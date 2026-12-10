"""Compare three causal factorizations on the same 45 target bytes per row."""
import argparse
import itertools
import json
import math
import platform
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
from torch import nn

from experiments.train_transformer import BATCH, LR, OUTPUT, STEPS, corpus, suffix_matches
from pixel import PixelConfig, PixelForCausalLM
from pixel.modeling_pixel import PixelBlock, PixelPreTrainedModel

SEEDS = (7, 17, 27)
MODES = ("RGB", "Byte", "BPE")


class TokenLM(PixelPreTrainedModel):
    """Decoder-only Transformer with learned token embeddings and an untied LM head."""

    def __init__(self, config, vocab_size):
        super().__init__(config)
        h = config.hidden_size
        self.tokens = nn.Embedding(vocab_size, h)
        self.positions = nn.Embedding(config.max_position_embeddings, h)
        self.blocks = nn.ModuleList(PixelBlock(config) for _ in range(config.num_hidden_layers))
        self.norm = nn.LayerNorm(h, eps=config.layer_norm_eps)
        self.head = nn.Linear(h, vocab_size)
        self.post_init()

    def forward(self, ids):
        t = ids.size(1)
        x = self.tokens(ids) + self.positions(torch.arange(t, device=ids.device))
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


def as_text(rows):
    return [bytes(row).decode("ascii") for row in rows.flatten(1).tolist()]


def fit_bpe(train):
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(r"[A-Za-z]+|[^A-Za-z]"), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(as_text(train), trainers.BpeTrainer(
        vocab_size=384, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    return tokenizer


def bpe_rows(tokenizer, rows):
    data = []
    for text in as_text(rows):
        ids = tokenizer.encode(text).ids
        # Boundaries after byte 3 (loss) and byte 42 (free generation) are token boundaries.
        assert tokenizer.decode(ids) == text
        assert ids[:1] == tokenizer.encode(text[:3]).ids
        assert ids[:20] == tokenizer.encode(text[:42]).ids and len(ids) == 23
        data.append(ids)
    return torch.tensor(data)


def loss_in_nats(mode, model, rows):
    if mode == "RGB":
        return model(pixel_values=rows, labels=rows).loss
    prefix = 3 if mode == "Byte" else 1
    logits = model(rows[:, :-1])[:, prefix - 1:]
    total = F.cross_entropy(logits.flatten(0, 1), rows[:, prefix:].reshape(-1), reduction="sum")
    return total / (len(rows) * 45)


@torch.no_grad()
def measure(mode, model, rows, tokenizer):
    model.eval()
    nats = sum(loss_in_nats(mode, model, batch).item() * len(batch) for batch in rows.split(BATCH))
    if mode == "RGB":
        correct = suffix_matches(model, rows)
    else:
        start = 42 if mode == "Byte" else 20
        prefix = rows[:, :start]
        # Six token steps suffice for six bytes even if BPE emits individual bytes.
        generated = prefix
        for _ in range(6):
            prediction = model(generated)[:, -1].argmax(-1, keepdim=True)
            generated = torch.cat((generated, prediction), dim=1)
        if mode == "Byte":
            correct = int((generated == rows).all(1).sum())
        else:
            endings = tokenizer.decode_batch(generated[:, start:].tolist())
            targets = tokenizer.decode_batch(rows[:, start:].tolist())
            correct = sum(ending.startswith(target) for ending, target in zip(endings, targets))
    return {"bpb": nats / (len(rows) * math.log(2)), "correct": correct}


def make_model(mode, width, bpe_vocab_size):
    cfg = PixelConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                      intermediate_size=width, max_position_embeddings=16 if mode == "RGB" else 48)
    if mode == "RGB":
        return PixelForCausalLM(cfg)
    return TokenLM(cfg, {"Byte": 256, "BPE": bpe_vocab_size}[mode])


def trainable_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def matched_widths(bpe_vocab_size):
    # The FFN count is affine in its width. Bracket the measured RGB budget for
    # each baseline, then choose the narrowest overall parameter-count spread.
    def count(mode, width):
        return trainable_count(make_model(mode, width, bpe_vocab_size))

    with torch.random.fork_rng(devices=[]):
        target = count("RGB", 128)
        choices = []
        for mode in ("Byte", "BPE"):
            at_one = count(mode, 1)
            delta = count(mode, 2) - at_one
            lo = max(1, 1 + (target - at_one) // delta)
            choices.append([(w, count(mode, w)) for w in (lo, lo + 1)])

    def spread(pair):
        counts = [target] + [n for _, n in pair]
        return max(counts) / min(counts) - 1

    best = min(itertools.product(*choices), key=spread)
    if spread(best) > 0.0012:
        raise ValueError(f"Parameter-count spread {spread(best):.3%} exceeds 0.12%")
    return {"RGB": 128, "Byte": best[0][0], "BPE": best[1][0]}


def run(mode, seed, data, batches, tokenizer, width):
    torch.manual_seed(seed)
    train, test = data
    model = make_model(mode, width, tokenizer.get_vocab_size())
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    history = [{"step": 0, **measure(mode, model, test, tokenizer)}]
    for step, indices in enumerate(batches, start=1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_in_nats(mode, model, train[indices]).backward()
        optimizer.step()
        if step % 25 == 0 or step == len(batches):
            history.append({"step": step, **measure(mode, model, test, tokenizer)})
    return {"seed": seed, "mode": mode, "parameters": trainable_count(model),
            "ffn_width": width, "history": history}


def plot(results, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4))
    fig.subplots_adjust(left=.08, right=.98, bottom=.16, top=.76, wspace=.28)
    colors = {"RGB": "#b24925", "Byte": "#25649b", "BPE": "#17745d"}
    for mode, marker in zip(MODES, ("o", "s", "^")):
        runs = [r["history"] for r in results["runs"] if r["mode"] == mode]
        steps = [p["step"] for p in runs[0]]
        for ax, key, scale in zip(axes, ("bpb", "correct"), (1, 100 / results["heldout_rows"])):
            values = np.array([[p[key] for p in run] for run in runs]) * scale
            ax.fill_between(steps, values.min(0), values.max(0), color=colors[mode], alpha=.11)
            ax.plot(steps, values.mean(0), marker=marker, markersize=3, linewidth=2,
                    color=colors[mode], label=mode)
    for ax in axes:
        ax.set(xlabel="Optimizer step", xlim=(0, results["steps"]))
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    axes[0].set(title="Held-out prediction loss", ylabel="Bits per original target byte", ylim=(0, None))
    axes[1].set(title="Greedy generation from 42 bytes", ylabel="Exact six-byte suffix (%)",
                ylim=(-3, 103), yticks=range(0, 101, 25))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", frameon=False, ncol=3)
    fig.savefig(output_dir / "conditional_rgb_comparison.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--batch-size", type=int, default=BATCH)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.batch_size) < 1:
        parser.error("steps and batch-size must be positive")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    train, test = corpus()
    tokenizer = fit_bpe(train)
    datasets = {"RGB": (train, test), "Byte": (train.flatten(1).long(), test.flatten(1).long()),
                "BPE": (bpe_rows(tokenizer, train), bpe_rows(tokenizer, test))}
    widths = matched_widths(tokenizer.get_vocab_size())
    results = dict(rgb_factorization="conditional", train_rows=len(train), heldout_rows=len(test), target_bytes_per_row=45,
                   split_seed=7, seeds=args.seeds, steps=args.steps, batch_size=args.batch_size, learning_rate=LR,
                   bpe_vocab=tokenizer.get_vocab_size(), device="cpu", python=platform.python_version(),
                   torch=torch.__version__, transformers=transformers.__version__, runs=[])
    for seed in args.seeds:
        sampler = torch.Generator().manual_seed(seed)
        batches = torch.randint(len(train), (args.steps, args.batch_size), generator=sampler)
        for mode in MODES:
            result = run(mode, seed, datasets[mode], batches, tokenizer, widths[mode])
            print(mode, seed, result["parameters"], result["history"][-1], flush=True)
            results["runs"].append(result)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "conditional_rgb_comparison.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n")
    if not args.no_plot:
        plot(results, args.output_dir)


if __name__ == "__main__":
    main()
