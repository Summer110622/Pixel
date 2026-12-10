"""Train Pixel on disjoint combinations of colors, animals, and objects."""
import argparse
import itertools
import json
import math
import platform
import random
from pathlib import Path

import torch
import transformers
from pixel import PixelConfig, PixelForCausalLM, encode_text


OUTPUT = Path(__file__).resolve().parent / "runs" / "conditional_rgb"
SEED = 7
STEPS = 300
BATCH = 32
LR = 0.002


def corpus():
    colors = "blue pink gray gold jade teal navy ruby".split()
    animals = "wolf bear lion seal hare crab mole lynx".split()
    items = "coin ring book lamp bell card rope drum".split()
    rows = [f"the {color} {animal} saw a {item}. the {animal} hid the {item}."
            for color, animal, item in itertools.product(colors, animals, items)]
    random.Random(SEED).shuffle(rows)
    assert len(set(rows)) == 512 and all(len(row.encode()) == 48 for row in rows)
    pixels = torch.stack([encode_text(row) for row in rows])
    return pixels[64:], pixels[:64]


@torch.no_grad()
def bits_per_byte(model, rows):
    loss_sum = sum(model(pixel_values=batch, labels=batch).loss.item() * len(batch)
                   for batch in rows.split(BATCH))
    return loss_sum / (len(rows) * math.log(2))


@torch.no_grad()
def suffix_matches(model, rows):
    # The last two pixels encode a space, the repeated four-letter item and a period.
    generated = model.generate_pixels(rows[:, :-2], max_new_pixels=2, do_sample=False, top_k=0)
    return int((generated[:, -2:] == rows[:, -2:]).flatten(1).all(1).sum())


def position_baseline(train, heldout):
    # One categorical distribution per byte position, fit only on the training split.
    targets = train.flatten(1)[:, 3:].long()
    counts = torch.full((45, 256), 0.01)
    counts.scatter_add_(1, targets.T, torch.ones_like(targets.T, dtype=counts.dtype))
    probs = counts / counts.sum(1, keepdim=True)
    targets = heldout.flatten(1)[:, 3:].long()
    bits = -probs.gather(1, targets.T).log2().mean().item()
    correct = (probs[-6:].argmax(1) == targets[:, -6:]).all(1).sum().item()
    return bits, correct


def plot(results, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    history = results["history"]
    steps = [point["step"] for point in history]
    fig, (loss_ax, recall_ax) = plt.subplots(1, 2, figsize=(10, 4),
                                             gridspec_kw={"width_ratios": [1.45, 1]},
                                             layout="constrained")
    for ax in (loss_ax, recall_ax):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e4e7eb")
        ax.set_axisbelow(True)
        ax.set_xlabel("Optimizer step")
    loss_ax.plot(steps, [p["train_bpb"] for p in history], color="#185c89", label="Train")
    loss_ax.plot(steps, [p["heldout_bpb"] for p in history], "o--", ms=3,
                 color="#b34427", label="Held out")
    loss_ax.axhline(results["baseline_bpb"], color="#525b65", ls=":", label="Position baseline")
    loss_ax.set(title="Next-pixel prediction", ylabel="Bits per predicted byte", ylim=(0, None))
    loss_ax.legend(frameon=False)
    n = results["heldout_rows"]
    recall_ax.plot(steps, [100 * p["suffix_correct"] / n for p in history], "o-",
                   ms=4, color="#b34427", label="Held out")
    recall_ax.axhline(100 * results["baseline_suffix_correct"] / n,
                      color="#525b65", ls=":", label="Position baseline")
    recall_ax.set(title="Generate the last two pixels", ylabel="Exact suffix match (%)",
                  ylim=(-3, 103), yticks=range(0, 101, 25))
    recall_ax.legend(frameon=False)
    fig.savefig(output_dir / "conditional_rgb_heldout.png", dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    train, heldout = corpus()
    config = PixelConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                         intermediate_size=128, max_position_embeddings=16)
    model = PixelForCausalLM(config).cpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    baseline_bpb, baseline_correct = position_baseline(train, heldout)
    history = []
    for step in range(STEPS + 1):
        if step % 25 == 0:
            model.eval()
            history.append(dict(step=step, train_bpb=bits_per_byte(model, train),
                                heldout_bpb=bits_per_byte(model, heldout),
                                suffix_correct=suffix_matches(model, heldout)))
        if step == STEPS:
            break
        model.train()
        batch = train[torch.randint(len(train), (BATCH,))]
        optimizer.zero_grad(set_to_none=True)
        model(pixel_values=batch, labels=batch).loss.backward()
        optimizer.step()

    results = dict(rgb_factorization="conditional", seed=SEED, steps=STEPS, batch_size=BATCH, learning_rate=LR,
                   parameters=sum(p.numel() for p in model.parameters()),
                   train_rows=len(train), heldout_rows=len(heldout), device="cpu",
                   python=platform.python_version(), torch=torch.__version__,
                   transformers=transformers.__version__, baseline_bpb=baseline_bpb,
                   baseline_suffix_correct=baseline_correct, history=history)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "conditional_rgb_heldout.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n")
    if not args.no_plot:
        plot(results, args.output_dir)
    print(json.dumps(history[-1]))


if __name__ == "__main__":
    main()
