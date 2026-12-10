"""Measure the held-out likelihood and greedy accuracy of the conditional RGB model on CPU."""
import argparse
import itertools
import json
import math
import platform
import random
import subprocess
from pathlib import Path

import torch
import transformers
import pixel
from pixel import PixelConfig, PixelForCausalLM, encode_text


def corpus():
    words = ("blue pink gray gold jade teal navy ruby", "wolf bear lion seal hare crab mole lynx",
             "coin ring book lamp bell card rope drum")
    sentences = [f"the {c} {a} saw a {i}. the {a} hid the {i}."
                 for c, a, i in itertools.product(*(w.split() for w in words))]
    random.Random(7).shuffle(sentences)
    assert len(set(sentences)) == 512 and all(len(s.encode()) == 48 for s in sentences)
    rows = torch.stack([encode_text(s) for s in sentences])
    return rows[64:], rows[:64]


# The model runs in float32. Accumulate the independent reference NLL in float64.
ALIGNMENT_ATOL_BPB = 1e-5


def generator_nll(model, context, target):
    """Score observed bytes with the R→G→B conditionals used by generate_pixels."""
    h = model._hidden(context)
    hg = h + model.condition_r(target[..., 0])
    hb = hg + model.condition_g(target[..., 1])
    nll = torch.zeros((), dtype=torch.float64, device=h.device)
    for channel, state in enumerate((h, hg, hb)):
        logits = model.channel_heads[channel](state)
        logp = logits.double().log_softmax(dim=-1)
        nll -= logp.gather(-1, target[..., channel, None]).sum()
    return nll.item()


@torch.inference_mode()
def evaluate(model, heldout):
    model.eval()
    reported_nll = joint_nll = correct = n_bytes = 0
    max_batch_gap = 0.0
    for batch in heldout.split(16):
        x, y = batch.float(), batch[:, 1:].long()
        n = y.numel()
        returned = model(pixel_values=x, labels=batch.long()).loss.item() * n
        reference = generator_nll(model, x[:, :-1], y)
        gap = abs(returned - reference) / (n * math.log(2))
        if not math.isfinite(gap) or gap > ALIGNMENT_ATOL_BPB:
            raise RuntimeError(
                f"Loss/chain-rule mismatch: {gap:.9g} bits/byte exceeds {ALIGNMENT_ATOL_BPB:g}"
            )
        max_batch_gap = max(max_batch_gap, gap)
        n_bytes += n
        reported_nll += returned
        joint_nll += reference
        generated = model.generate_pixels(x[:, :-2], max_new_pixels=2, do_sample=False, top_k=0)
        correct += (generated[:, -2:] == x[:, -2:]).flatten(1).all(1).sum().item()
    denom = n_bytes * math.log(2)
    return {"reported_loss_bpb": reported_nll/denom, "generation_distribution_bpb": joint_nll/denom,
            "max_batch_alignment_error_bpb": max_batch_gap, "greedy_exact_suffix_matches": int(correct),
            "examples": len(heldout), "bytes_scored": n_bytes}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", default=300, type=int)
    p.add_argument("--batch", default=32, type=int)
    p.add_argument("--seeds", default=[7, 17, 27], type=int, nargs="+")
    p.add_argument("--threads", default=2, type=int)
    p.add_argument("--eval-every", default=50, type=int)
    args = p.parse_args()
    if args.steps < 1 or min(args.batch, args.threads, args.eval_every) < 1:
        p.error("steps, batch, eval-every, and threads must be positive")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    train, heldout = corpus()
    cfg_args = {"hidden_size":64, "num_hidden_layers":2, "num_attention_heads":4,
                "intermediate_size":128, "max_position_embeddings":16}
    cfg = PixelConfig(**cfg_args)
    lr = .002
    repo = Path(pixel.__file__).resolve().parent
    try:
        sha = subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],
                                      stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        sha = None
    output = {"git_head_if_available":sha, "device":"cpu", "dtype":"float32",
              "torch":str(torch.__version__), "transformers":transformers.__version__,
              "python":platform.python_version(), "config":cfg_args,
              "training":{"steps":args.steps,"batch_size":args.batch,"learning_rate":lr,"optimizer":"AdamW",
                          "weight_decay":.01,"split_seed":7,"train_rows":len(train),"heldout_rows":len(heldout),
                          "eval_every":args.eval_every, "suffix_bytes":6,"prefix_bytes":42,"scored_bytes_per_row":45,"threads":args.threads},
              "audit":{"alignment_atol_bpb":ALIGNMENT_ATOL_BPB, "validation_batch_size":16},
              "runs":[]}
    for seed in args.seeds:
        torch.manual_seed(seed)
        model = PixelForCausalLM(cfg).float().cpu()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
        draw = torch.Generator().manual_seed(seed)
        history = [{"step": 0, **evaluate(model, heldout)}]
        for step in range(1, args.steps + 1):
            model.train()
            x = train[torch.randint(len(train), (args.batch,), generator=draw)].float()
            optimizer.zero_grad(set_to_none=True)
            loss = model(pixel_values=x, labels=x).loss
            loss.backward()
            optimizer.step()
            if step == args.steps or step % args.eval_every == 0:
                history.append({"step": step, **evaluate(model, heldout)})
        output["runs"].append({"seed":seed,"parameters":sum(p.numel() for p in model.parameters()),
                               "history": history})
    print(json.dumps(output, allow_nan=False, ensure_ascii=True))


if __name__ == "__main__":
    main()
