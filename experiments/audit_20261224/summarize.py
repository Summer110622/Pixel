"""Summarize all fixed runs; final checkpoint is not selected after evaluation."""
import argparse
import json
import statistics as st
from pathlib import Path


def stats(values):
    return dict(mean=st.mean(values), sample_sd=st.stdev(values) if len(values)>1 else None,
                min=min(values), max=max(values), n=len(values))


def summarize(data):
    runs = data["runs"]
    last = [r["history"][-1] for r in runs]
    accuracy = lambda x: 100*x["greedy_exact_suffix_matches"]/x["examples"]
    return {
        "seed_ids": [r["seed"] for r in runs],
        "final_bpb": stats([x["reported_loss_bpb"] for x in last]),
        "final_exact_percent": stats([accuracy(x) for x in last]),
        "last_two_checkpoints_bpb": stats([st.mean(x["reported_loss_bpb"] for x in r["history"][-2:]) for r in runs]),
        "last_two_checkpoints_exact_percent": stats([st.mean(accuracy(x) for x in r["history"][-2:]) for r in runs]),
        "last_step": last[0]["step"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", nargs="+", type=Path)
    args = p.parse_args()
    for path in args.input:
        print(path.name, json.dumps(summarize(json.loads(path.read_text())), allow_nan=False))


if __name__ == "__main__":
    main()
