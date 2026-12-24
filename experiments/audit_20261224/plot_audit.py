"""Plain matplotlib figures; no omitted seeds and no quality claim from fixes."""
import json
import math
from pathlib import Path
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def main():
    base = json.loads((ROOT/"base_rgb_10seeds.json").read_text())
    patch = json.loads((ROOT/"patched_rgb_3seeds.json").read_text())
    old = json.loads((ROOT.parent/"conditional_rgb_benchmark.json").read_text())
    cases = [("Published\n2.15.0+cpu", old), ("Re-run\n2.16.0+cpu", {**base,"runs":base["runs"][:3]}),
             ("Patched\n2.16.0+cpu", patch), ("Expanded\n2.16.0+cpu", base)]
    alt = ROOT/"base_rgb_torch215_3seeds.json"
    if alt.exists():
        cases.insert(1, ("Controlled\n2.15.0+cpu",json.loads(alt.read_text())))
    metric = json.loads((ROOT/"byte_metric.json").read_text())["patched"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), constrained_layout=True)
    for ax, field, ylabel in [(axes[0],"reported_loss_bpb","Bits per target byte"),
                              (axes[1],"greedy_exact_suffix_matches","Exact six-byte suffix (%)")]:
        for i,(label,data) in enumerate(cases):
            vals = [r["history"][-1][field] for r in data["runs"]]
            if field.startswith("greedy"):
                vals = [100*v/r["history"][-1]["examples"] for v,r in zip(vals,data["runs"])]
            ax.scatter([i+(.04*(j-(len(vals)-1)/2)) for j in range(len(vals))], vals, s=22, alpha=.75)
            mean=st.mean(vals)
            ax.errorbar(i,mean,yerr=st.stdev(vals),fmt="_",color="black",capsize=4)
        ax.set_xticks(range(len(cases)),[f"{k}\nn={len(d['runs'])}" for k,d in cases],fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
    axes[1].set_ylim(0,100)
    b = [r["batch"] for r in metric["runs"]]
    axes[2].plot(b,[r["trainer_eval_loss"]/math.log(2) for r in metric["runs"]],"o-",label="Trainer eval_loss / ln 2")
    axes[2].plot(b,[r["bits_per_byte"] for r in metric["runs"]],"s-",label="Byte-weighted BPB")
    axes[2].axhline(metric["reference_byte_nll"]/math.log(2),linestyle="--",color="black",label="Independent reference")
    axes[2].set(xlabel="Evaluation batch size",ylabel="Bits per byte",xticks=b,ylim=(0,4.3))
    axes[2].legend(fontsize=8)
    axes[0].set_title("RGB loss at 300 updates")
    axes[1].set_title("RGB exact suffix at 300 updates")
    axes[2].set_title("55 scored bytes: metric bias")
    fig.suptitle("Pixel audit | synthetic tasks only | points = seeds; bars = mean ± sample SD")
    fig.savefig(ROOT/"audit.png",dpi=150)


if __name__ == "__main__":
    main()
