"""Render the held-out conditional RGB benchmark: python plot_conditional_benchmark.py RESULTS.json FIGURE.png"""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter


def extract(data):
    """Verify that each seed measured the same steps on a nonempty held-out set."""
    total = data["training"]["steps"]
    runs = data["runs"]
    if not runs or len({r["seed"] for r in runs}) != len(runs):
        raise ValueError("Expected at least one run and one unique seed per run")
    steps, traces = None, []
    for run in runs:
        history = sorted(run["history"], key=lambda h: h["step"])
        current = [h["step"] for h in history]
        if (not current or current[0] != 0 or current[-1] != total
                or len(set(current)) != len(current) or (steps is not None and steps != current)):
            raise ValueError("All seeds must have the same checkpoints from step 0 to the final step")
        steps = current
        values = []
        for h in history:
            bpb = [float(h[k]) for k in ("reported_loss_bpb", "generation_distribution_bpb")]
            n, correct = h["examples"], h["greedy_exact_suffix_matches"]
            if not (all(math.isfinite(v) and v >= 0 for v in bpb) and n > 0 and 0 <= correct <= n):
                raise ValueError(f"Invalid metric at seed {run['seed']}, step {h['step']}")
            values.append((*bpb, 100 * correct / n))
        traces.append(values)
    return steps, traces


def render(data, destination):
    steps, runs = extract(data)
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.8), sharex=True)
    fig.subplots_adjust(left=.135, right=.95, top=.79, bottom=.14, hspace=.50)
    fig.suptitle("Conditional RGB on held-out text", x=.085, y=.973, ha="left",
                 fontsize=18, fontweight="bold", color="#192b38")
    count = len(runs)
    subtitle = (f"{count} seeds  ·  lines show means, bands span the observed range"
                if count > 1 else "Single seed  ·  markers show measured checkpoints")
    fig.text(.085, .913, subtitle, ha="left", fontsize=10, color="#425565")

    axes[0].set_title("A   Generator likelihood", loc="left", fontsize=12, fontweight="bold", pad=9)
    suffix = data["training"].get("suffix_bytes")
    panel_b = f"B   Greedy exact match for the {suffix}-byte suffix" if suffix else "B   Greedy exact match"
    axes[1].set_title(panel_b, loc="left", fontsize=12, fontweight="bold", pad=9)

    # The objective and independently computed chain-rule loss now coincide.
    # Plot their validated common value once and state the audit error separately.
    for k, ax, color in ((1, axes[0], "#006e79"), (2, axes[1], "#315c85")):
        samples = [[trace[j][k] for trace in runs] for j in range(len(steps))]
        if count > 1:
            ax.fill_between(steps, [min(v) for v in samples], [max(v) for v in samples],
                            color=color, alpha=.19, linewidth=0, zorder=1)
        ax.plot(steps, [fmean(v) for v in samples], marker="o", color=color,
                markersize=4.3, linewidth=1.8, clip_on=False, zorder=3)
    checkpoint_error = max(abs(row[0] - row[1]) for trace in runs for row in trace)
    fig.text(.085, .027, f"Maximum objective vs. generator difference across checkpoints: "
             f"{checkpoint_error:.2g} bits/byte", fontsize=9, color="#425565")
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color("#a4b0b7")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d8dee2", linewidth=.7)
        ax.tick_params(colors="#3c4c56", labelsize=9)
        ax.set_xlim(steps[0], steps[-1])
    axes[0].set_ylabel("Bits per byte", fontsize=10)
    axes[0].set_ylim(bottom=0)
    axes[0].yaxis.set_major_locator(MaxNLocator(nbins=5))
    axes[1].set_ylabel("Greedy exact match", fontsize=10)
    axes[1].set_ylim(0, 100)
    axes[1].set_yticks([0, 25, 50, 75, 100])
    axes[1].yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    if len(steps) <= 8:
        axes[1].set_xticks(steps)
    else:
        axes[1].xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    axes[1].set_xlabel("Optimizer updates", fontsize=10)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, format="png", dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(json.loads(args.results.read_text(encoding="utf-8")), args.output)


if __name__ == "__main__":
    main()
