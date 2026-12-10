"""Small end-to-end comparison using the same CLI, corpus and evaluation as a full run."""
import json
import math
from pathlib import Path
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]


def test_comparison_runs_all_modes_and_matches_parameters(tmp_path):
    subprocess.run(
        [sys.executable, "-m", "experiments.compare_training", "--steps", "1",
         "--batch-size", "2", "--seeds", "7", "--no-plot", "--output-dir", str(tmp_path)],
        cwd=ROOT, check=True,
    )
    output = tmp_path / "conditional_rgb_comparison.json"
    assert list(tmp_path.iterdir()) == [output]
    report = json.loads(output.read_text())
    assert report["rgb_factorization"] == "conditional"
    assert report["target_bytes_per_row"] == 45
    assert {r["mode"] for r in report["runs"]} == {"RGB", "Byte", "BPE"}
    counts = [r["parameters"] for r in report["runs"]]
    assert max(counts) / min(counts) - 1 <= 0.0012
    for run in report["runs"]:
        assert [p["step"] for p in run["history"]] == [0, 1]
        for point in run["history"]:
            assert math.isfinite(point["bpb"]) and point["bpb"] > 0
            assert 0 <= point["correct"] <= report["heldout_rows"]


def test_suffix_evaluator_scores_public_greedy_generation(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from experiments.train_transformer import suffix_matches

    rows = torch.arange(2 * 16 * 3, dtype=torch.uint8).reshape(2, 16, 3)

    class Generator:
        def generate_pixels(self, prefix, *, max_new_pixels, do_sample, top_k):
            assert torch.equal(prefix, rows[:, :-2])
            assert max_new_pixels == 2 and not do_sample and top_k == 0
            samples = rows.clone()
            samples[1, -1, -1] ^= 1
            return samples

    assert suffix_matches(Generator(), rows) == 1
