"""Integration test for the documented training CLI; install the train extra."""
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from transformers import set_seed

from pixel import PixelConfig, PixelForCausalLM


def test_cli_cpu_optimizer_step_and_checkpoint_reload(tmp_path):
    pytest.importorskip("accelerate", reason="CLI smoke test needs the train extra")
    root = Path(__file__).resolve().parents[1]
    path = tmp_path / "data.txt"
    # One partially padded row exercises masking in a real backward pass.
    path.write_text("abcdefg", encoding="utf-8")
    dest = tmp_path / "checkpoint"
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", HF_HUB_OFFLINE="1",
               PYTHONPATH=os.pathsep.join((str(root), os.environ.get("PYTHONPATH", ""))))
    result = subprocess.run(
        [sys.executable, str(root / "examples" / "train.py"), "--cpu", "--text", str(path),
         "--output_dir", str(dest), "--block_size", "3", "--batch_size", "1",
         "--epochs", "1", "--hidden_size", "16", "--layers", "1", "--heads", "2",
         "--seed", "817", "--gradient_checkpointing"],
        cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, timeout=180,
    )
    assert result.returncode == 0, result.stdout
    assert "(optimizer steps: 1)" in result.stdout
    restored = PixelForCausalLM.from_pretrained(dest, local_files_only=True).eval()
    set_seed(817)
    initial = PixelForCausalLM(PixelConfig(hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=64, max_position_embeddings=3))
    assert not torch.equal(initial.input_projection.weight, restored.input_projection.weight)
    x = torch.tensor([[[97, 98, 99], [100, 101, 102], [103, 0, 0]]])
    with torch.no_grad():
        out = restored(pixel_values=x, labels=x.masked_fill(x == 0, -100))
    assert torch.isfinite(out.loss)
