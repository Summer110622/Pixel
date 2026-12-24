"""Run fixed source mutations in isolated temporary copies, never the working tree.

A detection is a pytest assertion/test failure (exit 1), not a collection error.
Only behaviorally meaningful selected mutations are included; this is not a
complete mutation score for Pixel.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
T = "tests/test_audit_regressions.py::"
CASES = [
    ("M1", "pixel/modeling_pixel.py", "dropout_p=self.attn_dropout if self.training else 0.0,", "dropout_p=self.attn_dropout,", "test_generation_long_context_and_dropout"),
    ("M2", "pixel/modeling_pixel.py", "self._encode(context[:, -self.config.max_position_embeddings:])", "self._encode(context)", "test_generation_long_context_and_dropout"),
    ("M3", "pixel/modeling_pixel.py", "/ temperature\n", "/ 1.0\n", "test_sampling_temperature_and_top_k_original_ids"),
    ("M4", "pixel/modeling_pixel.py", "        if top_k:\n", "        if False:\n", "test_sampling_temperature_and_top_k_original_ids"),
    ("M5", "pixel/modeling_pixel.py", "return indices.gather(-1, choice).squeeze(-1)", "return choice.squeeze(-1)", "test_sampling_temperature_and_top_k_original_ids"),
    ("M6", "pixel/modeling_pixel.py", "if max_new_pixels < 0 or top_k < 0:", "if False:", "test_bad_generation_options"),
    ("M7", "pixel/modeling_pixel.py", "if not math.isfinite(temperature) or temperature < torch.finfo(torch.float32).tiny:", "if False:", "test_bad_generation_options"),
    ("M8", "pixel/configuration_pixel.py", "if not 0.0 <= hidden_dropout < 1.0 or not 0.0 <= attention_dropout < 1.0:", "if False:", "test_invalid_config"),
    ("M9", "pixel/configuration_pixel.py", "if hidden_size % num_attention_heads:", "if False:", "test_invalid_config"),
    ("M10", "pixel/configuration_pixel.py", "if intermediate_size <= 0 or max_position_embeddings <= 0:", "if False:", "test_invalid_config"),
    ("M12", "pixel/trainer.py", '    PixelConfig.register_for_auto_class("AutoConfig")\n    PixelForCausalLM.register_for_auto_class("AutoModelForCausalLM")', "    pass", "test_registered_remote_code"),
    ("M15", "examples/generate.py", "do_sample=not args.greedy", "do_sample=args.greedy", "test_generate_cli_greedy_flag"),
    ("M16", "examples/train.py", "stride=args.stride", "stride=None", "test_train_cli_stride_flag"),
    ("M18", "pixel/data.py", "if not rows:", "if False:", "test_empty_collator"),
    ("M21", "pixel/modeling_pixel.py", "        self.eval()\n        try:", "        try:", "test_generation_long_context_and_dropout"),
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = []
    with tempfile.TemporaryDirectory(prefix="pixel-mutations-") as temp:
        target = Path(temp)
        for folder in ("pixel", "tests", "examples"):
            shutil.copytree(ROOT / folder, target / folder, ignore=shutil.ignore_patterns("__pycache__"))
        env = dict(os.environ, PYTHONPATH=str(target), OMP_NUM_THREADS="2",
                   MKL_NUM_THREADS="2", HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
        for name, filename, old, new, test in CASES:
            path = target / filename
            original = path.read_text()
            if original.count(old) != 1:
                raise RuntimeError(f"{name}: source pattern no longer uniquely matches")
            path.write_text(original.replace(old, new))
            try:
                result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", T+test],
                    cwd=target, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, timeout=120)
            finally:
                path.write_text(original)
            row = {"mutation": name, "file": filename, "test": test, "exit_code": result.returncode,
                   "detected": result.returncode == 1 and "FAILED" in result.stdout,
                   "summary": [line for line in result.stdout.splitlines() if line.startswith("FAILED") or "failed," in line or "passed in" in line]}
            rows.append(row)
            print(name, row["detected"], row["summary"], flush=True)
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    if not all(r["detected"] for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
