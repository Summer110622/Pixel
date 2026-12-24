# Configuration serialization follow-up (S1/S2)

Previous PR head: [83f8fe8](https://github.com/Summer110622/Pixel/tree/83f8fe82df3a5684020305b0b3cc66b213c66efb). An independent re-audit confirmed all earlier Q1–Q3 fixes and identified two low-severity issues. This change keeps the model architecture, weights, training loop and optimizer unchanged.

- **S1:** Existing scalar conversion is correct, but its test previously checked only numerical equality. Add native-type assertions and actual config save/reload for NumPy signed/unsigned integer dimensions, Fraction epsilon and NumPy floating initializer std. Also test actual small-model save/reload and exact output logits.
- **S2:** Normalize both dropout fields through the existing real-scalar validator, then enforce a finite probability in [0,1). Python/NumPy real scalars (including integer zero and Fraction) are converted to native float; bool, NumPy bool, tensors, strings, None, complex, nonfinite and out-of-range inputs are rejected with field-specific ValueError. The explicit boolean rejection is intentional; use 0.0 instead of False. No new dependency.

## Results

Local CPU Intel Xeon Platinum 8573C, Python 3.12.16, PyTorch 2.16.0+cpu, NumPy 2.5.5, pytest 9.2.0; modern Transformers 5.27.1 / accelerate 1.16.0 and compatibility Transformers 4.40.0 / accelerate 0.29.3.

| Full suite (including 47 new cases) | Passed | Failed |
| --- | ---: | ---: |
| Previous PR head, modern HF | 169 | 41 |
| Patched, modern HF | 210 | 0 |
| Patched, legacy HF | 210 | 0 |

S1 already worked before this patch; the new tests protect that behavior. The six selected source mutations are detected (6/6): N2 and N7 remove type normalization; two remove dropout normalization; two remove the upper-bound checks independently. The original M8 mutation harness was adjusted to match the new source; its existing detector was also rechecked. These are selected behavior checks, not a whole-repository mutation score. Prior selected mutation data are historical and are not claimed to have been rerun in full for this patch.

All fixed RGB histories (seeds 7/17/27, 300 updates, 448 train / 64 held-out synthetic rows) equal the previous three-seed histories exactly. Final suffix accuracy 88/192 (45.83%), mean reported training-distribution validation loss 0.364743792 BPB, independently summed generation-distribution likelihood 0.364743789 BPB. No test-informed tuning. The tested patch was uncommitted, so the JSON head field identifies the previous head. CPU-only; no new GPU/distributed/remote Hub test or local Lean build. GitHub Actions is separate.

[Suite summary](test_summary.json) · [Selected mutation results](mutations.json) · [Original M8 detector repeat](m8_legacy_detector.json) · [Three-seed raw repeat](rgb_3seeds.json)

Reproduce in both dependency environments:
```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 python -m pytest -q
python experiments/audit_20261224/config_mutations.py --output config_mutations.json
python -m experiments.benchmark_conditional_rgb --steps 300 --seeds 7 17 27 --threads 2 > rgb_3seeds.json
```

For the pre-patch suite, check out 83f8fe8 separately, copy only tests/test_config_serialization.py into it, and run pytest. All 163 previous cases plus the 47 new ones are included in each run. No cases skipped or deselected.
