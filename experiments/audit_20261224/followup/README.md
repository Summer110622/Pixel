# Second adversarial audit follow-up

Previous PR head: [4ee4ffa](https://github.com/Summer110622/Pixel/tree/4ee4ffacdedb44331cbe65cb64eadcf305e70200). The supplied independent re-audit reproduced the prior benchmark and 122 tests; its remaining findings Q1–Q3 are addressed here. Q4 was a corrected calculation already documented (88/192 = 45.83%). No changes to architecture, optimizer or training data.

## Q1: explicit file/text boundary

An old implicit `TextDataset("data.txt")` now emits a visible **FutureWarning** instructing the caller to use `from_file` or `Path` for files and `from_text` for literal strings. All implicit strings are warned, not only paths that exist. This deliberately avoids filesystem probes on arbitrary text (including extensionless names and paths on inaccessible or remote filesystems). The text remains literal; no implicit file reads are reintroduced. The explicit text entrypoint preserves UTF-8, CRLF and NUL, without warning or file metadata access. Tests use a synthetic local file; no private files are read.

This migration warning is not a fatal error under normal warning settings, so callers that suppress warnings still need to migrate. Explicit file APIs and CLI behavior remain unchanged. There is no commitment to reintroduce ambiguous file inference.

## Q2: add tests for the five surviving re-audit mutations

| Re-audit mutation | Added detector |
|---|---|
| R3: nonintegral dimensions accepted | Float, string, tensor and bool invalid dimensions; NumPy integer positive control |
| R10: missing evaluation mode | Dropout .5, reference eval score and two repeat runs, restore mixed modes |
| R12: nonfinite NLL accepted | Inject NaN / inf loss, assert ValueError and restored train mode |
| R13: missing device guard | Fake world_size 2 and hf_device_map separately, assert clear rejection |
| R14: evaluation override ignored | Different dataset lengths (4 vs 13 scored bytes) |

The evaluation calculation itself has not changed. The helper uses native model forward precision rather than Trainer autocast; these CPU FP32 tests do not establish mixed-precision/distributed behavior.

## Q3: input validation

- Validate model dimensions and generation counts as Python/NumPy integral scalars, rejecting booleans (including NumPy bool), floats and tensor scalars. Callers needing tensor values can explicitly extract an integer first.
- LayerNorm epsilon must be a real, finite number in [float32 tiny, float32 max]. The initializer standard deviation must be a real finite value in [0, float32 max]; deliberately zero initialization is supported. These guards do not guarantee numerically useful outputs for arbitrary extreme finite settings.
- Normalize local safetensors JSON parser RecursionError into the same clear ValueError. Tests use both valid deeply nested JSON (20,000 levels) and a controlled parser failure injection. The latter guards behavior across Python versions with differing recursion limits. No remote model or external path is used.

## Verification

Local CPU Intel Xeon Platinum 8573C, Linux x86_64, Python 3.12.16, torch 2.16.0+cpu, Transformers 5.27.1, accelerate 1.16.0, safetensors 0.8.0, tokenizers 0.23.3. Compatibility: Transformers 4.40.0, accelerate 0.29.3, HF Hub 0.23.5, tokenizers 0.19.1, same torch and Python.

| Suite | Pass | Fail |
|---|---:|---:|
| Previous PR head + 41 new cases | 139 | 24 |
| Updated (current HF) | 163 | 0 |
| Updated (legacy HF) | 163 | 0 |

Selected follow-up mutation checks: **12/12 detected**, including all five previous survivors R3/R10/R12/R13/R14. The first pass detected 11/12: its depth-only test did not cross the parser limit on this Python build. Replaced that weak detector with the explicit parser-failure injection and increased the real JSON nesting depth to 20,000; both original and mutated exception paths are now tested. See [initial results](mutations_initial.json) and [final results](mutations.json). The original 15 selected mutations were also rerun, all 15/15 detected ([raw](prior_mutations.json)). The combined 27/27 selected detections are not a whole-repository mutation score.

All fixed three RGB seeds (7/17/27), 300 steps, 448 train / 64 held-out rows, all checkpoint histories match the previous PR exactly, including independent NLL and exact counts: **88/192**, **0.3647437923569174 BPB**. No additional optimization or test-informed selection. See [raw repeat](rgb_3seeds.json); the git_head field is the prior head because the tested patch was uncommitted. The original 10-seed results and graphs remain unchanged.

The following commands reproduce the tests and selected mutation runs:

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 python -m pytest -q
python experiments/audit_20261224/followup_mutations.py --output followup_mutations.json
python experiments/audit_20261224/mutation_check.py --output prior_mutations.json
python -m experiments.benchmark_conditional_rgb --steps 300 --seeds 7 17 27 --threads 2 > rgb_3seeds.json
```

For the previous-head failures, check out 4ee4ffa in a separate directory and copy only the new `tests/test_audit_followup.py` into that checkout. The explicit warning migration test is expected to fail there. No test was skipped or deselected in the final full suites. GPU, sharded and distributed eval, and remote Hub tests were not rerun. GitHub CI for this second head is a separate check.
