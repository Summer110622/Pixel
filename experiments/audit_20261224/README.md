# Adversarial audit follow-up (2026-12-24 UTC)

See also the [second adversarial audit follow-up](followup/README.md) for Q1–Q3 fixes, 163-test validation, and the repeated three-seed parity check.

Base: [59085c7](https://github.com/Summer110622/Pixel/tree/59085c75df02cf583550142dbb11ebccbaa6e183). The original audit identified six issues. This follow-up preserves model architecture, weights, training objective, seeds, held-out data and optimizer. It changes input handling, evaluation reporting, documentation and tests. No new model-quality claim is made.

## P1: reproducibility, not a performance improvement

CPU Intel Xeon Platinum 8573C, Linux x86_64, Python 3.12.16, Transformers 5.27.1, tokenizers 0.23.3, safetensors 0.8.0, accelerate 1.16.0, float32, two PyTorch/OMP/MKL threads. The controlled second CPU wheel run changes torch only to 2.15.0+cpu, sharing the other dependencies. The linked historical published run has Python 3.11.18, torch 2.15.0+cpu and Transformers 5.27.0; differences from that historical row cannot be assigned solely to torch.

Same 448 training / 64 held-out synthetic English sentences, 45 scored bytes per row, 42-byte prefix plus 6-byte exact suffix, 300 AdamW steps, batch 32, LR .002, split seed 7. Fixed seeds 7/17/27 and expanded list 7/17/27/37/47/57/67/77/87/97. No LR search, post-hoc checkpoint selection, or edits to held-out examples. Values are means ± **sample SD across seeds**, not confidence intervals.

| CPU run | Seeds | Final BPB ↓ | Exact suffix ↑ | Correct / evaluated | Per-seed accuracy range |
|---|---:|---:|---:|---:|---:|
| Historical published | 3 | 0.411539 ± 0.063192 | 41.15 ± 31.73% | 79/192 | 4.69–62.50% |
| Base, controlled torch 2.15.0+cpu | 3 | 0.393916 ± 0.022520 | 27.08 ± 4.51% | 52/192 | 21.88–29.69% |
| Base, torch 2.16.0+cpu | 3 | 0.364744 ± 0.037986 | 45.83 ± 18.90% | 88/192 | 31.25–67.19% |
| Patched, torch 2.16.0+cpu | 3 | 0.364744 ± 0.037986 | 45.83 ± 18.90% | 88/192 | 31.25–67.19% |
| Base, torch 2.16.0+cpu, expanded | 10 | 0.379934 ± 0.026778 | 46.25 ± 17.37% | 296/640 | 18.75–68.75% |

The same three seeds have **identical full checkpoint histories** before and after the patch, including independent generator NLL, alignment error and suffix counts. The two base CPU wheels differ by 18.75 percentage points on the same three seeds, despite matching other package versions. The ten-seed final BPB spans 0.330023–0.417580. Averaging the 250/300 checkpoints within each of those ten seeds (secondary statistic, not replacing the final endpoint) gives 0.422595 ± 0.022156 BPB and 33.52 ± 12.03% exact. The original audit's 46.4% is corrected to 88/192 = 45.83% from its stated counts.

Matched parameter comparison re-run on the base at torch 2.16.0+cpu:

| Mode | Parameters | Published BPB | Re-run BPB | Re-run exact |
|---|---:|---:|---:|---:|
| RGB | 150,528 | 0.411539 | 0.364744 | 88/192 |
| Byte | 150,644 | 0.219648 | 0.219648 | 192/192 |
| BPE | 150,515 | 0.211417 | 0.211417 | 192/192 |

Byte/BPE differences are below 1e-7 in mean BPB. The RGB conclusion on this synthetic task is unchanged: it trails both sequential baselines. Equal steps/parameter counts are not equal wall-clock budgets. The patch does not solve numerical sensitivity or claim generalization. Lower LR or schedule stabilization would require separate train/dev tuning and fresh held-out evaluation; not attempted here.

![Audit figure](audit.png)

Raw: [expanded base](base_rgb_10seeds.json), [controlled torch 2.15](base_rgb_torch215_3seeds.json), [patched three seeds](patched_rgb_3seeds.json), [matched comparison](base_comparison_3seeds.json). The patched JSON's git_head_if_available is the base SHA because testing used an uncommitted working tree; the code tested is the patch in this PR.

## P2: regression and mutation tests

- Existing suite: 75 tests passed on the original base (included among the passes below).
- Original code with 47 new regression cases: 103 passed / 19 failed.
- Patched: **122 passed / 0 failed**, torch 2.16.0+cpu / Transformers 5.27.1 / accelerate 1.16.0.
- Patched compatibility: **122 passed / 0 failed**, same torch and Python, Transformers 4.40.0 / accelerate 0.29.3 / HF Hub 0.23.5 / tokenizers 0.19.1. Pytest plugin autoload disabled because the isolated dependency overlay still exposed the installed newer Hub's plugin entry point; no test was disabled.
- Selected 15 source mutations (M1–M10, M12, M15, M16, M18, M21) each failed the new targeted tests when introduced independently into isolated copies. See [mutation results](mutations.json) and [harness](mutation_check.py). This is 15/15 selected detectors, **not** a whole-repository mutation score; redundant/no-effect mutations M11/M13/M14/M20 and already detected M17/M19 from the original audit were not re-run. No intentionally broken code is included in the runtime patch.

Sampling tests use 8,192 draws, fixed seeds, preselected logits, support checks and tolerance .025 on probabilities. Long-context and dropout tests check exact repeatability, mixed mode restoration and prefix preservation. CLI tests exercise argument wiring; the original suite also performs a real optimizer step and reload.

## P3: text/file boundary

Before: an ordinary str naming an existing synthetic file read its contents. After: str is always literal text; Path and TextDataset.from_file explicitly request file reading. This is a breaking change for ambiguous string paths. Migrate to either explicit API; the CLI was already explicit. No private file contents were read.

## P4: paper provenance

The historical parallel-channel PDF and TeX source remain intact. The README and paper directory explicitly distinguish the old ~118k-parameter paper and smoke experiment from the current 150,528-parameter conditional model. Published results are not silently replaced.

## P5: evaluation denominator

Synthetic 58-byte text, 3 windows, observed shifted bytes 21/21/13, independently recomputed double-precision reference = **2.181779427 nats/byte**. Conventional Trainer eval_loss at batches 1 and 2 = 2.666627884 (22.22% high); at batch 3 and 4 = 2.181779385. The new explicit evaluate_bytes / score_bytes path agrees within 4.3e-8 nats/byte across all four batch sizes (55 bytes, about 3.147642 BPB). See [raw metric](byte_metric.json) and [reproduction](byte_metric.py).

The ordinary Trainer objective, gradient accumulation, and conventional eval_loss are unchanged. Use the explicit byte-weighted metric for research reporting. The helper supports a single unsharded model; distributed/accelerator-sharded scoring and byte-weighted training accumulation are not implemented by this PR.

## P6: validation

Reject boolean integer generation counts or model dimensions, invalid LayerNorm epsilon, subnormal-below-float32-tiny temperatures, and malformed local safetensors indexes with a clear ValueError. Existing modern/legacy checkpoint and codec tests pass in both HF versions. Legacy migration code and model dimensions/weights are not changed.

## Reproduction

From a checkout of the base, copy only the new test file to the base test directory to observe the 19 failures; from the patched checkout:

```sh
python -m pip install 'torch==2.16.0' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[train,bench,dev]' 'transformers==5.27.1' 'accelerate==1.16.0' 'tokenizers==0.23.3' 'safetensors==0.8.0'
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 python -m pytest -q
python -m experiments.benchmark_conditional_rgb --steps 300 --seeds 7 17 27 --threads 2 > results.json
python -m experiments.benchmark_conditional_rgb --steps 300 --seeds 7 17 27 37 47 57 67 77 87 97 --threads 2 > expanded.json
python -m experiments.compare_training --steps 300 --seeds 7 17 27 --no-plot --output-dir results
python experiments/audit_20261224/summarize.py results.json expanded.json
python experiments/audit_20261224/byte_metric.py
python experiments/audit_20261224/mutation_check.py --output mutations.json
python experiments/audit_20261224/plot_audit.py
```

Repeat the base RGB command in a second environment with torch 2.15.0+cpu and identical other dependencies for the controlled version comparison. CPU results, test counts and timings are local; GitHub CI and GPU, Lean, remote Hub loading, and distributed evaluation have not been verified here. No publication of new weights, no release or merge.
