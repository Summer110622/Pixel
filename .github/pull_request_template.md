# Pixel pull request

<!-- Mark project-specific checks N/A with a reason when they do not apply. Open as Draft if required evidence is missing. Maintainers decide merge readiness; this template is not an enforcement mechanism. -->

## Summary / 概要

<!-- Explain what changed, why, and what is out of scope. Link a related issue if one exists. -->
- Change and motivation:
- Related issue (if any):
- Compatibility or migration impact (or N/A):

## Verification / 検証

- Commands and environment (OS, Python, dependencies, device/dtype where relevant):
- Results (passed, failed, or not run; link logs if available):
- Regression test: expected behavior, before/after result, and an unchanged control:

## Required checks / 必須

- [ ] This PR addresses one concern; unrelated refactors and generated artifacts are excluded.
- [ ] Public APIs, defaults, and saved formats are preserved, or breaking changes and a migration path are documented.
- [ ] New third-party code, dependencies, data, and models have documented provenance and compatible terms; no secrets, personal data, or private weights/logs are included.
- [ ] Tests I did not run, failures, and known limitations are stated. I reviewed and can explain all submitted changes, including AI-assisted changes.

## Benchmark claims / 性能を主張する場合のみ

<!-- If none, write N/A. A synthetic test is not evidence of real-model quality. -->
- Base and changed revisions; model/data revisions; split, seeds, and run count:
- Exact command, hardware/software, dtype, batch/length, metric and denominator:
- Before → after with raw results, variation, and regressions:
- Measurement scope (what was included/excluded):
- [ ] Settings and budgets match, or differences are disclosed. Evaluation examples were not used to tune the change. No cherry-picking, hidden failures, or post-hoc metric changes.

## Pixel-specific checks / 該当項目のみ

- [ ] Codec/data: exact UTF-8 byte round trip, including multibyte input, genuine trailing NULs, partial RGB triplets, and padding masked out of the loss.
- [ ] Model/generation: causal prefix invariance and consistent R → G → B conditioning in training, likelihood scoring and generation; preserve prompt bytes for partial-triplet prompts.
- [ ] Checkpoints/config: save and reload; verify supported legacy checkpoints if the loading path changes.
- [ ] RGB vs byte/BPE comparisons: score the same underlying held-out bytes, exclude padding, and state context/training-budget differences. Separate teacher-forced scoring from free-running generation; do not claim equal-compute performance from equal steps alone.

## Maintenance ownership / 保守の同意・引き継ぎ

<!-- Required for runtime code, persistent formats, or new dependencies. For docs-only changes, state N/A and why. Choose one option. Do not name someone who has not agreed. -->

- [ ] I agree to maintain the code changed by this PR within the scope and period below.
- [ ] I cannot commit to ongoing maintenance. The proposed maintainer must confirm ownership in this PR before it is ready to merge.

- Owner (GitHub handle) and confirmation (this checkbox if you own it, or link to their confirmation):
- Scope (e.g., regression triage, bug fixes, compatibility updates):
- Support period or review date, and any exclusions:
- Handoff (tests, reproduction steps, and rollback/migration notes if relevant):

<!-- No indefinite support or guaranteed response time is implied. If no one has agreed to own an applicable change, keep the PR as Draft or do not merge it. -->

## Rollout / マージ前の確認

- Remaining blockers, risks, or rollback plan (or N/A):
