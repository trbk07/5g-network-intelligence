# Frozen risk-policy chronology correction protocol

Declared before corrected scoring. This is a correction of a demonstrated bug
under plan5G.md section 13 and T6.6, not another model/weight/policy experiment.
The original execution and scientific artifacts remain immutable.

## Authority, limits and scope

The plan explicitly allows a new correction/version with provenance for real
historical bugs. Apply that provision narrowly: **one hosted CPU evaluation,
zero model fits, zero calibration fits, zero threshold/comparator selections**.
Cap worker computation at 120 seconds and the Kaggle runtime at 600 seconds.
Do not increase/reset the 24-hour engineering or 8-hour hosted cumulative caps.
The original 18-fit study and its used bootstrap technical rerun remain closed.
No automatic retry, additional hypothesis, point experiment or dataset search.

Earlier handoff wording left a stop-rule decision pending. This protocol records
the decision: a no-fitting, no-selection correction of frozen decisions falls
under the existing bug-correction provision. It does not permit repeating the
training/policy-selection worker or extending any search. If this single
correction fails, report the error and stop.

## Pinned inputs and unchanged decisions

Use only the six archived risk-record files, original policy JSON, original
comparison CSV and run metadata from hosted worker version 2. Match the original
output-manifest SHA256 in `configs/risk_policy_correction.json` and verify every
consumed member before loading it. Reuse all six original cutoffs per horizon/
level and the comparator identity recorded in the original policy rows. Do not
sort policy candidates, call threshold selection, fit a classifier or calibrator,
load a model checkpoint, or use raw observations from a different source.

The input is the original development prefix only. Indices >=504 and original
holdout are forbidden. Source code and configuration are committed before the
single cloud submission. Checkpoints remain on Kaggle; only aggregate metrics,
partition/decision identities, manifests and execution metadata are imported.

## Deterministic correction

Policy labels end at473. A frozen decision therefore requires origin t>=473.
Intersect that condition with each original scoring axis; do not refit policies
on a longer interval or choose windows using their observed metrics.

| Horizon | Original score origins | Corrected assessment origins | Target times | Count |
| --- | --- | --- | --- | ---: |
| +1h | 443..502 | 473..502 | 474..503 | 30 |
| +6h | 443..497 | 473..497 | 479..503 | 25 |
| +24h | 443..479 | 473..479 | 497..503 | 7 |

Retain every eligible beam and label on these axes. Missing labels remain missing;
missing scores on an eligible label are an error, never a reason to improve the
common mask. Report all six models, both levels, counts, coverage, TP/FP/FN/TN,
precision/recall/F1/FPR, AP and direct-score Brier. Apply the original fixed
cutoffs only. No assessment-derived threshold or ranking cutoff is produced.
Keep paired BS-cluster 500-draw recall/precision intervals, seed17, using the
existing implementation. P90 remains primary; P95 cannot rescue its outcome.

## Interpretation and stopping

This correction is on previously viewed development labels. It repairs causal
availability; it does not undo prior exposure or establish generalization.
Only seven +24h origins remain; BS clustering does not measure arbitrary temporal
uncertainty. No outcome authorizes promotion without fresh independent evidence.
Report the result even if weaker, undefined or negative; preserve the invalid
original assessment as superseded evidence. Stop after this evaluation regardless
of its metrics. The original user goal stays incomplete unless every remaining
quality/generalization requirement is independently verified.
