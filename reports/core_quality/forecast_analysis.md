# Bounded causal-feature ablation — 2026-11-29

**NO GAIN at the predeclared practical gate.** The hosted experiment completed
18/18 fits. Activity features have small positive MAE differences against the
matched causal40 refit, but neither hypothesis reaches 3% mean gain. Both lose
to the existing matched hurdle and fixed 80/20 hurdle/MLP-B controls.
Stop point research under plan5G.md §13; retain the frozen champion.

## Protocol and evidence

- Kaggle version 2: `truongbaokien/5g-ni-causal-network-features-and-alert-policy`.
- Source `9319837c838361d2bad9453ba6384be3b4dc0dc3`; launcher-only correction
  `6f8b447`. Model/data/protocol did not change for the technical rerun.
- [Protocol](../../configs/core_quality.yaml): fit/stop/score endpoints
  335/383/443 and 395/443/503, seed 17, stride 2, 500-round cap, patience 50.
- C0 = historical C1 parameters refitted on each matched training prefix;
  H = causal cell/BS context; A = causal activity inputs. No combined arm.
- Each fold has 60/55/37 scoring origins at +1/+6/+24h, 2,880 beams, respectively
  172,800/158,400/106,560 valid pairs. All eight models have 100% coverage.
- [Metrics](forecast_ablation.csv), [diagnostics](forecast_diagnostics.csv),
  [paired intervals](forecast_intervals.csv), [run metadata](run_metadata.json)
  and [import verification](import_verification.json) are preserved verbatim or
  checked by hash. Original-unit MAE/RMSE; WAPE is an error/actual ratio.

## All declared feature hypotheses

Mean gain is the arithmetic mean of the three per-horizon relative MAE gains
against the matched C0, computed from saved hosted aggregate rows.

| Fold | Hypothesis | +1h gain | +6h gain | +24h gain | Mean gain | 3% gate |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| inner1 | H | 0.0076% | -0.1635% | -0.2950% | -0.1503% | FAIL |
| inner1 | A | 0.1363% | 0.2229% | 0.1702% | 0.1765% | FAIL |
| inner2 | H | 0.0058% | -0.1812% | 0.0341% | -0.0471% | FAIL |
| inner2 | A | 0.0480% | 0.2561% | 0.1206% | 0.1416% | FAIL |

| inner2 model | +1h MAE | +6h MAE | +24h MAE |
| --- | ---: | ---: | ---: |
| C0 matched causal40 | 0.241671 | 0.256858 | 0.262343 |
| H | 0.241657 | 0.257323 | 0.262253 |
| A | 0.241555 | 0.256200 | 0.262026 |
| Hurdle control | 0.238425 | 0.255061 | 0.260410 |
| Fixed 80/20 hurdle/MLP-B control | 0.237189 | 0.253525 | 0.259279 |

The 500-draw paired BS-cluster intervals are candidate MAE minus control MAE;
negative favors the candidate. Every H/A interval versus the fixed blend is
strictly positive in both folds. For example inner2 A minus fixed blend is
+0.004367 [0.003670, 0.005119] at +1h and +0.002675
[0.001855, 0.003528] at +6h. Statistically detectable small gains against C0
do not establish superiority against the stronger existing research control.

## What the diagnostics support

Activity inputs do not resolve peak underprediction or inactive/active ambiguity.
On inner2 +6h, A's MAE on fit-P90 exceedances is 0.701039 versus C0 0.703155
and fixed blend 0.687913. On zero-to-active pairs it is 0.175759 versus
C0 0.175633 and fixed blend 0.173630. On true zeros, A MAE is 0.077098 and
strict zero FP is 99.8578%; strict FP counts any positive prediction, however
small. Lower pooled error is therefore insufficient evidence of useful alerts.

Observed group context adds little incremental signal under this model/protocol.
That is a bounded negative result, not proof of an intrinsic error floor, lack
of all spatial dependence or a reason to start an architecture search. The
hierarchical candidate also needs full cell/BS context; the 24-beam demo does
not provide a validated deployment route for it.

These are repeatedly used development windows, not independent generalization
tests. No observations at index >=504 were supplied to the worker. Raw records
and trained checkpoints remain on Kaggle Output; local review reads aggregates
and metadata only. No champion replacement or holdout replay occurred.
