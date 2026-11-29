# Model card - frozen v1.0.0 LightGBM C1

**Deployment:** three global LightGBM `regression_l1` forecasters with `causal40`
inputs for hourly DLPRB usage at +1h/+6h/+24h. The original artifact identity is
freeze commit `12262838648dbc36cef9ca7390857a88075247cc` (`pre-holdout`);
the product release is v1.0.0. v1.0.1-docs changes packaging documentation only.

## Data, causal inputs and intended use

NETOP GOTS-F (MIT), revision `c9ecaf153354b2cc415c64750a966c47c7f3f6ac`;
2,880 beams, four hourly KPIs. A 168-hour observed lookback supplies 40 inputs:
9 origin lags, 5 target-aligned seasonal, 9 rolling, 2 phase and 15 supporting-KPI
features. Beam IDs and full-fit beam summaries are metadata, not numerical inputs.
Zero is observed; NaN remains missing. Absolute errors use dataset usage units;
physical units and external-week continuity have not been established.

Intended use is an offline historical replay for reviewers and analysts.
The shared predictor serves FastAPI and Streamlit on CPU. Do not use it for
automated resource allocation or customer-impacting operational alarms.

## Frozen evaluation

Development selection: fit 0-503, validation 504-671. The selected champion was
refitted on hosted Kaggle using 0-671 with fixed rounds 284/457/414, seed 17.
The internal holdout 672-839 was opened once after freeze and is now closed.
No holdout early stopping, threshold tuning or candidate selection is allowed.

| Internal holdout metric | +1h | +6h | +24h |
| --- | ---: | ---: | ---: |
| LightGBM C1 MAE (dataset usage units) | 0.228237 | 0.250562 | 0.249446 |
| WAPE | 40.98% | 44.29% | 44.87% |
| Validation-selected baseline MAE | 0.298215 | 0.327570 | 0.326987 |
| Relative MAE reduction | 23.47% | 23.51% | 23.71% |

Sources: [point aggregates](../reports/champion_benchmark_holdout.csv),
[paired BS intervals](../reports/paired_comparison_holdout.csv),
[final protocol and counts](../reports/week6_results.md).
All comparisons use common finite pairs. The baseline identity was fixed on
validation. BS-cluster intervals do not establish future-network generalization.
GRU-A/B (phase4, global per-KPI preprocessing) remained validation comparators:
[results](../reports/model_comparison_val.csv).

## Historical risk and mathematical limitation

Per-beam historical P90/P95 thresholds are computed from development data.
Normal/Warning/Critical statuses compare point forecasts with those thresholds;
these are neither forecast quantiles nor incident probabilities. Missing values
use JSON null and exclusions have explicit reasons. Near-zero/low-activity guards
and the P90=P95 case are explicit; an all-missing target history is excluded.

Minimizing expected absolute error targets a conditional median. Rare high-load
outcomes can therefore lie well above the L1-optimal forecast, especially with
sparse activity. Lower MAE does not imply high threshold recall. Frozen P90
recall is 16.19% / 10.43% / 10.67%; P95 recall is 8.56% / 4.42% / 4.74%.
[Saved risk counts](../reports/risk_holdout.csv) distinguish misses, false
alarms and base rates. No predictive bands are supplied.

## Why v8.0 did not replace this model

Hierarchy/activity ablations failed the practical MAE gate; activity mean gains
were 0.1765% / 0.1416% and both arms lost to the stronger matched control.
The multi-step risk assessment initially used policy labels unavailable at early
assessment origins. A fail-closed guard now requires
`max(policy_targets) <= min(assessment_origins)`. The completed hosted correction
kept scores, cutoffs and controls frozen. Its primary P90 mean recall gain was
+0.6639 percentage points, with FPR 5.6652% / 5.6067% / 10.3328%, failing the
predeclared gates. Only 7 causal +24h origins remain in development 0-503.
No compatible independent evaluation was available; no candidate was promoted.

[Feature report](../reports/core_quality/forecast_analysis.md),
[corrected risk evidence](../reports/core_quality/risk_policy_correction/README.md),
[fresh-data screen](../reports/core_quality/fresh_data_screen.md),
[historical verification log](CORE_QUALITY_LOG.md).
The closed research procedure does not turn negative gates into successful outcomes.

## Limits, reproducibility and closeout

WAPE of about 41-45% reflects measured residual error on this sparse, short panel.
Unobserved scheduling, traffic and mobility can contribute conditional noise;
their causal contributions and a mathematical irreducible floor were not measured.
The negative feature study does not prove no better predictor can exist.

The internal holdout covers one network and a short period. Historical thresholds
have no operational event labels; no cross-network, live or service-guarantee claim
is supported. [CPU benchmark](../reports/core_quality/inference_benchmark.json)
and [engineering QA](../reports/core_quality/engineering_qa.md) describe their
actual measurement scopes separately from accuracy.

[Release assets](https://github.com/trbk07/5g-network-intelligence/releases/tag/v1.0.0)
retain the frozen model, checksums and demo package in the public repository.
Historical execution notebooks and all
`reports/` results stay unchanged. Closeout performs zero model/policy/calibration
fits, uses saved aggregates and non-fitting tests, and keeps the holdout closed.
