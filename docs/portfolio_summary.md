# Portfolio summary

5G Network Intelligence forecasts hourly DLPRB usage at one, six and 24 hours
and presents historical P90/P95 threshold exceedances through an offline replay
interface. Its panel aligns four KPIs across 2,880 beams, preserves observed
zeros and missing values separately, and pins dataset provenance and chronological
splits. A 168-hour lookback supplies 40 causal inputs to global LightGBM models;
GRU-A/B with global per-KPI preprocessing provide controlled neural comparators.

The frozen v1.0.0 LightGBM champion reduced internal holdout MAE by
23.47-23.71% against validation-selected baselines. WAPE remains approximately
41-45%, and point-proxy P90 recall is low. A bounded research extension tested
hierarchy/activity features and direct risk policies without replacing the
champion. We identified and fixed a multi-step decision-time availability error;
the corrected assessment still failed its quality gates. Only seven causal
24-hour assessment origins remained, so independent generalization was left
unproven and research stopped.

A shared predictor powers a five-endpoint FastAPI service and Streamlit dashboard
in CPU Docker Compose. Saved clean-clone evidence includes 72 CPU/API point
comparisons, measured latency and memory, and separate non-fitting CI results.
The documentation distinguishes engineering delivery from scientific success,
retains negative findings, and keeps the historical holdout and model artifacts frozen.

## CV bullets

- Built a causal 5G panel forecasting pipeline for 2,880 beams and four KPIs,
  with a 168-hour lookback, +1h/+6h/+24h horizons, future-perturbation checks and
  paired BS-bootstrap intervals; frozen LightGBM reduced internal holdout MAE
  by 23.47-23.71% against validation-selected baselines.
- Compared LightGBM with hosted GRU-A/B using global per-KPI preprocessing;
  completed bounded hierarchy/activity and risk-policy research, preserving
  negative results and withholding promotion when declared gates failed.
- Detected and fixed multi-step policy-label leakage with the fail-closed rule
  `max(policy_targets) <= min(assessment_origins)`; preserved the historical
  holdout instead of reusing it to enlarge a seven-origin +24h assessment.
- Packaged shared CPU inference with five FastAPI endpoints, Streamlit and
  Docker Compose; verified 72 CPU/API point comparisons and recorded 102
  non-fitting tests in the historical correction CI, with measured latency,
  RSS and Docker image footprint.

Evidence: [frozen results](../reports/week6_results.md),
[validation comparison](../reports/model_comparison_val.csv),
[corrected risk assessment and its 102-test CI receipt](../reports/core_quality/risk_policy_correction/README.md),
[72-point engineering QA](../reports/core_quality/engineering_qa.md),
[CPU measurements](../reports/core_quality/inference_benchmark.json).
The historical CI count describes its recorded subset; current closeout QA is
reported separately in [the closeout receipt](closeout_v8_1.md).
Use only bullets you can personally explain and demonstrate.
