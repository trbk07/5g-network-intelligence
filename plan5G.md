# 5G Network Intelligence - Master Plan v8.1

**Status: CLOSED — DELIVERED (v1.0.0 Product + v8.0 Research Post-Mortem)**

This is the sole current execution plan. The [owner-supplied v8.1 contract](docs/closeout_contract_v8_1.md)
is preserved as the detailed task specification. Budget: at most six active hours
for 5G-T1 through 5G-T5. No v9.0 or further research is authorized.

## Frozen v1.0.0 architecture and scientific contract

NETOP GOTS-F supplies four hourly KPIs across 2,880 beams. DLPRB is usage in
unverified physical units. Zero is observed; NaN remains missing. A 168-hour
lookback supplies causal40 features to three global LightGBM C1 L1 forecasters
at +1h/+6h/+24h. GRU-A/B phase4/global-per-KPI models remain comparators.
Historical per-beam P90/P95 thresholds feed the risk engine; the shared predictor
powers five FastAPI endpoints, Streamlit offline replay and CPU Docker Compose.

Selection used fit 0-503 / validation 504-671; the released model used a hosted
fixed-round refit on 0-671 before the single historical holdout evaluation
672-839. Keep that holdout closed. Multi-step policy availability requires
`max(policy_targets) <= min(assessment_origins)`.

[Model card](docs/model_card.md), [evaluation protocol](docs/evaluation.md),
[frozen holdout evidence](reports/week6_results.md),
[saved point metrics](reports/champion_benchmark_holdout.csv),
[CPU footprint](reports/core_quality/inference_benchmark.json).

## Research outcome - preserved, no promotion

v8.0 procedures are complete; point hypotheses are **NO GAIN**, corrected risk
is **NO GAIN / FPR FAIL**, and independent evaluation remains **BLOCKED**.
The frozen v1.0.0 model stays deployed. Administrative closeout does not claim
those quality gates passed. All of former v8.0 section 0.4 is retained in
[CORE_QUALITY_LOG](docs/CORE_QUALITY_LOG.md), including historical source/run IDs.
References to old plan sections in immutable reports mean that historical plan.

[Final study](reports/core_quality/final_report.md),
[feature analysis](reports/core_quality/forecast_analysis.md),
[chronology correction](reports/core_quality/risk_policy_correction/README.md),
[independent-data screen](reports/core_quality/fresh_data_screen.md).

## Closeout scope and acceptance

- [x] 5G-T1: archive the complete verification log, condense this plan, verify links.
- [x] 5G-T2: two-layer README with measured results, architecture, two-step demo,
  CPU footprint, actual screenshots and the v8.0 post-mortem.
- [x] 5G-T3: synchronize model card, English portfolio summary and four CV bullets;
  ten interview questions explain conditional noise and multi-step availability.
- [x] 5G-T4: clean commits with owner identity; inspect merge diff; merge the review
  branch into main where permitted; `ruff check .`, `pytest -q -m "not fitting"`,
  all local Markdown/image links, historical tag invariance and main CI pass.
- [x] 5G-T5: annotate v1.0.1-docs, retain v1.0.0 product assets, verify remote
  rendering/access and set status CLOSED - DELIVERED.

[Closeout QA receipt and release notes](docs/closeout_v8_1.md) record actual
commands, scopes, hashes and any owner follow-up. A docs tag is not a model promotion.

## Hard stops

Zero new training, refitting, tuning, calibration or policy fitting anywhere.
Do not reopen the historical holdout, modify reports or result artifacts, move
old tags, force-push, rebase shared history or change owner Git identity.
No operational event-detection, live telemetry, predictive-band calibration,
state-of-the-art or deployment-readiness claims are supported.
