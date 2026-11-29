# 5G Network Intelligence — v8 bounded completion report

> **Chronology correction — 2026-11-29:** The original +6h/+24h assessment
> below is invalid at decision time and retained as archived evidence. A separate
> [zero-fit hosted correction](risk_policy_correction/README.md) is COMPLETE:
> causal availability verified, frozen decisions unchanged, P90 NO GAIN/FPR FAIL.
> G6/T6.3 procedure is corrected; original numbers are not rewritten or validated.

**Original user goal: INCOMPLETE (status reconciliation, 2026-11-29).**
The bounded execution status below describes delivered experiments and engineering
only. Forecasting Quality and primary Risk Prediction have not passed their
quality gates; Generalization remains unverified. Keep the original goal active.
The completed procedure checkboxes do not close these outcome gaps or authorize
additional research beyond the existing stop rules.

Date: 2026-11-29 (Asia/Bangkok). Authority: [plan5G.md](../../plan5G.md),
existing-repository route, maximum 24 additional engineering hours / 8 hosted
compute hours. This report supplements immutable historical release evidence.

**Delivered:** the missing causal feature ablation and same-budget risk policy
study executed on hosted Kaggle and their aggregate outputs were verified.
**Outcome:** no practical point improvement; primary P90 risk gate not met;
fresh-test/generalization and promotion remain BLOCKED. Retain the frozen
LightGBM C1 champion and existing v1.0.0 product. Completion of an experiment
is distinct from a quality PASS or a production promotion.

## Gate ledger

| Gate | Execution status | Quality / evidence |
| --- | --- | --- |
| G1 | VERIFIED, reused | [Data audit](../data_audit.md), [split](../split_decision.md), [release integrity](release_integrity.json); pinned data, zeros/missing/units and frozen split preserved. |
| G2 | VERIFIED | Existing origin/mask/leakage contracts; [forecastability](forecastability.md), [hosted breakdowns](forecast_diagnostics.csv). |
| G3 | VERIFIED, reused | Historical causal40 C1; unchanged release artifacts. New C0 is explicitly a matched refit, not a historical artifact. |
| G4 | VERIFIED, reused | Existing GRU A/B phase4/per-KPI studies and [comparison](../model_comparison_val.csv); no new neural training. |
| G5 | VERIFIED execution; NO GAIN | [Full analysis](forecast_analysis.md), 18 fits, H/A versus C0/hurdle/fixed blend, paired intervals. |
| G6 development risk | VERIFIED CORRECTION; NO GAIN / FPR FAIL | [Separate hosted correction](risk_policy_correction/README.md), source cf41c81, origins≥473, frozen decisions invariant. Original assessment remains invalid/archived. |
| G6 independent test | BLOCKED | [Bounded fresh-data screen](fresh_data_screen.md); no compatible fresh beam-DLPRB test with adequate history/provenance. |
| Promotion | BLOCKED | Both primary quality gates fail; independent evidence absent. No new release candidate promoted. |
| G7 | VERIFIED for frozen product | [Engineering QA](engineering_qa.md): 5 endpoints, Docker startup, dashboard, 72 CPU/API comparisons; research candidates are not deployed. |
| G8 | VERIFIED for cited sources | [Clean remote clone](clean_clone_qa.json) of frozen product at b834242, [final source CI](https://github.com/trbk07/5g-network-intelligence/actions/runs/46220060646) at cf2414f, [latency](inference_benchmark.json), existing release assets/portfolio and [final QA](final_qa.json). |

## Forecasting quality

A detailed acceptance check reopened T2.5 because earlier descriptive reports
did not include every per-beam lag/profile output. A [separate hosted diagnostic](forecastability_completion/README.md)
then completed the 2,880-beam lag1/6/24/168 table, 768 tier/phase rows, peer
correlations and one three-panel plot with zero fits. Source/input/output hashes
were verified before re-ticking T2.5. It ran **after** the model outcomes were
known and is documentation only; it does not change candidates or policies.

[Both hypotheses](forecast_analysis.md) were fixed before execution. Activity
features reduce three-horizon mean relative MAE by 0.1765% on inner1 and
0.1416% on inner2 against matched causal40; hierarchy gives -0.1503% and
-0.0471%. Neither reaches 3%. All H/A paired intervals versus the fixed
80/20 hurdle/MLP-B control favor the control. Coverage remains 100%; missing
targets or hard zero/peak pairs were not removed to improve the comparison.

At inner2 +1/+6/+24h, fixed blend MAE is 0.237189 / 0.253525 / 0.259279;
activity-arm MAE is 0.241555 / 0.256200 / 0.262026. These refer to development
score windows, not the historical holdout or the deployed model. Active/zero,
zero-to-active, peak and fit-load-tier diagnostics are retained for every arm.
No new architecture or combined arm is justified within the bounded study.

## Risk prediction — current corrected result

The [causal correction](risk_policy_correction/README.md) ran once on hosted CPU
with0 fits/0 selections and verified frozen decisions. Assessment has30/25/7
origins; P90 mean recall gain is+0.6639 pp, below10 pp. Direct FPR is
5.6652% /5.6067% /10.3328%, all above5%; no risk-quality PASS or promotion.

### Archived original assessment (invalid at decision time)

The [frozen policy assessment](risk_policy.md) separates raw score ranking from
threshold transfer. Direct P90 recall is 32.90% / 29.94% / 26.70%, versus the
policy-selected fixed-blend control's 33.60% / 30.01% / 25.66%. Mean gain is
only +0.0907 pp; all recall-difference intervals include zero. Direct FPR is
5.67% / 6.49% / 5.41%, exceeding the declared 5% budget on later assessment.
Improved AP and secondary P95 recall do not override this negative primary
result. No assessment-selected cutoff, probability calibration or congestion
claim is introduced into the product.

## Generalization and scientific boundaries

Only original indices 0–503 were transported. Existing 504–671 validation and
672–839 historical holdout were not used for new selection, calibration or
scoring. Repeated development folds cannot establish independent generalization.
No verified fresh DLPRB block was identified within the bounded source screen;
isolated 168-hour weeks lack adequate verified warm-up plus future targets.
Traffic-volume transfer datasets are not relabelled as external DLPRB tests.

No external-test CSV is fabricated. Under §13, stop research, retain the
champion and report the blocker. A future study would require a genuinely
fresh licensed compatible block, exposure/continuity audit, a new preregistered
protocol and budget before fitting. This report does not authorize another run.

## Reproducibility, storage and budgets

- Hosted source: `9319837c838361d2bad9453ba6384be3b4dc0dc3`; launcher-only fix
  `6f8b447`, private Kaggle worker version 2. Kaggle reports COMPLETE.
- Dataset revision: `c9ecaf153354b2cc415c64750a966c47c7f3f6ac`; seed 17;
  Python 3.13.18, LightGBM 4.6.0, NumPy 2.1.3, pandas 2.3.3; hosted CPU.
- [Package](package.json), [input manifest](input_manifest.json),
  [output manifest](output_manifest.json), [run metadata](run_metadata.json),
  [import verification](import_verification.json), [execution ledger](execution_ledger.json).
  The import verifies 27 aggregate/metadata files, including all 18 model schemas,
  stopping rounds, parameters and checkpoint hashes. It never loads checkpoints
  or recomputes scientific metrics. Checksums detect transport changes, not an
  independent scientific replication or a signed attestation.
- Raw point/risk records and model bytes remain on Kaggle Output. Frozen
  checkpoints, release tags and historical reports remain unchanged. All new
  training, policy selection, scoring and 500-draw BS bootstrap ran hosted.
- Worker v2 reports **555.900 seconds**, 18/18 fits; execution log extends to
  **600.680 seconds** including notebook export. Failed bootstrap v1 log extends
  to **22.035 seconds**, with no training/policy selection. These are measured
  execution/log durations, not an exact billable allocation time. The separate
  zero-fit T2.5 completion reports **4.718 worker seconds**, log through
  **15.901 seconds**, under a 1,200-second cap. No additional model job, paid
  quota, extra arm, weighting search or model-evaluation rerun is started.
- The earliest v8 protocol commit is 08:45 +07 on this date; this report's
  finalization is tracked in the ledger. Exact active time before that commit
  was not instrumented, so no invented precise engineering total is reported.
  The 24-hour cap is not reset for this conversation or extended by old research.

## Product and portfolio

The frozen CPU replay product remains reproducible with checksum-verified
private release assets. Saved current-source QA reports 385 passing non-fitting
tests, 54 passing focused CI contracts, 96 protected integrity checks, 72
CPU/API point comparisons and healthy Docker services from a fresh remote clone.
Those counts retain their source identities; subsequent tooling tests are
recorded separately. CPU predictor p95 is 3.685 ms for one beam and 10.492 ms
for ten beams (100 repetitions after 10 warm-ups); this is not a network SLA
or an end-to-end HTTP latency claim. Load time is 6.252 seconds; native-memory
measurement caveats remain in the benchmark.

Final tooling QA adds **65 passing expanded CI-subset tests** (1 fitting test
deselected), **17 passing importer/causality/notebook checks** (1 fitting test
deselected), source lint PASS and a repeated **96/96** protected-identity audit.
See [final QA](final_qa.json) and [final integrity](final_release_integrity.json).

The [README](../../README.md), [model card](../../docs/model_card.md),
[portfolio](../../docs/portfolio_summary.md), real screenshots and walkthrough
provide the demo and interview entry points. Present this as a reproducible
offline prototype with honest negative findings. Do not claim calibrated
congestion prediction, SOTA, verified generalization or a production system.

Deferred by explicit stop rules: combined H+A, new neural/foundation/transfer
models, seed/weight/calibration searches, quantile pilot and public hosting.
New freeze/fresh scoring/promotion are not complete and remain unchecked in
the plan. The valid research handoff can be finished while these claims remain
unverified.

The correction/import source `3b33b329b0566ebd947734f6109fe271025ee9a8` passed
remote non-training CI: 102 tests, one cloud-fitting test deselected, full source
lint PASS. [CI receipt](risk_policy_correction/remote_ci_verification.json) records
run `46224420350`; committed aggregate/log hashes match the hosted identities.

## Delivery decision

**Current decision:** the separate hosted correction and aggregate verification
are complete, with NO GAIN/FPR FAIL. G6 scientific procedure is corrected; the
original user goal remains INCOMPLETE because point/risk quality and independent
generalization requirements are unmet. The older delivery wording below is
retained for traceability and cannot close the original goal.

The bounded plan's required deliverables and engineering handoff are complete
with the documented negative results and independent-test blocker. Milestone
commits `872dd13`, `c2a1c37` and `cf2414f` preserve the owner's configured Git
identity on `core-quality-v8-review`; the last source commit has successful
remote CI. Final checklist/receipt-only updates do not change that code or
scientific protocol. The plan keeps new freeze, fresh evaluation and promotion
unchecked. This is a completed bounded investigation and reproducible prototype
handoff, not confirmation that all three model-quality problems are solved.
