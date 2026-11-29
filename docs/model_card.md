# Model card - frozen LightGBM C1

The deployed model is a historical beam-level DLPRB usage forecaster, not a live
network controller. Intended users are reviewers, researchers and analysts
exploring offline KPI forecasting and statistical capacity-risk scenarios.

Three independent global LightGBM models forecast +1/+6/+24 hours from 168
observed hours and 40 causal inputs. Native missing values are retained. Beam
IDs and fit-beam summaries are metadata, not numerical model inputs. The model
version is the annotated `pre-holdout` commit recorded in the artifact manifest.

Data: NETOP GOTS-F (MIT), revision
`c9ecaf153354b2cc415c64750a966c47c7f3f6ac`; 2880 beams and four hourly KPIs.
Physical DLPRB units and continuity with external test weeks are unverified.
Fallback internal split, validation-only selection and one final holdout are
documented in [the experiment report](../reports/experiment_report.md).

All training occurred on hosted Kaggle, never the owner's computer. Final
development fit covers hours 0-671, seed 17, fixed rounds 284/457/414 without
holdout early stopping. Final MAE is 0.228237/0.250562/0.249446, reducing error
23.47%/23.51%/23.71% relative to validation-selected baselines. See CSV evidence
for exact values, masks, paired intervals and exclusions.

Outputs are point usage forecasts. Normal/Warning/Critical statuses compare
points with development-fitted historical P90/P95. These are not forecast
quantiles, congestion probabilities, verified incidents or guaranteed coverage.
No predictive bands are supplied. Missing values use JSON null; exclusions have
explicit reasons. All-missing target history is excluded from risk scoring.

Do not use this demo for automated resource allocation, customer-impacting
alarms, live operational decisions or claims of cross-network generalization.
P90 recall is only about 10-16%. Low-load WAPE and actual-zero errors are material
weaknesses. Inspect [limitations](limitations.md) before interpreting results.

The later improved ensemble is a separate research-only candidate, evaluated
on reused validation. It is not silently promoted to this frozen model. A new
promotion requires unseen chronological data and a frozen evaluation protocol.

The completed bounded v8 study adds causal network/activity feature ablations
and frozen risk policies selected under a 5% policy-window FPR budget,
using development indices 0–503 only.
Activity-arm mean MAE gains of 0.14–0.18% do not meet the 3% gate; both feature
arms lose to the matched fixed-blend research control. The later
[hosted chronology correction](../reports/core_quality/risk_policy_correction/README.md)
repairs the unavailable-policy-label error without refitting or selecting new
decisions. Corrected P90 mean recall gain is 0.66 pp and FPR is 5.61–10.33%, failing
the practical risk gate. The original invalid assessment remains archived;
only the separate corrected assessment is decision-time causal.
See [the final report](../reports/core_quality/final_report.md) and
[the independent-data blocker](../reports/core_quality/fresh_data_screen.md).
It does not change this model, certify calibrated probabilities or establish
fresh-time generalization. Current-source product QA includes72 CPU/API point
comparisons and a fresh remote-clone Docker check; details and source identities
are in [engineering QA](../reports/core_quality/engineering_qa.md).

Artifacts have SHA256 manifests and independent load/predict parity checks.
The app profile uses CPU LightGBM and has no Torch/CUDA dependency. Dataset
attribution is in `dataset_card.md`; artifact access currently requires the
authorized private project outputs.
