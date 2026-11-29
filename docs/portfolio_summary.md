# Portfolio summary

5G Network Intelligence is a reproducible historical beam-level forecasting
and capacity-risk monitoring project. It forecasts DLPRB usage at one, six and
24 hours and compares predictions with development-fitted historical P90/P95
thresholds. The interface explicitly presents offline replay, rather than
claiming live network telemetry or verified congestion detection.

The project aligns four hourly KPIs across 2,880 beams, preserves missing values
and observed zeros, and pins dataset provenance and chronological splits.
Global LightGBM models use 40 causal inputs; GRU A/B experiments use global
per-KPI preprocessing and four phase features. Model fitting runs only on
hosted Kaggle/Colab, while local execution supports verification and CPU inference.

The frozen LightGBM champion reduced internal holdout MAE by 23.47–23.71%
against validation-selected baselines. Its alerting limitations remain visible:
P90 recall is approximately 10–16%. A later research ensemble improved reused
validation MAE by 0.878% against the original C1, without changing the final
holdout or deploying an unvalidated replacement.

A shared predictor powers FastAPI and Streamlit, packaged with read-only Docker
assets. Twenty beam/origin pairs across three horizons matched saved offline
forecasts. The project emphasizes inspectable evidence, reproducibility and
honest limits, rather than production or state-of-the-art claims.

## CV bullets

- Built a reproducible 5G KPI forecasting pipeline for 2,880 beams with pinned
  provenance, chronological validation and causal feature/leakage checks.
- Compared global LightGBM and GRU A/B models; achieved 23.47–23.71% lower
  internal holdout MAE than validation-selected baselines at 1/6/24 hours.
- Implemented historical P90/P95 exceedance monitoring with explicit guards,
  confusion metrics and documented low-recall limitations.
- Delivered shared CPU inference, a five-endpoint FastAPI service and Streamlit
  replay dashboard; verified 60 offline/API prediction comparisons and Docker
  deployment with checksum-verified demo assets.

Ownership note: these bullets describe the repository's delivered engineering
work. Review and adapt the wording to the parts you can personally explain and
demonstrate; do not claim unaided authorship or external production deployment.

## Bounded v8 evidence

The [bounded v8 study](../reports/core_quality/final_report.md) tested two
causal feature hypotheses in 18 hosted fits. Activity gains of 0.14–0.18% fail
the practical point gate and both feature arms lose to the strongest matched
control. These are reused development results, not independent generalization.

A subsequent [policy chronology audit](../reports/core_quality/policy_chronology_audit.md)
found that separating policy and assessment targets was insufficient: at early
+6h/+24h forecast origins, some labels used to select the policy were still in
the future. The [preregistered hosted correction](../reports/core_quality/risk_policy_correction/README.md)
kept all model scores, 36 cutoffs and six comparator identities frozen, then
assessed only origins at which those policy labels were available. It used
zero new model fits, policy selections or calibration fits; original invalid
numeric outputs remain archived with a superseded interpretation.

Corrected primary P90 recall gain is only **0.6639 percentage points** against
a **10-point** gate, and direct assessment FPR is **5.6652% / 5.6067% / 10.3328%**
at +1h/+6h/+24h. Policies were selected under the same 5% policy-window budget;
that does not mean they achieved 5% FPR on the later assessment. Only seven
+24h origins remain, and these previously observed development windows do not
establish independent generalization. Secondary P95 gains cannot rescue the
primary gate. The original quality goal remains incomplete; the frozen champion
stays deployed and further search stops under the plan's existing limits.
