# Forecastability and bounded hypotheses

Pre-execution evidence: `reports/development_signal_audit.md`,
`reports/clipped_forecast_error_diagnostics.csv`, `reports/risk_probability_analysis.md`.
No new local scientific evaluation was run.

The saved 0..503 diagnostics distinguish between-beam scale variation from
within-beam temporal predictability. Current load is much less informative at
+6h than target-aligned seasonal history. Saved zero/positive error breakdowns
also show that better active-target forecasts can increase false positive
usage forecasts on true-zero targets. These support two narrow hypotheses:

1. **H:** observed cell/BS aggregate context could distinguish shared load changes
   from individual beam noise. Use usage means and active fractions, with explicit
   missing/group-denominator guards. No claim that beam sums equal capacity.
2. **A:** recent observed activity, transitions and censored time since activity
   could distinguish inactive beams and short bursts. Preserve zeros and missing
   separately; do not remove difficult targets.

`configs/core_quality.yaml` fixes C0/H/A, both existing development folds, all
three horizons, identical seed/stride/round caps. C0 is a matched refit using
historical C1 parameters, not the frozen release artifact. No combined arm,
architecture search, seed search or P1 quantile experiment is planned.

## Completed hosted check

Both hypotheses have now been tested under the pinned protocol. See
[forecast_analysis.md](forecast_analysis.md) and [forecast_diagnostics.csv](forecast_diagnostics.csv).
Activity gives only 0.1765% / 0.1416% mean MAE gains against matched C0, while
hierarchy gives -0.1503% / -0.0471%. Both lose to the matched fixed blend.
The peak/transition/zero breakdowns do not show a practical resolution of the
forecasting weakness. Conclude NO GAIN and stop further feature search under §13;
do not infer an intrinsic forecastability limit from this bounded negative result.

## Full T2.5 descriptive completion

A detailed acceptance audit found that earlier reports did not include all
per-beam lag1/6/24/168 tables or relative phase profiles. That checkbox was
reopened and closed only after a separate hosted **zero-fit** diagnostic job.
See [forecastability_completion/README.md](forecastability_completion/README.md),
the 2,880-beam table, 768 tier/phase rows and hashed source/runtime metadata.
This post-outcome documentation does not change hypotheses, candidate/policy
selection or the negative quality conclusions above.

Hosted outputs will include baseline and matched hurdle/fixed-MLP-blend scores,
coverage, active/zero/transition/peak/load-tier error breakdowns and paired
BS-cluster intervals. A small positive point estimate cannot override the
3% gate, a stronger control or a missing fresh test. Existing neural/transfer
negative results require no repeated training under this plan.
