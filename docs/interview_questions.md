# Interview questions - frozen product and research post-mortem

1. **What problem does the product solve?** It forecasts beam-level DLPRB usage
   at +1h/+6h/+24h and visualizes historical threshold exceedances through offline
   replay. DLPRB physical units are unverified and operational event labels are absent.
2. **How did you prevent temporal leakage?** Features at origin t use only
   indices <=t, with a 168-hour lookback. Future-perturbation canaries test this.
   Selection used fit 0-503 / validation 504-671; the final 672-839 holdout was
   opened once after freeze. Beam summaries support diagnostics, not causal40 inputs.
3. **What does causal40 contain?** Origin lags, target-aligned seasonal history,
   rolling summaries, phase and supporting KPIs: 40 inputs shared across beams.
   Zero remains observed and NaN remains missing; common finite masks and
   exclusion counts prevent methods from gaining by silently dropping difficult pairs.
4. **What exactly improved by about 23.5%?** Internal holdout MAE fell by
   23.47% / 23.51% / 23.71% relative to baselines selected on validation.
   This is a relative error reduction, not accuracy or an absolute percentage-point gain.
   MAE uses dataset usage units. Paired BS-cluster bootstrap intervals preserve
   dependence within BSs and do not certify another network or later unseen period.
5. **Why retain LightGBM rather than GRU?** C1 won the controlled validation
   comparison. GRU-A/B used phase4 and global per-KPI preprocessing, with fitting
   restricted to hosted runtimes. This observation does not rank architectures
   universally. Later research candidates failed promotion gates.
6. **Why can good MAE coexist with poor P90 recall?** L1 loss targets the
   conditional median. Rare peaks can remain above that forecast even when
   aggregate error improves. Historical P90 recall is only
   16.19% / 10.43% / 10.67%, so the point forecaster misses many exceedances.
7. **Are P90/P95 uncertainty intervals or event probabilities?** They are
   per-beam historical development thresholds, not forecast quantiles or event
   probabilities. When P90=P95 there is no Warning interval; values at or above
   the common threshold are Critical. Guarded invalid beams are Excluded.
8. **How do you know the application agrees with model inference?** Saved
   clean-clone evidence records 72 CPU/API point comparisons across real demo
   beams and all horizons. Predictor warm p95 was 3.685 ms for one beam and
   10.492 ms for ten beams. This excludes HTTP transport and provides no SLA.
9. **Why is WAPE around 41-45%, and why did hierarchy/activity improve mean
   MAE by less than 0.2%?** WAPE is summed absolute error divided by summed
   absolute actual usage. Sparse hourly beam usage and zero-to-active transitions
   leave substantial conditional variation given only four KPIs and the short
   series. Unobserved scheduling, mobility and traffic can create irreducible
   conditional noise: a deterministic forecast cannot recover an unobserved random
   outcome. However, this project's mathematical Bayes-error floor was not
   identified. Measured WAPE is residual error, not proof that 41-45% is unavoidable.
   Activity gains of 0.1765% / 0.1416% failed the 3% gate and both feature arms
   lost to the fixed blend. A bounded negative experiment establishes limits of
   those hypotheses, not impossibility for every future model.
10. **What was the multi-step decision-time availability bug, and why not reopen
    holdout 672-839 when only seven +24h origins remain?** Policy labels through
    index 473 were used at origins 468 (+6h) and 450 (+24h), when those labels
    were still in the future. Disjoint target windows alone did not prevent this.
    The fail-closed rule is `max(policy_targets) <= min(assessment_origins)`.
    The previously completed hosted correction froze all scores, cutoffs and
    controls and assessed origins >=473, leaving 30/25/7 origins in development
    0-503. Corrected P90 mean gain was +0.6639 percentage points, below +10;
    FPR was 5.6652% / 5.6067% / 10.3328%, above 5%. Many beams at one origin
    do not create independent temporal samples. Reusing the observed holdout to
    choose a policy or promotion would break the frozen protocol. Without an
    eligible independent block, the honest decision was to stop and retain v1.0.0.

Sources: [holdout result and bootstrap scope](../reports/week6_results.md),
[MAE/WAPE aggregates](../reports/champion_benchmark_holdout.csv),
[feature negative result](../reports/core_quality/forecast_analysis.md),
[forecastability caveat](../reports/core_quality/forecastability.md),
[chronology correction](../reports/core_quality/risk_policy_correction/README.md),
[engineering QA](../reports/core_quality/engineering_qa.md),
[benchmark](../reports/core_quality/inference_benchmark.json).
