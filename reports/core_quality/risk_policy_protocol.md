# Same-budget risk policy protocol

Declared before this worker executes. Authority: plan5G.md §8.2.

Reuse existing inner2 direct binary classifier scores/checkpoints unchanged:
fit targets <=395, stopping labels <=443, fit-prefix P90/P95 thresholds.
Policy labels are existing scoring targets through473, assessment labels are
later existing scoring targets through503. Missing/guarded labels stay missing.
No observation >=504 enters the new bundle. Neither partition is a fresh test:
both belong to repeatedly inspected development, an explicit limitation.

The original score origins remain 443..(503-h). Consequently +24h policy
targets are 467..473 (seven origins); +1h has30 and +6h has25 policy origins.
Assessment uses30 target times per horizon. Report counts rather than hiding
the short +24h policy window or inventing preceding observations.

No probability calibrator and no classifier refit. Treat direct outputs as raw
ranking scores. For each horizon/level, select an indivisible score cutoff to
maximize policy recall at FPR<=5%. Equal recall prefers the highest cutoff.
Apply exactly the same procedure/budget to continuous point-minus-historical-
threshold margins for persistence, seasonal24, seasonal168, hurdle and the
fixed80/20 MLP-B/hurdle blend. Choose the strongest comparator on policy labels
only, before looking at assessment performance.

Report assessment counts, coverage, AP, Brier for direct scores, frozen-policy
precision/recall/F1/FPR, and separately ranking Recall@FixedFPR. Thresholds
computed from an assessment curve are diagnostic and never saved as policies.
The policy budget is not an assessment guarantee: actual FPR must be reported,
and exceeding5% prevents claiming same-budget assessment improvement. Preserve
deterministic point>=historical threshold results as separate comparison rows.

Use paired BS-cluster500-draw intervals for direct-minus-control recall and
precision differences. P90 is primary, P95 secondary. This development study
does not certify probability calibration, nested probability coherence,
congestion detection, an operational SLA or generalization. Promotion requires
a genuinely fresh compatible test; production keeps the frozen champion.
