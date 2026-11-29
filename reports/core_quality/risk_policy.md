# Frozen same-budget alert policy assessment — 2026-11-29

> **Chronology correction — 2026-11-29:** The original +6h/+24h assessment
> below is invalid at decision time and retained as archived evidence. A separate
> [zero-fit hosted correction](risk_policy_correction/README.md) is COMPLETE:
> causal availability verified, frozen decisions unchanged, P90 NO GAIN/FPR FAIL.
> G6/T6.3 procedure is corrected; original numbers are not rewritten or validated.

## Archived original interpretation (superseded by erratum)

**NO GAIN for the primary P90 gate; assessment FPR FAIL.** Direct-risk scores
do not improve P90 recall by the required 10 percentage points against the
strongest policy-selected control. All three direct P90 assessment FPRs exceed
the declared 5% budget. No threshold is readjusted from assessment labels and
no risk model or probability is added to the product.

## Design and populations

[The protocol](risk_policy_protocol.md) was committed before execution. Existing
inner2 classifiers are reused unchanged (fit <=395, stopping <=443). Thresholds
and comparator selection use policy targets through 473; targets 474–503 are
assessment only. No calibrator or classifier refit is performed. Outputs are
raw ranking scores; a Brier score does not establish calibration.

Policy origins number 30/25/7 at +1/+6/+24h. Assessment has 30 origins and
2,880 eligible beams per horizon, 86,400 valid pairs and 100% coverage. P90
base rate is 12.7639% (11,028 positives); P95 is 6.9132% (5,973 positives).
The same 5% policy budget and indivisible score ties apply to every comparator.
The fixed 80/20 hurdle/MLP-B margin is the strongest control selected on policy
labels for every horizon/level. It is not selected using assessment outcomes.

## Primary P90 frozen-policy results

| Horizon | Direct recall | Control recall | Difference | Direct FPR | Control FPR | Direct precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| +1h | 32.8981% | 33.5963% | -0.6982 pp | 5.6652% | 5.1650% | 45.9357% |
| +6h | 29.9420% | 30.0145% | -0.0725 pp | 6.4852% | 6.0367% | 40.3175% |
| +24h | 26.7048% | 25.6620% | +1.0428 pp | 5.4052% | 4.4008% | 41.9575% |

Mean recall difference is +0.0907 pp, far below +10 pp. All three paired
BS-cluster recall-difference intervals include zero, and direct precision is
lower with intervals strictly below zero. At the *assessment ranking curve*
5% FPR, direct recall is 31.0664% / 25.8614% / 25.8433%, compared with the
control's 33.2789% / 27.8654% / 27.5209%. These curve values are diagnostic;
their cutoffs are never saved for deployment.

| P90 horizon | Direct AP | Control AP | Direct Brier | Direct TP / FP / FN / TN |
| --- | ---: | ---: | ---: | --- |
| +1h | 0.394585 | 0.393447 | 0.094460 | 3628 / 4270 / 7400 / 71102 |
| +6h | 0.345350 | 0.335990 | 0.098526 | 3302 / 4888 / 7726 / 70484 |
| +24h | 0.349187 | 0.332515 | 0.098185 | 2945 / 4074 / 8083 / 71298 |

AP improvements can coexist with weaker recall at a tight alert budget. Policy
fit meets <=5% FPR on its own window, but the unchanged cutoff does not preserve
that budget on the later window. This is evidence of policy transfer instability
within development, not an operational false-alert guarantee.

## Secondary P95 and limits

P95 recall improves by +4.1855 / +6.5461 / +7.6511 pp. Its paired recall
intervals are positive, but direct assessment FPR is 5.6076% / 6.3971% /
5.5379%, again above budget. P95 cannot substitute for the preregistered P90
primary outcome or justify promotion. All precision/recall/F1/count/AP/Brier
rows, control rows, deterministic comparisons and frozen cutoffs are retained
in [risk_comparison.csv](risk_comparison.csv), [risk_policies.json](risk_policies.json)
and [risk_intervals.json](risk_intervals.json).

The +24h policy has only seven target times. Both partitions are reused
development, not fresh data, and BS-cluster intervals do not establish arbitrary
future or network generalization. Scores are not calibrated/nested congestion
probabilities. Preserve the champion's guarded historical P90/P95 replay;
stop this bounded policy study without adding a new weighting/calibration search.
