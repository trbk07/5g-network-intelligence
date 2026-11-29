# Risk policy chronology correction — 2026-11-29

**G6 / T6.3 REOPENED.** The original +6h/+24h frozen-policy assessment is not
causal at decision time. The previous three-horizon risk conclusion is withdrawn
as evidence of frozen-policy performance. Original hosted files and values are
preserved; point-model results are unaffected.

## Reproduction without observations or fitting

A policy selected from labels through p is available only at decision origins
t >= p under the project's observation-through-t convention. The old protocol
checked disjoint targets, but not this availability condition.

| Horizon | Last policy label | First assessment origin | Information look-ahead | Old assessment origins | Origin-safe example origins |
| --- | ---: | ---: | ---: | ---: | ---: |
| +1h | 473 | 473 | 0h | 30 | 30 |
| +6h | 473 | 468 | 5h | 30 | 25 |
| +24h | 473 | 450 | 23h | 30 | 7 |

The example retains only assessment origins >=473 and gives index counts, not
new metrics or an approved replacement protocol. Withholding the first five or
23 origins would leave little evidence, especially at +24h. Repeated development
and previously viewed assessment labels would still not become a fresh test.

The original 30-target assessment windows are target-disjoint, but early +6h
and +24h decisions use a threshold/comparator selected from labels unavailable
at their forecast origins. AP or Brier arithmetic can still describe the saved
score window; the three-horizon frozen-policy comparison and transfer claims
cannot establish valid decision-time performance. +1h passes this specific
availability check only, not every requirement for promotion/generalization.

## Correction and verification

- `src/risk/temporal_policy.py` checks the maximum policy target against the
  earliest assessment origin, plus axes, masks, emptiness and disjointness.
- `scripts/run_core_quality.py` preflights every horizon before reading saved
  scores or selecting any policy. The historical configuration now fails closed;
  it is deliberately not changed silently or resubmitted.
- `tests/unit/test_policy_chronology.py` reproduces the old failure using indices
  only, tests the one-hour case, explicit embargo arithmetic and invalid inputs,
  and verifies the worker rejects the protocol before loading any score data.
- Focused local checks: **29 passed, 1 cloud-fitting test deselected**; lint PASS.
  Initial test setup hit an existing temp-directory ACL issue; a fresh workspace
  temp directory resolved it. No training boundary was bypassed.
- Exact expanded CI subset run locally: **82 passed, 1 cloud-fitting test
  deselected**, 4.29 seconds; full `src scripts tests app` lint PASS. Remote CI
  status is recorded separately and is not inferred from this local run.
- Machine-readable details and code/config hashes: [audit JSON](policy_chronology_audit.json).

No targets, checkpoints or forecasts were loaded for this audit. No model,
calibrator, threshold or comparator was fitted/selected; no scientific metric
was recomputed. The completed Kaggle jobs remain terminal and are not waiting
on a local process. Their pinned source, logs, policies and metrics are retained.

## Remaining work and stop rules

A causal corrected assessment has not run. It must use a new correction namespace,
explicit availability embargo and hosted runtime, preserve the original negative
results, disclose prior exposure, and obey a separately bounded correction
protocol. The current 18-fit limit and technical-rerun allowance are already
used; remaining compute alone does not authorize another study or rerun. No
original holdout, new tuning, new arm or deployment change is permitted here.

The original user goal remains **INCOMPLETE**. This is a verified correctness
repair and validity correction, not improved forecasting/risk performance.

## Subsequent correction — completed, separately versioned

The pending scope decision above was resolved under the plan's existing §13
bug-correction/T6.6 provision: exactly one no-fitting/no-selection hosted
evaluation, original models/cutoffs/comparators unchanged. Preregistered source
`cf41c81` completed in3.464 worker seconds; aggregates are verified.
See [the corrected report](risk_policy_correction/README.md). It supersedes the
original assessment interpretation, not its numeric files. G6/T6.3 procedure is
now corrected; P90 still has NO GAIN/FPR FAIL and fresh generalization is blocked.
No further correction submission, fitting or search is authorized.
