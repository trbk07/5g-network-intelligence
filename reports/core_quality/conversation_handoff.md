# Conversation handoff — 2026-11-29

## Latest correction: risk chronology defect, G6 reopened

A code-level audit found policy labels through473 were unavailable at the first
assessment origins468 (+6h) and450 (+24h). Original target-only separation is
not causal frozen-policy assessment; +1h passes this specific check. The previous
three-horizon risk conclusion is withdrawn as performance evidence. Point
results and original CSVs/JSON/logs remain unchanged. See `policy_chronology_audit.md`.

The current worker preflights all horizons using `src/risk/temporal_policy.py`
and rejects this historical protocol before loading scores/choosing cutoffs.
Index-only regression/integrity checks:29 PASS/1 cloud-fitting test deselected;
lint PASS. Both prior Kaggle jobs were authoritatively queried and are COMPLETE.
No new cloud job, scoring, calibration or fitting was performed. The review
notebook now warns readers and blocks manual execution of the closed study.
T6.3/G6 is unchecked in the plan; T6.3a guard/tests is checked. The original goal
remains active/incomplete. A corrected hosted-only assessment needs its own
bounded correction protocol and stop-rule/budget decision; do not silently
change the original config or use this bug to reopen model/policy search.

## Priority correction: original goal remains incomplete

The owner rejected equating bounded investigation delivery with solving the
original quality objectives. The goal tracker is active. Forecasting is NO GAIN,
primary risk quality FAILS, and independent generalization is BLOCKED. Do not
mark the goal complete based on the older bounded-delivery wording below.
`execution_ledger.json` now records goal status separately from execution status;
`plan5G.md` section 0.4 leaves all four outcome/promotion boxes unchecked.

A metadata-only follow-up inspected arXiv v3 (2025-08-14) and the linked current
publisher card at c9ecaf1. It identifies the same dataset alias/layout, with no
new eligible data or continuity/exposure clearance. See `fresh_data_screen.md`.
No new targets, model fits, scientific evaluation or cloud jobs were performed.
The 18-fit/one-rerun stop rules and cumulative budgets remain binding. This is
the first resumed blocker audit; do not mark the tracker blocked prematurely.
A new conversation was not created. Preserve the existing handoff rather than
claiming an automatic branch tool exists.

Owner asks to transition conversations before 100 responses. This session has
no tool to create/branch conversations automatically; this file preserves the
continuation state. It is not evidence that a new conversation was created.

## Read first

`AGENTS.md`, `plan5G.md` §0.4/§12–14, `reports/core_quality/final_report.md`,
`execution_ledger.json`, `final_qa.json` and the latest Git status/log.
Use the plan checkboxes to show completed tasks as the owner requested.

## Completed work and stop decision

- Historical data/split/causal40/GRU/product/release evidence reused.
- Hosted Kaggle v2 `truongbaokien/5g-ni-causal-network-features-and-alert-policy`
  is COMPLETE, 18 fits, worker 555.900 seconds. Do not resubmit or refit.
- 27 aggregate/metadata files imported and verified; checkpoints/raw forecast
  records stay on Kaggle Output. `scripts/import_core_quality.py` is idempotent
  and forbids conflicting evidence. It does no scientific evaluation.
- Point hypotheses H/A: NO GAIN; activity mean gain 0.1765% / 0.1416% is below
  3%; both lose to the strongest matched fixed-blend control.
- Primary P90 risk: NO GAIN; frozen assessment FPR exceeds 5% at all horizons.
  Do not tune from assessment, report secondary P95 as a primary win, calibrate
  scores locally, add a new arm or start another search.
- Independent test/promotion BLOCKED: bounded fresh-data screen found no suitable
  fresh beam-DLPRB block with enough verified history. Do not re-search indefinitely,
  fake continuity, reuse observed holdout, or relabel traffic volume as DLPRB.
- Frozen C1/v1.0.0 remains deployed. Research stops under plan §13.
- Current tooling checks: CI subset 59 PASS; focused importer/causality/notebook
  17 PASS; source lint PASS; protected integrity 96/96. Remote CI is tied to
  its exact SHA in the ledger, not inferred for later commits.

## Execution constraints

No local training, policy fitting, calibration or scientific evaluation, even
synthetic fitting. Local code/non-fitting tests/hash checks/CPU inference allowed.
24h additional engineering / 8h hosted limits are cumulative, not restarted by
a new conversation. One bootstrap technical rerun already used. No paid quota.
Do not overwrite historical reports/artifacts/tags or modify Git identity.

Sandbox process startup fails with `setup refresh had errors`; read/write shell
commands have worked through approved escalation. Use command-scoped
`git -c safe.directory=D:/5G`; do not edit global trust/identity configuration.
For gh, use `--repo trbk07/5g-network-intelligence` explicitly.

## Preserve owner work

Intake uncommitted work included notebook 33, model-card/ledger edits, goal.md,
TCN continuation config/script/test and several historical training logs.
Do not stage unrelated TCN/notebook changes or delete cache/temp files.
Model-card/ledger changes related to this task were extended without discarding
their earlier contents. The notebook 47 update is an unexecuted review only;
the Kaggle executed version remains immutable.

## Remaining

Milestone `872dd13` is committed/pushed to `core-quality-v8-review`; its remote
CI passed 59 tests. A subsequent detailed audit reopened T2.5 per-beam lag/profile
deliverables, then completed a zero-fit hosted diagnostic (source `c2a1c37`):
4.718 seconds, 2,880 beam rows, 768 tier/phase rows and plot, all verified.
That job is COMPLETE and must not be resubmitted. It did not reopen point/risk
search or change the negative findings. The expanded final CI subset passes
65 tests locally (1 fitting test deselected), and source `cf2414f` has passed
remote CI (run 46220060646). The final plan checkboxes reflect this evidence;
G1–G8 execution/engineering are complete, with NO GAIN and fresh-test BLOCKED
explicitly retained. Only new freeze, fresh independent scoring and promotion
remain unchecked and ineligible. No new model release or main merge is needed.
The bounded execution is delivered; do not auto-resubmit any completed job or
start more research in a follow-on conversation merely because quality gates
were not met. Read the final ledger/commit before answering a status request.
Fresh independent evaluation cannot proceed without a compatible, genuinely
unseen source and a separately bounded preregistered protocol. Report this
limitation clearly; do not claim all model-quality/generalization gates passed.
