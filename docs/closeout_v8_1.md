# v8.1 closeout QA and documentation release

**CLOSED — DELIVERED.** The deployed model artifact remains frozen v1.0.0. Research ends with
NO GAIN / FPR FAIL / BLOCKED, without promoting a candidate. This documentation
release implements the [owner contract](closeout_contract_v8_1.md); it does not
rewrite the immutable reports' historical goal status.

## Delivered documentation

- Complete v8.0 plan section 0.4 moved to [CORE_QUALITY_LOG](CORE_QUALITY_LOG.md),
  with only link destinations rebased; the root plan is now a concise v8.1 contract.
- README separates the frozen product from the research post-mortem and includes
  saved holdout metrics, architecture, two-step startup, CPU measurements and real screenshots.
- Model card, a 190-word English portfolio summary with four CV bullets, and ten
  interview answers explain the conditional-noise caveat and policy-label availability bug.

## Non-fitting local QA

Executed from the isolated closeout worktree using the owner's Python 3.12 project environment:

| Command | Actual result |
| --- | --- |
| `ruff check .` | PASS; source modules linted, immutable historical notebook snapshots explicitly excluded |
| `pytest -q -m "not fitting"` | 429 passed, 2 skipped, 6 deselected in 18.40 s on merged main |
| `python -m scripts.check_markdown_links` | 118 Markdown files; 158 local links/images; zero errors |
| `git diff --check` | PASS |

Six hosted model/policy-fitting tests were excluded at collection using the
`fitting` alias for `cloud_training`. No fitting test executed. The two skips
are optional real-demo HTTP/dashboard and real-artifact integration tests:
the isolated worktree has neither demo assets nor a running API. Existing real
product checks remain in [historical engineering evidence](../reports/core_quality/engineering_qa.md).
No accuracy metric, policy cutoff or holdout result was recomputed.

The CI workflow now runs source lint, all local Markdown/image/anchor checks
and the full non-fitting suite, with CPU Torch available for forward-only tests.
The review branch merged into main via merge commit `1388d83`; documentation
merged via `7a35a56`. Main was pushed without rebasing or force-pushing.
An initial full-suite CI collection found missing PyTables; installing the
existing audit dependency group fixed it without reducing the test scope.
[Main CI run 46272031049](https://github.com/trbk07/5g-network-intelligence/actions/runs/46272031049)
at `43d95e4ba2009be8baad182a05cf803f833f0a93` passed lint, all link checks,
and 429 tests, with 2 optional integrations skipped and 6 fitting tests deselected
(8.36 s test time). A dependency deprecation warning did not affect the result.
The tagged closure commit is additionally checked by the same workflow.

## Anonymous GitHub presentation verification

A fresh browser context with no sign-in loaded the public repository with HTTP
200. Both product screenshots returned HTTP 200 and were visible; the README
rendered four tables, the two product/research sections and the Mermaid SVG.
Screenshots of the actual public page and diagram are retained locally under
the isolated worktree's ignored `.cache/`; these are presentation checks, with
no model execution or historical holdout replay. All local links and anchors
are checked independently by the committed validator and CI.

## Preservation and link repairs

All 533 existing report files match source `8a2e8f6` byte-for-byte.
Mixed-line-ending reports are explicitly exempted from Git normalization in
`.gitattributes`; their stored bytes are unchanged. Model/config/split/frozen
holdout tables match main before merge. No training/refitting/tuning/calibration
or cloud fitting job was launched.

A missing legacy image destination was restored at
`reports/legacy_w3_w4/figures/data_audit.png` from its original Git blob
`3d38bd605016c9b94bc7a4859c7abe3f4d4988ca` (the pre-Week-5 figure at
`60010ed^:reports/figures/data_audit.png`). This adds the archived original,
without editing an existing report or using the later replacement figure.
The unchanged dataset card's missing HTML images were fetched from its pinned
publisher revision; [illustration provenance and checksums](../images/README.md)
record the exact files. No KPI observations were downloaded.

## Historical tags verified locally and against remote

| Tag | Annotated tag object | Peeled commit |
| --- | --- | --- |
| pre-holdout | `fc5c191f781d1ba0973f135cce4aa5d692a86c81` | `12262838648dbc36cef9ca7390857a88075247cc` |
| v1.0.0 | `79aaf7184f8939cf209a387a6ff5cb9bed8425bd` | `c976d6ca803496c8fe5e2a32f4cee047c6839cff` |

Local tags match the remote tag objects and commits. Owner Git identity remains
Truong Bao Kien / `157883397+trbk07@users.noreply.github.com`.
The owner's original dirty worktree and untracked research files are preserved.

## Documentation release note

Documentation, research post-mortem & portfolio packaging; deployed model artifact remains frozen v1.0.0.

v1.0.0 remains the product release and its existing asset identities are retained.
The annotated v1.0.1-docs tag identifies the closed main branch. There are no new
model artifacts, prediction metrics or operational claims in this release.

The public documentation release uses this exact annotation and keeps v1.0.0
as the Latest Product Release. No owner push/release step is required after
remote verification. The original `D:/5G` worktree stays on the review branch
with its pre-existing edits; the clean main worktree is at
`D:/5G/.cache/closeout-v8.1`. No owner edit was stashed, discarded or committed.

Changed/new closeout paths: `plan5G.md`, `README.md`,
`docs/CORE_QUALITY_LOG.md`, `docs/closeout_contract_v8_1.md`,
`docs/closeout_v8_1.md`, `docs/model_card.md`, `docs/portfolio_summary.md`,
`docs/interview_questions.md`, `.gitattributes`, `.github/workflows/ci.yml`,
`pyproject.toml`, `tests/conftest.py`, `scripts/check_markdown_links.py`,
`images/README.md`, `images/network.png`, `images/dataset_split.png`, and the
restored legacy figure named above. Existing reports and model artifacts were
not modified by closeout.
