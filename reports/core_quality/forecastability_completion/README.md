# Development forecastability diagnostics — 2026-11-29

**VERIFIED T2.5 completion; descriptive only.** This supplements the previously
saved development association/error reports with per-beam lag statistics and
relative daily/weekly profiles. It was run after the bounded H/A/risk outcomes
were known, solely to close an acceptance-documentation gap. It is not a
preregistered source of new hypotheses, a model-selection run or fresh evidence.

The private hosted Kaggle script
`truongbaokien/5g-ni-development-forecastability-audit/1` completed in
4.718 worker seconds, with zero model fits. The execution log extends to
15.901 seconds. Source is committed at `c2a1c37`; its exact SHA256 is pinned
in [metadata.json](metadata.json) and [import_verification.json](import_verification.json).
Only the existing hashed 504-hour, 2,880-beam development prefix was attached.

- [forecastability_by_beam.csv](forecastability_by_beam.csv): 2,880 rows of
  observed/missing/zero/active counts, transitions, fit-prefix load tiers,
  lag1/6/24/168 pairwise Pearson autocorrelations and eligible-pair flags.
  At least 24 finite lag pairs are required; constant and insufficient series
  have undefined correlations. Missing observations never count as zeros.
- [beam_profiles.csv](beam_profiles.csv): 768 rows, pooled observed usage by
  relative 24/168-hour phase and All/Low/Mid/High diagnostic tier. These are
  tier summaries of beams, not 768 individual beams or verified calendar profiles.
- Cell/BS associations use observed peer means excluding the focal beam, with
  missing-peer guards. They are simultaneous descriptive correlations. Existing
  residual dependence evidence is also retained in `reports/cell_dependence_audit.json`.

![Hosted descriptive lag/phase diagnostics](forecastability_profiles.png)

The saved plot shows stronger short-lag and daily/weekly associations than
six-hour associations, alongside substantial between-load-tier scale variation.
These observations describe this inspected development prefix. A visible cycle
does not establish predictive sufficiency, causal spatial effects, an error
floor, independent generalization or a reason to reopen the failed hypotheses.
The point/risk NO GAIN and fresh-test BLOCKED decisions remain unchanged.

Reproduce only on hosted Kaggle using `scripts/audit_core_forecastability.py`
and the pinned private source attachment. Local invocation of its main entrypoint
is forbidden. Synthetic hand-calculation tests and saved-file hash verification
are allowed locally. Exact source/input/output identities are in the metadata;
no raw observations, per-origin predictions or checkpoints are included here.
