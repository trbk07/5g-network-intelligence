# Core quality execution audit — 2026-11-29

Authority: `plan5G.md` v8.0, existing-repository route (§12). This is a new
evidence namespace; historical release/research reports remain immutable.

| Gate | Status at intake | Evidence / remaining work |
| --- | --- | --- |
| G1 | VERIFIED historical | `data_manifest.json`, `data_audit.md`, `split_decision.md`; pinned revision, zero/missing policy, conservative fallback. Recheck protected identities. |
| G2 | VERIFIED historical; refresh PENDING | Origins/common-mask/leakage tests and development_signal_audit.md. New forecastability breakdown must run hosted. |
| G3 | VERIFIED historical | causal40 C1, `release_model_quality_recheck.json`. Reuse; no historical refit. |
| G4 | VERIFIED historical | GRU A/B, phase4/per-KPI preprocessing, four hosted W5 runs; existing negative neural comparisons. No new neural training. |
| G5 | PENDING | Hierarchical/activity GBDT ablation required by v8 has no matched evidence yet. Maximum two feature hypotheses, C0/H/A only; omit combined arm to conserve budget. |
| G6 risk | PENDING | Direct/nested classifiers have verified ranking evidence but only fixed-0.5 decisions. Reuse inner2 classifiers; separately declare chronological policy/assessment at common 5% FPR budget. |
| G6 independent / promotion | BLOCKED at intake | No verified fresh compatible beam-level DLPRB block. Prior validation/holdout are observed; reused development cannot replace a fresh test. Bounded source screen pending. |
| G7 | VERIFIED historical | `release_qa.md`, `week7_product_evidence.json`, `clean_clone_qa.json`, existing private v1.0.0. New-source non-training smoke pending. |
| G8 | PENDING current snapshot | Historical release/benchmark/portfolio exist. `.github/workflows` absent; add safe CI and reconcile current evidence/report. Historical clean-clone evidence applies only to its source. |

## Boundaries and resources

- Intake HEAD: `d6fa449`; owner Git identity verified as Truong Bao Kien.
- Preserve existing uncommitted notebook, plan, logs, TCN-continuation files and goal.md.
- Local sandbox process setup is broken; approved escalated commands provide
  repository access. Git commands use command-scoped `safe.directory=D:/5G`;
  no global identity or trust configuration changes.
- Colab authoritative sessions: none active at intake. Kaggle direct-risk and
  cell-attention workers: COMPLETE. Never infer a new fit from stale report text.
- Additional limits: 24 active engineering hours, 8 hosted compute hours; no paid
  quota or expanded model search. Track actual hosted runtime in worker metadata.
- All fitting, policy selection, full-data scientific metrics and bootstrap run
  only on hosted Kaggle/Colab. Local work: code, metadata/hash checks, synthetic
  non-fitting tests, CPU/API smoke and inspection of saved aggregate evidence.
- Use original development indices <=503 only. Candidate checkpoints stay in
  Kaggle Output. Frozen champion, pre-holdout tag and holdout artifacts unchanged.

The intake status is not a claim that missing gates pass. Update results in new
reports after execution, retaining negative results and blockers explicitly.
