# Frozen risk-policy chronology correction — verified results

**Scientific correction COMPLETE; primary P90 quality gate NO GAIN / FPR FAIL.**
This replaces the invalid decision-time interpretation of the original assessment,
not its immutable numeric files. Original user goal remains **INCOMPLETE**.

## Primary P90 frozen-policy assessment

| Horizon | Origins / valid pairs | Direct recall | Frozen control recall | Difference | Direct FPR | Control FPR | Recall-difference 95% BS CI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| +1h | 30 / 86,400 | 32.8981% | 33.5963% | -0.6982 pp | 5.6652% | 5.1650% | [-2.5262, +1.3669] pp |
| +6h | 25 / 72,000 | 27.8810% | 29.1510% | -1.2700 pp | 5.6067% | 5.5673% | [-3.2890, +1.2018] pp |
| +24h | 7 / 20,160 | 38.0488% | 34.0890% | +3.9598 pp | 10.3328% | 7.5262% | [+2.0303, +6.3244] pp |

Mean recall difference is **+0.6639 percentage points**, below the
predeclared +10 pp requirement. All three direct FPRs exceed5%; the frozen
control also exceeds5% on these later windows. These are frozen policies selected
under the same policy-window budget, **not achieved same-budget assessment
performance**. Higher recall at +24h does not overcome its10.33% FPR or establish
transfer stability. Coverage is100% across all36 reported model/level/horizon rows.

## Secondary P95

| Horizon | Origins / valid pairs | Direct recall | Frozen control recall | Difference | Direct FPR | Control FPR | Recall-difference 95% BS CI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| +1h | 30 / 86,400 | 34.8569% | 30.6714% | +4.1855 pp | 5.6076% | 5.0232% | [+1.8358, +7.0751] pp |
| +6h | 25 / 72,000 | 27.7571% | 23.8325% | +3.9246 pp | 5.2788% | 5.3174% | [+1.2871, +6.7119] pp |
| +24h | 7 / 20,160 | 40.1430% | 27.3749% | +12.7681 pp | 10.7186% | 5.7576% | [+10.2134, +15.0850] pp |

P95 is secondary. Its recall gains do not rescue the primary gate or the violated
false-alert budget. Full precision/F1/confusion counts/AP/direct-score Brier and
all five unchanged point controls are in [the table](results/risk_comparison_corrected.csv).
The [paired intervals](results/risk_intervals_corrected.json) retain500 BS-cluster
draws with seed17. None of these scores is certified calibrated congestion risk.

## What changed, and what stayed frozen

The [preregistered correction](protocol.md) keeps model scores, all36 cutoffs and
the six original comparator identities unchanged. It assesses only origins>=473,
when every policy label through473 is available. Counts are30/25/7 origins and
86,400/72,000/20,160 valid beam-target pairs at+1/+6/+24h, with2,880 beams.
There was no model refit, threshold/comparator reselection, weighting search,
calibrator, point evaluation or deployment change. The +1h population is unchanged;
+6h excludes five early origins and+24h excludes23. See [partitions](results/partition_audit.json)
and [frozen decisions](results/frozen_decisions.json).

This is a corrective evaluation under plan5G.md section13/T6.6, not another model
hypothesis or repetition of the closed18-fit study. Its used bootstrap technical
rerun is unchanged. One correction job was allowed and has now been consumed;
no automatic retry or further search follows these results.

## Provenance and verification

- Hosted Kaggle `truongbaokien/5g-ni-frozen-risk-policy-chronology-correction`,
  version1, authoritative status COMPLETE.
- Code and protocol committed **before scoring** at
  `cf41c81074dff82fbb2053d77004c29fe71987b7`; that source passed remote94-test CI
  run46222985066. Source ZIP contains87 code/license/protocol files,106,145 bytes,
  with no raw data or checkpoints; it was uploaded privately.
- Original worker version2 and all consumed members are pinned by SHA256.
  [Package identities](package.json), [hosted metadata](results/run_metadata.json),
  [output manifest](results/output_manifest.json), [import verification](import_verification.json).
- Worker **3.464 seconds**; [execution log](execution.log)
  extends through **27.241 seconds** including platform export.
  These are worker/log durations, not exact billable allocation. Caps were120s
  worker/600s runtime within unchanged cumulative24h engineering/8h hosted limits.
- **0 model fits,0 policy selections,0 calibration fits**. No observation>=504,
  original holdout, checkpoint loading or production promotion. Raw archived
  score/label records were read only on Kaggle and remain there.
- Six aggregate/metadata files were imported. The importer verifies all36 rows,
  original member hashes, frozen decisions and index-only chronology before
  copying; repeated imports preserve identical files and reject conflicts.
  Eight importer tests cover tampering, noncausal partitions, changed cutoffs,
  forbidden execution and raw-array access. No metric or bootstrap was
  recomputed locally; local work inspected saved aggregates and formatted this report.

The aggregate importer/evidence commit `3b33b329b0566ebd947734f6109fe271025ee9a8`
also passed remote CI: **102 tests, one cloud-fitting test deselected**, plus full
source lint. [CI receipt](remote_ci_verification.json) records run `46224420350`;
[local QA](engineering_verification.json) records its separate scope. All six
committed aggregate/metadata files and the execution log match their hosted
hashes. These checks validate engineering and evidence integrity, not quality.

## Limits and current decision

These are previously observed development labels. Causal availability is now
correct, but prior exposure is not undone. Only seven +24h origins remain;
20,160 beam-target pairs are not20,160 independent time observations. BS-cluster
intervals do not establish arbitrary temporal or cross-network generalization.
The unobserved independent-data gate remains BLOCKED. P90 risk quality remains
unmet, point hypotheses remain NO GAIN, and the frozen champion stays deployed.
G6/T6.3 procedure can be checked again for this correction, not for a quality PASS.
Stop this study. No additional tuning/search or fresh-test claim is authorized.
