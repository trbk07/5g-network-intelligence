# Current-source engineering QA — 2026-11-29

Result: **VERIFIED** for the tested frozen-champion product/source. This does
not validate a research candidate or cross-network forecasting accuracy.

| Check | Observed evidence |
| --- | --- |
| Complete local suite without fitting |385 passed,1 skipped,6 deselected; `pytest -m 'not cloud_training'`, Python3.12 project venv; unique workspace temp directory. No training/calibration/scientific benchmark. |
| Focused CI contracts |54 passed,1 fitting/policy-selection test deselected. Includes causal features, all-group future poisoning, history/batch parity, origins, masks, metrics, runtime guard and HTTP contracts. |
| Source lint | `ruff check src scripts tests app` PASS. Historical executed notebooks remain immutable; no claim that `ruff check .` passes notebook lint. |
| Real GitHub CI | [Success at b834242](https://github.com/trbk07/5g-network-intelligence/actions/runs/46214425938), also preceding source c331fa7. Later source must cite its own CI state. |
| Frozen release/data integrity |96/96 read-only checks PASS, `release_integrity.json`. Saved target/forecast files checked by hash, not replayed to tune a model. |
| Fresh remote clone | `clean_clone_qa.json`: source b834242, explicit verified archive3563d044…401b, Docker build/start and both healthchecks PASS. |
| Product contracts | Five endpoints, docs,404/422 responses, forecast/risk parity and dashboard health PASS. |
| CPU/API parity |72 point comparisons (24 real demo beams ×3 horizons) matched at tolerance1e-10. Actual targets were not used for new accuracy metrics. |
| CPU latency |100 measured requests after10 warm-ups for1 and10 beams. p95=3.685ms /10.492ms; p50=3.107ms /7.797ms. Load6252.019ms, native memory caveat retained. See benchmark JSON for hardware/versions/RSS/images. |
| Cleanup | Isolated `fiveg-core-quality-qa` containers/network removed after the clean-clone check; no unrelated service stopped. |

An initial pytest attempt hit ACLs on a historical temporary directory; tests
passed using a fresh workspace temp directory without deleting old files.
The sandbox could not initialize processes, so approved elevated commands
provided access. Neither issue justifies changing model/data tolerances.

This preserves the original release evidence. The v8 feature/policy worker is a
separate hosted experiment. Hierarchical inference requires complete cell/BS
input context; the24-beam frozen demo is not a validated deployment route for
that candidate. No unverified probability or research model was added to the UI.

## Completion tooling checks

After importing the completed hosted study, the expanded CI subset passes
**65 tests, 1 fitting test deselected** locally, including the later six
diagnostic source/math/identity tests; importer/causality/notebook
checks pass **17 tests, 1 fitting test deselected**. Source lint passes. The
new importer rejects altered aggregates, conflicting destination evidence,
path traversal and metadata declaring local execution or holdout use. A
repeat import preserves identical evidence. Frozen data/release checks again
pass **96/96**, recorded separately in `final_release_integrity.json`.
These are integrity/engineering checks, not local scientific scoring or fitting.
See `final_qa.json` for their scope; source-specific remote CI remains separate.

The expanded source commit `cf2414fc8d32d53c123333d8b51bc4a1492f8cd1` subsequently
passed [remote CI](https://github.com/trbk07/5g-network-intelligence/actions/runs/46220060646).
This includes the saved diagnostic source/output identities and synthetic
diagnostic math tests. It is distinct from the frozen-product Docker clone at
`b834242`; no product inference code changed in this completion milestone.
