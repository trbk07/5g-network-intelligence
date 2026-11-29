# 5G Network Intelligence

Forecast hourly **DLPRB usage** at **+1h / +6h / +24h** across **2,880 beams**
in NETOP GOTS-F, then inspect historical P90/P95 threshold exceedances.
The frozen **v1.0.0** LightGBM C1 product combines CPU inference, FastAPI,
Streamlit and Docker Compose.

> **Offline Historical Replay Prototype - Not Live Network Telemetry**

## Frozen product - v1.0.0

| Internal holdout metric | +1h | +6h | +24h |
| --- | ---: | ---: | ---: |
| LightGBM C1 MAE (dataset usage units) | 0.228237 | 0.250562 | 0.249446 |
| WAPE | 40.98% | 44.29% | 44.87% |
| Validation-selected baseline MAE | 0.298215 | 0.327570 | 0.326987 |
| Relative MAE reduction | 23.47% | 23.51% | 23.71% |

Source: [saved holdout aggregates](reports/champion_benchmark_holdout.csv) and
[paired comparisons and protocol](reports/week6_results.md). Baselines were
selected on validation: persistence at +1h/+24h, seasonal naive 24h at +6h.
The final chronological holdout (672-839) was evaluated once after the
`pre-holdout` freeze. Closeout reads saved aggregates only.
All paired BS-bootstrap MAE-difference intervals favor C1; they do not prove
transfer to unseen networks. DLPRB physical units remain unverified.

GRU-A/B with phase4 and global per-KPI preprocessing were compared on validation;
C1 remained the selected champion. GRU validation results are not holdout scores:
[comparison](reports/model_comparison_val.csv), [training summary](reports/week5_training_summary.csv).

```mermaid
flowchart LR
    D[Hourly KPI panel] --> F[Causal40 features]
    F --> L[Frozen LightGBM C1]
    L --> R[Historical P90/P95 risk engine]
    L --> A[FastAPI]
    R --> A
    A --> S[Streamlit offline replay]
    S --> C[Docker Compose on CPU]
```

The lookback contains 168 observed hours. Inputs comprise origin lags,
target-aligned seasonal history, rolling statistics, phase and supporting KPIs.
The deployed risk engine compares point forecasts with per-beam historical
thresholds; it does not serve the research classifier.
See [architecture](docs/architecture.md) and [model card](docs/model_card.md).

### Run the demo in two steps

Prerequisites: Python 3.12+, the dependencies in `requirements-api.lock.txt`,
Docker Compose, and the existing `5g-demo-assets.tar.gz` from
[release v1.0.0](https://github.com/trbk07/5g-network-intelligence/releases/tag/v1.0.0).
The repository and the existing product release are publicly accessible.
The package contains actual replay data and the frozen models; installation
verifies the pinned archive checksum without fitting or accessing the full panel.

```powershell
python -m scripts.fetch_demo_assets --demo-archive PATH_TO_5g-demo-assets.tar.gz
docker compose up --build -d --wait
```

Open [Streamlit](http://127.0.0.1:8501) and
[FastAPI Swagger](http://127.0.0.1:8000/docs).
See [startup details](docs/week7.md) and the [recorded walkthrough](docs/demo_walkthrough.webm).

| Warm CPU request | p50 (ms) | p95 (ms) |
| --- | ---: | ---: |
| 1 beam(s), all horizons + history | 3.107 | 3.685 |
| 10 beam(s), all horizons + history | 7.797 | 10.492 |

| Measured footprint | Value |
| --- | ---: |
| Cold model load | 6252.019 ms |
| Process RSS after load | 186585088 bytes |
| Python traced peak allocations | 58461858 bytes |
| API Docker image | 142259260 bytes |
| Dashboard Docker image | 196415076 bytes |

[Benchmark evidence](reports/core_quality/inference_benchmark.json): Intel
Core i7-13650HX, Windows, Python 3.12.13; sequential requests with 10 warm-ups
and 100 repetitions. Timing covers the shared predictor, not HTTP transport.
Python allocation tracing excludes native LightGBM/NumPy memory. Image sizes
refer to the recorded images; these are measurements, with no service SLA.
[Clean-clone QA](reports/core_quality/engineering_qa.md) records 72 CPU/API
point comparisons across the real demo beams and all horizons.

![Actual Streamlit historical replay dashboard](docs/screenshots/dashboard.png)

![Actual FastAPI Swagger interface](docs/screenshots/api_docs.png)

## Research post-mortem - v8.0

The delivered product and the unpromoted research extension have separate outcomes.

| Question | Controlled evidence and decision |
| --- | --- |
| Why extend point forecasting into risk prediction? | Frozen point-proxy P90 recall is only 16.19% / 10.43% / 10.67%. L1 forecasts target conditional medians and can miss peaks. |
| Did added features or a classifier solve it? | Activity features gained only 0.1765% / 0.1416% mean MAE across the two folds, below the 3% gate; hierarchy/activity lost to the fixed blend. Corrected P90 recall gain was +0.6639 percentage points against a +10-point gate; FPR was 5.6652% / 5.6067% / 10.3328%, above the 5% budget. **NO GAIN / FPR FAIL**. |
| What was learned, and what shipped? | We found a multi-step decision-time availability error, added a fail-closed guard and preserved the negative results. The 0-503 development window leaves only 7 causal +24h origins. A compatible independent evaluation remained **BLOCKED**. No research model was promoted; v1.0.0 remains frozen. |

Disjoint policy and assessment target windows had still allowed policy labels
from the future at early assessment origins. The correction enforces
`max(policy_targets) <= min(assessment_origins)` before policy selection.
The earlier hosted correction retained all scores, cutoffs and controls and
restricted assessment to origins where policy labels existed; it did not refit.
It cannot undo prior exposure to development labels or turn beam pairs into
independent time observations. No additional fitting or evaluation is authorized
for this closeout, and the historical holdout stays closed.

Evidence: [final study report](reports/core_quality/final_report.md),
[feature ablation](reports/core_quality/forecast_analysis.md),
[causal correction](reports/core_quality/risk_policy_correction/README.md),
[complete verification log](docs/CORE_QUALITY_LOG.md).
The reports retain their original research-goal status; v8.1 closes the project
administratively while preserving the unmet scientific gates.

## Limitations and reproducibility

- The short series and sparse zero-to-active transitions constrain the observed
  forecasting results. WAPE is about 41-45%; this does not prove an irreducible error bound.
- The internal temporal holdout does not test new BSs, networks or later independent periods.
- Historical P90/P95 exceedances have no operational congestion or incident labels.
- The interface replays historical relative time; it has no live telemetry ingestion.
- Latency and footprint describe a sequential CPU prototype, without operational guarantees.

[Model card](docs/model_card.md), [evaluation contract](docs/evaluation.md),
[limitations](docs/limitations.md), [dataset card](dataset_card.md), and
[closeout plan](plan5G.md) document scope and provenance. Model artifacts stay
at v1.0.0; v1.0.1-docs packages documentation and the research post-mortem.
The [safe review notebook](notebooks/47_causal_network_features_and_alert_policy.ipynb)
reads saved reports by default. Historical executed snapshots and all results
under `reports/` are immutable.

Non-fitting engineering QA from an environment with the project development,
ML, audit and CPU Torch dependencies installed:

```powershell
ruff check .
pytest -q -m "not fitting"
```

`cloud_training` tests are also marked `fitting` before pytest deselection.
Ruff checks source modules; immutable notebook snapshots are excluded explicitly.
No training, refitting, tuning, calibration or holdout replay belongs to closeout.
Code: [MIT](LICENSE), copyright 2026 Truong Bao Kien.
Dataset attribution remains in the pinned dataset card.
