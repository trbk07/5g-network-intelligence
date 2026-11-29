# 5G Network Intelligence — Master Plan v8.0

**Beam-level DLPRB Forecasting & Historical Capacity-Risk Monitoring**  
**Solo project · AI Engineer Portfolio / VDT · 8 tuần × 12 giờ = 96 giờ tối đa**

> Đây là **master plan duy nhất**, thay thế phạm vi thực thi của v6.1, v7.0 và các roadmap nghiên cứu mở rộng trước đó. Kế hoạch bao quát từ lúc chưa có repo đến khi có sản phẩm và báo cáo cuối. Không yêu cầu làm lại các hạng mục đã có bằng chứng hợp lệ. Git history, release cũ, frozen artifacts và kết quả lịch sử phải được giữ nguyên.
>
> Mục tiêu là giải quyết tốt ba vấn đề: **dự báo DLPRB, phát hiện nguy cơ vượt ngưỡng tải và kiểm chứng độ tin cậy**. Không biến dự án sinh viên thành nghiên cứu vô hạn hoặc hệ thống điều hành mạng thương mại.

## 0. Scope, ngân sách và cách sử dụng plan

| Hạng mục | Quyết định |
|---|---|
| Dataset chính | NETOP GOTS-F (`netop/gotsf-ds`), pin revision và audit file thực tế |
| Target | DLPRB usage từng beam, không tự gán đơn vị % |
| Input | DLPRB, DLThpVol, DLThpTime, MR_number; chỉ thông tin quá khứ |
| Cấu trúc dự kiến | 30 BS × 3 cell × 32 beam = 2.880 beams; xác minh trước sử dụng |
| Context / horizons | 168 giờ; direct forecasts +1h, +6h, +24h |
| Point models | Persistence, Seasonal Naive 24h/168h, LightGBM; GRU-B làm DL comparator, GRU-A nếu cần ablation |
| Cải tiến trọng tâm | Hierarchical causal features, activity features, dedicated risk classifier |
| Product | Offline replay; FastAPI, Streamlit, Docker Compose; CPU inference |
| Compute | Colab/Kaggle cho full-data processing, training, tuning, calibration và scientific evaluation |
| Ngân sách từ đầu | 96 giờ active engineering, tối đa 12 giờ/tuần, gồm buffer |
| Ngân sách dự án đã có | Audit và chỉ làm phần thiếu; tối đa 24 giờ active bổ sung, tối đa 8 giờ hosted compute bổ sung theo quota hiện có |

96 giờ là ngân sách kế hoạch từ đầu, **không phải 96 giờ cộng thêm vào repo hiện tại**. Thời gian chờ cloud/dataset không tính là active engineering; quota compute không được tự tăng hoặc mua. Ngân sách là giới hạn nỗ lực, không bảo đảm kết quả model.

### 0.1. Điều gì tạo nên một dự án tốt?

1. Forecast hữu ích hơn baseline trên dữ liệu đánh giá hợp lệ; biết rõ trường hợp model dự báo kém.
2. Risk monitoring tách khỏi point forecast, có kiểm soát cảnh báo sai và bỏ sót.
3. Kết quả có thể kiểm chứng, chống leakage, đánh giá đúng trên dữ liệu chưa dùng để lựa chọn phương pháp.
4. Sản phẩm nhỏ nhưng chạy thật, đầu ra khớp với artifacts đã đánh giá.
5. Người làm dự án giải thích được mọi quyết định quan trọng trong phỏng vấn.

### 0.2. Phạm vi bắt buộc (P0) và không bắt buộc (P1)

**P0:** data audit, causal splits, baselines, LightGBM, một DL comparator GRU-B (nếu cloud khả dụng; fallback ghi rõ), forecastability/error analysis, thử cải tiến GBDT có căn cứ, risk classifier hoặc reuse probability candidate, validation/calibration policy, đánh giá độc lập hợp lệ, inference/API/dashboard/Docker, tests/CI tối thiểu, báo cáo và release.

**P1:** GRU-A hoặc seed thứ hai để kiểm chứng một câu hỏi thực nghiệm; q10/q90 LightGBM nếu có thời gian; CatBoost thay thế một lượt GBDT nếu có lý do. Chỉ thực hiện khi P0 đã được xử lý và còn ngân sách. Không bắt buộc mọi P1.

**Ngoài scope:** train thêm foundation models, LoRA, Transformer/attention/GNN mới, pretraining nhiều corpus, search hàng chục model, grid search lớn, live telemetry, tự động cấp phát PRB, Kafka/Kubernetes/microservices, frontend rewrite, public hosting, research paper submission. Các nghiên cứu đã làm được giữ làm evidence, không phải task bắt buộc phải lặp lại.

### 0.3. Hai cách bắt đầu, một chuỗi gate

- **Repo mới:** thực hiện W1–W8 theo thứ tự, chốt protocol và giữ test thật sự chưa quan sát trước khi fit.
- **Repo đang có:** audit W1–W8, gắn trạng thái `VERIFIED / PENDING / FAIL / BLOCKED / N/A`, mỗi trạng thái kèm file/commit/evidence. Tái sử dụng mọi gate đã đạt; chỉ sửa phần thiếu hoặc lỗi. Không chạy lại release lịch sử, không sửa metrics cũ. Thực hiện backlog rút gọn ở §12.
- Task nghiên cứu có kết quả âm có thể hoàn thành về **quy trình**, nhưng quality gate không tự PASS. Giữ champion/baseline tốt nhất nếu candidate thua. Nếu blocker không giải quyết được trong ngân sách, báo trạng thái thật.

### 0.4. Tiến độ đã xác minh — cập nhật 29/11/2026

**Trạng thái goal gốc: CHƯA HOÀN THÀNH — BLOCKED.** Hoàn tất thí nghiệm
có giới hạn không đồng nghĩa đã giải quyết ba mục tiêu chất lượng. Goal tracker
đã chuyển sang `blocked` sau ba lượt liên tiếp xác minh cùng blocker: quality
gates chưa đạt, số lượt nghiên cứu cho phép đã dùng hết và chưa có fresh DLPRB
data đủ điều kiện. Cần dữ liệu phù hợp và protocol/ngân sách bổ sung được chốt
trước để tiếp tục; trạng thái này không mở lại search đã dừng theo §13:

- [ ] Forecasting Quality: candidate đạt §2.4 — **NO GAIN**; mức giảm MAE
  tương đối trung bình 0,1765% / 0,1416% theo hai fold, dưới gate 3%; thua strongest matched control.
- [ ] Risk Prediction: corrected assessment **NO GAIN / FPR FAIL** — P90 recall
  tăng trung bình 0,6639 điểm phần trăm, dưới gate 10; FPR 5,67% / 5,61% / 10,33%.
  `reports/core_quality/risk_policy_correction/README.md`; chưa đạt quality gate.
- [ ] Generalization: fresh independent DLPRB evaluation — **BLOCKED**;
  chưa có nguồn tương thích đủ điều kiện, không dùng lại holdout đã quan sát.
- [ ] Freeze/promotion mới — **INELIGIBLE** do các gate trên chưa đạt.

Tick `[x]` nghĩa là deliverable/quy trình đã được kiểm chứng, **không có nghĩa
model đã đạt quality gate**. Kết quả âm ghi `NO GAIN`; fresh test/promotion
chưa đủ điều kiện giữ `[ ]`. Evidence tổng hợp:
[báo cáo v8](reports/core_quality/final_report.md),
[import verification](reports/core_quality/import_verification.json),
[engineering QA](reports/core_quality/engineering_qa.md).
Không chạy lại phần lịch sử đã đạt chỉ để tick.

- [x] T1.1–T1.6: setup, pinned download/panel/audit/split và tests; reuse
  `reports/data_manifest.json`, `reports/data_audit.md`, `reports/split_decision.md`,
  `reports/core_quality/release_integrity.json` (96/96 checks).
- [x] T2.1–T2.4: origins, metrics/common mask, baselines và leakage;
  reuse evaluator/tests và `reports/development_signal_audit.md`.
- [x] T2.5: đã bổ sung per-beam lag autocorrelation 1/6/24/168 và daily/weekly
  relative-phase profiles bằng hosted diagnostic-only job: 0 fits, 4,718 giây;
  2.880 beam rows, 768 tier/phase rows và plot. Source/input/output hashes verified
  tại `reports/core_quality/forecastability_completion/import_verification.json`.
  Đây là documentation sau outcome, không dùng chọn lại model/hypothesis.
- [x] T2.6: baseline/error breakdown và hai hypotheses —
  `reports/core_quality/forecast_diagnostics.csv`, `forecastability.md`.
- [x] T3.1–T3.5: causal40 LightGBM, hosted training/benchmark/error analysis;
  reuse `reports/lightgbm_analysis.md`, `reports/release_model_quality_recheck.json`.
- [x] T4.1–T4.5: GRU A/B phase4/global per-KPI comparator và parity;
  reuse `reports/week5_training_summary.csv`, `reports/model_comparison_val.csv`;
  không retrain neural model.
- [x] T5.1: root-cause refresh/hai hypotheses —
  `reports/core_quality/forecastability.md`, `forecast_analysis.md`.
- [x] T5.2: shared causal hierarchy/activity builder, missing/denominator guards,
  future canary và history parity — `src/features/network_context.py`,
  `tests/unit/test_network_context.py`, hosted model metadata.
- [x] T5.3: hosted bounded ablation — 18/18 fits, 2 folds × 3 horizons × C0/H/A;
  `reports/core_quality/run_metadata.json`, `forecast_ablation.csv`.
- [x] T5.4: matched controls, diagnostics, paired 500-draw BS CI — **NO GAIN**;
  activity mean gain 0,1765% / 0,1416%, dưới gate 3%; H/A thua fixed blend.
  `reports/core_quality/forecast_analysis.md`; giữ champion.
- [x] T5.5: đúng một technical rerun cho lỗi platform giải nén, không đổi
  model/data/protocol — `reports/core_quality/execution_ledger.json`.
- [x] T6.1: historical risk targets/guards/baselines — reuse threshold contract;
  `reports/core_quality/risk_comparison.csv` giữ cả deterministic comparators.
- [x] T6.2: reuse hosted direct-risk classifiers không refit; AP/Brier/coverage
  đủ 3 horizons/P90/P95 — `reports/core_quality/risk_comparison.csv`.
- [x] T6.3: **VERIFIED CORRECTION / NO GAIN** — frozen decisions được đánh giá
  hosted tại origins≥473; causal availability, cutoffs/comparator invariance và
  36 aggregate rows đã verify. Kết quả gốc sai giữ nguyên và ghi superseded;
  `reports/core_quality/risk_policy_correction/README.md`.
- [x] T6.3a: phát hiện/reproduce lỗi bằng indices, thêm fail-closed availability
  guard trước mọi policy selection, focused 29 tests PASS và expanded CI subset
  82 PASS/1 fitting test deselected, lint PASS;
  `reports/core_quality/policy_chronology_audit.md` và JSON kèm theo.
- [x] T6.3b: đúng một hosted correction theo §13, source `cf41c81`, COMPLETE;
  0 fits/0 policy selection, worker 3,464 giây, 30/25/7 origins, 36 rows/100% coverage;
  six-file import verified, giữ nguyên 18 fits và retry cap của study cũ.
- [ ] T6.4: freeze/tag mới cho promotion — **không thực hiện**: candidate chưa
  đạt gate; giữ nguyên frozen champion và `pre-holdout` lịch sử.
- [ ] T6.5: fresh independent final evaluation — **BLOCKED**:
  `reports/core_quality/fresh_data_screen.md`; không dùng lại holdout cũ.
- [x] T6.6: reproducibility/science report và gate decisions —
  `reports/core_quality/final_report.md`, manifests/hash và import verification.
- [x] T7.1–T7.6: frozen-product inference/API/dashboard/Docker/assets/smoke —
  fresh remote-clone QA tại `b834242`, 72 CPU/API point comparisons;
  `reports/core_quality/engineering_qa.md`, `clean_clone_qa.json`.
- [x] T8.1: non-fitting QA/lint/CI — correction/import source `3b33b32` remote CI
  102 PASS/1 fitting test deselected, full source lint PASS (run `46224420350`);
  `reports/core_quality/risk_policy_correction/remote_ci_verification.json`.
  Local 102-test QA có receipt riêng; frozen-product clone tại `b834242`.
- [x] T8.2: CPU latency/load/RAM/image benchmark —
  `reports/core_quality/inference_benchmark.json`; không claim SLA.
- [x] T8.3: final report từ outputs thật, giữ kết quả âm/blocker —
  `reports/core_quality/final_report.md`.
- [x] T8.4: README/model card phân biệt frozen release và research evidence —
  `README.md`, `docs/model_card.md` liên kết báo cáo v8.
- [x] T8.5: portfolio/interview notes đã bổ sung causal-policy bug, corrected
  P90/FPR và giới hạn 7 origins +24h; `docs/portfolio_summary.md`,
  `docs/interview_questions.md`. CV bullets chỉ mô tả frozen release; reuse
  screenshots/video/v1.0.0 assets, không tạo release model mới (§10/§13).
- [x] T8.6: final source/tooling verification và milestone commits — CI `cf2414f`
  PASS, lint PASS, 96/96 protected/link checks và committed cloud hashes PASS;
  owner identity giữ nguyên, evidence trên branch `core-quality-v8-review`.

**Stop decision:** dừng point/risk search theo §13; không thêm arm hoặc điều
chỉnh threshold từ assessment. Generalization và promotion vẫn chưa xác minh.

## 1. Quy tắc khoa học và kỹ thuật bắt buộc

- Local chỉ coding, Git, synthetic tests, metadata/checksum, CPU inference, API/Docker smoke và latency benchmark. **Mọi fit, refit, tuning, fine-tuning, calibration, full-data preprocessing/EDA/benchmark/bootstrap trên Colab hoặc Kaggle hosted runtime.** Không fit local, kể cả sklearn calibrator; CI không training.
- Tại forecast origin `t`, observations chỉ đến `t`. Feature rolling/expanding/group aggregation, lag, imputation và scoring phải giữ đúng information budget. Preprocessing fit trên training prefix của model fixed-at-cutoff; không fit trên validation/test.
- Zero là observation hợp lệ; NaN là missing. Không tự nội suy từ tương lai, không xóa low-load hoặc zero để cải thiện số liệu. Target không hợp lệ phải được đếm và giải thích.
- Chốt split, candidate, metric, mask contract, thresholds và lựa chọn model trước khi mở test. **Không dùng previously observed holdout (raw targets, forecasts, errors, metrics) để tuning, model selection, calibration hoặc định hướng nghiên cứu.** Kết quả cũ chỉ dùng mô tả lịch sử.
- Không ghi đè `pre-holdout`, champion config/artifact cũ, release tag hay reports lịch sử. Candidate mới có namespace, manifest và tag riêng. Không promote nếu không có bằng chứng độc lập tương ứng.
- Được tự tìm, tải, giải nén và xử lý dữ liệu công khai/hợp pháp khi có mục đích cụ thể. Kiểm tra license, provenance, target/unit, timestamp, overlap và prior exposure. Không mua, vượt xác thực/quota, commit secrets hoặc redistributable data khi license không cho phép.
- Mọi thực nghiệm lưu `run_id`, Git commit, config/data hash, split/origins, seed, dependency versions, device, duration, checkpoint identity, metrics và coverage. Giữ raw outputs hợp pháp; artifacts lớn để cloud storage. Không bịa logs hay sửa kết quả.
- Dùng Git identity của owner, giữ nguyên user changes, không force-push, rewrite history hoặc thay tag. Commit theo milestone. Chỉ push/publish nếu quyền và phạm vi cho phép.
- Tận dụng module/config đã tồn tại; tên file trong plan là gợi ý, không tạo bản sao chỉ để khớp tên. Mỗi task Done cần output, test liên quan và evidence; không mặc định số lượng test là thước đo chất lượng.

## 2. Evaluation contract — dùng xuyên suốt

### 2.1. Dataset và split

Dataset card dự kiến có 840 giờ chính, hai file riêng week6/week11 mỗi file 168 giờ; xác minh sampling, index, mapping và continuity. Không nối file vì tên tuần hoặc tương quan profile.

**Repo mới, chưa quan sát test:**

| Protocol | Fit | Validation | Final test |
|---|---|---|---|
| Primary, chỉ nếu week6 nối tiếp có bằng chứng | 0–671 | 672–839 | 840–1007 |
| Fallback | 0–503 | 504–671 | 672–839 |

Các chỉ số inclusive. Chốt split trước training; week11 để riêng, chỉ dùng làm fresh test nếu đủ provenance, history và exposure audit. Trong development tạo chronological subfolds để tách checkpoint stopping, candidate selection và risk calibration/policy; ghi endpoints cụ thể trong config. Giữ đủ 168 giờ lookback và đủ positive events. Nếu không đủ dữ liệu, giảm số candidate, không lấy test làm validation.

**Repo hiện tại, đã có frozen release:** C1 lịch sử fit cuối 0–671, test 672–839. Không mở lại test này cho cải tiến. Ưu tiên các research folds đã pin trong 0–503 (ví dụ fit/stop/score endpoints 335/383/443 và 395/443/503, xác minh config thực tế); không tự mở rộng sang 504 trở đi nếu các guard hiện tại cấm. Chọn calibration/policy partition hợp lệ trong development hoặc dùng OOF predictions đúng thứ tự thời gian. Các fold đã dùng nhiều lần **không phải fresh independent test**. Không coi random unseen-BS split tạo sau nhiều vòng nghiên cứu trên toàn bộ panel là test độc lập mới.

**Fresh evaluation cho candidate sau release:** ưu tiên DLPRB temporal block mới có metadata hợp lệ; hoặc network/BS thật sự chưa ảnh hưởng tới bất kỳ lựa chọn phương pháp nào. Kiểm tra access/exposure ledger trước; nếu không có nguồn tương thích, đánh dấu independent gate BLOCKED, giữ frozen champion. Telecom Italia traffic hoặc DLThpVol khác target không được gắn nhãn external DLPRB test. Nếu không chứng minh continuity, chỉ đánh giá block độc lập khi có đủ warm-up history và target semantics; không ghép giả.

### 2.2. Origin và common mask

- Training origin `t` có `t >= 167` và `t+h <= fit_end`; joint training đủ cả ba targets nếu GRU joint loss.
- Evaluation origin đầu tiên `max(167, fit_end, segment_start-1)`; cuối `segment_end-h`, với target nằm trong segment. Với protocol lịch sử, fit_end là ngay trước segment; nếu có gap phải kiểm tra history có thật, không giả định liên tục.
- Forecast history chính xác `[t-167, ..., t]`, label `t+h`. Fixed-model rolling origin: được cập nhật observed history đến t, không refit ở mỗi origin. Evaluation stride 1; training stride 2–3 nếu đã chốt và báo rõ.
- Với segment 168 giờ ngay sau fit, số origin h1/h6/h24 = 168/163/145. Mọi candidate so sánh trên cùng horizon, origin, beam và target.
- Common mask = actual hữu hạn và forecasts hợp lệ của các candidate, báo coverage từng model và số mẫu mất. Không dùng masking để model được lợi; candidate giảm coverage đáng kể không được promote. Giữ nguyên mask contract khi freeze, không chọn tập dễ sau test.
- Future-perturbation canary: thay tất cả observations sau t bằng nhiễu, features/predictions tại t không đổi. Có test-of-test với predictor cố ý đọc tương lai. Test scaler/imputer fit scope, split disjoint, feature index, group stats, label alignment, artifact identity.

### 2.3. Metrics và comparator

| Nhóm | Bắt buộc |
|---|---|
| Point forecast | MAE primary theo horizon, WAPE, RMSE, coverage, skill vs best validation baseline |
| Diagnostics | Active-only MAE, strict zero FP (`pred > 0` khi actual = 0), load-tier MAE, error theo transition/peak, counts |
| Risk | AP (average precision), Precision/Recall/F1/FPR, TP/FP/FN/TN, base rate, Brier score nếu xác suất, Recall@FixedFPR, frozen-policy performance |
| Uncertainty | Paired BS-cluster bootstrap 95% CI cho MAE differences; risk recall/precision difference nếu sample đủ; 500–1.000 reps, seed pin |

WAPE = sum absolute errors / sum absolute actuals; báo NaN/flag nếu mẫu số bằng 0. Không dùng MAPE cho zero-heavy data. Trên cùng mask, WAPE và MAE cải thiện cùng tỷ lệ, không tính như hai bằng chứng độc lập. Báo macro MAE/WAPE nếu hữu ích, không trộn với pooled metrics. BS bootstrap giữ history trong cluster, không chứng minh generalization toàn mạng.

Comparator: 3 naive baselines, causal40 C1 và strongest verified research control **cùng protocol** nếu đã có. Không dùng kết quả ở fold khác để claim thắng. Nếu cần matched refit, freeze hyperparameters và ghi rõ khác artifact lịch sử. Bài báo PRB allocation/ITU/Milan là tham khảo phương pháp; chỉ claim vượt paper khi cùng target, units, data, split, horizon, history và metrics.

### 2.4. Quality gates định trước

| Gate chất lượng | Điều kiện đề xuất |
|---|---|
| Base point model | So với best validation baseline, chọn model có MAE thấp hơn có ý nghĩa; baseline được phép thắng |
| Candidate cải tiến | Mean relative MAE gain ≥3% so với C1 trên 3 horizons, không horizon nào kém quá 2%, coverage không giảm đáng kể; không thua strongest matched control một cách có ý nghĩa; paired CI hỗ trợ trước promotion |
| Risk improvement | P90 recall trung bình tăng ≥10 điểm phần trăm so với strongest comparator có policy ở cùng FPR budget, không horizon nào giảm quá 5 điểm phần trăm; AP không suy giảm đáng kể, coverage giữ nguyên; P95 báo riêng |
| Final promotion | Gate của nhánh tương ứng được xác nhận trên fresh test, có uncertainty hỗ trợ, freeze hợp lệ; engineering QA pass |

**Stretch targets:** giảm MAE/WAPE tương đối 5–10%, P90 recall ≥50% tại alert budget phù hợp. Không xem WAPE dưới 10% là bắt buộc; chưa có căn cứ cho đúng bài toán. Risk FPR budget mặc định **≤5%** là kịch bản minh họa, không phải SLA của nhà mạng; chốt trong development trước thí nghiệm. Nếu thay đổi cần rationale trước test, không điều chỉnh sau khi thấy kết quả. So sánh threshold policy và ranking metrics riêng. Các ngưỡng trên là mục tiêu kỹ thuật đề xuất, không phải rubric VDT.

## 3. W1 — Data pipeline & audit (12h, G1)

**Mục tiêu:** data có provenance, panel đúng, split và missing/zero policy được khóa.

| Task | Giờ | Code / việc làm | Output và nghiệm thu |
|---|---:|---|---|
| T1.1 Setup | 1 | `pyproject.toml`, requirements ML/app, `src/utils/{config,seed,metadata}.py`; cloud setup | Repo cài được; ruff/pytest chạy; docs infra ghi quota thực tế |
| T1.2 Download | 1.5 | `src/data/io.py`, `scripts/prepare_data.py`: pin revision, license, hashes, idempotent download | `reports/data_manifest.json`; file đúng checksum; không commit raw dataset |
| T1.3 Panel | 2.5 | `src/data/{schema,panel}.py`: align Time và KPI, numeric-sort `(bs,cell,beam)`, mapping | `panel.npz`, metadata; fallback shape dự kiến `(840,2880,4)` nếu audit khớp; week files riêng; parity tests |
| T1.4 Audit | 2.5 | `src/data/audit.py`: missing, zeros, duplicate, range, mapping, sampling interval | `reports/data_audit.md`, data dictionary; NaN/zero/unit policy; không tự gán % |
| T1.5 Split | 2 | `src/data/splits.py`, `configs/{data,evaluation}.yaml`; exposure ledger và cutoffs | `reports/split_decision.md`, split manifest, origin tests; không fit trước khi chốt |
| T1.6 Tests + buffer | 2.5 | Synthetic alignment, invalid input, missing KPI, checksum, save/load, split tests | PASS hoặc documented blocker; milestone commit |

**Gate G1:** panel, mapping, provenance, license, temporal decision và policies được kiểm chứng. Thiếu data/continuity thì fallback hợp lệ hoặc BLOCKED, không tạo test giả.

## 4. W2 — Evaluation, baselines & forecastability (12h, G2)

**Mục tiêu:** biết độ khó dữ liệu trước khi tối ưu model. Học từ Milan: baseline mạnh và autocorrelation quan trọng hơn số lượng architecture.

| Task | Giờ | Code / việc làm | Output và nghiệm thu |
|---|---:|---|---|
| T2.1 Origins | 1.5 | `src/evaluation/origins.py`: train/eval/joint origins; no target overlap | Test exact ranges và horizon alignment |
| T2.2 Metrics/evaluator | 2.5 | `metrics.py`, `evaluator.py`, `common_mask.py`: shared forecaster protocol, metrics, export | Oracle MAE=0, hand-computed WAPE, NaN/zero denominator, common mask tests |
| T2.3 Baselines | 1.5 | `src/models/baselines.py`, `scripts/run_baselines.py`: Persistence, seasonal24/168 | `reports/baseline_benchmark_val.csv`; no future reads; seasonal24 h24 = persistence |
| T2.4 Leakage tests | 1.5 | `tests/unit/test_leakage.py`, future poisoning và intentional leaky predictor | Canary pass cho đúng predictor, fail cho predictor cố ý sai |
| T2.5 Forecastability | 3 | `src/evaluation/diagnostics.py`: ACF lag1/6/24/168, zero ratio, activity transitions, load tiers, daily/weekly profile, cell/BS correlation nếu mapping đúng | `reports/forecastability_by_beam.csv`, `beam_profiles.csv`, tối đa 3 plots; flag constant/insufficient series |
| T2.6 Report + buffer | 2 | Breakdown baseline errors theo horizon/load/zero/active/transition/peak; fit-only grouping; 3–5 failure cases | `reports/forecastability.md`, `error_breakdown.csv`; tổng absolute error khớp; ưu tiên tối đa 2 giả thuyết |

Không bắt buộc MSTL toàn bộ beam hoặc clustering phức tạp. ACF không phải bằng chứng về error floor; không kết luận dữ liệu không thể dự báo chỉ vì model thua.

**Gate G2:** evaluator, common mask, baselines, leakage tests và diagnostic report có số đo thật trên development. Không mở final test.

## 5. W3 — LightGBM point forecasting (12h, G3)

**Mục tiêu:** xây một champion đơn giản, mạnh, có thể tái lập và deploy CPU.

### 5.1. Model contract

Ba direct models độc lập cho h1/h6/h24. Causal40 schema lịch sử:

| Feature group | Số lượng | Định nghĩa |
|---|---:|---|
| Origin lags | 9 | DLPRB lag 0/1/2/3/6/12/24/48/167 |
| Seasonal aligned | 5 | DLPRB[t+h-24k], k=1,2,3,7; seasonal mean 7 ngày |
| Rolling stats | 9 | mean/std/max cho 6/24/168h, kết thúc tại t |
| Phase | 2 | (t+h) mod 24 và mod 168; không gán lịch thật nếu timestamp chưa xác minh |
| Supporting KPI | 15 | Mỗi KPI phụ: lag0/1/24, rolling mean6/24 |
| **Total** | **40** | Không thêm static stats tính cả fit segment vào input |

Nếu feature schema cũ dùng quy ước khác, audit và giữ nguyên artifact contract; không đổi âm thầm. LightGBM native missing handling. Fit-only group stats có thể dùng sampling/load tier/risk threshold, nhưng không thêm vào features nếu chưa đảm bảo origin-causal.

C1: `regression_l1`, num_leaves=31, lr=.05, n_estimators cap=500, early_stopping_rounds=50, seed=17. C2 `regression` (MSE) chỉ thử nếu có lý do so sánh objective; không grid search. Training stride2, evaluation stride1. Chọn bằng validation MAE.

| Task | Giờ | Code / việc làm | Output và nghiệm thu |
|---|---:|---|---|
| T3.1 Features | 3 | `src/features/lightgbm_features.py`: vectorized builder, manifest, shared training/inference | 40 names đúng; 10 feature hand-check, canary, schema/hash tests |
| T3.2 Train | 3 | `src/models/lgbm.py`, `scripts/train_lgbm.py`: train per horizon, early stopping, save/load | Models + run metadata; best iterations; CPU prediction parity |
| T3.3 Benchmark | 2 | C1/C2 (nếu cần) so với baselines trên mask chung | `reports/lightgbm_benchmark_val.csv`, coverage/skill/CI |
| T3.4 Error analysis | 2 | So sánh model theo nhóm đã chốt W2; kiểm tra feature importance như diagnostic, không causal claim | `reports/lightgbm_analysis.md`, 3–5 cases, updated error breakdown |
| T3.5 Buffer | 2 | Fix index, mismatch, resource failure; nếu baseline thắng, tìm lỗi trước khi tune | Tests/lint, evidence commit; không search vô hạn |

**Gate G3:** pipeline LightGBM và baselines hợp lệ, validation benchmark có provenance; model thua baseline vẫn báo đúng và chọn fallback.

## 6. W4 — Deep Learning comparator & model comparison (12h, G4)

**Mục tiêu:** thể hiện năng lực neural training thực sự, không biến dự án thành danh sách model.

GRU-B bắt buộc theo scope nếu cloud cho phép; GRU-A chỉ cần nếu muốn kiểm chứng giá trị KPI phụ bằng matched ablation. Nếu repo đã có GRU/TCN/Chronos/attention experiments hợp lệ thì reuse, không retrain để hoàn thành checklist.

- GRU-B inputs 168 × 8 (4 KPI + 4 masks); GRU-A 168 × 2. Global per-KPI median imputer và scaler fit chỉ trên fit prefix, shared DLPRB transform; inverse transform trước metrics.
- GRU hidden64, 2 layers, dropout .1; phase4 sin/cos theo 24h/168h; head 68→64→3, AdamW lr .001, masked L1, batch256, max25 epochs, patience5, clip1, seed17. Pin config; sample 600–800 beams theo fit-only load/activity, cùng sample cho A/B; eval trên toàn bộ eligible beams.
- Kaggle GPU primary, Colab GPU backup. Mỗi epoch checkpoint/resume; optimizer/RNG state khi phù hợp. Một seed chỉ là exploratory; seed thứ hai nếu còn ngân sách. Không ép GRU thắng LightGBM.

| Task | Giờ | Code / việc làm | Output và nghiệm thu |
|---|---:|---|---|
| T4.1 Input | 2.5 | `src/features/{gru_inputs,beam_sampling}.py`: sequence/target/mask/phase, scaler/imputer | Shape/index/fit-scope/inverse tests; sampled beam manifest |
| T4.2 Model/trainer | 3 | `src/models/{gru,gru_train}.py`, `scripts/train_gru.py`; masked loss, resume, early stopping | Synthetic forward/loss tests local; fitting/overfit/resume tests hosted; metadata |
| T4.3 Cloud pilot & train | 2.5 | GRU-B seed17; GRU-A/seed42 nếu hợp lý; target budget khoảng 4h GPU cho phase này | Valid checkpoints, curves, measured time; quota blocker rõ |
| T4.4 Comparison | 2 | GRU vs LightGBM/baselines; paired mask; A/B nếu có; error cases | `reports/model_comparison_val.csv`, `ablation_study.csv`, analysis |
| T4.5 Buffer | 2 | Fix training/artifact/parity; nếu GPU unavailable, giữ GBDT và ghi DL comparison blocked | Gate status và commit |

**Gate G4:** DL comparator có evidence hoặc cloud blocker được ghi; comparison công bằng. Không thêm Transformer/foundation model để thay thế một cách dàn trải.

## 7. W5 — Core point improvement (12h, G5)

**Mục tiêu:** giảm sai số bằng tín hiệu mạng có căn cứ; nếu không thắng, chấp nhận champion hiện có và chuyển sang risk.

### 7.1. Feature hypotheses

Dựa trên W2/W3 error analysis. Tối đa hai nhóm feature:

- **H — Hierarchy:** causal cell/BS aggregates (mean/sum khi ngữ nghĩa cho phép, active fraction, historical rolling summaries), beam share trong group nếu denominator hợp lệ. Không gọi tổng DLPRB là capacity utilization khi chưa xác minh đơn vị. Nếu group mapping hoặc availability chưa đủ, bỏ H có lý do. Group data chỉ gồm KPI đã quan sát tại origin.
- **A — Activity:** recent active/zero indicators, zero→active transitions, time since last active, rolling quantiles trong lookback, cross-KPI summary nếu evidence ủng hộ. Giữ missing khác zero. Không dùng expanding profile từ tương lai.

### 7.2. Bounded ablation

| Arm | Features | Mục đích |
|---|---|---|
| C0 | Causal40 reference | Matched control |
| C1 | C0 + H | Kiểm tra hierarchy |
| C2 | C0 + A | Kiểm tra activity |
| C3 | C0 + H + A | Chỉ chạy nếu C1/C2 có tín hiệu |

Tên arm khác champion lịch sử LightGBM C1; dùng prefix `hier_` trong run IDs tránh nhầm. Tối đa 4 config arms × 3 horizons, reuse controls nếu chính xác cùng protocol; tối đa 1 rerun xác minh. Giữ training budget, seeds, origins, mask nhất quán; CatBoost chỉ thay một arm nếu có lý do, không mở thêm search. Không tiếp tục thử architecture khi hết budget hoặc hypothesis thất bại.

| Task | Giờ | Code / việc làm | Output và nghiệm thu |
|---|---:|---|---|
| T5.1 Root-cause refresh | 2 | Diagnostic trên matched development predictions; so sánh strongest controls | `reports/core_quality/forecastability.md` giải thích 1–2 hypotheses |
| T5.2 Feature builder | 3 | `src/features/` module có version mới; preserve causal40; aggregate availability, NaN/denominator guards | Schema/hash; manual examples, future canary gồm toàn cell/BS, train/inference parity |
| T5.3 Hosted ablation | 3 | Train các arm giới hạn; cùng data/seed/config; predeclared selection rule | `reports/core_quality/forecast_ablation.csv`, raw outputs và metadata |
| T5.4 Assessment | 2 | MAE/WAPE/RMSE/coverage theo horizon, load/zero/peak; paired CI; compare C1 lịch sử dạng matched refit và strongest control | `forecast_analysis.md`; WIN/NO GAIN/BLOCKED; chốt candidate hoặc giữ C1 |
| T5.5 Buffer | 2 | Fix test/metadata hoặc một rerun; không tăng search | Evidence commit; không đè artifacts |

**Gate G5:** matched ablation có kết luận thật, không bắt buộc WIN. Mục tiêu 5–10% giảm MAE chỉ là stretch. Nếu không có gain, dừng point research.

## 8. W6 — Dedicated risk, selection & final test (12h, G6)

**Mục tiêu:** xử lý điểm yếu ứng dụng lớn nhất: bỏ sót tải cao. Không lấy dự báo trung vị làm proxy duy nhất cho risk.

### 8.1. Risk contract

Historical per-beam thresholds từ fit segment: P90 warning, P95 critical; actual event `y >= threshold`. Point comparator sử dụng `prediction >= threshold`. `P90==P95` không tạo warning band giả; near-zero/low-active/insufficient-history guards chốt trước, ghi số beam loại. Không positive samples → metric undefined/NaN kèm flag. Ngưỡng thống kê không phải congestion labels hoặc operational SLA.

Risk model riêng dùng binary LightGBM hoặc tái sử dụng direct/nested probability candidates đã có. Cùng causal features/history/horizons. P90 là primary, P95 secondary. Có thể dùng riêng 6 heads bằng pipeline chung; thử tối đa một weighting config nếu imbalance audit có căn cứ. Không yêu cầu neural classifier mới. Probability P95 không vượt P90 nếu hiển thị như nested probabilities; nếu chưa đảm bảo, hiển thị tách hoặc không hiển thị chung. Không dùng raw score như calibrated probability.

### 8.2. Calibration, alert policy & freeze

- **Decision-time availability:** mọi nhãn dùng chọn/calibrate policy hoặc
  comparator phải đã có tại mỗi assessment origin: `max(policy target indices)
  <= min(assessment origins)`. Tách target times đơn thuần chưa đủ ở multi-step
  horizons. Kiểm tra trước mọi selection; không sửa window sau khi xem metrics.

- Tách fit/stopping/candidate selection khỏi calibration và policy selection bằng chronological partitions hoặc OOF phù hợp. Calibration-fit và policy-selection không dùng cùng labels nếu làm sai lệch đánh giá; nếu ít dữ liệu, bỏ calibrator và dùng raw ranking score, chốt threshold trên partition hợp lệ. Không bắt buộc Platt/isotonic nếu không đủ evidence.
- Không mặc định threshold 0.5. Chọn policy trên development theo FPR budget đã định (mặc định 5%), so sánh strongest comparator cũng được chọn theo cùng budget; nếu chỉ có deterministic risk state không tạo ROC giả, ghi rõ hạn chế. Báo AP/Recall@FixedFPR từ ranking curve riêng với recall/FPR của frozen threshold; không chọn threshold deploy từ test curve.
- Chọn point model theo validation mean normalized MAE so với best baseline theo horizon; ưu tiên model đơn giản nếu khác biệt không rõ. Horizon-specific family chỉ khi gain ≥5% và CI hỗ trợ; không tối ưu risk bằng cách thay point champion sau test.
- Repo mới: freeze selection, hyperparameters và refit policy; refit point model trên final development với rounds/epochs đã chọn; risk calibration và thresholds phải còn hợp lệ cho chính model deploy (không refit classifier sau calibrating trừ khi có calibration data mới độc lập). Freeze manifests/config/tag và artifact hash trước khi đọc test labels. Repo hiện tại: tag mới, giữ `pre-holdout` cũ; chỉ fresh test, không rerun frozen holdout.

| Task | Giờ | Code / việc làm | Output và nghiệm thu |
|---|---:|---|---|
| T6.1 Risk targets/baselines | 2 | `src/risk/{thresholds,scorer,evaluator}.py`: fit thresholds, labels, guards, deterministic comparators | `risk_baselines_val.csv`; tests equal thresholds, no positives, missing, alignment |
| T6.2 Classifier | 2.5 | Reuse probability models hoặc simple LightGBM binary, same features; hosted | Score arrays, metadata, classifier artifacts; compare AP/Brier/coverage |
| T6.3 Decision policy | 2 | Separate calibration/policy split; threshold selection under FPR budget; optional simple calibrator | `risk_policy.md`, `risk_comparison.csv`, frozen thresholds, counts, CI nếu đủ |
| T6.4 Selection/freeze | 1.5 | `scripts/select_champion.py`, `refit_champion.py`; manifests/hash/one-run guard | Candidate registry, pre-test tag mới hoặc pre-holdout cho repo mới; reject config mismatch |
| T6.5 Final evaluation | 2.5 | Hosted, once: matched controls/candidate, point & risk metrics, paired CI, coverage, error cases; freeze outputs | `reports/holdout_benchmark.csv` (repo mới) hoặc `reports/core_quality/fresh_test.csv`; raw records/log; không overwrite lịch sử |
| T6.6 Buffer | 1.5 | Fix reproducibility, documented technical rerun only; không tuning sau test | Science report, gate results và commit |

**Gate G6 — Scientific validity:** protocol đúng, final evaluation có provenance hoặc independent test BLOCKED rõ ràng. **Promotion gate riêng:** point/risk chỉ promote khi đáp ứng §2.4 trên fresh test. Test bị lỗi kỹ thuật chỉ rerun với diff/log/lý do, không đổi phương pháp để chọn thắng. Nếu candidate không đạt, giữ champion cũ; không gọi dự án đã xác minh improvement khi thiếu fresh evidence.

## 9. W7 — Working product (12h, G7)

**Mục tiêu:** sản phẩm offline chạy thật, người xem hiểu trong 2 phút. Không xây hạ tầng production thương mại.

| Task | Giờ | Code / việc làm | Output và nghiệm thu |
|---|---:|---|---|
| T7.1 Inference | 3 | `src/inference/{replay_store,predictor,registry}.py`: read-only artifact load once, shared features/scaler/thresholds, model routes; rollback | ≥20 beam/origin parity pairs offline vs CPU/API; config/schema/hash validation; no training in request |
| T7.2 API | 2 | `src/api/{main,schemas}.py`: 5 endpoints, input validation, JSON null cho missing | `/health`, `/model-info`, `/replay/meta`, `POST /forecast`, `POST /risk`; 404 unknown beam, 422 invalid origin/batch, 503 missing artifact |
| T7.3 Dashboard | 2.5 | `app/dashboard.py`, `app/backends.py`: selector, history168, 3 forecast markers, actual nếu có, risk details, comparison | OFFLINE REPLAY label; correct loaded beam count; API parity; không fake real-time |
| T7.4 Docker/assets | 2 | Dockerfiles + compose, release assets fetch/hash, CPU dependencies, health checks, read-only volumes | Clean-start with documented assets; no CUDA package nếu LightGBM; GRU dùng CPU-only torch nếu deploy |
| T7.5 Smoke | 1.5 | `tests/integration/test_api.py` và smoke; invalid input/missing/guard/parity | PASS; no secrets/stack trace exposed |
| T7.6 Buffer | 1 | Fix startup/asset/dependency issues; cắt UI polish trước | Working demo, commit |

API contract: forecast response có beam IDs, origin, history, horizons/target indices, predictions, actual chỉ gắn sau inference, version và replay flag. Risk trả historical P90/P95, status/guards và score hoặc probability **chỉ nếu đã được kiểm chứng**. Quantile q10/q90 không phải historical P90/P95. Giữ endpoint tương thích. Nếu chưa promote research candidate, dashboard vẫn dùng champion và báo giới hạn, không gắn số research vào production model.

Docker: CPU-only; pin tested versions, dùng PyTorch CPU wheel chính thức nếu neural champion, không cài torch vào dashboard hoặc LightGBM-only runtime. Assets có license, attribution, SHA256; fixture synthetic chỉ dùng smoke và gắn nhãn. Không bịa download URL hoặc public assets chưa có.

**Gate G7:** inference/API/dashboard/Docker chạy với artifact hợp lệ; smoke và parity pass, demo semantics đúng.

## 10. W8 — QA, reproducibility & release (12h, G8)

| Task | Giờ | Code / việc làm | Output và nghiệm thu |
|---|---:|---|---|
| T8.1 CI & QA | 3 | `.github/workflows/ci.yml`: Ruff, synthetic/unit/integration tests không fitting, Docker smoke nếu khả thi; clean clone | CI kết quả thật, `reports/release_qa.md`; kiểm tra no-training CI/local |
| T8.2 Inference benchmark | 1.5 | `scripts/bench_inference.py`: warm CPU p50/p95 1 beam/batch10, load latency, RAM, image size | `reports/inference_benchmark.md`, hardware/runtime/repeats; không claim SLA |
| T8.3 Final report | 2.5 | Tạo bảng từ actual outputs: baseline, ablation, risk, uncertainty, fresh test, failures | `reports/final_report.md`, code/data/artifact identities; negative results giữ nguyên |
| T8.4 README & model card | 2 | Problem, key results, demo commands, architecture, limits; `docs/model_card.md` | README đọc nhanh, model version/metrics đúng; no unsupported claims |
| T8.5 Portfolio & release | 2 | Screenshot thật, 3–4 CV bullets có evidence, interview notes ngắn; tag/release mới nếu QA pass | Demo reproducible; release manifest, checksum/rollback; không sửa tag cũ; video optional |
| T8.6 Buffer | 1 | Fix broken links, dependency, release assets, smoke | Gate status và commit |

**Gate G8:** clean clone, tests/lint/CI, demo, documentation, release evidence đủ. Nếu scientific improvement gate không đạt hoặc fresh test blocked, vẫn có thể bàn giao nghiên cứu hợp lệ và giữ release cũ; không gọi candidate mới production-ready. Nếu thiếu P0 kỹ thuật, ghi incomplete.

## 11. Cấu trúc repo, outputs và cloud workflow

Dùng repo hiện có, không refactor chỉ để khớp cây thư mục.

```text
configs/             data, evaluation, lightgbm, gru, risk, champion, core_quality
src/data/            io, schema, panel, audit, splits
src/features/        causal40, hierarchy/activity, gru_inputs
src/models/          baselines, lgbm, gru, trainer
src/evaluation/      origins, metrics, common_mask, evaluator, bootstrap, diagnostics
src/risk/            thresholds, scorer, evaluator, classifier/policy (reuse)
src/inference/       replay_store, predictor, registry
src/api/             schemas, main
app/                 dashboard, backends
scripts/             prepare/train/evaluate/verify/release entrypoints
notebooks/           orchestration only; call scripts, not duplicate implementation
tests/               unit/integration, synthetic fixtures, leakage canaries
reports/             manifests, metrics, analysis, QA, historical evidence
reports/core_quality/ new candidate evidence, no overwriting old reports
artifacts/           gitignored, versioned hosted storage
docs/                architecture, data dictionary, model card, limitations
.github/workflows/   minimal CI
README.md            concise reproducible portfolio
plan5G.md            this master plan
```

**Cloud:** clone pinned commit, install pinned compatible deps, attach/mount authorized dataset/storage, verify checksums, run script, checkpoint periodically, preserve run metadata. Kaggle GPU primary / Colab backup cho DL; hosted CPU cho GBDT/EDA/eval. Không chạy duplicate job chỉ vì chưa có logs; kiểm tra authoritative job state, resume checkpoint nếu hợp lệ. Nếu cloud blocked, chuyển sang code/tests/docs không fitting rồi báo blocker. Không tải checkpoints lớn về local nếu policy/storage boundary cấm; verify in place và export aggregate evidence hợp lệ.

**Forecast records:** origins per horizon, beam_ids, y_true/y_pred/valid_mask, model/run identity. **Benchmark rows:** run/model/seed/split/horizon/origin count/beam count/valid pairs/coverage/MAE/RMSE/WAPE/active MAE/zero FP/skill. **Risk rows:** horizon/level/base rate/valid count/TP/FP/FN/TN/precision/recall/F1/FPR/AP/Brier khi phù hợp, score/policy identity. **Artifact manifest:** model paths/hashes, schema, scaler/imputer scope, cutoffs, calibration/threshold hash, versions, dataset revision, Git commit, intended uses. Pin masks/axes và verify replay trước release.

## 12. Áp dụng cho repo hiện tại — backlog tối đa 24 giờ

Không phải plan thứ hai: đây là cách thực thi các task W1–W8 còn thiếu. Audit trước, skip task đã verified. Các mốc tham chiếu từ lần review 28/11/2026 (commit `d6fa4491`) cần xác nhận bằng báo cáo mới nhất; **chỉ dùng để mô tả lịch sử, không dùng holdout để tuning**.

| Frozen C1 (lịch sử) | +1h | +6h | +24h |
|---|---:|---:|---:|
| MAE | 0.228237 | 0.250562 | 0.249446 |
| WAPE | 40.98% | 44.29% | 44.87% |
| Gain vs validation-selected baseline | 23.47% | 23.51% | 23.71% |
| P90 recall | 16.19% | 10.43% | 10.67% |
| P95 recall | 8.56% | 4.42% | 4.74% |

Không cộng các số này với candidate development results; comparator phải chạy matched protocol. Các research attempts LoRA/TCN/attention/transfer đã có không cần chạy lại; chốt/ghi trạng thái job đang tồn tại, không bắt buộc mở rộng hoặc hoàn thành mọi nghiên cứu ngoài scope.

| Thứ tự | Phần plan | Active hours | Đầu ra |
|---|---|---:|---|
| 1 | §0–2, audit G1–G8 | 2 | status/evidence ledger, protocol/cutoffs, comparator và budgets |
| 2 | T2.5–T2.6, T5.1 | 4 | forecastability và error breakdown trên development; chọn tối đa 2 hypotheses |
| 3 | T5.2–T5.4 | 6 | small hierarchical GBDT ablation; WIN/NO GAIN/BLOCKED |
| 4 | T6.1–T6.3 | 6 | reuse risk models, calibration/policy, same-budget comparison |
| 5 | T6.4–T6.5, T7–T8 phần thiếu | 4 | fresh test nếu có, integration tối thiểu/QA/CI/report; giữ champion nếu không pass |
| 6 | Buffer | 2 | sửa lỗi cốt lõi, không thêm nghiên cứu |
| **Tổng** | | **24** | 2 tuần × 12h; không cộng thêm 96h |

Trong task 5, tối đa 1h tìm fresh DLPRB dataset nếu cần. Nếu chưa có data phù hợp, đánh dấu BLOCKED, ưu tiên hoàn thành report/CI và không promote. Nếu 4h không đủ cho toàn bộ QA/CI/report, ưu tiên gate khoa học và smoke/report trước; các phần kỹ thuật chưa xong phải ghi pending, không tuyên bố done. Risk policy ưu tiên hơn point model polishing nếu thời gian/compute thiếu.

## 13. Stop rules, optional và scope cut

- Dừng một hypothesis khi quality gate đạt và đã verify, hết số arm/run hoặc budget, không còn lý do khoa học để tiếp tục, hoặc cloud/data blocked. Không tự tăng compute hay search cho đến khi ra số đẹp.
- Nếu thiếu thời gian: cắt video/public hosting (không bắt buộc), dashboard polish, quantile pilot, CatBoost, seed bổ sung, GRU-A, arm kết hợp C3 trước. Không cắt data integrity, leakage, mask, freeze, risk evaluation, report/limitations để đạt deadline.
- P1 quantile duy nhất nếu có ích: LightGBM q10/q90 cho h24, reuse code; pinball loss, interval width, empirical coverage, crossing. Nominal interval 80% không đồng nghĩa guaranteed/calibrated. Không bắt buộc conformal prediction, simulator chi phí hoặc probabilistic platform.
- Nếu model chưa vượt baseline/candidate cũ, triển khai baseline hoặc champion tốt nhất đã được xác minh. Nếu fresh data không tồn tại, không thay holdout cũ bằng tập đã quan sát để claim generalization.
- Nếu phát hiện bug thật sự trong lịch sử, báo issue và tạo correction/version mới có provenance; giữ nguyên evidence cũ, không rewrite frozen artifacts.

## 14. Final acceptance checklist

### Khoa học
- [x] G1 Data audit, provenance, missing/zero/unit policy, split đúng — reuse historical evidence và 96/96 integrity checks.
- [x] G2 Origins, common mask, leakage canaries và baseline benchmark đúng; forecastability có bằng chứng — T2.5 lag/profile hosted completion đã verify, 0 fits; không dùng kết quả sau outcome để chọn lại phương pháp.
- [x] G3 LightGBM training/evaluation hợp lệ và reproducible — frozen causal40 và matched C0 metadata.
- [x] G4 Neural comparator có evidence hoặc blocker/fallback được ghi rõ — reuse GRU A/B, không retrain.
- [x] G5 Causal hierarchical/activity ablation có kết luận, không cherry-pick — **NO GAIN**, đủ 18 fits và paired intervals.
- [x] G6 Risk policy validity — corrected frozen-policy assessment đã verified, **NO GAIN / FPR FAIL**; fresh independent test **BLOCKED**. Tick quy trình correction, không phải quality PASS; xem `reports/core_quality/risk_policy_correction/README.md`.
- [ ] Promotion cho từng nhánh chỉ khi fresh test đạt gate; nếu không đạt giữ champion.

### Engineering và portfolio
- [x] G7 Shared inference, API 5 endpoints, dashboard offline, Docker smoke, parity và artifact integrity — frozen product, source QA `b834242`.
- [x] G8 CI/lint/tests, clean clone, latency benchmark thật, report, README, model card và release manifest — frozen-product clone `b834242`, correction/import source CI `3b33b32` 102 PASS, `reports/core_quality/risk_policy_correction/remote_ci_verification.json`; giữ v1.0.0 theo stop rules.
- [x] Git commits, data/config/artifact hashes và results có provenance; no local fitting/no holdout tuning — commits `872dd13` / `c2a1c37` / `cf2414f`, hosted hashes verified, owner identity giữ nguyên.
- [x] Final report ghi `VERIFIED / NO GAIN / BLOCKED / PENDING` cho từng hạng mục, dataset đã dùng, comparison, limitations, budget thực tế, task deferred — `reports/core_quality/final_report.md`.

**Không tuyên bố:** confirmed congestion/incident detection khi không có labels thật; real-time monitoring khi replay; calibrated uncertainty nếu chưa kiểm chứng; generalization/SOTA khi không có matched benchmark; production-ready khi chỉ là prototype. Spatial features được phép mô tả chính xác khi đã triển khai, không claim GNN hoặc nghiên cứu spatial-temporal đã thắng nếu chưa có evidence.

**Definition of Done:** phân biệt (1) thực thi plan đúng và hoàn thành deliverables, (2) model cải thiện được xác minh, (3) release candidate đủ điều kiện promote. Negative results không phải thất bại quy trình, nhưng không được biến thành quality PASS. Khi hết ngân sách, báo trung thực các mục chưa đạt. Một dự án tốt là dự án giải quyết vấn đề cốt lõi bằng phương pháp phù hợp, có bằng chứng và có thể giải thích được — không phải dự án có nhiều model nhất.
