# Core quality verification log - v8.0 archive

Archived from `plan5G.md` section 0.4 at commit
`8a2e8f6d927fe3f694711cfc56474fb9d2627a33`, before the v8.1 closeout.
The complete section follows; only Markdown link destinations are rebased to
this directory. Inline code paths are relative to the repository root.
Section references belong to that historical v8.0 plan, available through Git.

The former research objective remains scientifically unmet. The subsequent
[closeout contract](closeout_contract_v8_1.md) ends research and packages the
frozen product; administrative closure does not change any research gate.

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
[báo cáo v8](../reports/core_quality/final_report.md),
[import verification](../reports/core_quality/import_verification.json),
[engineering QA](../reports/core_quality/engineering_qa.md).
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
