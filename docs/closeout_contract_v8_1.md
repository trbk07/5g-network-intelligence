<!-- Owner-supplied v8.1 execution contract, preserved before condensation. -->
# 5G Network Intelligence — Master Plan v8.1
## Closeout & Portfolio Finalization Edition

**Beam-level DLPRB Forecasting & Historical Capacity-Risk Monitoring**  
**Solo project · AI Engineer Portfolio / VDT · Closeout Sprint: 6 giờ (không training thêm)**

> **Vị trí tài liệu:** Đây là **master plan duy nhất** thay thế phạm vi thực thi của v6.1, v7.0 và v8.0. Lịch sử Git, release `v1.0.0`, tag `pre-holdout`, frozen artifacts và toàn bộ báo cáo kết quả lịch sử trong `reports/` phải được giữ nguyên tuyệt đối.
>
> **Quyết định đóng dự án (29/11/2026):** Đóng chính thức pha nghiên cứu mở rộng v8.0 và chuyển trạng thái tổng thể sang **Closeout & Portfolio Finalization**. Sản phẩm lõi `v1.0.0` đã hoàn chỉnh end-to-end; các giả thuyết cải tiến trên cửa sổ ngắn `0-503` đã được kiểm chứng đầy đủ theo quy trình nhưng không đạt ngưỡng promote (`NO GAIN / FPR FAIL / BLOCKED fresh data`). Dự án dừng ở 6 giờ hoàn thiện tài liệu, tách nhật ký kiểm toán, merge nhánh sạch và chốt release tài liệu — **0 giờ training mới, không mở v9.0**.

---

## 0. Tóm tắt hiện trạng đã xác minh (29/11/2026)

| Hạng mục | Trạng thái | Bằng chứng đã khóa |
| :--- | :--- | :--- |
| **Sản phẩm lõi (`v1.0.0`)** | **VERIFIED & FROZEN** | Frozen LightGBM `causal40` C1; giảm MAE so với baseline: **23.47% (+1h), 23.51% (+6h), 23.71% (+24h)** |
| **Engineering & Parity QA** | **VERIFIED** | Fresh remote-clone tại `b834242`; **72** điểm so sánh CPU/API parity; **102 PASS** CI không fitting (`3b33b32`, run `46224420350`); **96/96** integrity checks; có benchmark CPU latency/RAM/image thật |
| **DL Comparator (GRU A/B)** | **VERIFIED (REUSED)** | Phase4 + global per-KPI scaler/imputer (`reports/week5_training_summary.csv`, `reports/model_comparison_val.csv`); không retrain |
| **Nhánh Point Improvement (v8.0)** | **CLOSED — NO GAIN** | 18/18 fits (2 folds, 3 horizons, C0/H/A); mean MAE gain chỉ **0.1765% / 0.1416%** (dưới gate $3\%$); thua fixed blend control |
| **Nhánh Risk Policy (v8.0)** | **CLOSED — NO GAIN / FPR FAIL** | Tự phát hiện & vá fail-closed lỗi *decision-time availability* (`cf41c81`); đánh giá hosted tại $\text{origins} \ge 473$ (30 / 25 / 7 origins): P90 recall tăng **+0.6639 điểm %** (dưới gate $10$ điểm %), FPR **5.67% / 5.61% / 10.33%** |
| **Fresh External Evaluation** | **CLOSED — BLOCKED** | Chưa có nguồn DLPRB độc lập tương thích (`reports/core_quality/fresh_data_screen.md`); kiên quyết không mở lại holdout lịch sử `672-839` |
| **Promotion model mới** | **INELIGIBLE** | Giữ nguyên frozen champion `v1.0.0`; không promote ứng viên chưa qua gate |

### Bảng kết quả Frozen Champion `v1.0.0` (chỉ dùng báo cáo lịch sử, không tuning)

| Frozen C1 (`causal40`, test `672-839`) | `+1h` | `+6h` | `+24h` |
| :--- | ---: | ---: | ---: |
| MAE | `0.228237` | `0.250562` | `0.249446` |
| WAPE | `40.98%` | `44.29%` | `44.87%` |
| Relative MAE gain vs validation-selected baseline | `23.47%` | `23.51%` | `23.71%` |
| Historical P90 recall (point proxy) | `16.19%` | `10.43%` | `10.67%` |
| Historical P95 recall (point proxy) | `8.56%` | `4.42%` | `4.74%` |

---

## 1. Kiến trúc hệ thống và hợp đồng khoa học đã khóa

Phần này giữ làm tài liệu tham chiếu cố định cho repo và phỏng vấn; mọi nhật ký kiểm toán chi tiết theo từng commit được chuyển sang `docs/CORE_QUALITY_LOG.md` (xem Task `5G-T1`).

### 1.1. Dataset, Panel và Split Policy
* **Dataset:** NETOP GOTS-F (`netop/gotsf-ds`), 30 BS, 3 cell/BS, 32 beam/cell ($2{,}880$ beams), lấy mẫu theo giờ, 4 KPI (`DLPRB`, `DLThpVol`, `DLThpTime`, `MR_number`). Target là `DLPRB usage` (không tự gán đơn vị `%`).
* **Missing/Zero Policy:** Giữ `zero` là observation hợp lệ; giữ `NaN` là missing; loại target `NaN` có đếm rõ; không dùng MAPE.
* **Temporal Split (Fallback Chronological Holdout đã khóa):**
  * Development validation split: Fit `0-503`, Validation `504-671`.
  * Final frozen release `v1.0.0`: Refit `0-671`, Holdout `672-839` (chỉ mở một lần sau tag `pre-holdout`, khóa vĩnh viễn).
  * Research subfolds (v8.0): chỉ nằm trong `0-503`, không đọc lại `672-839`.
* **Forecast-origin & Causal Rules:** Lookback $168$ giờ (`[t-167, ..., t]`), dự báo trực tiếp tại $t + h$ với $h \in \{1, 6, 24\}$. Tại origin $t$, toàn bộ feature, scaling và ngưỡng chỉ được dùng dữ liệu có chỉ số $\le t$. Với chọn policy/threshold đa bước, áp dụng điều kiện bắt buộc:
  $$\max(\text{policy target indices}) \le \min(\text{assessment origins})$$

### 1.2. Mô hình & Sản phẩm đang triển khai (`v1.0.0`)
* **Point Champion:** Global LightGBM (`regression_l1`, `num_leaves=31`, `lr=0.05`, `causal40` features: 9 origin lags + 5 target-aligned seasonal + 9 rolling + 2 phase + 15 supporting KPI; không chứa static beam stats của cả fit segment).
* **Comparators:** Persistence, Seasonal Naive 24h/168h, GRU-A/GRU-B (phase4, `global_per_kpi` scaler/imputer, `hidden=64`, head `68 -> 64 -> 3`).
* **Risk Engine (`v1.0.0`):** Ngưỡng thống kê lịch sử theo từng beam (`historical_warning_p90`, `historical_critical_p95`) tính trên fit segment; xử lý suy biến $P90 = P95$; có guard loại near-zero/low-activity beam; ghi rõ đây là *historical threshold-exceedance monitoring*, không phải congestion/fault detection.
* **Serving Stack:** `ReplayStore` + `Predictor` độc lập notebook -> FastAPI (5 endpoints: `/health`, `/model-info`, `/replay/meta`, `POST /forecast`, `POST /risk`) -> Streamlit 1-page dashboard (gắn nhãn `HISTORICAL / OFFLINE REPLAY`) -> Docker Compose (CPU-only, read-only mounts).

---

## 2. Kế hoạch thực thi Closeout 6 giờ (5 Task bắt buộc)

Mỗi task chỉ được đánh dấu `[x]` khi hoàn thành đủ file, lệnh kiểm chứng và commit sạch trên đúng Git identity của owner.

| Task | Thời lượng | Trọng tâm | Cổng kiểm soát (Exit Gate) |
| :--- | ---: | :--- | :--- |
| **5G-T1** | `1.0h` | Tách nhật ký kiểm toán v8.0 sang `docs/CORE_QUALITY_LOG.md` | Mọi link tới `reports/` hợp lệ; 0 số liệu bị mất |
| **5G-T2** | `1.5h` | Viết lại `README.md` theo cấu trúc 2 tầng (Product + Post-Mortem) | Trang đầu nêu rõ `v1.0.0`; số liệu khớp 100% CSV/JSON |
| **5G-T3** | `1.5h` | Đồng bộ `model_card.md`, `portfolio_summary.md`, `interview_questions.md` | Đủ 3-4 CV bullets thật; 0 claim cấm; bổ sung 2 câu hỏi kỹ thuật sâu |
| **5G-T4** | `1.0h` | Merge `core-quality-v8-review` vào `main` & chạy QA không fitting | `ruff check` & `pytest` xanh; CI trên `main` PASS |
| **5G-T5** | `1.0h` | Tạo tag `v1.0.1-docs` & đóng băng repo hoàn toàn | Trạng thái repo chuyển `CLOSED — DELIVERED` |
| **Tổng** | **`6.0h`** | | **0 giờ training mới** |

---

### 5G-T1 — Tách nhật ký kiểm toán & dọn cấu trúc tài liệu (`1.0h`)

* **File thao tác:**
  * Tạo mới: `docs/CORE_QUALITY_LOG.md`
  * Cập nhật: `plan5G.md` (thay bằng đúng tài liệu v8.1 này)
* **Việc cần làm:**
  1. Di chuyển toàn bộ danh sách nhật ký chi tiết từ mục §0.4 của v8.0 (từ T1.1 đến T8.6, kèm đầy đủ commit SHA `cf41c81`, `b834242`, `3b33b32`, `cf2414f`, run ID `46224420350` và các đường dẫn JSON/CSV) sang `docs/CORE_QUALITY_LOG.md`.
  2. Giữ nguyên tuyệt đối mọi file trong `reports/` và `reports/core_quality/` — không chỉnh sửa hay xóa file lịch sử.
  3. Kiểm tra tất cả đường dẫn tương đối trong `plan5G.md` và `docs/CORE_QUALITY_LOG.md` trỏ đúng tệp đang tồn tại.
* **Lệnh kiểm chứng:**
  ```bash
  git status --short
  git diff --check
  ```
* **Gate T1:** `plan5G.md` gọn, dễ đọc; `docs/CORE_QUALITY_LOG.md` lưu đủ 100% vết kiểm toán lịch sử; không sửa artifact hay báo cáo cũ.

---

### 5G-T2 — Viết lại `README.md` theo cấu trúc 2 tầng (`1.5h`)

* **File thao tác:** `README.md`
* **Mục tiêu:** Nhà tuyển dụng hoặc hội đồng kỹ thuật hiểu rõ bài toán, sản phẩm chạy được, số đo thật và tư duy khoa học của bạn trong dưới 2 phút — không bị choáng bởi nhãn `BLOCKED / FAIL` ngay màn hình đầu tiên.
* **Cấu trúc bắt buộc cho `README.md`:**
  1. **Header & Problem Statement (3-4 dòng):** Dự báo `DLPRB usage` đa bước (`+1h / +6h / +24h`) trên $2{,}880$ beams mạng 5G (NETOP GOTS-F) kết hợp theo dõi vượt ngưỡng thống kê lịch sử (`P90/P95`). Ghi rõ badge/dòng lưu ý: *Offline Historical Replay Prototype — Not Live Network Telemetry*.
  2. **Tầng 1 — Frozen Production Prototype (`v1.0.0`):**
     * Bảng kết quả holdout của Frozen LightGBM `causal40` (MAE, WAPE, `+23.47% / +23.51% / +23.71%` MAE gain vs best validation baseline, kèm so sánh ngắn với GRU comparator).
     * Sơ đồ kiến trúc ngắn gọn (`Data Panel -> Causal40 Features -> LightGBM / Risk Engine -> FastAPI -> Streamlit -> Docker Compose`).
     * Hướng dẫn chạy demo trong 2 bước (`fetch_demo_assets.py` -> `docker compose up --build`), kèm bảng benchmark CPU latency / RAM / Docker image size lấy trực tiếp từ `reports/core_quality/inference_benchmark.json`.
     * Screenshots thật của Streamlit Dashboard và FastAPI Swagger `/docs`.
  3. **Tầng 2 — Controlled Research Extension & Engineering Post-Mortem (`v8.0`):**
     * Bảng tóm tắt 3 dòng: *(a)* Lý do mở rộng (P90 recall của point forecast L1 chỉ `10.43%-16.19%`), *(b)* Kết quả thử nghiệm có kiểm soát (Hierarchical/Activity features chỉ tăng `0.14%-0.18%` MAE -> `NO GAIN`; Risk classifier sau sửa lỗi nhân quả đạt `+0.66pp` P90 recall và FPR `5.61%-10.33%` -> `NO GAIN / FPR FAIL`), *(c)* Quyết định kỹ thuật: **tự phát hiện & vá lỗi *decision-time availability* ở multi-step policy**, chứng minh giới hạn mẫu trên cửa sổ ngắn `0-503` (còn 7 origins ở `+24h`), kiên quyết không mở lại holdout cũ và **không promote** mô hình chưa qua gate.
     * Liên kết thẳng tới `reports/core_quality/final_report.md`, `reports/core_quality/risk_policy_correction/README.md` và `docs/CORE_QUALITY_LOG.md`.
  4. **Limitations & Reproducibility:** 5 gạch đầu dòng trung thực (chuỗi ngắn, không test BS mới, ngưỡng thống kê không phải nhãn congestion thật, offline replay, không có SLA production) + link tới `docs/model_card.md`.
* **Gate T2:** Mọi con số khớp chính xác với file CSV/JSON trong `reports/`; mọi ảnh screenshot hiển thị đúng; không còn chữ `BLOCKED` đặt sai ngữ cảnh gây hiểu nhầm sản phẩm `v1.0.0` không chạy được.

---

### 5G-T3 — Khóa bộ tài liệu bảo vệ phỏng vấn & Model Card (`1.5h`)

* **File thao tác:** `docs/model_card.md`, `docs/portfolio_summary.md`, `docs/interview_questions.md`
* **Việc cần làm:**
  1. **`docs/model_card.md`:** Đồng bộ rõ mô hình đang deploy là `v1.0.0` (`causal40` LightGBM), giải thích bản chất toán học khiến hàm mất mát L1 (`regression_l1`) tối ưu trung vị nên bị làm mượt đỉnh tải (dẫn đến P90 recall thấp `10%-16%`), và nêu rõ lý do risk classifier ở nhánh v8.0 chưa được promote.
  2. **`docs/portfolio_summary.md`:** Chốt đúng đoạn tóm tắt 150-220 từ tiếng Anh + **3-4 CV bullets** chuẩn chỉ dùng số liệu đã đo:
     * Bullet 1: Thiết kế pipeline dự báo chuỗi thời gian panel 5G (`2,880` beams, 4 KPI, lookback 168h, horizons `+1h/+6h/+24h`) chống rò rỉ dữ liệu (future-perturbation canary, chronological split, cluster bootstrap CI); Global LightGBM giảm **23.5%-23.7% MAE** so với baseline trên holdout độc lập.
     * Bullet 2: Xây dựng vòng so sánh mô hình có kiểm soát (LightGBM vs GRU-A/GRU-B trên cloud GPU với `global_per_kpi` preprocessing) và thực hiện nghiên cứu mở rộng có kỷ luật (hierarchical/activity features, dedicated risk classifier) đi kèm nguyên tắc dừng không promote khi chưa qua gate.
     * Bullet 3: Tự phát hiện và vá fail-closed lỗi *decision-time availability* ở bài toán chọn ngưỡng đa bước ($\max(\text{policy target}) \le \min(\text{assessment origin})$), bảo vệ tính hợp lệ khoa học bằng cách khóa vĩnh viễn holdout lịch sử.
     * Bullet 4: Đóng gói hệ thống inference độc lập notebook với FastAPI (5 endpoints), Streamlit dashboard và Docker Compose CPU-only; xác minh **72 điểm CPU/API parity**, **102 bài test CI** không fitting, clean-clone QA và đo latency/footprint thực tế.
  3. **`docs/interview_questions.md`:** Đảm bảo có đủ 10 câu hỏi trọng tâm, đặc biệt bổ sung và hoàn thiện 2 câu hỏi kỹ thuật sâu sau:
     * *Câu 9:* "Tại sao WAPE của mô hình khoảng 41-45% và việc thêm hierarchical/activity features chỉ cải thiện chưa tới 0.2% MAE?" -> Giải thích sàn nhiễu của dữ liệu DLPRB cấp beam theo giờ trên chuỗi 3 tuần với chỉ 4 KPI, kết hợp độ thưa/zero-to-active transition.
     * *Câu 10:* "Lỗi *decision-time availability* trong bài toán chọn risk policy đa bước là gì, và tại sao bạn không mở lại tập holdout `672-839` để tăng cỡ mẫu khi `+24h` chỉ còn 7 origins?" -> Giải thích cơ chế rò rỉ nhãn tương lai khi $t + h$ vượt qua mốc ra quyết định và nguyên tắc giữ tính bất biến của holdout.
* **Gate T3:** Rà soát không còn bất kỳ claim cấm nào ở Mục 3.

---

### 5G-T4 — Merge nhánh có kiểm soát & Kiểm định cuối (`1.0h`)

* **Việc cần làm:**
  1. Kiểm tra diff giữa nhánh `core-quality-v8-review` và `main` để chắc chắn không vô tình ghi đè frozen artifacts, config `v1.0.0` hay file dữ liệu lớn.
  2. Merge `core-quality-v8-review` vào `main` bằng merge commit chuẩn (tuyệt đối không `rebase` lịch sử đã push, không `force-push`).
  3. Chạy kiểm thử toàn repo (không fitting), lint và kiểm tra tag lịch sử:
     ```bash
     ruff check .
     pytest -q -m "not fitting"
     git tag -l --format="%(refname:short) %(objectname:short)"
     ```
  4. Push `main` và xác nhận GitHub Actions CI trên `main` chuyển xanh hoàn toàn.
* **Gate T4:** `ruff check` PASS, `pytest` PASS (khớp ~102 tests không fitting), CI trên `main` PASS, tag `pre-holdout` và `v1.0.0` giữ nguyên commit hash ban đầu.

---

### 5G-T5 — Chốt Release tài liệu & Đóng dự án (`1.0h`)

* **Việc cần làm:**
  1. Cập nhật dòng trạng thái đầu `plan5G.md` thành `CLOSED — DELIVERED (v1.0.0 Product + v8.0 Research Post-Mortem)`.
  2. Tạo tag `v1.0.1-docs` trên `main` và cập nhật ghi chú Release (hoặc giữ `v1.0.0` là Latest Product Release và ghi chú rõ `v1.0.1-docs` chỉ cập nhật tài liệu/báo cáo nghiên cứu, **không đổi model artifact**).
  3. Kiểm tra giao diện trang GitHub thực tế (README hiển thị ảnh, bảng, link không 404) trên trình duyệt ẩn danh.
* **Gate T5 (Đóng dự án):** Repo hoàn thiện 100% để pin trên GitHub và gắn link vào CV.

---

## 3. Quy tắc dừng tuyệt đối & Danh sách Claims cấm

### Quy tắc dừng (Hard Stop Rules)
1. **0 giờ training mới** trên Colab, Kaggle hay máy cá nhân.
2. **Không mở lại** tập holdout `672-839` và không chỉnh sửa/ghi đè bất kỳ file nào thuộc tag `pre-holdout` hoặc `v1.0.0`.
3. **Không săn thêm** dataset ngoài và **không tạo** bản v9.0. Hết 6 giờ là khóa dự án hoàn toàn.

### Claims tuyệt đối không được đưa vào README / CV
* Không ghi "5G congestion detection" hoặc "fault/incident prediction" (vì không có ground-truth labels).
* Không ghi "real-time network monitoring" (chỉ là offline historical replay).
* Không ghi "DLPRB utilization (%)" (khi đơn vị chưa được xác minh từ nhà cung cấp dữ liệu).
* Không ghi "calibrated uncertainty", "SOTA" hoặc "production-ready telecom system".
* Không gán kết quả của nhánh nghiên cứu v8.0 thành chỉ số của bản deploy `v1.0.0`.

---

## 4. Checklist đóng dự án cuối cùng

- [ ] `5G-T1`: Đã tách nhật ký kiểm toán sang `docs/CORE_QUALITY_LOG.md`, `plan5G.md` rút gọn sạch.
- [ ] `5G-T2`: `README.md` hoàn chỉnh theo cấu trúc 2 tầng (Product `v1.0.0` + Research Post-Mortem `v8.0`).
- [ ] `5G-T3`: `docs/model_card.md`, `docs/portfolio_summary.md` và `docs/interview_questions.md` đã đồng bộ số liệu thật.
- [ ] `5G-T4`: Đã merge sạch vào `main`, `ruff check`, `pytest` và GitHub Actions CI đều PASS; tags lịch sử nguyên vẹn.
- [ ] `5G-T5`: Đã gắn tag `v1.0.1-docs`, kiểm tra hiển thị thực tế trên GitHub và đóng dự án.