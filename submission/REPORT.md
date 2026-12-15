# Báo cáo & Phiếu phát hành v2 · Lab Day 28 (Buổi 13)

- **MSHV:** 03936
- **Họ và tên:** Nguyễn Hải Quang
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Bộ nhận thức `det-v2` có độ trễ trung bình ~27 ms (nhỏ hơn ngân sách 33,3 ms ở 30 Hz). Khi phát lại theo thời gian thực trên cảnh đông người, tỷ lệ rớt khung có bằng 0 % không? | Không. Độ trễ trung bình 27 ms không đảm bảo không rớt khung vì độ trễ đỉnh có thể vượt 33,3 ms. |
| 2 | Planner `EgoMLP` chỉ đọc lịch sử tốc độ 1,5 s qua của chính robot (không nhìn vật cản) sẽ xếp hạng cao hay thấp trên sai số L2 vòng hở? Và chuyện gì xảy ra khi cho tự cầm lái vòng kín? | Vòng hở tương đối tốt, vòng kín kém. Thiếu thông tin vật cản khiến sai số tích lũy và tăng nguy cơ va chạm. |
| 3 | Nếu giữ nguyên chuyển động đã ghi của xe bám đuôi trong log (phát lại không phản ứng), planner an toàn phanh sớm trước người đi bộ sẽ gặp hiện tượng gì? | Đánh giá thiếu thực tế. Xe bám đuôi không phản ứng với phanh sớm, có thể dẫn đến khoảng cách không an toàn. |
| 4 | Chạy thử 30 lượt đêm mưa không xảy ra va chạm nào (`0/30`): có đủ bằng chứng kết luận xác suất va chạm dưới 1 % ở mức tin cậy 95 % không? |Không. Với 0/30 va chạm, cận trên 95% của xác suất va chạm vẫn khoảng 9,5%, lớn hơn 1%. |
| 5 | Khi huấn luyện bù dữ liệu vòng kín bằng thuật toán DAgger (`PercMLP_plus`), sai số L2 vòng hở so với nhật ký người lái sẽ giảm (tốt hơn) hay tăng (kém hơn) so với `PercMLP`? |Có thể tăng nhẹ. DAgger bổ sung dữ liệu ngoài phân phối nhật ký người lái, nên sai số L2 vòng hở có thể tăng nhưng khả năng chạy vòng kín thường được cải thiện. |

## 2. Phát lại nhật ký và kiểm toán lát cắt (CP1 · Chặng 1 của Phiếu phát hành)

- Manifest lỗi thiếu `calib_id`. Khi thiếu mã hiệu chuẩn, không thể xác nhận lượt chạy lại dùng đúng cấu hình hiệu chuẩn của lượt gốc. Manifest đầy đủ qua kiểm tra. Với dung sai `1e-4`, lần chạy lại trên GPU có sai khác tuyệt đối lớn nhất `4e-5` và đạt, còn lượt bị đảo thứ tự thông điệp có sai khác lớn nhất `0,22` và trượt.
- Độ trễ trung bình của `det-v2` là **26,86 ms**. Tỷ lệ khung vượt ngân sách **33,3 ms** là **14,67%**, cao hơn ngưỡng R2 là 2%. `det-v1` có độ trễ trung bình 18,54 ms và tỷ lệ rớt khung 0%.
- Recall của `day_occluded` giảm **5,50 điểm phần trăm**, vượt ngưỡng suy giảm 2 điểm phần trăm của R3. Recall của `night_rain` tăng **46,00 điểm phần trăm** và mức thay đổi trung bình trên bốn lát cắt là **+11,60 điểm phần trăm**. Kết quả trung bình che khuất suy giảm ở cảnh ban ngày bị che khuất.

Nguồn số liệu: [cp1_replay.json](../results/cp1_replay.json)

## 3. Vòng hở so với Vòng kín (CP2 · Chặng 2)

| Planner | ADE vòng hở (m) | Hạng vòng hở | Điểm vòng kín | Hạng vòng kín | Tỷ lệ va chạm vòng kín |
|---|---:|---:|---:|---:|---:|
| `EgoMLP` | 0,031402 | 1 | 0,000000 | Đồng hạng 4 | 100% |
| `ConstVel` | 0,255154 | 2 | 0,000000 | Đồng hạng 4 | 100% |
| `SafeRule` | 0,418369 | 3 | 0,891000 | 2 | 0% |
| `PercMLP_plus` | 0,594433 | 4 | 0,962667 | 1 | 0% |
| `PercMLP` | 0,835444 | 5 | 0,133333 | 3 | 83,33% |

Hệ số Spearman trên thứ hạng là **−0,666886**. `EgoMLP` khai thác lịch sử vận tốc của robot để dự đoán quỹ đạo gần với log trong các cửa sổ vòng hở. Khi tự điều khiển, policy này thiếu thông tin về khoảng hở và vận tốc vật cản nên không thể chọn mức phanh theo tình huống cắt ngang. `PercMLP` có dùng thông tin vật cản, nhưng khi tự chạy, nó gặp các trạng thái khoảng hở nhỏ và cần phanh mạnh hơn những gì thường có trong log huấn luyện. Đây là lệch phân phối trạng thái giữa dữ liệu học bắt chước và quá trình điều khiển vòng kín.

Nguồn số liệu: [cp2_open_vs_closed.json](../results/cp2_open_vs_closed.json) · [Biểu đồ CP2](../results/fig_cp2_open_vs_closed.png)

## 4. Kịch bản và Tác nhân phản ứng (CP3 · Chặng 4–5)

- Trên cùng 60 kịch bản của `SafeRule`, chế độ `replay` cho **60 va chạm đuôi**, còn `reactive` cho **0**. Việc chuyển sang tác nhân phản ứng loại bỏ **60 va chạm đuôi giả** trong mô phỏng.
- 90 đoạn log tự nhiên bao phủ **9/20 ô (45%)**, còn 11 ô trống.
- Trên lưới 30 biến thể cắt ngang, `PercMLP` va chạm **30/30 ô (100%)**, còn `PercMLP_plus` va chạm **0/30 ô (0%)**. `PercMLP_plus` đạt ở khoảng hở nhỏ nhất đã thử là 1,4 m tại cả năm mức trễ của lưới. `PercMLP` thiếu một khoảng hở đạt trong phạm vi thử.

Nguồn số liệu: [cp3_scenarios.json](../results/cp3_scenarios.json) · [Biểu đồ CP3](../results/fig_cp3_cutin_grid.png)

## 5. Thống kê Wilson, Oracle Substitution và Cổng phát hành (CP4–CP5 · Chặng 3, 6 và 7)

| Phiên bản | Thành công trên 60 kịch bản | Khoảng Wilson 95% |
|---|---:|---:|
| `v1` | 51/60 (85,00%) | 73,89%–91,90% |
| `v2_monolith` | 2/60 (3,33%) | 0,92%–11,36% |
| `v2_staged_patch` | 59/60 (98,33%) | 91,14%–99,71% |

- Khoảng **Scene-Cluster Bootstrap 95%** của `v2_staged_patch` là **95,00%–100,00%**. Phép lấy mẫu lại dùng cả cụm cảnh để giữ sự phụ thuộc giữa những lượt thuộc cùng một cảnh. So với `v1`, có **10 cặp bất đồng**: 9 cặp chỉ bản vá thành công và 1 cặp chỉ `v1` thành công.
- Với 0 va chạm trong 30 lượt, cận trên nhị thức một phía ở mức tin cậy 95% là **9,50%** (`1 − 0,05^(1/30)`). Dữ liệu 0/30 chưa đủ để kết luận xác suất va chạm dưới 1%.
- **Oracle Substitution:** `planner` là nút thắt lớn nhất của `v2_monolith`. Khi chỉ thay `PercMLP` bằng `SafeRule`, tỷ lệ thành công tăng từ **3,33% lên 95,00%**, tương đương **+91,67 điểm phần trăm**. Đặt trễ nhận diện về 0 tăng **13,33 điểm phần trăm**. Loại bỏ riêng lỗi bỏ sót vật cản cho mức tăng **0,00 điểm phần trăm** trong phép thử này. Việc `PercMLP` vẫn phanh yếu giải thích vì sao chỉ sửa khả năng phát hiện chưa cải thiện được gói monolith trên bộ này.
- Lá chắn TTC bọc `PercMLP` chọn `shield_ttc_s = 1,1 s` và `shield_brake = 1,6 m/s²`. Trên 36 kịch bản kiểm tra tách riêng, ghi nhận **0/36 va chạm** và điểm vòng kín trung bình **0,988889**.

### Quyết định qua cổng phát hành

| Ứng viên | Quyết định | Quy tắc trượt | Căn cứ |
|---|---|---|---|
| `v2_monolith` | **ROLLBACK** | R2 độ trễ thời gian thực, R3 suy giảm lát cắt, R4 Wilson vòng kín, R5 an toàn trên lưới, R6 chịu trễ | Va chạm 100% trên lưới, vượt ngưỡng rollback 40%. |
| `v2_dagger_only` | **HOLD** | R2 độ trễ thời gian thực, R3 suy giảm lát cắt | Planner cải thiện và đạt R4–R6, nhưng bộ nhận thức vẫn rớt 14,67% khung và giảm Recall 5,50 điểm phần trăm ở lát cắt tệ nhất. |
| `v2_staged_patch` | **PROMOTE** | Đạt 6/6 quy tắc | Rớt 0,50% khung, lát cắt tệ nhất giảm 0,50 điểm phần trăm, cận dưới Wilson 91,14%, không va chạm trên lưới và thành công 98,33% khi cộng 200 ms. |

Phiếu phát hành chọn **`v2_staged_patch`** với hành động **`PROMOTE`** theo cổng mô phỏng.

### Đường cong thử độ trễ

| Cấu hình | +0 ms | +100 ms | +200 ms |
|---|---:|---:|---:|
| `v1` | 85,00% | 85,00% | 85,00% |
| `PercMLP_plus` với `det-v2` chưa vá | 95,00% | 95,00% | 95,00% |
| `PercMLP_plus` với bộ nhận thức đã vá | 98,33% | 98,33% | 98,33% |

Cả ba đường đều phẳng trong dải đo. Chênh lệch giữa hai cấu hình dùng `PercMLP_plus` xuất hiện ngay ở +0 ms và giữ nguyên đến +200 ms. Điều này phù hợp với việc hai cấu hình dùng các độ trễ nhận diện và tỷ lệ bỏ sót khác nhau, còn phần trễ truyền lệnh cộng thêm chưa làm giảm tỷ lệ thành công trong dải thử này. Hàng `det-v2` chưa vá dùng `PercMLP_plus`, nên 95% ở +200 ms thuộc ứng viên `v2_dagger_only`. `v2_monolith` dùng `PercMLP` và có tỷ lệ thành công 0% ở phép thử R6 riêng. R6 chỉ xác nhận kết quả tại mức trễ và bộ kịch bản đã thử.

### Bốn lỗi cài sẵn và tác động

| Lỗi | Vị trí | Sửa và tác động |
|---|---|---|
| B1 | `starter/replay.py` · `realtime_drop_rate` | Đếm khung vượt ngân sách rồi chia cho tổng số khung. So ngưỡng với trung bình sẽ che mất những đỉnh trễ và có thể khiến R2 đạt sai. |
| B2 | `starter/open_vs_closed.py` · `closed_loop_score` | Cho mọi lượt va chạm điểm 0. Chỉ trừ 0,25 vẫn có thể để một lượt va chạm giữ điểm dương, làm sai thứ hạng vòng kín. |
| B3 | `starter/diagnosis.py` · `rule_of_three_upper_bound` | Tính cận trên nhị thức khi quan sát 0 lỗi. Trả về 0 sẽ đánh giá quá mức độ chắc chắn của mẫu nhỏ. |
| B4 | `starter/release_gate.py` · `stress_degradation_drop` | Tính tỷ lệ thành công tại 0 ms trừ tỷ lệ tại 200 ms. Đảo thứ tự sẽ biến mức suy giảm thành số âm. |

Nguồn số liệu: [cp4_diagnosis.json](../results/cp4_diagnosis.json) · [cp5_release_gate.json](../results/cp5_release_gate.json) · [release_sheet.json](../results/release_sheet.json) · [Biểu đồ Oracle và độ trễ](../results/fig_cp4_oracle_latency.png) · [Ma trận cổng phát hành](../results/fig_cp5_release_gate.png)

## 6. Đối chiếu dự đoán, giải thích và lộ trình khắc phục

| # | Đối chiếu với kết quả trên MSHV 03936 |
|---|---|
| 1 | **Đúng.** Trung bình 26,86 ms vẫn đi kèm 14,67% khung vượt 33,3 ms. |
| 2 | **Đúng.** `EgoMLP` đứng đầu vòng hở với ADE 0,031402 m, nhưng có điểm vòng kín 0 và va chạm 100%. |
| 3 | **Đúng.** Xe phía sau phát lại cứng gây 60 va chạm đuôi trên 60 lượt `SafeRule`; kết quả về 0 khi xe phía sau phản ứng theo khoảng cách. |
| 4 | **Đúng.** Cận trên 95% cho 0/30 là 9,50%, cao hơn 1%. |
| 5 | **Lệch ở chiều thay đổi ADE.** Tôi dự đoán ADE có thể tăng, nhưng trên bộ này nó giảm từ 0,835444 m xuống 0,594433 m, tức giảm khoảng 0,241 m. Điểm vòng kín tăng từ 0,133333 lên 0,962667, phù hợp với phần dự đoán về khả năng điều khiển vòng kín. |

Trong phát lại cứng, xe phía sau giữ chuyển động từ log dù robot phía trước đã đổi quỹ đạo và phanh sớm. Va chạm phát sinh từ tương tác bị mô hình hóa sai có thể khiến `SafeRule` bị loại. Với tác nhân phản ứng, xe phía sau giảm tốc theo khoảng hở và tránh được các va chạm đó. Ở lưới cắt ngang, `PercMLP` có giới hạn độ lớn gia tốc phanh khoảng 0,68 m/s². Khi vật cản xuất hiện gần, robot hết khoảng hở trước khi giảm đủ tốc độ, phù hợp với kết quả 30/30 ô va chạm.

90 đoạn log chỉ phủ 9 ô vì nhiều đoạn rơi vào cùng một tổ hợp khoảng hở và tốc độ. Cần bổ sung mẫu ở các ô còn trống để tăng độ bao phủ. Trong so sánh ghép cặp, 50 kịch bản cả hai bản cùng thành công. Chênh lệch giữa hai bản nằm ở 10 cặp bất đồng, với lợi ròng `(9 − 1)/60` = **13,33 điểm phần trăm** nghiêng về bản vá.

Trước lần phát hành tiếp theo, tôi đề xuất bổ sung log `day_occluded` ở góc tường với nhiều khoảng hở và tốc độ cắt ngang, đồng thời giữ `night_rain` trong bộ hồi quy để theo dõi lợi ích đã đạt. Ưu tiên planner đã bổ sung ca cắt ngang và tối ưu các khung nhận diện vượt 33,3 ms. Chạy `v2_staged_patch` song song ở chế độ bóng để ghi lại dự đoán, lệnh đề xuất, thời điểm nhận diện và độ trễ từng khung, trong khi `v1` tiếp tục điều khiển. Dùng log thu được để đánh giá lại với tác nhân phản ứng trước khi thử bản vá trên robot. Nếu độ trễ truyền lệnh đo được thường xuyên vượt dải đã kiểm tra hoặc có các đỉnh dài khi khoảng hở nhỏ, mở rộng thử nghiệm trễ kết hợp với cảnh cắt ngang sát và rớt khung.

### Kết quả chấm thử công khai

`evaluate.py` cho **67,62/70**. Các mục ngoài thử thách mở đạt **55/55**. `safe_policy_action` đạt **12,62/15** ở bản xem trước, với điểm vòng kín khoảng 0,89 trên P1 và 0,90 trên P2, đều ghi nhận 0% va chạm. Kết quả này đến từ hai bộ công khai. Điểm thử thách chính thức phụ thuộc gói Release Pack `E1–E5`.
