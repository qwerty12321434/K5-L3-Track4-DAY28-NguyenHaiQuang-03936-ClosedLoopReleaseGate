# Phản tư và khai báo sử dụng AI · Lab Day 28 (Buổi 13)

## 1. Khai báo sử dụng công cụ AI

- **Công cụ đã dùng:** Codex (ChatGPT).
- **Mục đích sử dụng:** Đọc cấu trúc repo và hướng dẫn chạy các checkpoint trên WSL. Sau khi tôi chạy mô phỏng và chấm thử,  dùng Codex để tổng hợp các JSON theo MSHV 03936, đối chiếu số liệu với năm dự đoán ban đầu.

## 2. Kiểm chứng độc lập

Tôi chạy `python run.py all` và xem `results/run_status.json` để xác nhận CP1–CP5 đều ở trạng thái `ok` trên dữ liệu MSHV 03936. Tôi chạy thêm `python evaluate.py` để kiểm tra mã trên bộ công khai. Trong ca B1, có một trong bốn khung vượt ngân sách 33,3 ms, nên tỷ lệ mong đợi là `1/4 = 0,25`. Evaluator in `drop_rate=0.250` và chấm B1 đạt 2/2. Ca thử giúp phát hiện trực tiếp cách tính sai dùng độ trễ trung bình, vì phép tính đó chỉ có thể trả về 0 hoặc 1.

Kết quả công khai là 67,62/70, trong đó thử thách mở đạt 12,62/15. Tôi ghi riêng kết quả này với quyết định `PROMOTE` trên dữ liệu MSHV 03936 vì hai kết quả đến từ các phép đánh giá khác nhau.
