# Kế hoạch demo dự đoán giá Airbnb

## Phạm vi MVP

Một trang GitHub Pages công khai, không yêu cầu đăng nhập. Người xem chọn M1–M5, nhập thông tin cho một chỗ ở hoặc bấm **Dùng dữ liệu mẫu**, rồi bấm **Chạy dự đoán**. Kết quả hiển thị tên model và tổng giá ước tính theo EUR cho 2 người, 2 đêm (`realSum`).

Lịch sử dự đoán, tải CSV, huấn luyện trên web và dashboard đánh giá nằm ngoài MVP. Hai baseline mean và median phục vụ phần đánh giá trong notebook.

## Input theo model

Nhóm trường cơ bản gồm loại phòng, sức chứa, số phòng ngủ, ngày thường/cuối tuần, cờ Superhost, `multi`, `biz` và khoảng cách tới trung tâm và ga metro (km).

| Nút chọn | Trường đầu vào |
| --- | --- |
| M1 · Cơ bản | Nhóm trường cơ bản |
| M2 · Tiếp cận chuẩn hóa | M1 + `attr_index_norm`, `rest_index_norm` |
| M3 · Điểm đánh giá | M2 + điểm sạch sẽ và hài lòng (0–100) |
| M4 · Tiếp cận gốc | M1 + `attr_index`, `rest_index` + hai điểm đánh giá |
| M5 · Log-price | Cùng trường với M3. Dùng `expm1` để đổi dự đoán về EUR. |

Form hiển thị các trường phù hợp với model đang chọn và báo lỗi ngay tại trường thiếu hoặc sai định dạng. Thành phố dùng làm nhóm đánh giá trong [notebook](notebooks/analysis.ipynb). Mẫu điền sẵn cần có đủ chỉ số tiếp cận theo đúng định nghĩa và thang đo của nguồn dữ liệu.

## Triển khai và nghiệm thu

1. Hoàn thành đánh giá Leave-One-City-Out. Fit bộ model demo trên toàn bộ dữ liệu và xuất hệ số, intercept, quy tắc tiền xử lý và mẫu đầu vào ra JSON.
2. Dùng HTML, CSS và JavaScript để đọc JSON, dựng form và tính dự đoán trên trình duyệt.
3. Đối chiếu kết quả JavaScript với Python cho cả năm model bằng cùng bộ input và dung sai số học. Kiểm tra luồng dùng mẫu, nhập tay và báo lỗi.
4. Publish lên GitHub Pages và thêm link demo vào README. Người xem mở link trực tiếp, chọn được M1–M5 và nhận kết quả đúng đơn vị.
