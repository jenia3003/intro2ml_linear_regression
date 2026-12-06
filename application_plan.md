# Kế hoạch demo dự đoán giá Airbnb

## Phạm vi MVP

Demo chạy trên GitHub Pages. Người xem chọn một mẫu theo ID từ tập demo hoặc chọn trong danh sách lọc theo thành phố và ngày thường/cuối tuần. Khi chọn mẫu, trang hiển thị thông tin chỗ ở, giá dự đoán, giá thực tế và chênh lệch. Mỗi giá là tổng tiền bằng EUR cho 2 người, 2 đêm (`realSum`).

Mỗi ID có 11 kết quả hiển thị gồm 1 giá thực tế, 5 dự đoán từ mô hình chính và 5 dự đoán từ baseline. Người xem có thể chọn tất cả hoặc bật/tắt từng mục. M7 Huber là mô hình mặc định ở phần đánh giá toàn tập theo [notebook đánh giá](notebooks/evaluate.ipynb).

## Mô hình và baseline

| Nhóm | Lựa chọn trong demo |
| --- | --- |
| 5 mô hình chính | **M3** · OLS trên giá EUR với chỉ số tiếp cận chuẩn hóa và điểm đánh giá. **M4** · OLS trên giá EUR với chỉ số tiếp cận gốc. **M5** · OLS trên giá log với đặc trưng của M3. **M6** · Ridge trên giá log với spline bậc hai. **M7** · Huber trên giá log với các biến tương tác. |
| 5 baseline | **M1** · Hồi quy tuyến tính với nhóm đặc trưng cơ bản. **M2** · M1 bổ sung hai chỉ số tiếp cận chuẩn hóa. **Training mean** · Trung bình giá của tập huấn luyện. **Training median** · Trung vị giá của tập huấn luyện. **City/day median** · Trung vị giá huấn luyện theo thành phố và loại ngày. |

Danh sách theo [notebook mô hình](notebooks/modeling.ipynb), [notebook baseline](notebooks/baselines.ipynb) và [mã đánh giá](src/random_split_protocol.py).

## Nguồn dữ liệu và dự đoán

1. Dùng [`lab1_demo_ids.csv`](data/processed/lab1_demo_ids.csv) làm danh sách ID đầu vào. File chỉ có cột `id`. Ghép từng ID với [CSV đã xử lý](data/processed/airbnb_prices_european_cities_processed.csv) để lấy đặc trưng và giá thực tế. Dùng khóa `id` để ghép và kiểm tra đủ 490 kết quả, mỗi ID đúng một dòng. Nếu thiếu CSV đã xử lý, tạo lại theo [notebook chuẩn bị dữ liệu](notebooks/analysis.ipynb).
2. Dùng [`random_m7_train_90.csv`](data/processed/random_m7_train_90.csv) làm tập huấn luyện chung. Gọi [`fit_predictors`](src/random_split_protocol.py) cho M3–M7 và `baseline_predictions` cho năm baseline. Truyền các đặc trưng của 490 mẫu vào bộ dự đoán. Dùng `realSum` của tập demo làm giá đối chiếu sau khi dự đoán. Kiểm tra tập demo tách biệt với các tập huấn luyện, kiểm thử và ngoại lệ.
3. Thêm một script Python xuất `docs/assets/demo_predictions.json` với ID, thành phố, loại ngày, thông tin chỗ ở cần hiển thị, giá thực tế và giá dự đoán theo từng model đã xuất. Giữ độ chính xác gốc trong JSON, làm tròn khi hiển thị. Trang đọc JSON bằng đường dẫn tương đối để chạy được cả trên GitHub Pages và máy cục bộ.

## Giao diện và biểu đồ

- **Mẫu đang chọn.** Hiển thị thông tin chỗ ở và 11 ô chọn, kèm nút chọn tất cả và bỏ chọn tất cả. Bộ chọn điều khiển đồng thời biểu đồ và bảng, giữ lựa chọn khi đổi ID.
- **Biểu đồ thanh ngang theo mẫu.** Mỗi thanh biểu diễn một mức giá trên cùng trục EUR. Đường dọc đánh dấu giá thực tế khi mục này được chọn. Màu thanh thể hiện dự đoán cao hay thấp hơn thực tế.
- **Bảng theo mẫu.** Mỗi dòng hiển thị tên kết quả, giá, chênh lệch có dấu `dự đoán − thực tế` theo EUR và sai số phần trăm trên giá thực tế. Sai số tiếp tục dùng giá thực tế khi người xem ẩn mục này.
- **Kết quả trên tập demo.** Mở phần đánh giá toàn tập để xem hai biểu đồ phân tán và chỉ số cho một mô hình hoặc baseline.
- **Biểu đồ phân tán giá thực tế và dự đoán.** Trục X là giá thực tế, trục Y là giá dự đoán. Dùng cùng thang EUR trên hai trục và thêm đường tham chiếu `y = x`. Mỗi điểm đại diện cho một ID. Điểm nằm trên đường là dự đoán cao, điểm nằm dưới là dự đoán thấp. Làm nổi bật mẫu đang chọn và cho phép chọn mẫu từ biểu đồ hoặc danh sách.
- **Biểu đồ sai số theo giá thực tế.** Trục X là giá thực tế, trục Y là `dự đoán − thực tế` theo EUR. Đường tham chiếu tại 0 giúp quan sát mô hình có xu hướng dự đoán cao hoặc thấp ở từng khoảng giá.
- **Chỉ số tổng hợp.** Hiển thị số mẫu, Pearson `r` và MAE theo EUR cho tập đang lọc. Pearson mô tả mức độ liên hệ tuyến tính giữa hai mức giá, còn MAE cho biết độ lệch tuyệt đối trung bình. Hiển thị dấu gạch khi `r` không xác định, chẳng hạn khi bộ lọc chỉ còn một mẫu hoặc một dãy giá có phương sai bằng 0.

## Phương án cập nhật mã

| Hạng mục | Thay đổi đề xuất |
| --- | --- |
| Pipeline Python | Ghép ID, kiểm tra tính toàn vẹn và xuất giá thực tế cùng 10 dự đoán theo từng mẫu, dùng chung tập huấn luyện cố định. |
| [`docs/index.html`](docs/index.html) | Bộ lọc, bộ chọn mẫu, nhóm ô chọn kết quả, biểu đồ thanh, bảng và phần đánh giá toàn tập. |
| [`docs/app.js`](docs/app.js) và [`docs/comparison.js`](docs/comparison.js) | Đồng bộ bộ lọc, mẫu, lựa chọn hiển thị, biểu đồ, bảng và chỉ số. |
| [`docs/styles.css`](docs/styles.css) | Bố trí kết quả và biểu đồ cho màn hình rộng lẫn thiết bị di động. Thể hiện dấu sai số bằng nhãn bên cạnh màu sắc. |

Tính trước trong Python là phương án ưu tiên cho 490 mẫu cố định. Cách này dùng trực tiếp pipeline M7 hiện có, gồm biến đổi log và các tương tác theo thành phố, rồi phục vụ kết quả tĩnh. Nếu cần dự đoán tức thời từ form nhập tay, phương án thứ hai là xuất đầy đủ tiền xử lý và hệ số để tính trong trình duyệt, sau đó đối chiếu với Python trên toàn bộ tập demo.

## Chạy demo trên máy

Từ thư mục gốc, chạy `python -m http.server 8000 --directory docs` và mở [http://localhost:8000/](http://localhost:8000/). Trang dùng kết quả đã xuất trong `docs/assets/demo_predictions.json`.

Để xuất lại kết quả, kích hoạt môi trường Python có [các thư viện của dự án](requirements-random-split.txt) rồi chạy `python -m src.export_demo` từ thư mục gốc.

## Nghiệm thu

1. Ghép đủ 490 ID duy nhất, thuộc 10 thành phố và 20 nhóm thành phố/loại ngày. Xác nhận giá thực tế dương, mỗi lựa chọn có đủ 490 dự đoán hữu hạn và không có ID trùng với các tập huấn luyện, kiểm thử hoặc ngoại lệ.
2. Đối chiếu giá hiển thị, sai số và MAE với Python. Thử trường hợp dự đoán cao hơn, thấp hơn và bằng thực tế.
3. Kiểm tra đủ 11 dòng và thanh ở trạng thái mặc định. Thử tắt riêng giá thực tế, chọn một vài kết quả, bỏ chọn tất cả, bật lại và đổi ID trong khi giữ các lựa chọn. Kiểm tra bộ lọc và chỉ số ở phần đánh giá toàn tập.
4. Chạy `python -m http.server 8000 --directory docs` tại thư mục gốc. Kiểm tra giao diện và đường dẫn tài nguyên trên máy trước khi cập nhật GitHub Pages.
