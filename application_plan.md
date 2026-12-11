# Kế hoạch demo dự đoán giá Airbnb

## Phạm vi MVP

Demo chạy trên GitHub Pages. Người xem chọn một mẫu theo ID từ tập demo hoặc chọn trong danh sách lọc theo thành phố và ngày thường/cuối tuần. Khi chọn mẫu, trang hiển thị thông tin chỗ ở, giá dự đoán, giá thực tế và chênh lệch. Mỗi giá là tổng tiền bằng EUR cho 2 người, 2 đêm (`realSum`).

Mỗi ID có 17 kết quả hiển thị gồm 1 giá thực tế và 16 dự đoán. Người xem có thể chọn tất cả hoặc bật/tắt từng mục. M9 là mô hình mặc định ở phần đánh giá toàn tập theo [notebook đánh giá](notebooks/evaluate.ipynb).

## Mô hình và baseline

| Nhóm | Lựa chọn trong demo |
| --- | --- |
| 7 mô hình chính | **M3** · OLS trên giá EUR với chỉ số tiếp cận chuẩn hóa và điểm đánh giá. **M4** · OLS trên giá EUR với chỉ số tiếp cận gốc. **M5** · OLS trên giá log với đặc trưng của M3. **M6** · Ridge trên giá log với spline bậc hai. **M7** · Huber trên giá log với các biến tương tác. **M8** · OLS trên giá log với tọa độ và đặc trưng tương tác. **M9** · OLS riêng theo thành phố với 16 hàm cơ sở Gaussian theo vị trí. |
| 4 biến thể M5 | **M5 expanded**, **M5 previous calibration**, **M5 MAE calibration** và **M5 Huber**. |
| 5 baseline | **M1** · Hồi quy tuyến tính với nhóm đặc trưng cơ bản. **M2** · M1 bổ sung hai chỉ số tiếp cận chuẩn hóa. **Training mean** · Trung bình giá của tập huấn luyện. **Training median** · Trung vị giá của tập huấn luyện. **City/day median** · Trung vị giá huấn luyện theo thành phố và loại ngày. |

Danh sách theo [notebook mô hình](notebooks/modeling.ipynb), [notebook baseline](notebooks/baselines.ipynb) và [mã chia tập theo vị trí](src/location_split_protocol.py).

## Nguồn dữ liệu và dự đoán

1. Dùng [`lab1_demo_ids.csv`](data/processed/lab1_demo_ids.csv) làm danh sách ID đầu vào. File chỉ có cột `id`. Ghép từng ID với [CSV đã xử lý](data/processed/airbnb_prices_european_cities_processed.csv) để lấy đặc trưng và giá thực tế. Dùng khóa `id` để ghép và kiểm tra đủ 490 kết quả, mỗi ID đúng một dòng. Nếu thiếu CSV đã xử lý, tạo lại theo [notebook chuẩn bị dữ liệu](notebooks/analysis.ipynb).
2. Dùng [quy trình 80/20 theo vị trí](src/location_split_protocol.py). Dành riêng 490 ID và các căn có cùng thành phố, kinh độ và vĩ độ trước khi chia tập. Huấn luyện các mô hình và baseline trên cùng tập huấn luyện sau khi áp dụng ngưỡng IQR.
3. [`src/export_demo.py`](src/export_demo.py) ghi `docs/assets/demo_predictions.json` với thông tin chỗ ở, giá thực tế và 16 giá dự đoán theo ID. File `docs/assets/models.json` lưu các tham số mô hình và tiền xử lý để tính What-if. Trang đọc cả hai file bằng đường dẫn tương đối.

## Giao diện và biểu đồ

- **Mẫu đang chọn.** Hiển thị thông tin chỗ ở và 17 ô chọn, kèm nút chọn tất cả và bỏ chọn tất cả. Bộ chọn điều khiển đồng thời biểu đồ và bảng, giữ lựa chọn khi đổi ID.
- **Biểu đồ thanh ngang theo mẫu.** Mỗi thanh biểu diễn một mức giá trên cùng trục EUR. Đường dọc đánh dấu giá thực tế khi mục này được chọn. Màu thanh thể hiện dự đoán cao hay thấp hơn thực tế.
- **Bảng theo mẫu.** Mỗi dòng hiển thị tên kết quả, giá, chênh lệch có dấu `dự đoán − thực tế` theo EUR và sai số phần trăm trên giá thực tế. Sai số tiếp tục dùng giá thực tế khi người xem ẩn mục này.
- **Kết quả trên tập demo.** Mở phần đánh giá toàn tập để xem hai biểu đồ phân tán và chỉ số cho một mô hình hoặc baseline.
- **Biểu đồ phân tán giá thực tế và dự đoán.** Trục X là giá thực tế, trục Y là giá dự đoán. Dùng cùng thang EUR trên hai trục và thêm đường tham chiếu `y = x`. Mỗi điểm đại diện cho một ID. Điểm nằm trên đường là dự đoán cao, điểm nằm dưới là dự đoán thấp. Làm nổi bật mẫu đang chọn và cho phép chọn mẫu từ biểu đồ hoặc danh sách.
- **Biểu đồ sai số theo giá thực tế.** Trục X là giá thực tế, trục Y là `dự đoán − thực tế` theo EUR. Đường tham chiếu tại 0 giúp quan sát mô hình có xu hướng dự đoán cao hoặc thấp ở từng khoảng giá.
- **Chỉ số tổng hợp.** Hiển thị số mẫu, Pearson `r` và MAE theo EUR cho tập đang lọc. Pearson mô tả mức độ liên hệ tuyến tính giữa hai mức giá, còn MAE cho biết độ lệch tuyệt đối trung bình. Hiển thị dấu gạch khi `r` không xác định, chẳng hạn khi bộ lọc chỉ còn một mẫu hoặc một dãy giá có phương sai bằng 0.
- **What-if prediction.** Chỉnh thông tin chỗ ở để tính lại cả 16 dự đoán trên trình duyệt. M8 và M9 sử dụng kinh độ, vĩ độ. Khi đổi thành phố, biểu mẫu lấy tọa độ trung vị của thành phố mới làm giá trị ban đầu.

## Phương án cập nhật mã

| Hạng mục | Thay đổi đề xuất |
| --- | --- |
| Pipeline Python | Ghép ID, kiểm tra tính toàn vẹn và xuất giá thực tế cùng 16 dự đoán theo từng mẫu, dùng chung tập huấn luyện cố định. |
| [`docs/index.html`](docs/index.html) | Bộ lọc, bộ chọn mẫu, nhóm ô chọn kết quả, biểu đồ thanh, bảng và phần đánh giá toàn tập. |
| [`docs/app.js`](docs/app.js) và [`docs/comparison.js`](docs/comparison.js) | Đồng bộ bộ lọc, mẫu, lựa chọn hiển thị, biểu đồ, bảng và chỉ số. |
| [`docs/styles.css`](docs/styles.css) | Bố trí kết quả và biểu đồ cho màn hình rộng lẫn thiết bị di động. Thể hiện dấu sai số bằng nhãn bên cạnh màu sắc. |

Python tính trước giá cho 490 mẫu cố định. What-if dùng các tham số xuất từ cùng mô hình Python. Đối chiếu kết quả JavaScript với Python trên cả 490 mẫu trước khi triển khai.

## Chạy demo trên máy

Từ thư mục gốc, chạy `python -m http.server 8000 --directory docs` và mở [http://localhost:8000/](http://localhost:8000/). Trang dùng kết quả đã xuất trong `docs/assets/demo_predictions.json`.

Để xuất lại kết quả, kích hoạt môi trường Python có [các thư viện của dự án](requirements-location-split.txt) rồi chạy `python -m src.export_demo` từ thư mục gốc.

## Nghiệm thu

1. Ghép đủ 490 ID duy nhất, thuộc 10 thành phố và 20 nhóm thành phố/loại ngày. Xác nhận giá thực tế dương, mỗi lựa chọn có đủ 490 dự đoán hữu hạn và không có ID trùng với các tập huấn luyện, kiểm thử hoặc ngoại lệ.
2. Đối chiếu giá hiển thị, sai số và MAE với Python. Thử trường hợp dự đoán cao hơn, thấp hơn và bằng thực tế.
3. Kiểm tra đủ 17 dòng và thanh ở trạng thái mặc định. Thử tắt riêng giá thực tế, chọn một vài kết quả, bỏ chọn tất cả, bật lại và đổi ID trong khi giữ các lựa chọn. Kiểm tra bộ lọc và chỉ số ở phần đánh giá toàn tập. Trong What-if, kiểm tra đủ 16 dự đoán khi chỉnh tọa độ và đổi thành phố.
4. Chạy `python -m http.server 8000 --directory docs` tại thư mục gốc. Kiểm tra giao diện và đường dẫn tài nguyên trên máy trước khi cập nhật GitHub Pages.

## Kịch bản quay demo

Mở bản chạy cục bộ theo hướng dẫn trên và tải lại trang để bắt đầu từ trạng thái mặc định. Dùng cửa sổ trình duyệt rộng hơn 880 px để biểu đồ và bảng có thể nằm cạnh nhau. Kịch bản dùng đúng nhãn tiếng Anh trên giao diện.

| Cảnh | Thao tác và khung hình | Lời thoại gợi ý |
| --- | --- | --- |
| 1. Mở đầu | Quay tiêu đề **Airbnb Price Prediction**, dòng **EUR · 2 guests · 2 nights** và ba hộp **City**, **Day type**, **Listing ID** cùng nút **Apply**. Giữ **All cities** và **All days**. | “Demo so sánh giá dự đoán với giá thực tế. Mỗi mức giá là tổng tiền cho hai khách trong hai đêm.” |
| 2. Đánh giá toàn tập | Mở **Demo dataset results**. Quay **490** mẫu và MAE của **M9 · City-specific location model**. Đổi sang **M2 · Normalized accessibility**, quay MAE rồi chuyển lại M9. | “Trên 490 mẫu demo, MAE của M9 là khoảng 49,72 euro, so với 61,93 euro của M2.” |
| 3. So sánh một chỗ ở | Chọn **Barcelona** → **Weekends** → **#9761 · Barcelona · Weekends**, rồi bấm **Apply**. Trong **Results to display**, bấm **Clear selection** và bật **Actual price**, **M9**, **M2**. Quay biểu đồ và bảng. | “Ở mẫu 9761, giá thực tế là 439,64 euro. M9 dự đoán khoảng 447,31 euro và M2 dự đoán khoảng 439,08 euro.” |
| 4. Thử thay đổi đầu vào | Trong **What-if prediction**, đổi **Bedrooms** từ **2** thành **3** và bấm **Predict**. Quay bảng **Original and edited predictions**, tập trung vào dòng M9. Bấm **Reset** sau khi quay xong. | “Khi tăng số phòng ngủ từ hai lên ba, M9 dự đoán khoảng 459,56 euro, tăng 12,25 euro cho kịch bản này.” |
| 5. Đánh giá nhóm đã lọc | Quay **12** mẫu ở **Demo dataset results** với M9, rồi quay cả hai biểu đồ. | “Bộ lọc Barcelona cuối tuần có 12 mẫu demo. MAE của M9 ở nhóm này là khoảng 79,89 euro.” |
