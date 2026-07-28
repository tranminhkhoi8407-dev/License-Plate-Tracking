# Hướng dẫn đo và cảnh báo vượt tốc độ

## 1. Phạm vi của tính năng

Tính năng mới xử lý đồng thời bốn bài toán:

1. Nhận diện `motorcycle`, `car`, `bus`, `truck` bằng YOLO. `bus` và `truck`
   được gom vào nhóm ô tô khi áp ngưỡng.
2. Nhận diện biển giới hạn tốc độ tròn, viền đỏ và đọc số 10–120.
3. Tracking phương tiện qua nhiều frame và liên kết biển số nằm trong hộp xe.
4. Đo thời gian xe đi từ vạch A đến vạch B, tính km/h và tạo cảnh báo.

Ảnh tĩnh có thể cho biết loại xe, biển số và biển giới hạn xuất hiện trong ảnh,
nhưng **không thể cho biết tốc độ thật** vì không có chênh lệch thời gian.

## 2. Luật cảnh báo của project

Thứ tự ưu tiên:

1. Nếu chọn **Nhập tay**, trị số nhập tay được áp dụng cho mọi xe.
2. Nếu chọn **Tự động đọc biển** và biển đã được nhận diện ổn định, trị số trên
   biển được áp dụng cho mọi xe.
3. Nếu không có biển, xe máy dùng 60 km/h và ô tô dùng 65 km/h theo yêu cầu
   của project. Hai số này có thể thay đổi trên giao diện.

Hệ thống chỉ đánh dấu cảnh báo khi:

- Track được YOLO phân loại là xe máy hoặc ô tô.
- Cùng một track đi qua đủ cả vạch A và vạch B.
- Tốc độ đo được lớn hơn giới hạn đang áp dụng.

Track chưa qua đủ hai vạch có trạng thái `Chưa đi qua đủ hai vạch` và không bị
đánh dấu vi phạm.

## 3. Công thức đo

```text
thời_gian_giây = |frame_qua_B - frame_qua_A| / FPS
tốc_độ_km_h = khoảng_cách_mét / thời_gian_giây × 3.6
```

Ví dụ: hai vạch cách nhau 10 m, video 30 FPS và xe mất 15 frame để đi từ A đến
B:

```text
thời gian = 15 / 30 = 0,5 giây
tốc độ = 10 / 0,5 × 3,6 = 72 km/h
```

Thời điểm cắt vạch được nội suy giữa hai frame để giảm sai số lượng tử theo FPS.
Hệ thống hỗ trợ xe đi từ A đến B hoặc từ B đến A.

## 4. Hiệu chuẩn camera

### 4.1 Yêu cầu camera

- Camera phải cố định, không rung, không zoom hoặc quay trong lúc ghi.
- Hai vạch nên nằm trên cùng mặt đường và gần vuông góc với hướng chuyển động.
- Không đặt vạch tại vùng xe thường bị che khuất.
- Video nên đạt ít nhất 25 FPS; ưu tiên 1080p nếu cần đọc biển số từ xa.
- Góc camera càng xiên thì điểm chạm mặt đường càng khó xác định.

### 4.2 Chọn hai mốc thật

1. Chọn hai đường ngang dễ nhận biết trên mặt đường, ví dụ hai vạch sơn hoặc hai
   khe nối.
2. Đo khoảng cách dọc theo hướng xe chạy bằng thước; không đo khoảng cách trên
   ảnh.
3. Nhập khoảng cách đó vào **Khoảng cách thật giữa A và B (m)**.
4. Điều chỉnh phần trăm chiều cao của vạch A/B cho trùng hai mốc trên video kết
   quả.

Tọa độ giao diện là:

```text
y_vạch = phần_trăm / 100 × chiều_cao_frame
```

Ví dụ với video cao 1080 pixel, vạch ở `y = 432` tương ứng 40%.

### 4.3 Kiểm chứng

Chạy thử bằng một xe có tốc độ tham chiếu hoặc đo thủ công bằng đồng hồ. Nếu mọi
kết quả cùng cao hoặc thấp theo một tỷ lệ gần cố định, điều chỉnh khoảng cách A–B.
Không dùng một hệ số tùy ý để che lỗi tracking hoặc camera rung.

## 5. Nhận diện biển giới hạn tốc độ

Mặc định, OpenCV tìm vùng tròn viền đỏ, tách chữ số đen rồi so khớp mẫu. Một trị
số phải xuất hiện ở ít nhất hai frame trước khi được kích hoạt, giúp giảm báo giả.
Giới hạn đã xác nhận được giữ cho tới khi một biển khác được xác nhận.

Để dùng model riêng, nhập đường dẫn ở **Model biển báo YOLO**. Model nên:

- Phát hiện trực tiếp từng trị số với tên class như `speed_limit_40`,
  `speed_limit_60`, `80`; hoặc
- Có class chứa `speed`, `limit`, `maximum`, sau đó bộ OCR nội bộ sẽ đọc crop.

Model riêng đặc biệt hữu ích khi biển nhỏ, nghiêng, mờ, bị che hoặc quay ban đêm.
Nếu biết chắc giới hạn của camera cố định, chế độ **Nhập tay** đáng tin cậy hơn OCR.

## 6. Kết quả đầu ra

Video hiển thị:

- Hai vạch đo A/B và khoảng cách đã nhập.
- Hộp đỏ cho xe vượt ngưỡng, hộp xanh cho xe đã đo và không vượt, hộp vàng khi
  còn chờ đủ hai vạch.
- ID track, loại xe, biển số nếu liên kết được, tốc độ, giới hạn và trạng thái.
- Hộp nhận diện biển tốc độ cùng độ tin cậy.

Bảng kết quả gồm:

| Cột | Ý nghĩa |
|---|---|
| ID xe | ID tạm thời của track trong video |
| Loại xe | Xe máy hoặc ô tô |
| Biển số | Kết quả OCR ổn định nếu liên kết được |
| Tốc độ | Tốc độ đo qua A–B |
| Giới hạn | Giới hạn tại thời điểm kết thúc track |
| Vượt | Số km/h lớn hơn giới hạn |
| Nguồn giới hạn | Biển báo, nhập tay hoặc mặc định theo loại xe |
| Trạng thái đo | Đã đo, chưa đủ hai vạch hoặc loại ngoại lệ |

File ZIP bằng chứng chứa `violations.csv` và một ảnh JPEG tại frame đầu tiên mà
mỗi track được xác định vượt ngưỡng.

## 7. Xử lý lỗi thường gặp

### Không nhận diện được phương tiện

- Giảm nhẹ độ tin cậy phương tiện, ví dụ từ 0,35 xuống 0,25.
- Kiểm tra `models/yolo11n.pt` tồn tại.
- Dùng video sáng hơn hoặc model phương tiện được train cho góc camera đó.

### Xe bị đổi ID giữa hai vạch

- Đặt `N = 1` hoặc `N = 2`.
- Tránh vùng xe che nhau giữa A và B.
- Rút ngắn khoảng cách hai vạch nhưng vẫn giữ đủ nhiều frame để đo.

### Không đo được tốc độ

- Kiểm tra đáy hộp xe có thực sự cắt cả hai vạch.
- Đảo vị trí A/B không gây lỗi; hệ thống dùng trị tuyệt đối.
- Đảm bảo clip chứa toàn bộ quá trình xe đi qua hai vạch.

### Tốc độ sai nhiều

- Đo lại khoảng cách thật.
- Kiểm tra FPS của file có đúng hay đã bị phần mềm khác thay đổi.
- Với góc phối cảnh mạnh hoặc nhiều làn có tỷ lệ khác nhau, nên hiệu chuẩn
  homography theo mặt đường hoặc dùng một cặp vạch riêng cho từng làn.

### Biển tốc độ bị đọc sai

- Chuyển sang nhập tay với camera cố định.
- Cung cấp model biển báo YOLO riêng.
- Tăng kích thước/độ phân giải vùng biển báo và tránh lóa sáng.

## 8. Giới hạn pháp lý và vận hành

Ngưỡng tốc độ thực tế tại Việt Nam không chỉ phụ thuộc loại xe. Nó còn phụ thuộc
biển báo, khu đông dân cư, loại đường, số làn và nhóm phương tiện. Thông tư
38/2024/TT-BGTVT có hiệu lực từ 01/01/2025 quy định các trường hợp này:

- [Văn bản chính thức](https://vanban.chinhphu.vn/?docid=211873&pageid=27160)
- [PDF Thông tư 38/2024/TT-BGTVT](https://datafiles.chinhphu.vn/cpp/files/vbpq/2024/11/38-bgtvt.pdf)

Nghị định 168/2024/NĐ-CP quy định xử phạt hành chính trong lĩnh vực giao thông:

- [Văn bản chính thức](https://vanban.chinhphu.vn/?classid=1&docid=212167&pageid=27160)

Hai ngưỡng 60/65 trong project là yêu cầu nghiệp vụ có thể cấu hình, **không phải
bảng giới hạn pháp lý tổng quát**. Kết quả từ camera thông thường và AI chưa phải
chứng cứ xử phạt. Muốn sử dụng nghiệp vụ thực tế cần thiết bị đo được kiểm định,
quy trình hiệu chuẩn, lưu vết thời gian, bảo toàn dữ liệu và thẩm quyền xử lý phù
hợp quy định.

Chỉ thu thập, lưu trữ và sử dụng biển số/ảnh phương tiện khi có mục đích hợp pháp;
giới hạn quyền truy cập và thời gian lưu dữ liệu.
