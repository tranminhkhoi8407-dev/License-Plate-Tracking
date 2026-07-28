# Models

- Chế độ `fastalpr` tự tải model pretrained trong lần chạy đầu.
- Sau khi train detector riêng, chép `best.pt` vào thư mục này và chọn backend `yolo`.
- `yolo11n.pt` là model COCO dùng để phân loại xe máy, ô tô, xe buýt và xe tải
  cho tính năng đo tốc độ. Ultralytics tự tải file này trong lần dùng đầu.
- Có thể đặt model biển báo riêng tại `models/speed_signs.pt`; nên đặt tên class
  theo dạng `speed_limit_40`, `speed_limit_60`, ...
- Không commit file trọng số lớn vào Git nếu repository không dùng Git LFS.
