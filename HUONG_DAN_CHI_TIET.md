# Hướng dẫn chi tiết: License Plate Detection & Recognition

## 1. Project giải quyết bài toán gì?

Một hệ thống đọc biển số hoàn chỉnh thường có hai bài toán khác nhau:

1. **Detection**: tìm vị trí biển số trong toàn bộ ảnh, trả về bounding box.
2. **Recognition/OCR**: cắt vùng biển số rồi đọc chuỗi ký tự.

Model detector tốt không đảm bảo OCR tốt. Ví dụ detector có thể khoanh đúng biển số
nhưng ảnh crop quá nhỏ, bị nghiêng hoặc cháy sáng khiến OCR đọc sai. Vì vậy project
tách hai bước và giữ riêng `detection_confidence` với `ocr_confidence`.

Luồng xử lý:

1. OpenCV giải mã ảnh thành BGR.
2. Detector tìm tất cả biển số.
3. Mỗi box được giới hạn trong biên ảnh; backend YOLO custom nới crop thêm một tỷ lệ nhỏ.
4. OCR nhận crop và trả về chuỗi cùng độ tin cậy.
5. Chuỗi được viết hoa, bỏ dấu phân cách lạ và định dạng để dễ đọc.
6. Với video, IoU ghép box giữa các frame thành track.
7. Mỗi track bỏ phiếu cho các kết quả OCR; chuỗi lặp lại đủ số lần mới thành
   `stable_text`.

Project không tự đổi `O` thành `0` hoặc `I` thành `1`. Sửa cưỡng bức có thể làm một
ký tự đúng biến thành sai. `text_raw` và `text_normalized` đều được giữ trong output.

## 2. Giải thích cấu trúc thư mục

```text
license-plate-detection/
├── data/license_plate.yaml        # cấu hình dataset một lớp
├── models/                        # đặt best.pt ở đây
├── samples/                       # ảnh/video tự thêm
├── scripts/
│   ├── validate_dataset.py        # bắt lỗi nhãn và data leakage
│   ├── train_detector.py          # fine-tune YOLO
│   └── export_detector.py         # best.pt -> ONNX
├── src/license_plate_detection/
│   ├── backends.py                # FastALPR và YOLO custom
│   ├── service.py                 # lớp service dùng chung
│   ├── plate_text.py              # chuẩn hóa chuỗi
│   ├── tracking.py                # IoU + voting
│   ├── video.py                   # đọc/ghi video
│   ├── cli.py                     # lệnh lpr
│   └── api.py                     # FastAPI
├── tests/                         # unit test không cần tải model
├── streamlit_app.py
├── pyproject.toml
└── requirements.txt
```

Điểm quan trọng là Streamlit, CLI và API đều gọi cùng một `RecognitionService`.
Do đó logic nhận diện không bị sao chép thành ba phiên bản khác nhau.

## 3. Cài đặt từ đầu trên Windows

### 3.1 Kiểm tra Python

Mở PowerShell:

```powershell
py --list
py -3.11 --version
```

FastALPR 0.4.0 yêu cầu Python từ 3.10 đến dưới 4.0. Project giới hạn dưới 3.14 để
tránh những wheel chưa tương thích; Python 3.11 là lựa chọn dễ cài nhất.

### 3.2 Tạo virtual environment

```powershell
cd đường_dẫn_tới\license-plate-detection
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

Khi môi trường được bật, PowerShell thường có tiền tố `(.venv)`.

Nếu không muốn bật environment, có thể gọi trực tiếp:

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

### 3.3 Chạy giao diện

```powershell
streamlit run streamlit_app.py
```

Mở `http://localhost:8501`. Ở sidebar:

- `fastalpr`: chạy pretrained ngay.
- `yolo`: dùng detector `models/best.pt`.
- `auto`: thư viện tự chọn thiết bị.
- `Detector confidence`: box có confidence thấp hơn bị loại.
- `Video: chạy model mỗi N frame`: `1` chính xác/mượt nhất; `2–4` nhanh hơn.

Lần dùng `fastalpr` đầu tiên, model detector và OCR được tải và cache. Những lần sau
không cần tải lại nếu cache còn nguyên.

## 4. Sử dụng từng chế độ

### 4.1 Ảnh bằng CLI

```powershell
lpr image samples\car.jpg `
  --output outputs\car_result.jpg `
  --json outputs\car_result.json
```

Output JSON có dạng:

```json
{
  "count": 1,
  "elapsed_ms": 42.5,
  "plates": [
    {
      "bbox": [100, 200, 280, 260],
      "detection_confidence": 0.94,
      "text_raw": "30A12345",
      "text_normalized": "30A12345",
      "text_display": "30A-123.45",
      "ocr_confidence": 0.88,
      "is_vietnamese_format": true
    }
  ]
}
```

`is_vietnamese_format` chỉ là kiểm tra hình dạng chuỗi tương đối rộng, không phải xác
nhận biển số tồn tại hay hợp pháp.

### 4.2 Video

```powershell
lpr video samples\traffic.mp4 `
  --output outputs\traffic_result.mp4 `
  --csv outputs\traffic_events.csv `
  --process-every 1
```

CSV chứa một dòng cho mỗi track: ID, chuỗi biển số ổn định, frame đầu/cuối, số lần
quan sát và confidence detector trung bình.

Nếu máy chậm:

```powershell
lpr video samples\traffic.mp4 -o outputs\fast.mp4 --process-every 3
```

Tăng quá cao có thể làm biển số di chuyển xa giữa hai lần inference, IoU thấp và
tracker tạo ID mới.

### 4.3 Webcam

```powershell
lpr camera --camera 0
```

Nhấn `q` để thoát. Nếu webcam ngoài không phải index 0, thử `--camera 1`.

### 4.4 REST API

Chạy server:

```powershell
uvicorn license_plate_detection.api:app --host 127.0.0.1 --port 8000 --reload
```

Mở `http://localhost:8000/docs` để thử API trực tiếp.

Python client:

```python
import requests

with open("samples/car.jpg", "rb") as image:
    response = requests.post(
        "http://localhost:8000/recognize",
        files={"image": ("car.jpg", image, "image/jpeg")},
        params={"include_annotated_image": False},
        timeout=120,
    )

response.raise_for_status()
print(response.json())
```

API giới hạn ảnh 15 MB và không tự lưu request. Endpoint `/health` không tải model,
nhờ vậy health check khởi động nhanh.

## 5. Vì sao có hai backend?

### FastALPR pretrained

Ưu điểm:

- Chạy ngay, model ONNX nhẹ hơn pipeline PyTorch đầy đủ.
- Có cả detector và OCR.
- Phù hợp để tạo baseline và kiểm tra giao diện.

Giới hạn:

- Dataset huấn luyện không được tối ưu riêng cho góc camera và biển số Việt Nam của bạn.
- Biển xe máy hai dòng, ảnh đêm hoặc biển quá nhỏ vẫn có thể sai.

### YOLO custom

Ưu điểm:

- Fine-tune chính xác cho camera, khoảng cách, loại xe và điều kiện ánh sáng thực tế.
- Dễ đo precision, recall và mAP trên tập test riêng.

Giới hạn:

- Cần dataset có nhãn tốt.
- `best.pt` chỉ thay detector; OCR vẫn là model OCR global. Nếu detector đúng nhưng
  ký tự sai, cần cải thiện ảnh crop hoặc fine-tune OCR riêng.

## 6. Chuẩn bị dataset YOLO đúng cách

### 6.1 Cấu trúc

```text
datasets/license_plate/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

Tên ảnh và nhãn phải khớp:

```text
images/train/frame_001.jpg
labels/train/frame_001.txt
```

### 6.2 Định dạng nhãn

Một class duy nhất:

```text
0 x_center y_center width height
```

Tất cả tọa độ đã chia cho chiều rộng/chiều cao ảnh, nên nằm trong `[0, 1]`.

Ví dụ box từ `(x1, y1)` đến `(x2, y2)` trên ảnh kích thước `W × H`:

```text
x_center = ((x1 + x2) / 2) / W
y_center = ((y1 + y2) / 2) / H
width    = (x2 - x1) / W
height   = (y2 - y1) / H
```

Chỉ khoanh vùng **tấm biển**, không khoanh cả xe. Box nên sát biển nhưng không cắt
mất viền hoặc ký tự.

### 6.3 Ảnh âm để giảm false positive

Ảnh âm là ảnh không có biển số cần nhận diện. Ví dụ:

- Ô tô/xe máy ở góc không thấy biển.
- Bảng hiệu, bảng số nhà, chữ nhật có chữ.
- Logo xe, đèn xe, sticker và màn hình.
- Biển bị che hoàn toàn hoặc quá nhỏ theo tiêu chuẩn sử dụng của bạn.

Ảnh âm có thể không có file `.txt` hoặc có file nhãn rỗng. Đừng gắn nhãn sai cho vật
giống biển số: chính các ảnh này dạy model không dự đoán nhầm.

Một điểm khởi đầu hợp lý là thu thập tối thiểu khoảng 1.000 ảnh có nhãn đa dạng và
10–30% ảnh âm, nhưng chất lượng và độ phủ điều kiện camera quan trọng hơn con số.

### 6.4 Chia train/val/test mà không rò rỉ dữ liệu

Không chia ngẫu nhiên từng frame của cùng video. Các frame liền nhau gần như giống
hệt nhau; nếu chúng xuất hiện ở cả train và val, mAP sẽ cao giả tạo.

Nên chia theo:

- Video/camera session.
- Phương tiện hoặc biển số.
- Ngày/địa điểm.

Ví dụ: 70% train, 20% val, 10% test; toàn bộ frame của một xe chỉ thuộc một split.

### 6.5 Kiểm tra tự động

```powershell
python scripts\validate_dataset.py --data data\license_plate.yaml
```

Script kiểm tra:

- Tên class.
- Train/val có rỗng không.
- Mỗi dòng có đúng 5 trường không.
- Class ID có phải 0 không.
- Tọa độ có nằm trong `[0, 1]`, box có vượt biên không.
- Ảnh giống hệt có bị đặt ở nhiều split không.
- Thống kê ảnh có nhãn và ảnh âm.

## 7. Train YOLO custom

### 7.1 Baseline đầu tiên

```powershell
python scripts\train_detector.py `
  --data data\license_plate.yaml `
  --model yolo11n.pt `
  --epochs 100 `
  --imgsz 640 `
  --batch -1 `
  --device 0 `
  --name yolo11n_v1
```

Ý nghĩa:

- `yolo11n.pt`: weight COCO pretrained để transfer learning, không phải detector
  biển số có sẵn.
- `epochs 100`: số vòng tối đa; early stopping dùng `patience`.
- `imgsz 640`: kích thước input. Nếu biển rất nhỏ, thử 960 sau khi baseline ổn.
- `batch -1`: Ultralytics tự chọn batch theo VRAM.
- `device 0`: GPU đầu tiên; dùng `cpu` nếu không có CUDA.

Script dùng augmentation vừa phải. Không flip ngang vì flip làm ngược thứ tự ký tự
và khác dữ liệu thực. Perspective/rotation quá mạnh cũng có thể làm nhãn không thực tế.

### 7.2 Resume khi bị ngắt

```powershell
python scripts\train_detector.py `
  --resume runs\license_plate\yolo11n_v1\weights\last.pt
```

Resume phải dùng `last.pt`, không dùng `best.pt`, vì `last.pt` chứa trạng thái optimizer
gần nhất.

### 7.3 Lấy weight tốt nhất

```powershell
Copy-Item runs\license_plate\yolo11n_v1\weights\best.pt models\best.pt
```

Chạy thử:

```powershell
lpr image samples\car.jpg `
  --backend yolo `
  --model models\best.pt `
  --conf 0.35 `
  -o outputs\custom_result.jpg
```

### 7.4 Export ONNX

```powershell
python scripts\export_detector.py `
  runs\license_plate\yolo11n_v1\weights\best.pt `
  --imgsz 640 `
  --dynamic
```

Ứng dụng custom hiện nạp trực tiếp `.pt`; file ONNX dành cho bước triển khai tối ưu
sau này.

## 8. Đánh giá model chuyên nghiệp

Không chỉ nhìn `mAP50`. Theo dõi:

| Chỉ số | Câu hỏi nó trả lời |
|---|---|
| Precision | Trong các box model dự đoán, bao nhiêu box đúng? |
| Recall | Trong các biển số thật, model tìm được bao nhiêu? |
| mAP50 | Chất lượng phát hiện ở IoU 0.5 |
| mAP50–95 | Chất lượng box trên nhiều mức IoU, nghiêm ngặt hơn |
| OCR exact match | Bao nhiêu biển số được đọc đúng toàn bộ chuỗi? |
| Character accuracy | Bao nhiêu ký tự được đọc đúng? |
| End-to-end accuracy | Bao nhiêu biển vừa detect vừa OCR đúng? |

Tách lỗi thành hai nhóm:

1. **Detector miss/false positive**: cải thiện nhãn, ảnh âm, độ phân giải và detector.
2. **Detector đúng, OCR sai**: crop lớn hơn, ảnh nét hơn, rectification hoặc fine-tune OCR.

Luôn xem confusion theo điều kiện:

- Ngày/đêm.
- Ô tô/xe máy.
- Biển một dòng/hai dòng.
- Gần/xa.
- Chính diện/nghiêng.
- Camera cố định/video cầm tay.

## 9. Cách cải thiện độ chính xác cho biển số Việt Nam

Ưu tiên theo thứ tự:

1. Sửa nhãn sai và box không nhất quán.
2. Bổ sung ảnh âm đúng loại đang bị dự đoán nhầm.
3. Thêm dữ liệu đúng camera triển khai.
4. Đảm bảo biển số đủ pixel; model không thể khôi phục ký tự không có trong ảnh.
5. Tăng `imgsz` từ 640 lên 960 nếu biển nhỏ và GPU cho phép.
6. So sánh `yolo11n` với `yolo11s`; chỉ tăng model sau khi data tốt.
7. Tuning ngưỡng confidence trên validation set.
8. Với video, dùng voting nhiều frame thay vì tin một frame duy nhất.

Không nên:

- Train và đánh giá trên frame của cùng video.
- Dùng test set để chọn hyperparameter.
- Tăng augmentation quá mạnh rồi cho rằng nhiều augmentation luôn tốt hơn.
- Chỉ nhìn loss train.
- Tự động sửa mọi `O/0`, `I/1`, `B/8` mà không dùng cấu trúc biển số rõ ràng.

## 10. Cấu hình bằng biến môi trường

Sao chép `.env.example` thành `.env` nếu dùng công cụ nạp `.env`, hoặc đặt trực tiếp
trong PowerShell:

```powershell
$env:LPR_BACKEND = "yolo"
$env:LPR_YOLO_MODEL_PATH = "models/best.pt"
$env:LPR_DEVICE = "0"
$env:LPR_DETECTOR_CONF = "0.35"
uvicorn license_plate_detection.api:app --port 8000
```

Các biến chính:

| Biến | Mặc định | Ý nghĩa |
|---|---:|---|
| `LPR_BACKEND` | `fastalpr` | `fastalpr` hoặc `yolo` |
| `LPR_DEVICE` | `auto` | `auto`, `cpu`, `cuda`, `0` |
| `LPR_DETECTOR_CONF` | `0.40` | ngưỡng detector |
| `LPR_IOU_THRESHOLD` | `0.45` | NMS IoU của YOLO custom |
| `LPR_YOLO_MODEL_PATH` | `models/best.pt` | weight custom |
| `LPR_IMAGE_SIZE` | `640` | input size YOLO custom |
| `LPR_CROP_PADDING` | `0.08` | nới crop OCR |

## 11. Docker

Chạy bản CPU:

```powershell
docker compose up --build
```

Mở `http://localhost:8501`. Volume `model-cache` giúp model đã tải không mất khi tạo
lại container.

## 12. Lỗi thường gặp

### `No module named ...`

Kiểm tra đang ở đúng môi trường:

```powershell
.\.venv\Scripts\Activate.ps1
python -c "import sys; print(sys.executable)"
pip install -r requirements.txt
```

### PowerShell không cho activate

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
```

Lệnh chỉ thay policy cho cửa sổ PowerShell hiện tại.

### Lần đầu đứng lâu

FastALPR đang tải model. Chờ hoàn tất và không xóa thư mục cache. Sau đó model được
tái sử dụng.

### `Không tìm thấy YOLO weight`

Backend đang là `yolo` nhưng file chưa tồn tại. Chọn `fastalpr` hoặc chép `best.pt`
vào `models\best.pt`.

### CUDA out of memory

- Giảm `--batch`.
- Giảm `--imgsz`.
- Dùng `yolo11n.pt`.
- Đóng notebook/app khác đang dùng GPU.

### Video đầu ra không mở được

OpenCV dùng codec `mp4v`. Thử video MP4 đầu vào, cập nhật OpenCV, hoặc chuyển file
đầu ra bằng FFmpeg sau khi xử lý.

### Webcam đen hoặc không mở

- Đóng ứng dụng khác đang dùng camera.
- Thử `--camera 1`.
- Kiểm tra quyền camera của Windows.
- Backend `opencv-python-headless` phù hợp server; nếu `cv2.imshow` không hoạt động,
  chạy `pip uninstall opencv-python-headless` rồi `pip install opencv-python`.

## 13. Kiểm thử project

```powershell
pip install -r requirements-dev.txt
pytest
python -m compileall src scripts streamlit_app.py
```

Unit test dùng backend giả, nên test logic config, chuẩn hóa, tracking và service mà
không tải model. Test model thật cần ảnh validation do chính bạn cung cấp.

## 14. Quyền riêng tư và phạm vi sử dụng

Biển số có thể liên quan đến dữ liệu nhận dạng phương tiện. Khi triển khai:

- Chỉ thu thập dữ liệu cần thiết cho mục đích đã xác định.
- Hạn chế lưu ảnh gốc và log biển số.
- Quy định thời gian xóa dữ liệu.
- Bảo vệ API, thư mục output và bản sao lưu.
- Không công khai dataset chứa biển số thật nếu chưa có quyền hoặc chưa ẩn thông tin.
- Có cơ chế kiểm tra thủ công; không dùng một kết quả OCR để tự động đưa ra quyết
  định quan trọng khi chưa xác minh.

## 15. Tài liệu kỹ thuật tham khảo

- FastALPR: <https://github.com/ankandrew/fast-alpr>
- Fast Plate OCR: <https://github.com/ankandrew/fast-plate-ocr>
- Ultralytics Python: <https://docs.ultralytics.com/usage/python/>
- Ultralytics train: <https://docs.ultralytics.com/modes/train/>
- Ultralytics predict: <https://docs.ultralytics.com/modes/predict/>
- Ultralytics track: <https://docs.ultralytics.com/modes/track/>

