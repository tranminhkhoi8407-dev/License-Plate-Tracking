"""Streamlit user interface for plate recognition and speeding alerts."""

from __future__ import annotations

import csv
import io
import tempfile
import zipfile
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from license_plate_detection.config import RuntimeConfig
from license_plate_detection.service import RecognitionService
from license_plate_detection.speeding import (
    SpeedingConfig,
    SpeedMonitor,
    SpeedSignDetector,
    VehicleDetector,
    draw_speeding,
)
from license_plate_detection.video import (
    VideoProcessingResult,
    process_video_detailed,
)

st.set_page_config(
    page_title="Nhận diện biển số và vượt tốc độ",
    page_icon="🚘",
    layout="wide",
)


@st.cache_resource(show_spinner=False, max_entries=4)
def load_plate_service(
    backend: str,
    model_path: str,
    device: str,
    detector_conf: float,
) -> RecognitionService:
    config = RuntimeConfig.from_env().with_overrides(
        backend=backend,
        yolo_model_path=Path(model_path),
        device=device,
        detector_conf=detector_conf,
    )
    return RecognitionService(config)


@st.cache_resource(show_spinner=False, max_entries=4)
def load_speed_detectors(
    vehicle_model: str,
    speed_sign_model: str,
    device: str,
    confidence: float,
    image_size: int,
) -> tuple[VehicleDetector, SpeedSignDetector]:
    vehicle_detector = VehicleDetector(
        vehicle_model,
        confidence=confidence,
        image_size=image_size,
        device=device,
    )
    sign_detector = SpeedSignDetector(
        speed_sign_model.strip() or None,
        confidence=confidence,
        image_size=image_size,
        device=device,
    )
    return vehicle_detector, sign_detector


def records_table(records: list[object]) -> list[dict[str, object]]:
    return [record.to_dict() for record in records]  # type: ignore[attr-defined]


def speed_rows(result: VideoProcessingResult) -> list[dict[str, object]]:
    labels = {
        "track_id": "ID xe",
        "vehicle_type": "Loại xe",
        "plate": "Biển số",
        "speed_kmh": "Tốc độ (km/h)",
        "speed_limit_kmh": "Giới hạn (km/h)",
        "over_by_kmh": "Vượt (km/h)",
        "violation": "Cảnh báo vượt tốc độ",
        "measurement_status": "Trạng thái đo",
        "limit_source": "Nguồn giới hạn",
        "first_frame": "Frame đầu",
        "last_frame": "Frame cuối",
        "hits": "Số lần thấy",
        "mean_vehicle_confidence": "Độ tin cậy xe",
    }
    vehicle_labels = {"motorcycle": "Xe máy", "car": "Ô tô"}
    source_labels = {
        "manual": "Nhập tay",
        "speed_sign": "Biển báo",
        "default_motorcycle": "Mặc định xe máy",
        "default_car": "Mặc định ô tô",
    }
    status_labels = {
        "measured": "Đã đo",
        "waiting_for_two_lines": "Chưa đi qua đủ hai vạch",
        "invalid_speed_outlier": "Loại do tốc độ bất thường",
    }
    output: list[dict[str, object]] = []
    for event in result.speed_events:
        row = {
            labels[key]: value
            for key, value in event.items()
            if key in labels
        }
        row["Loại xe"] = vehicle_labels.get(str(event["vehicle_type"]), event["vehicle_type"])
        row["Nguồn giới hạn"] = source_labels.get(
            str(event["limit_source"]), event["limit_source"]
        )
        row["Trạng thái đo"] = status_labels.get(
            str(event["measurement_status"]), event["measurement_status"]
        )
        output.append(row)
    return output


def build_evidence_zip(result: VideoProcessingResult) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        violations = [event for event in result.speed_events if event["violation"]]
        csv_buffer = io.StringIO()
        if violations:
            writer = csv.DictWriter(csv_buffer, fieldnames=list(violations[0]))
            writer.writeheader()
            writer.writerows(violations)
        archive.writestr("violations.csv", "\ufeff" + csv_buffer.getvalue())
        for snapshot in result.violation_snapshots:
            archive.writestr(
                f"track_{snapshot.track_id}_frame_{snapshot.frame_index}.jpg",
                snapshot.jpeg_bytes,
            )
    return buffer.getvalue()


st.title("Nhận diện biển số và cảnh báo vượt tốc độ")
st.caption(
    "Biển số • phân loại xe máy/ô tô • đọc biển giới hạn • đo qua hai vạch • ảnh bằng chứng"
)

mode = st.segmented_control(
    "Nguồn dữ liệu",
    options=("Ảnh", "Video"),
    default="Video",
    selection_mode="single",
)

with st.sidebar:
    st.header("Cấu hình nhận diện")
    backend = st.selectbox(
        "Backend biển số",
        options=("fastalpr", "yolo"),
        format_func=lambda value: (
            "FastALPR pretrained (khuyên dùng trước)"
            if value == "fastalpr"
            else "YOLO best.pt custom"
        ),
    )
    model_path = st.text_input("Đường dẫn model biển số", "models/best.pt")
    device = st.selectbox("Thiết bị", ("auto", "cpu", "cuda"))
    detector_conf = st.slider("Độ tin cậy biển số", 0.10, 0.90, 0.40, 0.05)
    process_every = st.slider(
        "Video: chạy model mỗi N frame",
        1,
        10,
        1,
        help="Đo tốc độ chính xác nhất khi N = 1 hoặc 2.",
    )

    st.divider()
    enable_speeding = st.toggle("Bật cảnh báo vượt tốc độ", value=True)
    with st.expander("Cấu hình đo tốc độ", expanded=enable_speeding):
        vehicle_model = st.text_input(
            "Model nhận diện phương tiện",
            "models/yolo11n.pt",
            help="YOLO COCO nhận diện motorcycle, car, bus và truck.",
        )
        vehicle_confidence = st.slider(
            "Độ tin cậy phương tiện", 0.10, 0.90, 0.35, 0.05
        )
        speed_limit_mode = st.segmented_control(
            "Nguồn giới hạn tốc độ",
            ("Tự động đọc biển", "Nhập tay"),
            default="Tự động đọc biển",
        )
        manual_limit: float | None = None
        speed_sign_model = ""
        if speed_limit_mode == "Nhập tay":
            manual_limit = float(
                st.number_input(
                    "Giới hạn áp dụng cho mọi xe (km/h)",
                    min_value=10,
                    max_value=120,
                    value=60,
                    step=5,
                )
            )
        else:
            speed_sign_model = st.text_input(
                "Model biển báo YOLO (không bắt buộc)",
                "",
                placeholder="models/speed_signs.pt",
                help=(
                    "Để trống sẽ dùng OpenCV đọc biển tròn viền đỏ. "
                    "Model riêng nên có class như speed_limit_60."
                ),
            )

        motorcycle_limit = float(
            st.number_input(
                "Không có biển: ngưỡng xe máy (km/h)",
                min_value=10,
                max_value=120,
                value=60,
                step=5,
            )
        )
        car_limit = float(
            st.number_input(
                "Không có biển: ngưỡng ô tô (km/h)",
                min_value=10,
                max_value=120,
                value=65,
                step=5,
            )
        )
        line_a_percent = st.slider(
            "Vạch A (% chiều cao khung hình)",
            5,
            90,
            40,
            help="Vạch ngang đầu tiên mà xe đi qua.",
        )
        line_b_percent = st.slider(
            "Vạch B (% chiều cao khung hình)",
            5,
            95,
            72,
            help="Vạch ngang thứ hai mà xe đi qua.",
        )
        distance_meters = float(
            st.number_input(
                "Khoảng cách thật giữa A và B (m)",
                min_value=0.5,
                max_value=500.0,
                value=10.0,
                step=0.5,
            )
        )
        st.caption(
            "Phải đo khoảng cách thật trên mặt đường. Sai số khoảng cách 10% "
            "sẽ tạo sai số tốc độ xấp xỉ 10%."
        )

    st.info(
        "Lần chạy đầu cần Internet để tải model. File tải lên chỉ được xử lý "
        "trong thư mục tạm và bị xóa sau khi hoàn tất."
    )

with st.container(border=True):
    st.subheader("Luật cảnh báo đang áp dụng")
    st.write(
        "Nếu đọc được biển giới hạn tốc độ, biển được ưu tiên cho cả xe máy và ô tô. "
        f"Nếu không có biển: xe máy **{motorcycle_limit:g} km/h**, "
        f"ô tô **{car_limit:g} km/h**."
    )
    st.caption(
        "Đây là ngưỡng nghiệp vụ do người dùng cấu hình. Kết quả AI là cảnh báo kỹ thuật, "
        "không phải quyết định xử phạt hay thiết bị đo tốc độ đã được kiểm định."
    )

uploaded = st.file_uploader(
    "Chọn file",
    type=("jpg", "jpeg", "png", "webp")
    if mode == "Ảnh"
    else ("mp4", "avi", "mov", "mkv"),
)

if uploaded is not None:
    try:
        with st.spinner(
            "Đang khởi tạo model biển số..."
            if backend == "fastalpr"
            else "Đang nạp best.pt..."
        ):
            plate_service = load_plate_service(
                backend, model_path, device, detector_conf
            )

        speed_config: SpeedingConfig | None = None
        speed_detectors: tuple[VehicleDetector, SpeedSignDetector] | None = None
        if enable_speeding:
            speed_config = SpeedingConfig(
                vehicle_model=vehicle_model,
                speed_sign_model=speed_sign_model.strip() or None,
                device=device,
                vehicle_confidence=vehicle_confidence,
                line_a_ratio=line_a_percent / 100.0,
                line_b_ratio=line_b_percent / 100.0,
                distance_meters=distance_meters,
                motorcycle_default_limit=motorcycle_limit,
                car_default_limit=car_limit,
                manual_speed_limit=manual_limit,
                tracker_max_age_frames=max(30, process_every * 10),
            ).validated()
            with st.spinner("Đang nạp model phương tiện và biển báo..."):
                speed_detectors = load_speed_detectors(
                    vehicle_model,
                    speed_sign_model,
                    device,
                    vehicle_confidence,
                    speed_config.image_size,
                )

        if mode == "Ảnh":
            data = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
            frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if frame is None:
                st.error("Không giải mã được ảnh.")
                st.stop()

            with st.spinner("Đang nhận diện ảnh..."):
                plate_result = plate_service.recognize(frame)
                annotated = plate_service.annotate(frame, plate_result)
                image_speed_result = None
                if speed_config is not None and speed_detectors is not None:
                    image_config = replace(speed_config, sign_confirmations=1)
                    speed_monitor = SpeedMonitor(
                        image_config, speed_detectors[0], speed_detectors[1]
                    )
                    image_speed_result = speed_monitor.process(
                        frame,
                        0,
                        fps=1.0,
                        plate_records=plate_result.records,
                    )
                    annotated = draw_speeding(
                        annotated,
                        image_speed_result,
                        image_config,
                        show_calibration_lines=False,
                    )

            left, right = st.columns([2, 1])
            with left:
                st.image(
                    cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                    caption="Kết quả",
                    width="stretch",
                )
            with right:
                st.metric("Số biển số", len(plate_result.records))
                st.metric("Thời gian model biển số", f"{plate_result.elapsed_ms:.1f} ms")
                if image_speed_result is not None:
                    st.metric("Số phương tiện", len(image_speed_result.vehicles))
                    sign_value = image_speed_result.detected_speed_limit
                    st.metric(
                        "Biển giới hạn",
                        f"{sign_value:g} km/h" if sign_value is not None else "Không thấy",
                    )
                st.warning(
                    "Ảnh tĩnh chỉ nhận diện xe và biển báo; không thể đo tốc độ. "
                    "Hãy dùng video camera cố định để xác định vượt tốc độ."
                )
                st.dataframe(records_table(plate_result.records), width="stretch")

            ok, encoded = cv2.imencode(
                ".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 92]
            )
            if ok:
                st.download_button(
                    "Tải ảnh kết quả",
                    data=encoded.tobytes(),
                    file_name="license_plate_result.jpg",
                    mime="image/jpeg",
                )
        else:
            with tempfile.TemporaryDirectory() as temp_dir:
                suffix = Path(uploaded.name).suffix or ".mp4"
                input_path = Path(temp_dir) / f"input{suffix}"
                output_path = Path(temp_dir) / "result.mp4"
                input_path.write_bytes(uploaded.getvalue())
                progress_bar = st.progress(0.0, text="Chuẩn bị video...")

                def update_progress(current: int, total: int) -> None:
                    ratio = min(1.0, current / total) if total > 0 else 0.0
                    progress_bar.progress(
                        ratio, text=f"Đã xử lý {current}/{total or '?'} frame"
                    )

                speed_monitor = None
                if speed_config is not None and speed_detectors is not None:
                    speed_monitor = SpeedMonitor(
                        speed_config, speed_detectors[0], speed_detectors[1]
                    )

                processing_result = process_video_detailed(
                    input_path,
                    output_path,
                    plate_service,
                    process_every=process_every,
                    progress_callback=update_progress,
                    speed_monitor=speed_monitor,
                )
                output_bytes = output_path.read_bytes()

            progress_bar.progress(1.0, text="Hoàn tất")
            st.video(output_bytes)

            if enable_speeding:
                measured = [
                    event
                    for event in processing_result.speed_events
                    if event["speed_kmh"] != ""
                ]
                violations = [
                    event
                    for event in processing_result.speed_events
                    if event["violation"]
                ]
                metric_columns = st.columns(4)
                metric_columns[0].metric(
                    "Track biển số", len(processing_result.plate_events)
                )
                metric_columns[1].metric(
                    "Xe đã đo được tốc độ", len(measured)
                )
                metric_columns[2].metric("Cảnh báo vượt tốc độ", len(violations))
                metric_columns[3].metric(
                    "Ảnh bằng chứng", len(processing_result.violation_snapshots)
                )

                rows = speed_rows(processing_result)
                st.subheader("Kết quả đo tốc độ")
                st.dataframe(rows, width="stretch")
                if not measured:
                    st.warning(
                        "Chưa đo được xe nào. Hãy kiểm tra xe có đi qua đủ hai vạch, "
                        "camera có đứng yên và model có nhận diện đúng loại xe hay không."
                    )

                with st.container(horizontal=True):
                    st.download_button(
                        "Tải video đã gắn nhãn",
                        data=output_bytes,
                        file_name="speeding_detection_result.mp4",
                        mime="video/mp4",
                    )
                    if violations:
                        st.download_button(
                            "Tải hồ sơ cảnh báo (.zip)",
                            data=build_evidence_zip(processing_result),
                            file_name="speeding_evidence.zip",
                            mime="application/zip",
                        )
            else:
                st.subheader("Các track biển số")
                st.dataframe(processing_result.plate_events, width="stretch")
                st.download_button(
                    "Tải video kết quả",
                    data=output_bytes,
                    file_name="license_plate_result.mp4",
                    mime="video/mp4",
                )
    except Exception as exc:  # noqa: BLE001 - surface model/setup errors in the UI.
        st.error(f"Không thể xử lý file: {exc}")
        st.exception(exc)
