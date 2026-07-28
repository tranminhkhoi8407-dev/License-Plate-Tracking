"""Video processing with temporal OCR aggregation."""

from __future__ import annotations

import csv
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from license_plate_detection.drawing import draw_records
from license_plate_detection.service import RecognitionService
from license_plate_detection.speeding import EventValue, SpeedMonitor, draw_speeding
from license_plate_detection.tracking import PlateTracker

ProgressCallback = Callable[[int, int], None]


@dataclass(frozen=True, slots=True)
class ViolationSnapshot:
    track_id: int
    frame_index: int
    jpeg_bytes: bytes


@dataclass(slots=True)
class VideoProcessingResult:
    plate_events: list[dict[str, int | float | str]] = field(default_factory=list)
    speed_events: list[dict[str, EventValue]] = field(default_factory=list)
    violation_snapshots: list[ViolationSnapshot] = field(default_factory=list)


def process_video(
    input_path: str | Path,
    output_path: str | Path,
    service: RecognitionService,
    *,
    process_every: int = 1,
    progress_callback: ProgressCallback | None = None,
) -> list[dict[str, int | float | str]]:
    """Process license plates while preserving the original public API."""

    return process_video_detailed(
        input_path,
        output_path,
        service,
        process_every=process_every,
        progress_callback=progress_callback,
    ).plate_events


def process_video_detailed(
    input_path: str | Path,
    output_path: str | Path,
    service: RecognitionService,
    *,
    process_every: int = 1,
    progress_callback: ProgressCallback | None = None,
    speed_monitor: SpeedMonitor | None = None,
) -> VideoProcessingResult:
    """Process plates and optional vehicle-speed alerts in a single pass."""

    if process_every < 1:
        raise ValueError("process_every phải >= 1")

    source = Path(input_path)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"Không mở được video: {source}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 0 else 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if width <= 0 or height <= 0:
        capture.release()
        raise ValueError("Video không có kích thước hợp lệ")

    writer = cv2.VideoWriter(
        str(destination),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(
            "Không tạo được video đầu ra. Hãy kiểm tra codec OpenCV và đường dẫn output."
        )

    tracker = PlateTracker(
        iou_threshold=0.25,
        max_age_frames=max(10, process_every * 6),
        min_text_votes=2,
    )
    frame_index = 0
    captured_violations: set[int] = set()
    violation_snapshots: list[ViolationSnapshot] = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            if frame_index % process_every == 0:
                result = service.recognize(frame)
                records = tracker.update(result.records, frame_index)
            else:
                records = tracker.active_records(frame_index)

            annotated = draw_records(frame, records)
            speed_result = None
            if speed_monitor is not None:
                if frame_index % process_every == 0:
                    speed_result = speed_monitor.process(
                        frame,
                        frame_index,
                        fps=fps,
                        plate_records=records,
                    )
                else:
                    speed_result = speed_monitor.active(frame_index)
                annotated = draw_speeding(
                    annotated,
                    speed_result,
                    speed_monitor.config,
                )

            if speed_result is not None:
                for vehicle in speed_result.vehicles:
                    if (
                        vehicle.is_speeding is True
                        and vehicle.track_id not in captured_violations
                    ):
                        encoded_ok, encoded = cv2.imencode(
                            ".jpg",
                            annotated,
                            [cv2.IMWRITE_JPEG_QUALITY, 92],
                        )
                        if encoded_ok:
                            violation_snapshots.append(
                                ViolationSnapshot(
                                    track_id=vehicle.track_id,
                                    frame_index=frame_index,
                                    jpeg_bytes=encoded.tobytes(),
                                )
                            )
                            captured_violations.add(vehicle.track_id)

            writer.write(annotated)
            frame_index += 1
            if progress_callback is not None and (
                frame_index % 10 == 0 or frame_index == total_frames
            ):
                progress_callback(frame_index, total_frames)
    finally:
        capture.release()
        writer.release()

    return VideoProcessingResult(
        plate_events=tracker.finish(),
        speed_events=speed_monitor.finish() if speed_monitor is not None else [],
        violation_snapshots=violation_snapshots,
    )


def write_events_csv(
    events: list[dict[str, int | float | str]], output_path: str | Path
) -> None:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "track_id",
        "plate",
        "first_frame",
        "last_frame",
        "hits",
        "mean_detection_confidence",
    ]
    with destination.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(events)
