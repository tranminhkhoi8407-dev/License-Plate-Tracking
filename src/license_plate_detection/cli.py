"""Command-line interface for image, video and webcam inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from license_plate_detection.config import RuntimeConfig
from license_plate_detection.drawing import draw_records
from license_plate_detection.service import RecognitionService
from license_plate_detection.tracking import PlateTracker
from license_plate_detection.video import process_video, write_events_csv


def _add_runtime_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--backend",
        choices=("fastalpr", "yolo"),
        default=None,
        help="fastalpr chạy pretrained; yolo dùng best.pt custom",
    )
    parser.add_argument("--model", type=Path, default=None, help="Đường dẫn best.pt")
    parser.add_argument("--device", default=None, help="auto, cpu, cuda hoặc 0")
    parser.add_argument("--conf", type=float, default=None, help="Ngưỡng detector")


def _build_service(args: argparse.Namespace) -> RecognitionService:
    config = RuntimeConfig.from_env()
    changes: dict[str, object] = {}
    if args.backend is not None:
        changes["backend"] = args.backend
    if args.model is not None:
        changes["yolo_model_path"] = args.model
    if args.device is not None:
        changes["device"] = args.device
    if args.conf is not None:
        changes["detector_conf"] = args.conf
    return RecognitionService(config.with_overrides(**changes))


def _image_command(args: argparse.Namespace) -> None:
    frame = cv2.imread(str(args.input))
    if frame is None:
        raise SystemExit(f"Không đọc được ảnh: {args.input}")

    service = _build_service(args)
    result = service.recognize(frame)
    annotated = service.annotate(frame, result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), annotated):
        raise SystemExit(f"Không ghi được ảnh: {args.output}")

    payload = result.to_dict()
    payload["output_image"] = str(args.output)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _video_command(args: argparse.Namespace) -> None:
    service = _build_service(args)

    def progress(current: int, total: int) -> None:
        if total > 0:
            print(f"\rĐang xử lý: {current}/{total} ({current / total:.1%})", end="")
        else:
            print(f"\rĐang xử lý frame {current}", end="")

    events = process_video(
        args.input,
        args.output,
        service,
        process_every=args.process_every,
        progress_callback=progress,
    )
    print()
    csv_path = args.csv or args.output.with_suffix(".csv")
    write_events_csv(events, csv_path)
    print(
        json.dumps(
            {
                "output_video": str(args.output),
                "output_csv": str(csv_path),
                "tracks": events,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def _camera_command(args: argparse.Namespace) -> None:
    service = _build_service(args)
    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        raise SystemExit(f"Không mở được camera index {args.camera}")

    tracker = PlateTracker(min_text_votes=2)
    frame_index = 0
    print("Nhấn q trong cửa sổ camera để thoát.")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            result = service.recognize(frame)
            records = tracker.update(result.records, frame_index)
            cv2.imshow("License Plate Detection - press q to quit", draw_records(frame, records))
            frame_index += 1
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lpr", description="License plate detection and recognition"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    image = subparsers.add_parser("image", help="Nhận diện một ảnh")
    image.add_argument("input", type=Path)
    image.add_argument("-o", "--output", type=Path, default=Path("outputs/result.jpg"))
    image.add_argument("--json", type=Path, default=None)
    _add_runtime_arguments(image)
    image.set_defaults(handler=_image_command)

    video = subparsers.add_parser("video", help="Nhận diện và tracking video")
    video.add_argument("input", type=Path)
    video.add_argument("-o", "--output", type=Path, default=Path("outputs/result.mp4"))
    video.add_argument("--csv", type=Path, default=None)
    video.add_argument(
        "--process-every",
        type=int,
        default=1,
        help="Chạy model mỗi N frame; tăng để chạy nhanh hơn",
    )
    _add_runtime_arguments(video)
    video.set_defaults(handler=_video_command)

    camera = subparsers.add_parser("camera", help="Nhận diện webcam")
    camera.add_argument("--camera", type=int, default=0)
    _add_runtime_arguments(camera)
    camera.set_defaults(handler=_camera_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()

