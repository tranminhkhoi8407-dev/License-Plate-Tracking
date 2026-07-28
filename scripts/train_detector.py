"""Train or resume a one-class Ultralytics YOLO license-plate detector."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/license_plate.yaml")
    parser.add_argument(
        "--model",
        default="yolo11n.pt",
        help="Checkpoint pretrained để fine-tune, ví dụ yolo11n.pt",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=-1, help="-1 để YOLO tự chọn")
    parser.add_argument("--device", default="auto", help="auto, cpu, 0 hoặc 0,1")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--project", default="runs/license_plate")
    parser.add_argument("--name", default="yolo11n_v1")
    parser.add_argument("--cache", action="store_true")
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="last.pt của run bị gián đoạn",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.resume is not None:
        if not args.resume.is_file():
            raise SystemExit(f"Không tìm thấy checkpoint: {args.resume}")
        print(f"Resume từ {args.resume}")
        YOLO(str(args.resume)).train(resume=True)
        return

    device = None if args.device == "auto" else args.device
    model = YOLO(args.model)
    result = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        patience=args.patience,
        project=args.project,
        name=args.name,
        exist_ok=False,
        pretrained=True,
        optimizer="auto",
        seed=42,
        deterministic=True,
        amp=True,
        cos_lr=True,
        close_mosaic=10,
        cache=args.cache,
        # Conservative augmentations for small, rigid rectangular objects.
        hsv_h=0.015,
        hsv_s=0.55,
        hsv_v=0.35,
        degrees=7.0,
        translate=0.10,
        scale=0.35,
        shear=2.0,
        perspective=0.0005,
        flipud=0.0,
        fliplr=0.0,
        mosaic=0.7,
        mixup=0.0,
    )
    print(f"Hoàn tất. Kết quả được lưu tại: {result.save_dir}")
    best_weight = Path(result.save_dir) / "weights" / "best.pt"
    print(f"Weight tốt nhất thường ở: {best_weight}")


if __name__ == "__main__":
    main()
