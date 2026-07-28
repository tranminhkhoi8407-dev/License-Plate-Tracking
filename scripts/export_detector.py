"""Export a custom YOLO detector to ONNX for deployment."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, help="Đường dẫn best.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--half", action="store_true", help="FP16; cần phần cứng hỗ trợ")
    parser.add_argument("--dynamic", action="store_true", help="Dynamic input shape")
    args = parser.parse_args()

    if not args.weights.is_file():
        raise SystemExit(f"Không tìm thấy weight: {args.weights}")
    exported = YOLO(str(args.weights)).export(
        format="onnx",
        imgsz=args.imgsz,
        simplify=True,
        dynamic=args.dynamic,
        half=args.half,
        opset=17,
    )
    print(f"Đã export: {exported}")


if __name__ == "__main__":
    main()

