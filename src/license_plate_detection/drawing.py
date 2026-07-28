"""OpenCV annotation helpers."""

from __future__ import annotations

import cv2
import numpy as np

from license_plate_detection.schemas import PlateRecord


def draw_records(frame: np.ndarray, records: list[PlateRecord]) -> np.ndarray:
    output = frame.copy()
    height, width = output.shape[:2]
    font_scale = min(0.9, max(0.45, width / 1400))

    for record in records:
        x1, y1, x2, y2 = record.bbox
        valid = record.is_vietnamese_format or bool(record.stable_text)
        color = (40, 210, 60) if valid else (0, 170, 255)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

        text = record.stable_text or record.text_display or "license_plate"
        if record.track_id is not None:
            text = f"#{record.track_id} {text}"
        confidence = record.ocr_confidence if record.text_normalized else record.detection_confidence
        label = f"{text} {confidence:.0%}"

        (label_width, label_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
        )
        label_y1 = max(0, y1 - label_height - baseline - 8)
        label_y2 = max(label_height + baseline + 8, y1)
        label_x2 = min(width, x1 + label_width + 10)
        cv2.rectangle(output, (x1, label_y1), (label_x2, label_y2), color, -1)
        cv2.putText(
            output,
            label,
            (x1 + 5, label_y2 - baseline - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (10, 10, 10),
            1,
            cv2.LINE_AA,
        )
    return output

