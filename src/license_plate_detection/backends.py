"""Inference backends.

`FastAlprBackend` works out of the box with optimized ONNX models.
`YoloBackend` uses a custom Ultralytics detector and the same plate OCR model.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from license_plate_detection.config import RuntimeConfig
from license_plate_detection.plate_text import (
    format_vietnamese_plate,
    looks_like_vietnamese_plate,
    normalize_plate_text,
)
from license_plate_detection.schemas import PlateRecord
from license_plate_detection.utils import (
    clamp_bbox,
    first_attribute,
    mean_confidence,
    pad_bbox,
)


class RecognitionBackend(ABC):
    @abstractmethod
    def infer(self, frame: np.ndarray) -> list[PlateRecord]:
        """Return all plate detections for one BGR frame."""


def _record(
    bbox: tuple[int, int, int, int],
    detection_confidence: float,
    text: str = "",
    ocr_confidence: float = 0.0,
    region: str | None = None,
) -> PlateRecord:
    normalized = normalize_plate_text(text)
    return PlateRecord(
        bbox=bbox,
        detection_confidence=max(0.0, min(1.0, float(detection_confidence))),
        text_raw=text or "",
        text_normalized=normalized,
        text_display=format_vietnamese_plate(normalized),
        ocr_confidence=max(0.0, min(1.0, float(ocr_confidence))),
        is_vietnamese_format=looks_like_vietnamese_plate(normalized),
        region=region,
    )


class FastAlprBackend(RecognitionBackend):
    """Pretrained detector + OCR from FastALPR 0.4."""

    def __init__(self, config: RuntimeConfig) -> None:
        try:
            from fast_alpr import ALPR
        except ImportError as exc:
            raise RuntimeError(
                "Thiếu FastALPR. Hãy chạy: pip install -e '.[all]'"
            ) from exc

        ocr_device = config.device if config.device in {"auto", "cpu", "cuda"} else "auto"
        self._model = ALPR(
            detector_model=config.detector_model,
            detector_conf_thresh=config.detector_conf,
            ocr_model=config.ocr_model,
            ocr_device=ocr_device,
        )

    def infer(self, frame: np.ndarray) -> list[PlateRecord]:
        if frame is None or frame.size == 0:
            raise ValueError("Frame rỗng hoặc không hợp lệ")

        height, width = frame.shape[:2]
        records: list[PlateRecord] = []
        for result in self._model.predict(frame):
            detection = result.detection
            box = detection.bounding_box
            bbox = clamp_bbox(
                (int(box.x1), int(box.y1), int(box.x2), int(box.y2)),
                width,
                height,
            )
            det_conf = mean_confidence(
                first_attribute(detection, ("confidence", "score", "conf"), 0.0)
            )

            ocr = result.ocr
            text = getattr(ocr, "text", "") if ocr is not None else ""
            ocr_conf = mean_confidence(getattr(ocr, "confidence", 0.0))
            region = getattr(ocr, "region", None) if ocr is not None else None
            records.append(_record(bbox, det_conf, text, ocr_conf, region))
        return records


class YoloBackend(RecognitionBackend):
    """Custom Ultralytics YOLO detector with FastALPR's OCR model."""

    def __init__(self, config: RuntimeConfig) -> None:
        model_path = Path(config.yolo_model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Không tìm thấy YOLO weight: {model_path}. "
                "Hãy train model hoặc chọn backend fastalpr."
            )
        try:
            from fast_alpr.default_ocr import DefaultOCR
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Backend YOLO cần Ultralytics. Hãy chạy: pip install -e '.[all]'"
            ) from exc

        self._config = config
        self._detector = YOLO(str(model_path))
        ocr_device = config.device if config.device in {"auto", "cpu", "cuda"} else "auto"
        self._ocr = DefaultOCR(hub_ocr_model=config.ocr_model, device=ocr_device)

    def infer(self, frame: np.ndarray) -> list[PlateRecord]:
        if frame is None or frame.size == 0:
            raise ValueError("Frame rỗng hoặc không hợp lệ")

        device: str | int | None = None if self._config.device == "auto" else self._config.device
        predictions = self._detector.predict(
            source=frame,
            conf=self._config.detector_conf,
            iou=self._config.iou_threshold,
            imgsz=self._config.image_size,
            device=device,
            verbose=False,
        )

        height, width = frame.shape[:2]
        records: list[PlateRecord] = []
        for prediction in predictions:
            boxes: Any = prediction.boxes
            if boxes is None:
                continue
            xyxy = boxes.xyxy.detach().cpu().numpy()
            confidences = boxes.conf.detach().cpu().numpy()
            for coords, confidence in zip(xyxy, confidences, strict=True):
                bbox = clamp_bbox(tuple(int(value) for value in coords), width, height)
                crop_box = pad_bbox(
                    bbox, width, height, fraction=self._config.crop_padding
                )
                x1, y1, x2, y2 = crop_box
                crop = frame[y1:y2, x1:x2]
                ocr = self._ocr.predict(crop) if crop.size else None
                text = getattr(ocr, "text", "") if ocr is not None else ""
                ocr_conf = mean_confidence(getattr(ocr, "confidence", 0.0))
                region = getattr(ocr, "region", None) if ocr is not None else None
                records.append(
                    _record(bbox, float(confidence), text, ocr_conf, region)
                )
        return records


def build_backend(config: RuntimeConfig) -> RecognitionBackend:
    if config.backend == "fastalpr":
        return FastAlprBackend(config)
    if config.backend == "yolo":
        return YoloBackend(config)
    raise ValueError(f"Backend không được hỗ trợ: {config.backend}")

