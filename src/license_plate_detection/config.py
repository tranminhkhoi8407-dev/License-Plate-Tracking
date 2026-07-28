"""Runtime configuration loaded from environment variables or CLI arguments."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{name} phải là số, nhưng nhận được {value!r}") from exc


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name} phải là số nguyên, nhưng nhận được {value!r}") from exc


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    """Settings shared by the web app, REST API and CLI."""

    backend: str = "fastalpr"
    device: str = "auto"
    detector_conf: float = 0.40
    iou_threshold: float = 0.45
    detector_model: str = "yolo-v9-t-384-license-plate-end2end"
    ocr_model: str = "cct-xs-v2-global-model"
    yolo_model_path: Path = Path("models/best.pt")
    image_size: int = 640
    crop_padding: float = 0.08

    @classmethod
    def from_env(cls) -> "RuntimeConfig":
        return cls(
            backend=os.getenv("LPR_BACKEND", "fastalpr").strip().lower(),
            device=os.getenv("LPR_DEVICE", "auto").strip(),
            detector_conf=_env_float("LPR_DETECTOR_CONF", 0.40),
            iou_threshold=_env_float("LPR_IOU_THRESHOLD", 0.45),
            detector_model=os.getenv(
                "LPR_DETECTOR_MODEL", "yolo-v9-t-384-license-plate-end2end"
            ).strip(),
            ocr_model=os.getenv("LPR_OCR_MODEL", "cct-xs-v2-global-model").strip(),
            yolo_model_path=Path(os.getenv("LPR_YOLO_MODEL_PATH", "models/best.pt")),
            image_size=_env_int("LPR_IMAGE_SIZE", 640),
            crop_padding=_env_float("LPR_CROP_PADDING", 0.08),
        ).validated()

    def with_overrides(self, **changes: object) -> "RuntimeConfig":
        return replace(self, **changes).validated()

    def validated(self) -> "RuntimeConfig":
        if self.backend not in {"fastalpr", "yolo"}:
            raise ValueError("backend phải là 'fastalpr' hoặc 'yolo'")
        if not 0.0 < self.detector_conf < 1.0:
            raise ValueError("detector_conf phải nằm trong khoảng (0, 1)")
        if not 0.0 < self.iou_threshold < 1.0:
            raise ValueError("iou_threshold phải nằm trong khoảng (0, 1)")
        if not 0.0 <= self.crop_padding <= 0.5:
            raise ValueError("crop_padding phải nằm trong khoảng [0, 0.5]")
        if self.image_size < 128:
            raise ValueError("image_size phải >= 128")
        return self

