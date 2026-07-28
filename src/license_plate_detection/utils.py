"""Small helpers that do not own model state."""

from __future__ import annotations

from collections.abc import Iterable
from statistics import mean
from typing import Any


def mean_confidence(value: Any) -> float:
    if value is None:
        return 0.0
    if isinstance(value, (list, tuple)):
        numeric = [float(item) for item in value if item is not None]
        return float(mean(numeric)) if numeric else 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def first_attribute(obj: Any, names: Iterable[str], default: Any = None) -> Any:
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    return default


def clamp_bbox(
    bbox: tuple[int, int, int, int], width: int, height: int
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    return (
        max(0, min(int(x1), width - 1)),
        max(0, min(int(y1), height - 1)),
        max(1, min(int(x2), width)),
        max(1, min(int(y2), height)),
    )


def pad_bbox(
    bbox: tuple[int, int, int, int],
    width: int,
    height: int,
    fraction: float,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    pad_x = int((x2 - x1) * fraction)
    pad_y = int((y2 - y1) * fraction)
    return clamp_bbox((x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y), width, height)

