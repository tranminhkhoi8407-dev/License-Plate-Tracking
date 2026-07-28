"""Internal data structures and JSON-safe serialization."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

BBox = tuple[int, int, int, int]


@dataclass(slots=True)
class PlateRecord:
    bbox: BBox
    detection_confidence: float
    text_raw: str = ""
    text_normalized: str = ""
    text_display: str = ""
    ocr_confidence: float = 0.0
    is_vietnamese_format: bool = False
    region: str | None = None
    track_id: int | None = None
    stable_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["bbox"] = list(self.bbox)
        return value


@dataclass(slots=True)
class RecognitionResult:
    records: list[PlateRecord] = field(default_factory=list)
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": len(self.records),
            "elapsed_ms": round(self.elapsed_ms, 2),
            "plates": [record.to_dict() for record in self.records],
        }

