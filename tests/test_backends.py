import sys
import types
import unittest
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np

from license_plate_detection.backends import FastAlprBackend
from license_plate_detection.config import RuntimeConfig


@dataclass
class FakeBox:
    x1: int = 10
    y1: int = 20
    x2: int = 110
    y2: int = 60


@dataclass
class FakeDetection:
    bounding_box: FakeBox
    confidence: float = 0.91


@dataclass
class FakeOcr:
    text: str = "30A12345"
    confidence: tuple[float, ...] = (0.8, 0.9)
    region: str | None = "vn"


@dataclass
class FakeResult:
    detection: FakeDetection
    ocr: FakeOcr


class FakeAlprModel:
    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs

    def predict(self, frame: np.ndarray) -> list[FakeResult]:
        return [FakeResult(FakeDetection(FakeBox()), FakeOcr())]


class BackendTest(unittest.TestCase):
    def test_fastalpr_result_is_mapped_to_project_schema(self) -> None:
        fake_module = types.ModuleType("fast_alpr")
        fake_module.ALPR = FakeAlprModel  # type: ignore[attr-defined]

        with patch.dict(sys.modules, {"fast_alpr": fake_module}):
            backend = FastAlprBackend(RuntimeConfig())
            records = backend.infer(np.zeros((100, 200, 3), dtype=np.uint8))

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].bbox, (10, 20, 110, 60))
        self.assertAlmostEqual(records[0].detection_confidence, 0.91)
        self.assertAlmostEqual(records[0].ocr_confidence, 0.85)
        self.assertEqual(records[0].text_display, "30A-123.45")
        self.assertTrue(records[0].is_vietnamese_format)

    def test_empty_frame_is_rejected(self) -> None:
        fake_module = types.ModuleType("fast_alpr")
        fake_module.ALPR = FakeAlprModel  # type: ignore[attr-defined]

        with patch.dict(sys.modules, {"fast_alpr": fake_module}):
            backend = FastAlprBackend(RuntimeConfig())
            with self.assertRaises(ValueError):
                backend.infer(np.array([], dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
