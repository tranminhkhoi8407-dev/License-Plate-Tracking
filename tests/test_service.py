import unittest

import numpy as np

from license_plate_detection.backends import RecognitionBackend
from license_plate_detection.config import RuntimeConfig
from license_plate_detection.schemas import PlateRecord
from license_plate_detection.service import RecognitionService


class FakeBackend(RecognitionBackend):
    def infer(self, frame: np.ndarray) -> list[PlateRecord]:
        assert frame.shape == (100, 200, 3)
        return [
            PlateRecord(
                bbox=(10, 20, 100, 50),
                detection_confidence=0.9,
                text_normalized="30A12345",
                text_display="30A-123.45",
            )
        ]


class ServiceTest(unittest.TestCase):
    def test_service_with_fake_backend(self) -> None:
        service = RecognitionService(RuntimeConfig(), backend=FakeBackend())
        result = service.recognize(np.zeros((100, 200, 3), dtype=np.uint8))
        self.assertEqual(result.records[0].text_display, "30A-123.45")
        self.assertGreaterEqual(result.elapsed_ms, 0)
        self.assertEqual(result.to_dict()["count"], 1)


if __name__ == "__main__":
    unittest.main()
