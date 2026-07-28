import unittest
from pathlib import Path

from license_plate_detection.config import RuntimeConfig


class ConfigTest(unittest.TestCase):
    def test_valid_config(self) -> None:
        config = RuntimeConfig(
            backend="yolo", yolo_model_path=Path("best.pt")
        ).validated()
        self.assertEqual(config.backend, "yolo")

    def test_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            RuntimeConfig(detector_conf=1.2).validated()

    def test_override_keeps_immutability(self) -> None:
        original = RuntimeConfig()
        changed = original.with_overrides(device="cpu")
        self.assertEqual(original.device, "auto")
        self.assertEqual(changed.device, "cpu")


if __name__ == "__main__":
    unittest.main()
