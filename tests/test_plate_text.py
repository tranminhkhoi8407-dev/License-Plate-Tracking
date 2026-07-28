import unittest

from license_plate_detection.plate_text import (
    format_vietnamese_plate,
    looks_like_vietnamese_plate,
    normalize_plate_text,
)


class PlateTextTest(unittest.TestCase):
    def test_normalize_plate_text(self) -> None:
        self.assertEqual(normalize_plate_text(" 59-x1 123.45 "), "59X112345")
        self.assertEqual(normalize_plate_text(None), "")

    def test_format_common_car_plate(self) -> None:
        self.assertEqual(format_vietnamese_plate("30A12345"), "30A-123.45")

    def test_format_common_motorbike_plate(self) -> None:
        self.assertEqual(format_vietnamese_plate("59X112345"), "59X1-123.45")

    def test_format_special_series(self) -> None:
        self.assertEqual(format_vietnamese_plate("30LD12345"), "30LD-123.45")

    def test_shape_check_is_conservative(self) -> None:
        self.assertTrue(looks_like_vietnamese_plate("51G-123.45"))
        self.assertFalse(looks_like_vietnamese_plate("HELLO"))
        self.assertFalse(looks_like_vietnamese_plate("1A123"))


if __name__ == "__main__":
    unittest.main()
