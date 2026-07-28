import unittest

from license_plate_detection.schemas import PlateRecord
from license_plate_detection.tracking import PlateTracker, bbox_iou


def record(
    bbox: tuple[int, int, int, int],
    text: str,
    det: float = 0.9,
    ocr: float = 0.8,
) -> PlateRecord:
    return PlateRecord(
        bbox=bbox,
        detection_confidence=det,
        text_raw=text,
        text_normalized=text,
        text_display=text,
        ocr_confidence=ocr,
    )


class TrackerTest(unittest.TestCase):
    def test_bbox_iou(self) -> None:
        self.assertAlmostEqual(
            bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0
        )
        self.assertEqual(bbox_iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)

    def test_tracker_reuses_id_and_votes_text(self) -> None:
        tracker = PlateTracker(iou_threshold=0.2, min_text_votes=2)
        first = tracker.update([record((10, 10, 110, 50), "30A12345")], 0)
        second = tracker.update([record((12, 11, 112, 51), "30A12345")], 1)

        self.assertEqual(first[0].track_id, 1)
        self.assertEqual(second[0].track_id, 1)
        self.assertEqual(first[0].stable_text, "")
        self.assertEqual(second[0].stable_text, "30A-123.45")

    def test_tracker_separates_non_overlapping_plates(self) -> None:
        tracker = PlateTracker(iou_threshold=0.2)
        output = tracker.update(
            [
                record((0, 0, 50, 20), "30A12345"),
                record((200, 200, 260, 225), "59X112345"),
            ],
            0,
        )
        self.assertEqual({item.track_id for item in output}, {1, 2})

    def test_tracker_finishes_expired_track(self) -> None:
        tracker = PlateTracker(max_age_frames=2, min_text_votes=1)
        tracker.update([record((0, 0, 50, 20), "30A12345")], 0)
        tracker.update([], 3)
        events = tracker.finish()
        self.assertEqual(events[0]["plate"], "30A-123.45")
        self.assertEqual(events[0]["first_frame"], 0)
        self.assertEqual(events[0]["last_frame"], 0)


if __name__ == "__main__":
    unittest.main()
