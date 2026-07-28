import unittest

import cv2
import numpy as np

from license_plate_detection.schemas import PlateRecord
from license_plate_detection.speeding import (
    SpeedingConfig,
    SpeedLimitDetection,
    SpeedLimitPolicy,
    SpeedLimitState,
    SpeedSignDetector,
    VehicleDetection,
    VehicleSpeedTracker,
    associate_plates,
)


def vehicle(
    bbox: tuple[int, int, int, int],
    kind: str = "motorcycle",
) -> VehicleDetection:
    return VehicleDetection(
        bbox=bbox,
        confidence=0.9,
        vehicle_kind=kind,  # type: ignore[arg-type]
        source_class=kind,
    )


class SpeedLimitPolicyTest(unittest.TestCase):
    def test_sign_has_priority_over_vehicle_defaults(self) -> None:
        policy = SpeedLimitPolicy(
            SpeedingConfig(
                motorcycle_default_limit=60,
                car_default_limit=65,
            )
        )
        self.assertEqual(policy.resolve("motorcycle", 50), (50, "speed_sign"))
        self.assertEqual(policy.resolve("car", 50), (50, "speed_sign"))
        self.assertEqual(
            policy.resolve("motorcycle", None), (60, "default_motorcycle")
        )
        self.assertEqual(policy.resolve("car", None), (65, "default_car"))

    def test_manual_limit_has_highest_priority(self) -> None:
        policy = SpeedLimitPolicy(SpeedingConfig(manual_speed_limit=55))
        self.assertEqual(policy.resolve("car", 40), (55, "manual"))


class SpeedLimitStateTest(unittest.TestCase):
    def test_requires_repeated_sign_observations(self) -> None:
        state = SpeedLimitState(confirmations=2)
        detection = SpeedLimitDetection((0, 0, 50, 50), 50, 0.9)
        self.assertIsNone(state.update([detection]))
        self.assertEqual(state.update([detection]), 50)
        self.assertEqual(state.source, "speed_sign")


class VehicleSpeedTrackerTest(unittest.TestCase):
    def test_measures_speed_between_two_lines_and_flags_violation(self) -> None:
        config = SpeedingConfig(
            line_a_ratio=0.30,
            line_b_ratio=0.70,
            distance_meters=10,
            motorcycle_default_limit=60,
            tracker_iou_threshold=0.10,
        )
        tracker = VehicleSpeedTracker(config)
        policy = SpeedLimitPolicy(config)

        tracker.update(
            [vehicle((10, 0, 50, 20))],
            0,
            fps=25,
            frame_height=100,
            policy=policy,
            detected_limit=None,
        )
        tracker.update(
            [vehicle((10, 10, 50, 40))],
            10,
            fps=25,
            frame_height=100,
            policy=policy,
            detected_limit=None,
        )
        observations = tracker.update(
            [vehicle((10, 50, 50, 80))],
            20,
            fps=25,
            frame_height=100,
            policy=policy,
            detected_limit=None,
        )

        self.assertEqual(len(observations), 1)
        self.assertAlmostEqual(observations[0].speed_kmh or 0, 72.0, places=1)
        self.assertEqual(observations[0].speed_limit_kmh, 60)
        self.assertTrue(observations[0].is_speeding)

    def test_track_without_both_lines_is_not_marked_as_violation(self) -> None:
        config = SpeedingConfig(line_a_ratio=0.30, line_b_ratio=0.70)
        tracker = VehicleSpeedTracker(config)
        policy = SpeedLimitPolicy(config)
        observations = tracker.update(
            [vehicle((10, 0, 50, 20), "car")],
            0,
            fps=25,
            frame_height=100,
            policy=policy,
            detected_limit=None,
        )
        self.assertIsNone(observations[0].speed_kmh)
        self.assertIsNone(observations[0].is_speeding)


class AssociationTest(unittest.TestCase):
    def test_plate_is_attached_to_containing_vehicle(self) -> None:
        vehicles = [vehicle((0, 0, 200, 150), "car")]
        plates = [
            PlateRecord(
                bbox=(70, 100, 130, 125),
                detection_confidence=0.9,
                text_display="30A-123.45",
            )
        ]
        associate_plates(vehicles, plates)
        self.assertEqual(vehicles[0].plate_text, "30A-123.45")


class SpeedSignDetectorTest(unittest.TestCase):
    def test_reads_synthetic_red_circle_speed_sign(self) -> None:
        image = np.full((160, 160, 3), 255, dtype=np.uint8)
        cv2.circle(image, (80, 80), 68, (0, 0, 230), 12, cv2.LINE_AA)
        text = "60"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 2.4
        thickness = 5
        (width, height), _ = cv2.getTextSize(text, font, scale, thickness)
        cv2.putText(
            image,
            text,
            ((160 - width) // 2, (160 + height) // 2),
            font,
            scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA,
        )

        detections = SpeedSignDetector().detect(image)
        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0].limit_kmh, 60)
        self.assertGreater(detections[0].confidence, 0.7)


if __name__ == "__main__":
    unittest.main()
