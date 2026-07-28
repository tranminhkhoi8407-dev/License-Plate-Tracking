"""Vehicle speed estimation and configurable speeding alerts.

Speed is measured from the time a tracked vehicle takes to cross two horizontal
calibration lines. The distance between the lines must be measured at the real
camera location; a still image alone cannot provide vehicle speed.
"""

from __future__ import annotations

import math
import re
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from license_plate_detection.schemas import BBox, PlateRecord
from license_plate_detection.tracking import bbox_iou
from license_plate_detection.utils import clamp_bbox

VehicleKind = Literal["motorcycle", "car"]
EventValue = bool | int | float | str

_VEHICLE_NAMES: dict[str, VehicleKind] = {
    "motorcycle": "motorcycle",
    "motorbike": "motorcycle",
    "motor cycle": "motorcycle",
    "xe may": "motorcycle",
    "car": "car",
    "bus": "car",
    "truck": "car",
    "van": "car",
    "automobile": "car",
}
_VALID_SIGN_LIMITS = frozenset(range(10, 121, 10))
_LIMIT_PATTERN = re.compile(r"(?<!\d)(10|20|30|40|50|60|70|80|90|100|110|120)(?!\d)")


@dataclass(frozen=True, slots=True)
class SpeedingConfig:
    """Configuration for vehicle detection, speed measurement, and alert rules."""

    vehicle_model: str = "models/yolo11n.pt"
    speed_sign_model: str | None = None
    device: str = "auto"
    vehicle_confidence: float = 0.35
    image_size: int = 640
    line_a_ratio: float = 0.40
    line_b_ratio: float = 0.72
    distance_meters: float = 10.0
    motorcycle_default_limit: float = 60.0
    car_default_limit: float = 65.0
    manual_speed_limit: float | None = None
    sign_confirmations: int = 2
    tracker_iou_threshold: float = 0.10
    tracker_max_age_frames: int = 30
    max_valid_speed_kmh: float = 250.0

    def validated(self) -> SpeedingConfig:
        if not 0.0 < self.vehicle_confidence < 1.0:
            raise ValueError("vehicle_confidence phải nằm trong khoảng (0, 1)")
        if self.image_size < 128:
            raise ValueError("image_size phải >= 128")
        if not 0.0 <= self.line_a_ratio <= 1.0:
            raise ValueError("line_a_ratio phải nằm trong khoảng [0, 1]")
        if not 0.0 <= self.line_b_ratio <= 1.0:
            raise ValueError("line_b_ratio phải nằm trong khoảng [0, 1]")
        if abs(self.line_a_ratio - self.line_b_ratio) < 0.05:
            raise ValueError("Hai vạch đo tốc độ phải cách nhau ít nhất 5% chiều cao ảnh")
        if self.distance_meters <= 0:
            raise ValueError("distance_meters phải > 0")
        if self.motorcycle_default_limit <= 0 or self.car_default_limit <= 0:
            raise ValueError("Ngưỡng tốc độ mặc định phải > 0")
        if self.manual_speed_limit is not None and self.manual_speed_limit <= 0:
            raise ValueError("manual_speed_limit phải > 0")
        if self.sign_confirmations < 1:
            raise ValueError("sign_confirmations phải >= 1")
        if not 0.0 < self.tracker_iou_threshold < 1.0:
            raise ValueError("tracker_iou_threshold phải nằm trong khoảng (0, 1)")
        if self.tracker_max_age_frames < 1:
            raise ValueError("tracker_max_age_frames phải >= 1")
        if self.max_valid_speed_kmh <= 0:
            raise ValueError("max_valid_speed_kmh phải > 0")
        return self


@dataclass(slots=True)
class VehicleDetection:
    bbox: BBox
    confidence: float
    vehicle_kind: VehicleKind
    source_class: str
    plate_text: str = ""

    @property
    def anchor(self) -> tuple[float, float]:
        """Bottom-center point, which best approximates contact with the road."""

        x1, _, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, float(y2))


@dataclass(frozen=True, slots=True)
class SpeedLimitDetection:
    bbox: BBox
    limit_kmh: int
    confidence: float
    source: str = "red_circle_ocr"


@dataclass(frozen=True, slots=True)
class VehicleObservation:
    track_id: int
    bbox: BBox
    vehicle_kind: VehicleKind
    confidence: float
    plate: str
    speed_kmh: float | None
    speed_limit_kmh: float
    limit_source: str
    is_speeding: bool | None
    measurement_status: str

    @property
    def over_by_kmh(self) -> float:
        if self.speed_kmh is None:
            return 0.0
        return max(0.0, self.speed_kmh - self.speed_limit_kmh)


@dataclass(frozen=True, slots=True)
class SpeedFrameResult:
    vehicles: list[VehicleObservation]
    speed_signs: list[SpeedLimitDetection]
    detected_speed_limit: float | None
    limit_source: str


@dataclass(slots=True)
class _VehicleTrack:
    track_id: int
    bbox: BBox
    vehicle_kind: VehicleKind
    first_frame: int
    last_frame: int
    hits: int = 0
    confidence_sum: float = 0.0
    plate_counts: Counter[str] = field(default_factory=Counter)
    crossings: dict[str, float] = field(default_factory=dict)
    previous_frame: int | None = None
    previous_anchor: tuple[float, float] | None = None
    speed_kmh: float | None = None
    measurement_status: str = "waiting_for_two_lines"
    speed_limit_kmh: float = 0.0
    limit_source: str = ""

    @property
    def plate(self) -> str:
        if not self.plate_counts:
            return ""
        return self.plate_counts.most_common(1)[0][0]

    @property
    def is_speeding(self) -> bool | None:
        if self.speed_kmh is None:
            return None
        return self.speed_kmh > self.speed_limit_kmh

    def update_limit(self, limit_kmh: float, source: str) -> None:
        self.speed_limit_kmh = float(limit_kmh)
        self.limit_source = source

    def add(
        self,
        detection: VehicleDetection,
        frame_index: int,
        *,
        fps: float,
        frame_height: int,
        config: SpeedingConfig,
    ) -> None:
        previous_frame = self.previous_frame
        previous_anchor = self.previous_anchor
        current_anchor = detection.anchor

        self.bbox = detection.bbox
        self.last_frame = frame_index
        self.hits += 1
        self.confidence_sum += detection.confidence
        if detection.plate_text:
            self.plate_counts[detection.plate_text] += 1

        if previous_frame is not None and previous_anchor is not None:
            line_positions = {
                "a": config.line_a_ratio * frame_height,
                "b": config.line_b_ratio * frame_height,
            }
            for key, line_y in line_positions.items():
                if key in self.crossings:
                    continue
                crossing_frame = _interpolated_crossing_frame(
                    previous_frame,
                    previous_anchor[1],
                    frame_index,
                    current_anchor[1],
                    line_y,
                )
                if crossing_frame is not None:
                    self.crossings[key] = crossing_frame

            if "a" in self.crossings and "b" in self.crossings and self.speed_kmh is None:
                elapsed_frames = abs(self.crossings["b"] - self.crossings["a"])
                if elapsed_frames > 0 and fps > 0:
                    measured = config.distance_meters / (elapsed_frames / fps) * 3.6
                    if 0.0 < measured <= config.max_valid_speed_kmh:
                        self.speed_kmh = measured
                        self.measurement_status = "measured"
                    else:
                        self.measurement_status = "invalid_speed_outlier"

        self.previous_frame = frame_index
        self.previous_anchor = current_anchor

    def observation(self) -> VehicleObservation:
        return VehicleObservation(
            track_id=self.track_id,
            bbox=self.bbox,
            vehicle_kind=self.vehicle_kind,
            confidence=self.confidence_sum / max(1, self.hits),
            plate=self.plate,
            speed_kmh=self.speed_kmh,
            speed_limit_kmh=self.speed_limit_kmh,
            limit_source=self.limit_source,
            is_speeding=self.is_speeding,
            measurement_status=self.measurement_status,
        )

    def event(self) -> dict[str, EventValue]:
        speed = round(self.speed_kmh, 2) if self.speed_kmh is not None else ""
        over_by = (
            round(max(0.0, self.speed_kmh - self.speed_limit_kmh), 2)
            if self.speed_kmh is not None
            else ""
        )
        return {
            "track_id": self.track_id,
            "vehicle_type": self.vehicle_kind,
            "plate": self.plate,
            "speed_kmh": speed,
            "speed_limit_kmh": round(self.speed_limit_kmh, 2),
            "over_by_kmh": over_by,
            "violation": bool(self.is_speeding),
            "measurement_status": self.measurement_status,
            "limit_source": self.limit_source,
            "first_frame": self.first_frame,
            "last_frame": self.last_frame,
            "hits": self.hits,
            "mean_vehicle_confidence": round(
                self.confidence_sum / max(1, self.hits), 4
            ),
        }


def _interpolated_crossing_frame(
    previous_frame: int,
    previous_y: float,
    current_frame: int,
    current_y: float,
    line_y: float,
) -> float | None:
    if previous_y == current_y:
        return None
    previous_side = previous_y - line_y
    current_side = current_y - line_y
    if previous_side * current_side > 0:
        return None
    ratio = (line_y - previous_y) / (current_y - previous_y)
    if not 0.0 <= ratio <= 1.0:
        return None
    return previous_frame + ratio * (current_frame - previous_frame)


class SpeedLimitPolicy:
    """Resolve a sign/manual/default limit for each supported vehicle kind."""

    def __init__(self, config: SpeedingConfig) -> None:
        self.config = config.validated()

    def resolve(
        self, vehicle_kind: VehicleKind, detected_limit: float | None
    ) -> tuple[float, str]:
        if self.config.manual_speed_limit is not None:
            return self.config.manual_speed_limit, "manual"
        if detected_limit is not None:
            return detected_limit, "speed_sign"
        if vehicle_kind == "motorcycle":
            return self.config.motorcycle_default_limit, "default_motorcycle"
        return self.config.car_default_limit, "default_car"


class SpeedLimitState:
    """Debounce sign OCR results and retain the last confirmed road limit."""

    def __init__(self, confirmations: int = 2, manual_limit: float | None = None) -> None:
        if confirmations < 1:
            raise ValueError("confirmations phải >= 1")
        self.confirmations = confirmations
        self.manual_limit = manual_limit
        self._counts: Counter[int] = Counter()
        self._confidence_sums: dict[int, float] = defaultdict(float)
        self._active_limit: float | None = manual_limit

    @property
    def active_limit(self) -> float | None:
        return self._active_limit

    @property
    def source(self) -> str:
        if self.manual_limit is not None:
            return "manual"
        return "speed_sign" if self._active_limit is not None else "vehicle_defaults"

    def update(self, detections: list[SpeedLimitDetection]) -> float | None:
        if self.manual_limit is not None:
            return self._active_limit

        # Count one vote per distinct value per frame, using the strongest box.
        strongest: dict[int, float] = {}
        for detection in detections:
            strongest[detection.limit_kmh] = max(
                strongest.get(detection.limit_kmh, 0.0), detection.confidence
            )
        for limit, confidence in strongest.items():
            self._counts[limit] += 1
            self._confidence_sums[limit] += confidence

        eligible = [
            limit for limit, count in self._counts.items() if count >= self.confirmations
        ]
        if eligible:
            self._active_limit = float(
                max(
                    eligible,
                    key=lambda value: (
                        self._counts[value],
                        self._confidence_sums[value],
                        value,
                    ),
                )
            )
        return self._active_limit


class VehicleDetector:
    """Ultralytics detector restricted to motorcycles and automobile classes."""

    def __init__(
        self,
        model: str,
        *,
        confidence: float = 0.35,
        image_size: int = 640,
        device: str = "auto",
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Tính năng tốc độ cần Ultralytics. Hãy chạy: "
                "python -m pip install -e '.[all]'"
            ) from exc

        self.model_name = model
        self.confidence = confidence
        self.image_size = image_size
        self.device = device
        self._model = YOLO(model)
        self._lock = threading.Lock()

    def detect(self, frame: np.ndarray) -> list[VehicleDetection]:
        if frame is None or frame.size == 0:
            raise ValueError("Frame rỗng hoặc không hợp lệ")
        device: str | int | None = None if self.device == "auto" else self.device
        with self._lock:
            predictions = self._model.predict(
                source=frame,
                conf=self.confidence,
                imgsz=self.image_size,
                device=device,
                verbose=False,
            )

        height, width = frame.shape[:2]
        detections: list[VehicleDetection] = []
        for prediction in predictions:
            boxes: Any = prediction.boxes
            if boxes is None:
                continue
            names = prediction.names
            xyxy = boxes.xyxy.detach().cpu().numpy()
            confidences = boxes.conf.detach().cpu().numpy()
            class_ids = boxes.cls.detach().cpu().numpy().astype(int)
            for coords, confidence, class_id in zip(
                xyxy, confidences, class_ids, strict=True
            ):
                class_name = str(names[int(class_id)]).strip().lower()
                vehicle_kind = _VEHICLE_NAMES.get(class_name)
                if vehicle_kind is None:
                    continue
                detections.append(
                    VehicleDetection(
                        bbox=clamp_bbox(
                            tuple(int(value) for value in coords), width, height
                        ),
                        confidence=float(confidence),
                        vehicle_kind=vehicle_kind,
                        source_class=class_name,
                    )
                )
        return detections


class SpeedSignDetector:
    """Detect circular red speed signs and read their numeric value.

    A custom Ultralytics model can be supplied for stronger sign localization or
    direct class labels such as ``speed_limit_60``. Without one, OpenCV detects
    red circular candidates and performs lightweight digit template matching.
    """

    def __init__(
        self,
        model: str | None = None,
        *,
        device: str = "auto",
        confidence: float = 0.30,
        image_size: int = 640,
    ) -> None:
        self.model_name = model
        self.device = device
        self.confidence = confidence
        self.image_size = image_size
        self._model: Any | None = None
        self._lock = threading.Lock()
        if model:
            model_path = Path(model)
            if not model_path.is_file():
                raise FileNotFoundError(
                    f"Không tìm thấy model biển báo tốc độ: {model_path}"
                )
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise RuntimeError(
                    "Model biển báo YOLO cần Ultralytics. Hãy chạy: "
                    "python -m pip install -e '.[all]'"
                ) from exc
            self._model = YOLO(str(model_path))
        self._templates = _build_digit_templates()

    def detect(self, frame: np.ndarray) -> list[SpeedLimitDetection]:
        if frame is None or frame.size == 0:
            raise ValueError("Frame rỗng hoặc không hợp lệ")
        detections: list[SpeedLimitDetection] = []
        if self._model is not None:
            detections.extend(self._detect_with_model(frame))
        detections.extend(self._detect_red_circles(frame))
        return _deduplicate_signs(detections)

    def _detect_with_model(self, frame: np.ndarray) -> list[SpeedLimitDetection]:
        device: str | int | None = None if self.device == "auto" else self.device
        with self._lock:
            predictions = self._model.predict(
                source=frame,
                conf=self.confidence,
                imgsz=self.image_size,
                device=device,
                verbose=False,
            )
        height, width = frame.shape[:2]
        output: list[SpeedLimitDetection] = []
        for prediction in predictions:
            boxes: Any = prediction.boxes
            if boxes is None:
                continue
            names = prediction.names
            xyxy = boxes.xyxy.detach().cpu().numpy()
            confidences = boxes.conf.detach().cpu().numpy()
            class_ids = boxes.cls.detach().cpu().numpy().astype(int)
            for coords, confidence, class_id in zip(
                xyxy, confidences, class_ids, strict=True
            ):
                class_name = str(names[int(class_id)]).strip().lower()
                match = _LIMIT_PATTERN.search(class_name)
                bbox = clamp_bbox(
                    tuple(int(value) for value in coords), width, height
                )
                if match:
                    output.append(
                        SpeedLimitDetection(
                            bbox=bbox,
                            limit_kmh=int(match.group(1)),
                            confidence=float(confidence),
                            source="sign_model_class",
                        )
                    )
                    continue
                if not any(
                    token in class_name
                    for token in ("speed", "limit", "maximum", "toc do", "max")
                ):
                    continue
                x1, y1, x2, y2 = bbox
                value, ocr_confidence = self.read_limit(frame[y1:y2, x1:x2])
                if value is not None:
                    output.append(
                        SpeedLimitDetection(
                            bbox=bbox,
                            limit_kmh=value,
                            confidence=float(confidence) * ocr_confidence,
                            source="sign_model_plus_ocr",
                        )
                    )
        return output

    def _detect_red_circles(self, frame: np.ndarray) -> list[SpeedLimitDetection]:
        height, width = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_red = cv2.inRange(hsv, (0, 70, 55), (12, 255, 255))
        upper_red = cv2.inRange(hsv, (165, 70, 55), (180, 255, 255))
        red = cv2.bitwise_or(lower_red, upper_red)
        red = cv2.morphologyEx(
            red, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        minimum_side = max(16, int(min(height, width) * 0.018))
        maximum_side = int(min(height, width) * 0.98)
        output: list[SpeedLimitDetection] = []

        for contour in contours:
            x, y, box_width, box_height = cv2.boundingRect(contour)
            if (
                min(box_width, box_height) < minimum_side
                or max(box_width, box_height) > maximum_side
            ):
                continue
            aspect = box_width / max(1, box_height)
            if not 0.72 <= aspect <= 1.28:
                continue
            contour_area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            if perimeter <= 0:
                continue
            circularity = 4.0 * math.pi * contour_area / (perimeter * perimeter)
            if circularity < 0.35:
                continue

            pad = max(2, int(max(box_width, box_height) * 0.08))
            bbox = clamp_bbox(
                (x - pad, y - pad, x + box_width + pad, y + box_height + pad),
                width,
                height,
            )
            x1, y1, x2, y2 = bbox
            crop = frame[y1:y2, x1:x2]
            value, ocr_confidence = self.read_limit(crop)
            if value is None:
                continue
            shape_confidence = min(1.0, max(0.0, circularity))
            output.append(
                SpeedLimitDetection(
                    bbox=bbox,
                    limit_kmh=value,
                    confidence=0.45 * shape_confidence + 0.55 * ocr_confidence,
                    source="red_circle_ocr",
                )
            )
        return output

    def read_limit(self, crop: np.ndarray) -> tuple[int | None, float]:
        """Read a supported speed value from an already-cropped sign image."""

        if crop is None or crop.size == 0:
            return None, 0.0
        height, width = crop.shape[:2]
        margin_x = max(1, int(width * 0.17))
        margin_y = max(1, int(height * 0.17))
        inner = crop[margin_y : height - margin_y, margin_x : width - margin_x]
        if inner.size == 0:
            return None, 0.0

        hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        # Remove colored ring fragments; black digits have low saturation.
        binary[hsv[:, :, 1] > 85] = 0
        binary = cv2.morphologyEx(
            binary, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8)
        )

        components = _digit_components(binary)
        if not 2 <= len(components) <= 3:
            return None, 0.0

        digits: list[str] = []
        scores: list[float] = []
        for component in components:
            digit, score = _classify_digit(component, self._templates)
            if digit is None:
                return None, 0.0
            digits.append(digit)
            scores.append(score)

        value = int("".join(digits))
        confidence = float(sum(scores) / len(scores))
        if value not in _VALID_SIGN_LIMITS or confidence < 0.36:
            return None, confidence
        return value, confidence


class VehicleSpeedTracker:
    """Greedy IoU/centroid tracker with two-line speed measurement."""

    def __init__(self, config: SpeedingConfig) -> None:
        self.config = config.validated()
        self._tracks: dict[int, _VehicleTrack] = {}
        self._finished: list[_VehicleTrack] = []
        self._next_id = 1

    def update(
        self,
        detections: list[VehicleDetection],
        frame_index: int,
        *,
        fps: float,
        frame_height: int,
        policy: SpeedLimitPolicy,
        detected_limit: float | None,
    ) -> list[VehicleObservation]:
        self._expire(frame_index)
        unmatched_detections = set(range(len(detections)))
        unmatched_tracks = set(self._tracks)
        candidates: list[tuple[float, int, int]] = []

        for track_id, track in self._tracks.items():
            for detection_index, detection in enumerate(detections):
                if detection.vehicle_kind != track.vehicle_kind:
                    continue
                iou = bbox_iou(track.bbox, detection.bbox)
                distance = _anchor_distance(track.bbox, detection.bbox)
                max_distance = _matching_distance(track.bbox, detection.bbox)
                if iou < self.config.tracker_iou_threshold and distance > max_distance:
                    continue
                distance_score = max(0.0, 1.0 - distance / max_distance)
                candidates.append(
                    (0.75 * iou + 0.25 * distance_score, track_id, detection_index)
                )

        for _, track_id, detection_index in sorted(candidates, reverse=True):
            if track_id not in unmatched_tracks or detection_index not in unmatched_detections:
                continue
            track = self._tracks[track_id]
            detection = detections[detection_index]
            limit, source = policy.resolve(track.vehicle_kind, detected_limit)
            track.update_limit(limit, source)
            track.add(
                detection,
                frame_index,
                fps=fps,
                frame_height=frame_height,
                config=self.config,
            )
            unmatched_tracks.remove(track_id)
            unmatched_detections.remove(detection_index)

        for detection_index in sorted(unmatched_detections):
            detection = detections[detection_index]
            limit, source = policy.resolve(detection.vehicle_kind, detected_limit)
            track = _VehicleTrack(
                track_id=self._next_id,
                bbox=detection.bbox,
                vehicle_kind=detection.vehicle_kind,
                first_frame=frame_index,
                last_frame=frame_index,
            )
            self._next_id += 1
            track.update_limit(limit, source)
            track.add(
                detection,
                frame_index,
                fps=fps,
                frame_height=frame_height,
                config=self.config,
            )
            self._tracks[track.track_id] = track

        # A newly confirmed sign also updates tracks that were unmatched this frame.
        for track in self._tracks.values():
            limit, source = policy.resolve(track.vehicle_kind, detected_limit)
            track.update_limit(limit, source)
        return [track.observation() for track in self._tracks.values()]

    def active(self, frame_index: int) -> list[VehicleObservation]:
        self._expire(frame_index)
        return [track.observation() for track in self._tracks.values()]

    def finish(self) -> list[dict[str, EventValue]]:
        self._finished.extend(self._tracks.values())
        self._tracks.clear()
        return [
            track.event()
            for track in sorted(self._finished, key=lambda value: value.track_id)
        ]

    def _expire(self, frame_index: int) -> None:
        expired = [
            track_id
            for track_id, track in self._tracks.items()
            if frame_index - track.last_frame > self.config.tracker_max_age_frames
        ]
        for track_id in expired:
            self._finished.append(self._tracks.pop(track_id))


class SpeedMonitor:
    """Orchestrate sign detection, vehicle detection, association, and tracking."""

    def __init__(
        self,
        config: SpeedingConfig,
        vehicle_detector: VehicleDetector,
        sign_detector: SpeedSignDetector,
    ) -> None:
        self.config = config.validated()
        self.vehicle_detector = vehicle_detector
        self.sign_detector = sign_detector
        self.policy = SpeedLimitPolicy(config)
        self.limit_state = SpeedLimitState(
            confirmations=config.sign_confirmations,
            manual_limit=config.manual_speed_limit,
        )
        self.tracker = VehicleSpeedTracker(config)

    def process(
        self,
        frame: np.ndarray,
        frame_index: int,
        *,
        fps: float,
        plate_records: list[PlateRecord] | None = None,
    ) -> SpeedFrameResult:
        signs = (
            []
            if self.config.manual_speed_limit is not None
            else self.sign_detector.detect(frame)
        )
        detected_limit = self.limit_state.update(signs)
        vehicles = self.vehicle_detector.detect(frame)
        associate_plates(vehicles, plate_records or [])
        observations = self.tracker.update(
            vehicles,
            frame_index,
            fps=fps,
            frame_height=frame.shape[0],
            policy=self.policy,
            detected_limit=detected_limit,
        )
        return SpeedFrameResult(
            vehicles=observations,
            speed_signs=signs,
            detected_speed_limit=detected_limit,
            limit_source=self.limit_state.source,
        )

    def active(self, frame_index: int) -> SpeedFrameResult:
        return SpeedFrameResult(
            vehicles=self.tracker.active(frame_index),
            speed_signs=[],
            detected_speed_limit=self.limit_state.active_limit,
            limit_source=self.limit_state.source,
        )

    def finish(self) -> list[dict[str, EventValue]]:
        return self.tracker.finish()


def associate_plates(
    vehicles: list[VehicleDetection], plates: list[PlateRecord]
) -> None:
    """Attach each plate to the smallest vehicle box containing its center."""

    for plate in plates:
        px1, py1, px2, py2 = plate.bbox
        center_x = (px1 + px2) / 2.0
        center_y = (py1 + py2) / 2.0
        candidates: list[tuple[int, VehicleDetection]] = []
        for vehicle in vehicles:
            vx1, vy1, vx2, vy2 = vehicle.bbox
            if vx1 <= center_x <= vx2 and vy1 <= center_y <= vy2:
                candidates.append(((vx2 - vx1) * (vy2 - vy1), vehicle))
        if not candidates:
            continue
        vehicle = min(candidates, key=lambda item: item[0])[1]
        text = plate.stable_text or plate.text_display or plate.text_normalized
        if text:
            vehicle.plate_text = text


def draw_speeding(
    frame: np.ndarray,
    result: SpeedFrameResult,
    config: SpeedingConfig,
    *,
    show_calibration_lines: bool = True,
) -> np.ndarray:
    """Draw calibration, sign detections, measured speed, and alert state."""

    output = frame.copy()
    height, width = output.shape[:2]
    font_scale = min(0.75, max(0.42, width / 1700))

    if show_calibration_lines:
        line_a_y = int(config.line_a_ratio * height)
        line_b_y = int(config.line_b_ratio * height)
        cv2.line(output, (0, line_a_y), (width - 1, line_a_y), (255, 210, 0), 2)
        cv2.line(output, (0, line_b_y), (width - 1, line_b_y), (255, 210, 0), 2)
        cv2.putText(
            output,
            "SPEED LINE A",
            (10, max(20, line_a_y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 210, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            output,
            f"SPEED LINE B - {config.distance_meters:g} m from A",
            (10, max(20, line_b_y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 210, 0),
            2,
            cv2.LINE_AA,
        )

    if result.detected_speed_limit is not None:
        limit_text = (
            f"ACTIVE LIMIT: {result.detected_speed_limit:g} km/h "
            f"({result.limit_source})"
        )
    else:
        limit_text = (
            f"NO SIGN - MOTORCYCLE {config.motorcycle_default_limit:g} / "
            f"CAR {config.car_default_limit:g} km/h"
        )
    _draw_label(output, limit_text, 8, 8, (40, 40, 230), font_scale)

    for sign in result.speed_signs:
        x1, y1, x2, y2 = sign.bbox
        cv2.rectangle(output, (x1, y1), (x2, y2), (30, 30, 240), 2)
        _draw_label(
            output,
            f"SIGN {sign.limit_kmh} ({sign.confidence:.0%})",
            x1,
            max(0, y1 - 25),
            (30, 30, 240),
            font_scale,
        )

    for vehicle in result.vehicles:
        x1, y1, x2, y2 = vehicle.bbox
        if vehicle.is_speeding is True:
            color = (20, 20, 240)
            status = "VIOLATION"
        elif vehicle.speed_kmh is not None:
            color = (40, 200, 60)
            status = "OK"
        else:
            color = (0, 180, 255)
            status = "MEASURING"
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

        kind = "MOTORCYCLE" if vehicle.vehicle_kind == "motorcycle" else "CAR"
        if vehicle.speed_kmh is None:
            speed_text = "-- km/h"
        else:
            speed_text = f"{vehicle.speed_kmh:.1f} km/h"
        plate = f" {vehicle.plate}" if vehicle.plate else ""
        label = (
            f"#{vehicle.track_id} {kind}{plate} | {speed_text} | "
            f"LIMIT {vehicle.speed_limit_kmh:g} | {status}"
        )
        _draw_label(
            output,
            label,
            x1,
            max(0, y1 - 25),
            color,
            font_scale,
        )
    return output


def _draw_label(
    image: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
    font_scale: float,
) -> None:
    height, width = image.shape[:2]
    thickness = 1 if font_scale < 0.6 else 2
    (text_width, text_height), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
    )
    x = min(max(0, x), max(0, width - text_width - 8))
    top = min(max(0, y), max(0, height - text_height - baseline - 8))
    bottom = min(height - 1, top + text_height + baseline + 8)
    cv2.rectangle(
        image,
        (x, top),
        (min(width - 1, x + text_width + 8), bottom),
        color,
        -1,
    )
    cv2.putText(
        image,
        text,
        (x + 4, bottom - baseline - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def _anchor_distance(left: BBox, right: BBox) -> float:
    left_x = (left[0] + left[2]) / 2.0
    right_x = (right[0] + right[2]) / 2.0
    return math.hypot(left_x - right_x, left[3] - right[3])


def _matching_distance(left: BBox, right: BBox) -> float:
    sizes = (
        left[2] - left[0],
        left[3] - left[1],
        right[2] - right[0],
        right[3] - right[1],
    )
    return max(40.0, max(sizes) * 2.5)


def _deduplicate_signs(
    detections: list[SpeedLimitDetection],
) -> list[SpeedLimitDetection]:
    output: list[SpeedLimitDetection] = []
    for detection in sorted(detections, key=lambda item: item.confidence, reverse=True):
        duplicate = any(
            detection.limit_kmh == kept.limit_kmh
            and bbox_iou(detection.bbox, kept.bbox) >= 0.35
            for kept in output
        )
        if not duplicate:
            output.append(detection)
    return output


def _digit_components(binary: np.ndarray) -> list[np.ndarray]:
    height, width = binary.shape[:2]
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    candidates: list[tuple[int, int, np.ndarray]] = []
    for index in range(1, count):
        x, y, box_width, box_height, area = stats[index]
        if area < max(5, int(height * width * 0.006)):
            continue
        if box_height < height * 0.28 or box_height > height * 0.98:
            continue
        if box_width < max(1, width * 0.025) or box_width > width * 0.48:
            continue
        component = binary[y : y + box_height, x : x + box_width]
        candidates.append((x, box_height, component))

    if not candidates:
        return []
    max_height = max(item[1] for item in candidates)
    candidates = [
        item for item in candidates if item[1] >= max(5, int(max_height * 0.68))
    ]
    candidates.sort(key=lambda item: item[0])
    return [item[2] for item in candidates[:3]]


def _normalize_glyph(glyph: np.ndarray, size: tuple[int, int] = (28, 40)) -> np.ndarray:
    target_width, target_height = size
    points = cv2.findNonZero(glyph)
    output = np.zeros((target_height, target_width), dtype=np.uint8)
    if points is None:
        return output
    x, y, width, height = cv2.boundingRect(points)
    cropped = glyph[y : y + height, x : x + width]
    scale = min((target_width - 4) / max(1, width), (target_height - 4) / max(1, height))
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    resized = cv2.resize(
        cropped, (resized_width, resized_height), interpolation=cv2.INTER_NEAREST
    )
    offset_x = (target_width - resized_width) // 2
    offset_y = (target_height - resized_height) // 2
    output[
        offset_y : offset_y + resized_height, offset_x : offset_x + resized_width
    ] = resized
    return output


def _build_digit_templates() -> dict[str, list[np.ndarray]]:
    templates: dict[str, list[np.ndarray]] = defaultdict(list)
    fonts = (
        cv2.FONT_HERSHEY_SIMPLEX,
        cv2.FONT_HERSHEY_DUPLEX,
        cv2.FONT_HERSHEY_COMPLEX,
        cv2.FONT_HERSHEY_TRIPLEX,
    )
    for digit in "0123456789":
        for font in fonts:
            for thickness in (1, 2, 3, 4):
                canvas = np.zeros((80, 60), dtype=np.uint8)
                (width, height), _ = cv2.getTextSize(digit, font, 2.0, thickness)
                origin = ((60 - width) // 2, (80 + height) // 2)
                cv2.putText(
                    canvas,
                    digit,
                    origin,
                    font,
                    2.0,
                    255,
                    thickness,
                    cv2.LINE_AA,
                )
                _, canvas = cv2.threshold(canvas, 80, 255, cv2.THRESH_BINARY)
                templates[digit].append(_normalize_glyph(canvas))
    return dict(templates)


def _classify_digit(
    glyph: np.ndarray, templates: dict[str, list[np.ndarray]]
) -> tuple[str | None, float]:
    normalized = (_normalize_glyph(glyph) > 0).astype(np.float32)
    if normalized.sum() == 0:
        return None, 0.0
    best_digit: str | None = None
    best_score = -1.0
    for digit, variants in templates.items():
        for template in variants:
            expected = (template > 0).astype(np.float32)
            intersection = float(np.minimum(normalized, expected).sum())
            union = float(np.maximum(normalized, expected).sum())
            iou = intersection / union if union > 0 else 0.0
            correlation = float(
                np.dot(normalized.ravel(), expected.ravel())
                / (
                    np.linalg.norm(normalized.ravel())
                    * np.linalg.norm(expected.ravel())
                    + 1e-6
                )
            )
            score = 0.55 * iou + 0.45 * correlation
            if score > best_score:
                best_digit = digit
                best_score = score
    return best_digit, max(0.0, best_score)
