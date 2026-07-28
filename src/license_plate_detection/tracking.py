"""Lightweight IoU tracking and temporal OCR voting for video."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from license_plate_detection.plate_text import format_vietnamese_plate
from license_plate_detection.schemas import BBox, PlateRecord


def bbox_iou(left: BBox, right: BBox) -> float:
    lx1, ly1, lx2, ly2 = left
    rx1, ry1, rx2, ry2 = right
    inter_w = max(0, min(lx2, rx2) - max(lx1, rx1))
    inter_h = max(0, min(ly2, ry2) - max(ly1, ry1))
    intersection = inter_w * inter_h
    if intersection <= 0:
        return 0.0
    left_area = max(0, lx2 - lx1) * max(0, ly2 - ly1)
    right_area = max(0, rx2 - rx1) * max(0, ry2 - ry1)
    union = left_area + right_area - intersection
    return intersection / union if union > 0 else 0.0


@dataclass(slots=True)
class _Track:
    track_id: int
    bbox: BBox
    first_frame: int
    last_frame: int
    hits: int = 0
    text_counts: Counter[str] = field(default_factory=Counter)
    text_scores: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    confidence_sum: float = 0.0

    def add(self, record: PlateRecord, frame_index: int) -> None:
        self.bbox = record.bbox
        self.last_frame = frame_index
        self.hits += 1
        self.confidence_sum += record.detection_confidence
        if record.text_normalized:
            self.text_counts[record.text_normalized] += 1
            weight = max(0.05, record.ocr_confidence) * max(
                0.05, record.detection_confidence
            )
            self.text_scores[record.text_normalized] += weight

    def best_text(self, min_votes: int) -> str:
        eligible = [
            text for text, count in self.text_counts.items() if count >= min_votes
        ]
        if not eligible:
            return ""
        best = max(
            eligible,
            key=lambda text: (self.text_scores[text], self.text_counts[text], text),
        )
        return format_vietnamese_plate(best)


class PlateTracker:
    def __init__(
        self,
        iou_threshold: float = 0.30,
        max_age_frames: int = 20,
        min_text_votes: int = 2,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_age_frames = max_age_frames
        self.min_text_votes = min_text_votes
        self._tracks: dict[int, _Track] = {}
        self._finished: list[_Track] = []
        self._next_id = 1

    def update(
        self, records: list[PlateRecord], frame_index: int
    ) -> list[PlateRecord]:
        self._expire(frame_index)
        unmatched_records = set(range(len(records)))
        unmatched_tracks = set(self._tracks)

        candidates: list[tuple[float, int, int]] = []
        for track_id, track in self._tracks.items():
            for record_index, record in enumerate(records):
                score = bbox_iou(track.bbox, record.bbox)
                if score >= self.iou_threshold:
                    candidates.append((score, track_id, record_index))

        for _, track_id, record_index in sorted(candidates, reverse=True):
            if track_id not in unmatched_tracks or record_index not in unmatched_records:
                continue
            track = self._tracks[track_id]
            track.add(records[record_index], frame_index)
            self._attach(records[record_index], track)
            unmatched_tracks.remove(track_id)
            unmatched_records.remove(record_index)

        for record_index in sorted(unmatched_records):
            record = records[record_index]
            track = _Track(
                track_id=self._next_id,
                bbox=record.bbox,
                first_frame=frame_index,
                last_frame=frame_index,
            )
            self._next_id += 1
            track.add(record, frame_index)
            self._tracks[track.track_id] = track
            self._attach(record, track)
        return records

    def active_records(self, frame_index: int) -> list[PlateRecord]:
        self._expire(frame_index)
        output: list[PlateRecord] = []
        for track in self._tracks.values():
            stable = track.best_text(self.min_text_votes)
            output.append(
                PlateRecord(
                    bbox=track.bbox,
                    detection_confidence=track.confidence_sum / max(1, track.hits),
                    text_display=stable,
                    is_vietnamese_format=bool(stable),
                    track_id=track.track_id,
                    stable_text=stable,
                )
            )
        return output

    def finish(self) -> list[dict[str, int | float | str]]:
        self._finished.extend(self._tracks.values())
        self._tracks.clear()
        events: list[dict[str, int | float | str]] = []
        for track in sorted(self._finished, key=lambda item: item.track_id):
            stable = track.best_text(self.min_text_votes)
            events.append(
                {
                    "track_id": track.track_id,
                    "plate": stable,
                    "first_frame": track.first_frame,
                    "last_frame": track.last_frame,
                    "hits": track.hits,
                    "mean_detection_confidence": round(
                        track.confidence_sum / max(1, track.hits), 4
                    ),
                }
            )
        return events

    def _attach(self, record: PlateRecord, track: _Track) -> None:
        record.track_id = track.track_id
        record.stable_text = track.best_text(self.min_text_votes)

    def _expire(self, frame_index: int) -> None:
        expired = [
            track_id
            for track_id, track in self._tracks.items()
            if frame_index - track.last_frame > self.max_age_frames
        ]
        for track_id in expired:
            self._finished.append(self._tracks.pop(track_id))

