from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.detector import ObjectDetector


def _iou(first: list[int], second: list[int]) -> float:
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    union = (first[2] - first[0]) * (first[3] - first[1]) + (second[2] - second[0]) * (second[3] - second[1]) - intersection
    return intersection / union if union else 0.0


@dataclass
class Track:
    track_id: int
    class_name: str
    confidence: float
    bbox: list[int]
    first_seen_frame: int
    frames_tracked: int = 1
    missed_frames: int = 0


class ObjectTracker:
    """IoU association layer compatible with YOLO/ByteTrack detections and CPU-only demos."""

    def __init__(self, detector: ObjectDetector | Any | None = None, max_missed_frames: int = 30, association_iou: float = 0.3) -> None:
        if max_missed_frames < 0:
            raise ValueError("max_missed_frames must be non-negative")
        self.detector = detector or ObjectDetector()
        self.max_missed_frames = max_missed_frames
        self.association_iou = association_iou
        self.active_tracks: dict[int, Track] = {}
        self.frame_index = 0
        self._next_track_id = 1

    def update(self, frame: np.ndarray) -> list[dict]:
        self.frame_index += 1
        native_tracks = self.detector.track(frame) if hasattr(self.detector, "track") else []
        if native_tracks:
            tracked = []
            seen_ids = set()
            for detection in native_tracks:
                track_id = int(detection["track_id"])
                previous = self.active_tracks.get(track_id)
                track = Track(track_id=track_id, class_name=detection["class_name"], confidence=float(detection["confidence"]), bbox=list(detection["bbox"]), first_seen_frame=previous.first_seen_frame if previous else self.frame_index, frames_tracked=(previous.frames_tracked + 1) if previous else 1)
                self.active_tracks[track_id] = track
                seen_ids.add(track_id)
                tracked.append({"track_id": track.track_id, "class_name": track.class_name, "confidence": track.confidence, "bbox": track.bbox, "first_seen_frame": track.first_seen_frame, "frames_tracked": track.frames_tracked})
            for track_id, track in self.active_tracks.items():
                if track_id not in seen_ids:
                    track.missed_frames += 1
            self.active_tracks = {track_id: track for track_id, track in self.active_tracks.items() if track.missed_frames <= self.max_missed_frames}
            return tracked
        detections = self.detector.detect(frame)
        unmatched_tracks = set(self.active_tracks)
        tracked: list[dict] = []
        for detection in detections:
            candidates = [(track_id, _iou(track.bbox, detection["bbox"])) for track_id, track in self.active_tracks.items() if track_id in unmatched_tracks and track.class_name == detection["class_name"]]
            track_id, score = max(candidates, key=lambda item: item[1], default=(None, 0.0))
            if track_id is None or score < self.association_iou:
                track = Track(track_id=self._next_track_id, class_name=detection["class_name"], confidence=float(detection["confidence"]), bbox=list(detection["bbox"]), first_seen_frame=self.frame_index)
                self.active_tracks[track.track_id] = track
                self._next_track_id += 1
            else:
                track = self.active_tracks[track_id]
                unmatched_tracks.remove(track_id)
                track.bbox, track.confidence, track.frames_tracked, track.missed_frames = list(detection["bbox"]), float(detection["confidence"]), track.frames_tracked + 1, 0
            tracked.append({"track_id": track.track_id, "class_name": track.class_name, "confidence": track.confidence, "bbox": track.bbox, "first_seen_frame": track.first_seen_frame, "frames_tracked": track.frames_tracked})
        for track_id in unmatched_tracks:
            self.active_tracks[track_id].missed_frames += 1
        self.active_tracks = {track_id: track for track_id, track in self.active_tracks.items() if track.missed_frames <= self.max_missed_frames}
        return tracked
