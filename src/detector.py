from __future__ import annotations

import logging
from typing import Any, Iterable

import numpy as np

LOGGER = logging.getLogger(__name__)
DEFAULT_TARGET_CLASSES = ["person", "car", "truck", "bicycle"]


class ObjectDetector:
    """Thin, testable wrapper around YOLOv8 inference."""

    def __init__(self, model_path: str = "yolov8n.pt", confidence_threshold: float = 0.4, target_classes: Iterable[str] | None = None, model: Any | None = None) -> None:
        if not 0 <= confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be between 0 and 1")
        self.confidence_threshold = confidence_threshold
        self.target_classes = set(target_classes or DEFAULT_TARGET_CLASSES)
        if model is None:
            try:
                from ultralytics import YOLO
                model = YOLO(model_path)
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(f"Unable to load YOLO model '{model_path}': {exc}") from exc
        self.model = model

    def detect(self, frame: np.ndarray) -> list[dict]:
        if frame.ndim != 3:
            raise ValueError("frame must be a colour image with shape (height, width, channels)")
        results = self.model(frame, conf=self.confidence_threshold, verbose=False)
        detections: list[dict] = []
        for result in results:
            names = result.names
            for box in result.boxes:
                class_index = int(box.cls[0].item())
                class_name = str(names[class_index])
                confidence = float(box.conf[0].item())
                if class_name not in self.target_classes or confidence < self.confidence_threshold:
                    continue
                bbox = [int(round(value)) for value in box.xyxy[0].tolist()]
                detections.append({"class_name": class_name, "confidence": confidence, "bbox": bbox})
        return detections

    def track(self, frame: np.ndarray) -> list[dict]:
        """Use Ultralytics' native ByteTrack integration when it is available."""
        if not hasattr(self.model, "track"):
            return []
        results = self.model.track(frame, conf=self.confidence_threshold, persist=True, tracker="bytetrack.yaml", verbose=False)
        tracked: list[dict] = []
        for result in results:
            names = result.names
            for box in result.boxes:
                if box.id is None:
                    continue
                class_name = str(names[int(box.cls[0].item())])
                confidence = float(box.conf[0].item())
                if class_name not in self.target_classes or confidence < self.confidence_threshold:
                    continue
                tracked.append({"track_id": int(box.id[0].item()), "class_name": class_name, "confidence": confidence, "bbox": [int(round(value)) for value in box.xyxy[0].tolist()]})
        return tracked
