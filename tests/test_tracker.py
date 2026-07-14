import numpy as np

from src.tracker import ObjectTracker


class SequenceDetector:
    def __init__(self):
        self.calls = 0

    def detect(self, frame):
        boxes = [[10, 10, 30, 30], [12, 10, 32, 30]]
        detection = {"class_name": "person", "confidence": 0.9, "bbox": boxes[self.calls]}
        self.calls += 1
        return [detection]


def test_tracker_preserves_identifier_across_motion():
    tracker = ObjectTracker(detector=SequenceDetector())
    first = tracker.update(np.zeros((40, 40, 3), dtype=np.uint8))[0]
    second = tracker.update(np.zeros((40, 40, 3), dtype=np.uint8))[0]
    assert first["track_id"] == second["track_id"]
    assert second["frames_tracked"] == 2


class NativeBox:
    cls = np.array([0])
    conf = np.array([0.95])
    xyxy = np.array([[5, 5, 25, 25]])
    id = np.array([42])


class NativeModel:
    def track(self, frame, **kwargs):
        from types import SimpleNamespace
        return [SimpleNamespace(names={0: "person"}, boxes=[NativeBox()])]


def test_tracker_uses_native_bytetrack_identifiers():
    from src.detector import ObjectDetector

    tracker = ObjectTracker(detector=ObjectDetector(model=NativeModel()))
    first = tracker.update(np.zeros((40, 40, 3), dtype=np.uint8))[0]
    second = tracker.update(np.zeros((40, 40, 3), dtype=np.uint8))[0]
    assert first["track_id"] == second["track_id"] == 42
    assert second["frames_tracked"] == 2
