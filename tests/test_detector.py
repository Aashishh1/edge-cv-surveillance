from types import SimpleNamespace

import numpy as np

from src.detector import ObjectDetector


class FakeBox:
    cls = np.array([0])
    conf = np.array([0.91])
    xyxy = np.array([[1, 2, 20, 30]])


class FakeModel:
    def __call__(self, frame, **kwargs):
        return [SimpleNamespace(names={0: "person"}, boxes=[FakeBox()])]


def test_detector_returns_surveillance_schema():
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    result = ObjectDetector(model=FakeModel()).detect(image)
    assert result == [{"class_name": "person", "confidence": 0.91, "bbox": [1, 2, 20, 30]}]
