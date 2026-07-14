import cv2
import numpy as np
from pathlib import Path

from src.pipeline import run_pipeline


class NoopTracker:
    def update(self, frame):
        return []


def test_pipeline_processes_short_video():
    artifacts = Path(__file__).parent / "artifacts" / "pipeline"
    artifacts.mkdir(parents=True, exist_ok=True)
    source = artifacts / "input.avi"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 32))
    for _ in range(3):
        writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
    writer.release()
    assert run_pipeline(str(source), tracker=NoopTracker(), display=False, save_output=True, output_path=str(artifacts / "out.mp4")) == 3
