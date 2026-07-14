from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from src.anomaly import run_anomaly_checks
from src.tracker import ObjectTracker


def _draw(frame: np.ndarray, tracked: list[dict], alerts: list[dict], fps: float) -> np.ndarray:
    output = frame.copy()
    alert_track_ids = {alert["track_id"] for alert in alerts}
    for item in tracked:
        x1, y1, x2, y2 = item["bbox"]
        color = (0, 0, 255) if item["track_id"] in alert_track_ids else (0, 255, 0)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        cv2.putText(output, f"{item['class_name']} #{item['track_id']}", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    cv2.putText(output, f"FPS: {fps:.1f}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    if alerts:
        cv2.putText(output, f"ALERT: {alerts[0]['alert_type']}", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return output


def run_pipeline(source: int | str = 0, model_variant: str = "onnx", save_output: bool = False, output_path: str = "reports/annotated_output.mp4", tracker: ObjectTracker | None = None, display: bool = True) -> int:
    """Run live tracking. CUDA-backed OpenCV/ONNX providers can keep frames on GPU to minimize transfers."""
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video source: {source}")
    tracker = tracker or ObjectTracker()
    writer = None
    frames = 0
    config = {"fps": capture.get(cv2.CAP_PROP_FPS) or 30.0, "loitering_seconds": 10.0}
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            started = time.perf_counter()
            tracked = tracker.update(frame)
            elapsed = time.perf_counter() - started
            alerts = run_anomaly_checks(tracked, config, frame)
            annotated = _draw(frame, tracked, alerts, 1 / elapsed if elapsed else 0.0)
            if save_output:
                if writer is None:
                    target = Path(output_path)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), config["fps"], (annotated.shape[1], annotated.shape[0]))
                writer.write(annotated)
            if display:
                cv2.imshow(f"Surveillance ({model_variant})", annotated)
                if cv2.waitKey(1) & 0xFF in {ord("q"), 27}:
                    break
            frames += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()
    return frames


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0")
    parser.add_argument("--model-variant", default="onnx")
    parser.add_argument("--save-output", action="store_true")
    args = parser.parse_args()
    source = int(args.source) if args.source.isdigit() else args.source
    run_pipeline(source=source, model_variant=args.model_variant, save_output=args.save_output)
