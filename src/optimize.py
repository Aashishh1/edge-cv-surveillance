from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def export_to_onnx(model_path: str, output_path: str = "models/optimized/model.onnx") -> Path:
    from ultralytics import YOLO
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    exported = Path(YOLO(model_path).export(format="onnx"))
    if exported.resolve() != target.resolve():
        shutil.copy2(exported, target)
    return target


def export_to_tensorrt(onnx_path: str, output_path: str = "models/optimized/model.trt", precision: str = "fp16") -> Path:
    """TensorRT is optional and requires NVIDIA hardware plus the NVIDIA-provided trtexec binary."""
    if precision not in {"fp16", "fp32"}:
        raise ValueError("precision must be fp16 or fp32")
    executable = shutil.which("trtexec")
    if executable is None:
        raise RuntimeError("TensorRT is unavailable: install NVIDIA TensorRT and ensure trtexec is on PATH")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [executable, f"--onnx={onnx_path}", f"--saveEngine={output}"] + (["--fp16"] if precision == "fp16" else [])
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"TensorRT conversion failed: {exc.stderr or exc.stdout}") from exc
    return output


def benchmark_inference(model_variants: dict[str, str], test_video_path: str) -> pd.DataFrame:
    from src.detector import ObjectDetector
    video = cv2.VideoCapture(test_video_path)
    if not video.isOpened():
        raise FileNotFoundError(f"Unable to open test video: {test_video_path}")
    results: list[dict] = []
    for name, path in model_variants.items():
        detector, frames, detections, elapsed = ObjectDetector(path), 0, 0, 0.0
        video.set(cv2.CAP_PROP_POS_FRAMES, 0)
        while True:
            ok, frame = video.read()
            if not ok:
                break
            started = time.perf_counter()
            detections += len(detector.detect(frame))
            elapsed += time.perf_counter() - started
            frames += 1
        results.append({"variant": name, "average_fps": frames / elapsed if elapsed else 0.0, "frames": frames, "detections": detections})
    video.release()
    report = Path("reports/optimization_benchmark.csv")
    report.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(results)
    frame.to_csv(report, index=False)
    return frame
