from __future__ import annotations

from pathlib import Path


def fine_tune(base_model: str = "yolov8n.pt", data_yaml: str = "data/data.yaml", epochs: int = 50, imgsz: int = 640) -> Path:
    """Optional: only needed when a camera-specific labelled dataset is available."""
    from ultralytics import YOLO
    model = YOLO(base_model)
    result = model.train(data=data_yaml, epochs=epochs, imgsz=imgsz, mosaic=1.0, fliplr=0.5, hsv_h=0.015, project="models/fine_tuned", name="run", exist_ok=True)
    best_path = Path(result.save_dir) / "weights" / "best.pt"
    if not best_path.exists():
        raise RuntimeError(f"Fine-tuning did not produce expected weights at {best_path}")
    return best_path
