from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np


def check_loitering(tracked_objects: list[dict], threshold_seconds: float = 10.0, fps: float = 30.0) -> list[dict]:
    return [item for item in tracked_objects if item["frames_tracked"] / fps > threshold_seconds]


def _inside(item: dict, zone: list[tuple]) -> bool:
    x1, y1, x2, y2 = item["bbox"]
    return cv2.pointPolygonTest(np.asarray(zone, dtype=np.float32), ((x1 + x2) / 2, (y1 + y2) / 2), False) >= 0


def check_zone_intrusion(tracked_objects: list[dict], restricted_zone: list[tuple]) -> list[dict]:
    return [item for item in tracked_objects if _inside(item, restricted_zone)]


def check_traffic_threshold(tracked_objects: list[dict], zone: list[tuple], max_count: int) -> list[dict]:
    inside = [item for item in tracked_objects if _inside(item, zone)]
    return inside if len(inside) > max_count else []


def run_anomaly_checks(tracked_objects: list[dict], config: dict, frame: np.ndarray | None = None) -> list[dict]:
    now = datetime.now(UTC).isoformat()
    alerts = []
    for item in check_loitering(tracked_objects, config.get("loitering_seconds", 10.0), config.get("fps", 30.0)):
        alerts.append({"alert_type": "loitering", "track_id": item["track_id"], "timestamp": now})
    zone = config.get("restricted_zone")
    if zone:
        for item in check_zone_intrusion(tracked_objects, zone):
            alerts.append({"alert_type": "zone_intrusion", "track_id": item["track_id"], "timestamp": now})
    traffic_zone = config.get("traffic_zone")
    if traffic_zone:
        for item in check_traffic_threshold(tracked_objects, traffic_zone, config.get("max_traffic_count", 10)):
            alerts.append({"alert_type": "traffic_threshold", "track_id": item["track_id"], "timestamp": now})
    if alerts and frame is not None:
        output = Path(config.get("alerts_dir", "reports/alerts"))
        output.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output / f"alert_{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%f')}.jpg"), frame)
    return alerts
