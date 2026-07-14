from src.anomaly import check_loitering, check_traffic_threshold, check_zone_intrusion


def tracked(track_id=1, bbox=None, frames=400):
    return {"track_id": track_id, "class_name": "person", "confidence": 0.9, "bbox": bbox or [4, 4, 8, 8], "frames_tracked": frames}


def test_anomaly_rules():
    zone = [(0, 0), (20, 0), (20, 20), (0, 20)]
    item = tracked()
    assert check_loitering([item], threshold_seconds=10, fps=30) == [item]
    assert check_zone_intrusion([item], zone) == [item]
    assert check_traffic_threshold([item, tracked(2)], zone, max_count=1)
