import pytest

from src.optimize import export_to_tensorrt


def test_tensorrt_export_has_actionable_missing_dependency_error(monkeypatch):
    monkeypatch.setattr("src.optimize.shutil.which", lambda _: None)
    with pytest.raises(RuntimeError, match="TensorRT is unavailable"):
        export_to_tensorrt("missing.onnx")
