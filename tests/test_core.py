import numpy as np
import pytest

from core.analytics import SessionAnalytics
from core.preprocess import preprocess

LABELS = ["angry", "fearful", "happy", "neutral", "sad", "surprised"]


def test_preprocess_shape_and_dtype():
    frame = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
    out = preprocess(frame, (100, 60, 200, 180))
    assert out.shape == (48, 48, 1) and out.dtype == np.float32


def test_preprocess_rejects_tiny_or_empty_box():
    frame = np.zeros((100, 100, 3), np.uint8)
    assert preprocess(frame, (50, 50, 52, 52)) is None


def test_analytics_summary_trend_csv_reset():
    a = SessionAnalytics(LABELS, min_interval=0)
    a.log([{"id": 1, "label": "happy", "confidence": 0.9}, {"id": 2, "label": "sad", "confidence": 0.6}])
    a.log([{"id": 1, "label": "happy", "confidence": 0.8}])
    s = a.summary()
    assert s["total"] == 3 and s["dominant"] == "happy" and s["faces_seen"] == 2
    assert abs(sum(s["share"].values()) - 1) < 1e-6
    assert len(a.trend(bucket=10)["t"]) >= 1
    assert a.to_csv().startswith("t,clock,face,label,confidence")
    a.reset()
    assert a.summary()["total"] == 0


def test_detector_finds_no_face_in_blank_image():
    pytest.importorskip("mediapipe")
    from core.detector import FaceDetector
    assert FaceDetector(static=True).detect(np.zeros((240, 320, 3), np.uint8)) == []


def test_model_output_contract():
    """Runs only after `python train.py` has produced a model."""
    from pathlib import Path
    if not Path("models/emotion_cnn.keras").exists():
        pytest.skip("model not trained yet")
    from core.inference import ExpressionClassifier
    c = ExpressionClassifier()
    p = c.predict([np.zeros((48, 48, 1), "float32")] * 2, smooth=False)
    assert p.shape == (2, len(c.labels)) and np.allclose(p.sum(1), 1, atol=1e-4)
