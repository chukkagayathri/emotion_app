"""Keras model inference with per-face temporal smoothing (EMA) to reduce flicker."""
import json
import threading
from pathlib import Path

import numpy as np


class ExpressionClassifier:
    def __init__(self, model_path="models/emotion_cnn.keras", labels_path="models/labels.json", smoothing=0.5):
        if not Path(model_path).exists() or not Path(labels_path).exists():
            raise FileNotFoundError(f"Model not found at {model_path}. Run `python train.py` first (see README).")
        import tensorflow as tf
        self.model = tf.keras.models.load_model(model_path)
        self.labels = json.loads(Path(labels_path).read_text())
        self.alpha, self._ema, self._lock = smoothing, {}, threading.Lock()
        self.model(np.zeros((1, 48, 48, 1), "float32"), training=False)  # warm-up

    def predict(self, batch, smooth=True):
        """batch: list of 48x48x1 arrays -> (n, n_classes) probabilities."""
        with self._lock:
            probs = self.model(np.stack(batch), training=False).numpy()
            if smooth:
                for i in list(self._ema):
                    if i >= len(probs):
                        del self._ema[i]
                for i, p in enumerate(probs):
                    probs[i] = p = self.alpha * self._ema.get(i, p) + (1 - self.alpha) * p
                    self._ema[i] = p
        return probs

    def top(self, p):
        k = int(np.argmax(p))
        return self.labels[k], float(p[k])
