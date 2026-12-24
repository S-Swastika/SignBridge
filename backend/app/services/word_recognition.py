"""Inference for isolated ISL word recognition with unknown-gesture rejection."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.preprocessing import normalize


class WordRecognizer:
    def __init__(self, model_path: Path) -> None:
        bundle = joblib.load(model_path)
        self.model = bundle.get("global_model") or bundle.get("model")
        if self.model is None:
            raise ValueError(f"No word classifier in {model_path}")
        self.labels = bundle["labels"]
        self.frames = int(bundle["frames"])
        self.feature_count = int(bundle["feature_count"])
        self.centroids = bundle.get("centroids")
        self.min_confidence = float(bundle.get("min_confidence", 0.35))
        self.min_margin = float(bundle.get("min_margin", 0.10))
        self.min_cosine_sim = float(bundle.get("min_cosine_sim", 0.42))
        self.min_motion = float(bundle.get("min_motion", 0.025))

    def _window_motion(self, window: list[list[float]]) -> float:
        seq = np.asarray(window, dtype=np.float32)
        left_delta = np.abs(seq[1:, :63] - seq[:-1, :63]).mean()
        right_delta = np.abs(seq[1:, 64:127] - seq[:-1, 64:127]).mean()
        return float(left_delta + right_delta)

    def predict(self, window: list[list[float]]) -> dict[str, object]:
        if len(window) != self.frames:
            return {"ready": False, "detected": False, "label": None}
        vector = np.asarray(window, dtype=np.float32).reshape(1, -1)
        if not np.any(vector):
            return {"ready": True, "detected": False, "label": None}

        if self.centroids is not None and hasattr(self.model, "predict_proba"):
            motion = self._window_motion(window)
            if motion < self.min_motion:
                return {"ready": True, "detected": False, "label": None, "reason": "static"}

            scaler = self.model.named_steps["standardscaler"]
            vec_norm = normalize(scaler.transform(vector))
            cosine_sim = float((vec_norm @ self.centroids.T).max())
            if cosine_sim < self.min_cosine_sim:
                return {"ready": True, "detected": False, "label": None, "reason": "out_of_distribution"}

            probs = self.model.predict_proba(vector)[0]
            top2_idx = np.argsort(probs)[-2:]
            top1_idx = int(top2_idx[-1])
            top1_prob = float(probs[top1_idx])
            margin = float(probs[top1_idx] - probs[int(top2_idx[0])])
            if top1_prob < self.min_confidence or margin < self.min_margin:
                return {
                    "ready": True,
                    "detected": False,
                    "label": None,
                    "confidence": top1_prob,
                    "reason": "low_confidence",
                }
            label = str(self.model.classes_[top1_idx])
            return {
                "ready": True,
                "detected": True,
                "label": label,
                "confidence": top1_prob,
                "cosine_sim": cosine_sim,
            }

        label = str(self.model.predict(vector)[0])
        return {"ready": True, "detected": True, "label": label}
