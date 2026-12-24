"""Runtime MediaPipe + SVM inference for a single static alphabet image."""

from __future__ import annotations

import threading
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np

from ai.recognition.landmark_features import MAX_HANDS, features_for_result


class StaticRecognizer:
    def __init__(self, model_path: Path, landmarker_path: Path) -> None:
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.labels = bundle["labels"]
        self._lock = threading.Lock()
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(landmarker_path)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=MAX_HANDS,
        )
        self.landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def extract_features(self, image_bytes: bytes) -> tuple[list[float] | None, int]:
        encoded = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("That file could not be read as an image.")
        height, width = bgr.shape[:2]
        if width < 2 or height < 2:
            raise ValueError("The image is too small to analyze.")

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        with self._lock:
            result = self.landmarker.detect(mp_image)
        return features_for_result(result), len(result.hand_landmarks)

    def predict_features(self, vector: list[float] | None, detected_hands: int = 1) -> dict[str, object]:
        if vector is None:
            return {"detected": False, "label": None, "message": "No hand found. Try a clear image with your hand fully in frame."}
        if len(vector) != 128:
            raise ValueError(f"Expected 128 landmark features, got {len(vector)}.")

        sample = np.asarray([vector], dtype=np.float32)
        if not np.isfinite(sample).all() or not np.any(sample):
            return {"detected": False, "label": None, "message": "No hand found. Try a clear image with your hand fully in frame."}
        label = str(self.model.predict(sample)[0])
        scores = np.asarray(self.model.decision_function(sample))[0]
        ordered_scores = np.sort(scores)
        confidence_margin = float(ordered_scores[-1] - ordered_scores[-2])
        return {
            "detected": True,
            "label": label,
            "confidence_margin": confidence_margin,
            "detected_hands": detected_hands,
            "message": "Static alphabet prediction. This prototype does not recognize motion-based signs.",
        }

    def predict(self, image_bytes: bytes) -> dict[str, object]:
        vector, detected_hands = self.extract_features(image_bytes)
        return self.predict_features(vector, detected_hands)

    def close(self) -> None:
        self.landmarker.close()
