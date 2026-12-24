"""Shared test fixtures for isolated SignBridge backend API tests."""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient

from backend.app.api.auth import router as auth_router
from backend.app.api.calls import router as calls_router
from backend.app.api.captions import router as captions_router
from backend.app.api.recognition import router as recognition_router
from backend.app.api.translation import router as translation_router
from backend.app.api.users import router as users_router
from backend.app.config import Settings
from backend.app.services.translation import TranslationService
from backend.app.storage.store import SignBridgeStore


class FakeStaticRecognizer:
    labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

    def extract_features(self, image_bytes: bytes) -> tuple[list[float] | None, int]:
        if image_bytes == b"no-hand":
            return None, 0
        return [0.1] * 128, 1

    def predict_features(self, vector: list[float] | None, detected_hands: int = 1) -> dict[str, object]:
        if vector is None:
            return {"detected": False, "label": None, "message": "No hand found."}
        return {"detected": True, "label": "A", "confidence_margin": 1.5, "detected_hands": detected_hands}

    def predict(self, image_bytes: bytes) -> dict[str, object]:
        if image_bytes == b"no-hand":
            return {"detected": False, "label": None, "message": "No hand found."}
        return {"detected": True, "label": "A", "confidence_margin": 1.5, "detected_hands": 1}


class FakeWordRecognizer:
    frames = 12
    feature_count = 128
    labels = ["hello", "thank you", "water", "wanted", "doctor", "help", "mother", "yes", "no"]

    def predict(self, window: list[list[float]]) -> dict[str, object]:
        if len(window) != self.frames:
            return {"ready": False, "detected": False, "label": None}
        first_val = float(window[0][0])
        if first_val < 0:
            return {"ready": True, "detected": False, "label": None, "reason": "low_confidence"}
        label = "hello" if first_val < 0.5 else "water"
        return {"ready": True, "detected": True, "label": label, "confidence": 0.91, "cosine_sim": 0.72}


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    settings = Settings(
        db_path=tmp_path / "test_signbridge.db",
        jwt_secret="test-secret-key-for-pytest",
        token_ttl_seconds=3600,
    )
    app = FastAPI(title="SignBridge Test API")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_origin_regex=r"^chrome-extension://[a-z]{32}$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.settings = settings
    app.state.store = SignBridgeStore(settings.db_path)
    app.state.static_recognizer = FakeStaticRecognizer()
    app.state.word_recognizer = FakeWordRecognizer()
    app.state.translator = TranslationService(app.state.word_recognizer.labels)

    app.include_router(auth_router)
    app.include_router(users_router)
    app.include_router(recognition_router)
    app.include_router(captions_router)
    app.include_router(calls_router)
    app.include_router(translation_router)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    with TestClient(app) as tc:
        yield tc
    app.state.store.close()
