"""Tests for vocabulary, word sample saving, utterance live-words WebSocket, and real model boot."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.api import recognition
from backend.app.config import Settings
from backend.app.main import create_app


def test_vocabulary_and_word_sample_collection(client: TestClient, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(recognition, "SAMPLES_ROOT", tmp_path / "samples")
    monkeypatch.setattr(recognition, "WORD_FEATURES_NPZ", tmp_path / "samples" / "confirmed_word_features.npz")

    vocab = client.get("/api/recognize/vocabulary")
    assert vocab.status_code == 200
    assert vocab.json()["alphabet_count"] == 26
    assert "hello" in vocab.json()["words"]

    seq = [[0.2] * 128 for _ in range(12)]
    saved = client.post(
        "/api/recognize/word-samples",
        data={
            "label": "Hello",
            "signer_id": "tester_1",
            "session_id": "sess_1",
            "frames_json": json.dumps(seq),
        },
    )
    assert saved.status_code == 200
    assert saved.json()["saved"] is True
    assert saved.json()["label"] == "hello"
    assert saved.json()["label_sample_count"] == 1

    bad = client.post(
        "/api/recognize/word-samples",
        data={
            "label": "Hello",
            "signer_id": "tester_1",
            "session_id": "sess_1",
            "frames_json": json.dumps([[0.2] * 10]),
        },
    )
    assert bad.status_code == 422


def test_live_words_landmarks_and_utterance_flush(client: TestClient) -> None:
    with client.websocket_connect("/api/recognize/live-words") as ws:
        ws.send_json({"type": "landmarks", "frames": [[0.1] * 128 for _ in range(12)]})
        r1 = ws.receive_json()
        assert r1["detected"] is True
        assert r1["label"] == "hello"
        assert r1["utterance_tokens"] == ["hello"]
        assert r1["utterance_final"] is False

        ws.send_json({"type": "landmarks", "frames": [[0.7] * 128 for _ in range(12)]})
        r2 = ws.receive_json()
        assert r2["label"] == "water"
        assert r2["utterance_tokens"] == ["hello", "water"]
        assert r2["english_text"] == "Hello water"
        assert r2["hindi_text"] == "नमस्ते पानी"

        ws.send_json({"type": "flush"})
        flushed = ws.receive_json()
        assert flushed["utterance_final"] is True
        assert flushed["utterance_tokens"] == ["hello", "water"]


def test_single_frame_landmark_streaming_and_pause_finalization(client: TestClient) -> None:
    with client.websocket_connect("/api/recognize/live") as ws_alpha:
        ws_alpha.send_json({"type": "landmark_frame", "vector": [0.1] * 128, "detected_hands": 1})
        res = ws_alpha.receive_json()
        assert res["detected"] is True
        assert res["label"] == "A"

        ws_alpha.send_json({"type": "landmark_frame", "vector": None, "detected_hands": 0})
        miss = ws_alpha.receive_json()
        assert miss["detected"] is False

    with client.websocket_connect("/api/recognize/live-words") as ws_words:
        # Fill 12-frame rolling buffer via single-frame landmark messages
        for _ in range(11):
            ws_words.send_json({"type": "landmark_frame", "vector": [0.1] * 128, "detected_hands": 1})
            r = ws_words.receive_json()
            assert r["ready"] is False
        ws_words.send_json({"type": "landmark_frame", "vector": [0.1] * 128, "detected_hands": 1})
        pred = ws_words.receive_json()
        assert pred["ready"] is True
        assert pred["detected"] is True
        assert pred["label"] == "hello"
        assert pred["utterance_tokens"] == ["hello"]
        assert pred["utterance_final"] is False

        # Trigger pause finalization (3 misses flush window + 8 idle frames finalize utterance)
        for _ in range(11):
            ws_words.send_json({"type": "landmark_frame", "vector": None, "detected_hands": 0})
            idle = ws_words.receive_json()
            if idle.get("utterance_final"):
                break
        assert idle["utterance_final"] is True
        assert idle["english_text"] == "Hello"
        assert idle["hindi_text"] == "नमस्ते"


def test_real_app_startup_and_health(tmp_path: Path) -> None:
    settings = Settings(db_path=tmp_path / "real_boot.db")
    app = create_app(settings)
    with TestClient(app) as real_client:
        health = real_client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}

        vocab = real_client.get("/api/recognize/vocabulary")
        assert vocab.status_code == 200
        assert vocab.json()["word_count"] == 590
