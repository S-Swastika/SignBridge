"""Tests for bidirectional call rooms, legacy captions relay, and translation endpoints."""
from __future__ import annotations

from fastapi.testclient import TestClient


def test_explicit_call_room_and_bidirectional_events(client: TestClient) -> None:
    created = client.post("/api/calls", json={"label": "Team standup"})
    assert created.status_code == 201
    data = created.json()
    room_code = data["room_code"]
    assert len(room_code) == 6

    info = client.get(f"/api/calls/{room_code}")
    assert info.status_code == 200
    assert info.json()["label"] == "Team standup"

    with client.websocket_connect(data["ws_path"]) as ws1:
        state1 = ws1.receive_json()
        assert state1["type"] == "room_state"
        with client.websocket_connect(data["ws_path"]) as ws2:
            state2 = ws2.receive_json()
            assert state2["type"] == "room_state"

            ws2.send_json({"type": "join", "role": "speaker", "target_language": "Hindi"})
            joined = ws1.receive_json()
            assert joined["type"] == "participant_joined"
            assert joined["participant"]["target_language"] == "Hindi"

            # Direction 1: Signer -> Speaker interim & final captions
            ws1.send_json({"type": "caption_final", "utterance_id": "u1", "tokens": ["hello", "water"], "text": "hello water"})
            cap = ws2.receive_json()
            assert cap["type"] == "caption_final"
            assert cap["is_final"] is True
            assert cap["english_text"] == "Hello water"
            assert cap["hindi_text"] == "नमस्ते पानी"

            # Direction 2: Speaker -> Signer speech transcript -> avatar sequence
            ws2.send_json({"type": "speech_transcript", "text": "I need water please", "source_language": "English"})
            av1 = ws1.receive_json()
            av2 = ws2.receive_json()
            assert av1["type"] == "avatar_sequence"
            assert av2["type"] == "avatar_sequence"
            assert av1["supported_glosses"] == ["wanted", "water"]
            assert len(av1["avatar_cues"]) >= 2

            # Heartbeat & optional invite
            ws1.send_json({"type": "ping"})
            assert ws1.receive_json() == {"type": "pong"}

            ws1.send_json({"type": "invite", "language": "English"})
            ack = ws1.receive_json()
            assert ack == {"type": "invite_sent", "peers_notified": 1}
            inv = ws2.receive_json()
            assert inv["type"] == "invite"


def test_legacy_auto_captions_websocket_preserved(client: TestClient) -> None:
    room = "a" * 64
    with client.websocket_connect(f"/api/captions/auto/{room}") as ws1:
        with client.websocket_connect(f"/api/captions/auto/{room}") as ws2:
            ws1.send_json({"type": "invite", "language": "English"})
            assert ws1.receive_json() == {"type": "invite_sent", "peers_notified": 1}
            assert ws2.receive_json() == {"type": "invite", "language": "English"}
            ws1.send_json({"type": "caption", "text": "HELLO"})
            assert ws2.receive_json() == {"type": "caption", "text": "HELLO"}


def test_translation_endpoints_with_custom_dictionary(client: TestClient) -> None:
    reg = client.post(
        "/api/auth/register",
        json={"email": "dict@example.com", "display_name": "Dict User", "password": "strongpassword123"},
    )
    headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}
    client.post(
        "/api/me/dictionary",
        headers=headers,
        json={"word": "doctor", "meaning": "चिकित्सक", "language": "Hindi"},
    )

    resp = client.post(
        "/api/translate/gloss-to-text",
        headers=headers,
        json={"glosses": ["doctor", "help"], "target_language": "Hindi"},
    )
    assert resp.status_code == 200
    assert resp.json()["translated_text"] == "चिकित्सक मदद"

    seq = client.post(
        "/api/translate/text-to-isl",
        json={"text": "Thank you for the water", "source_language": "English"},
    )
    assert seq.status_code == 200
    assert "thank you" in seq.json()["supported_glosses"]
    assert "water" in seq.json()["supported_glosses"]
