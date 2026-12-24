"""Tests for auth, user settings, personal dictionary, and opt-in history."""
from __future__ import annotations

from fastapi.testclient import TestClient


def _auth_headers(client: TestClient, email: str = "signer@example.com") -> dict[str, str]:
    resp = client.post(
        "/api/auth/register",
        json={"email": email, "display_name": "Test Signer", "password": "strongpassword123"},
    )
    assert resp.status_code == 201, resp.text
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_register_login_and_me(client: TestClient) -> None:
    headers = _auth_headers(client, "alice@example.com")
    me = client.get("/api/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["email"] == "alice@example.com"

    dup = client.post(
        "/api/auth/register",
        json={"email": "alice@example.com", "display_name": "Alice", "password": "strongpassword123"},
    )
    assert dup.status_code == 409

    bad_login = client.post("/api/auth/login", json={"email": "alice@example.com", "password": "wrong"})
    assert bad_login.status_code == 401

    good_login = client.post(
        "/api/auth/login",
        json={"email": "alice@example.com", "password": "strongpassword123"},
    )
    assert good_login.status_code == 200
    assert "access_token" in good_login.json()

    assert client.get("/api/auth/me").status_code == 401


def test_settings_and_personal_dictionary_crud(client: TestClient) -> None:
    headers = _auth_headers(client, "bob@example.com")

    s0 = client.get("/api/me/settings", headers=headers)
    assert s0.status_code == 200
    assert s0.json()["target_language"] == "English"
    assert s0.json()["save_history"] is False

    s1 = client.put(
        "/api/me/settings",
        headers=headers,
        json={"target_language": "Hindi", "caption_speed": 1.25, "tts_enabled": True},
    )
    assert s1.status_code == 200
    assert s1.json()["target_language"] == "Hindi"
    assert s1.json()["caption_speed"] == 1.25
    assert s1.json()["tts_enabled"] is True

    created = client.post(
        "/api/me/dictionary",
        headers=headers,
        json={"word": "chai", "meaning": "चाय", "language": "Hindi", "notes": "Morning drink"},
    )
    assert created.status_code == 201
    entry_id = created.json()["id"]

    listed = client.get("/api/me/dictionary", headers=headers)
    assert listed.status_code == 200
    assert len(listed.json()) == 1
    assert listed.json()[0]["word"] == "chai"

    patched = client.patch(
        f"/api/me/dictionary/{entry_id}",
        headers=headers,
        json={"meaning": "गरम चाय"},
    )
    assert patched.status_code == 200
    assert patched.json()["meaning"] == "गरम चाय"

    deleted = client.delete(f"/api/me/dictionary/{entry_id}", headers=headers)
    assert deleted.status_code == 200
    assert client.get("/api/me/dictionary", headers=headers).json() == []


def test_opt_in_history_and_deletion_controls(client: TestClient) -> None:
    headers = _auth_headers(client, "cara@example.com")

    blocked = client.post(
        "/api/me/history",
        headers=headers,
        json={"title": "Call 1", "source_text": "hello", "translated_text": "Hello", "glosses": ["hello"]},
    )
    assert blocked.status_code == 403

    client.put("/api/me/settings", headers=headers, json={"save_history": True})
    saved1 = client.post(
        "/api/me/history",
        headers=headers,
        json={"room_id": "abc123", "title": "Doctor call", "source_text": "help", "translated_text": "Help", "glosses": ["help"]},
    )
    assert saved1.status_code == 201
    session_id = saved1.json()["session_id"]

    saved2 = client.post(
        "/api/me/history",
        headers=headers,
        json={"session_id": session_id, "source_text": "water", "translated_text": "Water", "glosses": ["water"]},
    )
    assert saved2.status_code == 201

    sessions = client.get("/api/me/history", headers=headers)
    assert sessions.status_code == 200
    assert len(sessions.json()) == 1
    assert sessions.json()[0]["entry_count"] == 2

    detail = client.get(f"/api/me/history/{session_id}", headers=headers)
    assert detail.status_code == 200
    assert len(detail.json()["entries"]) == 2

    purged = client.delete("/api/me/history", headers=headers)
    assert purged.status_code == 200
    assert purged.json()["deleted_sessions"] == 1
    assert client.get("/api/me/history", headers=headers).json() == []
