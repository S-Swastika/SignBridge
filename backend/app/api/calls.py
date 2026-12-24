"""Bidirectional call rooms with explicit room codes and typed WebSocket events."""
from __future__ import annotations

import asyncio
import re
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, WebSocket, WebSocketDisconnect

from backend.app.auth.security import get_optional_user
from backend.app.models.schemas import (
    CallRoomInfo,
    CreateCallRoomRequest,
    CreateCallRoomResponse,
    UserPublic,
)

router = APIRouter(prefix="/api/calls", tags=["calls"])
CALL_ROOMS: dict[str, dict[str, object]] = {}
CALL_LOCK = asyncio.Lock()
_ROOM_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")


def _normalize_room_key(room_id: str) -> str:
    return room_id.strip().lower()


@router.post("", response_model=CreateCallRoomResponse, status_code=201)
async def create_call_room(
    request: Request,
    payload: CreateCallRoomRequest | None = None,
    user: Annotated[UserPublic | None, Depends(get_optional_user)] = None,
) -> CreateCallRoomResponse:
    label = payload.label if payload is not None else ""
    created_by = user.id if user is not None else None
    created = request.app.state.store.create_call_room(label=label, created_by=created_by)
    return CreateCallRoomResponse(
        room_id=created["room_id"],
        room_code=created["room_code"],
        ws_path=f"/api/calls/{created['room_id']}",
        created_at=created["created_at"],
    )


@router.get("/{room_ref}", response_model=CallRoomInfo)
async def get_call_room(request: Request, room_ref: str) -> CallRoomInfo:
    found = request.app.state.store.get_call_room(room_ref)
    if found is None:
        raise HTTPException(status_code=404, detail="Call room not found.")
    key = _normalize_room_key(found["room_id"])
    async with CALL_LOCK:
        live = CALL_ROOMS.get(key)
        active = len(live["participants"]) if live else 0
    return CallRoomInfo(
        room_id=found["room_id"],
        room_code=found["room_code"],
        label=found["label"],
        active_participants=active,
        created_at=found["created_at"],
    )


async def _broadcast(
    peers: tuple[WebSocket, ...],
    sender: WebSocket | None,
    payload: dict[str, object],
) -> int:
    sent = 0
    for peer in peers:
        if peer is sender:
            continue
        try:
            await peer.send_json(payload)
            sent += 1
        except Exception:
            pass
    return sent


@router.websocket("/{room_id}")
async def bidirectional_call_socket(websocket: WebSocket, room_id: str) -> None:
    """Bidirectional relay for interim/final sign captions, speech transcripts, avatar cues, and invites."""
    if not _ROOM_ID_RE.fullmatch(room_id):
        await websocket.close(code=1008, reason="Invalid call room identifier")
        return

    key = _normalize_room_key(room_id)
    participant_id = uuid.uuid4().hex[:10]
    participant_info = {
        "participant_id": participant_id,
        "role": "participant",
        "target_language": "English",
    }

    async with CALL_LOCK:
        room = CALL_ROOMS.setdefault(
            key,
            {
                "participants": {},
                "latest_caption": None,
                "latest_avatar": None,
            },
        )
        participants = room["participants"]
        assert isinstance(participants, dict)
        participants[websocket] = participant_info
        latest_caption = room["latest_caption"]
        latest_avatar = room["latest_avatar"]
        roster = list(participants.values())

    await websocket.accept()
    translator = websocket.app.state.translator

    try:
        await websocket.send_json(
            {
                "type": "room_state",
                "room_id": key,
                "participant_id": participant_id,
                "participants": roster,
                "latest_caption": latest_caption,
                "latest_avatar": latest_avatar,
            }
        )

        while True:
            message = await websocket.receive_json()
            if not isinstance(message, dict):
                continue
            msg_type = str(message.get("type", "")).strip()

            if msg_type == "ping":
                await websocket.send_json({"type": "pong"})
                continue

            if msg_type == "join":
                role = str(message.get("role", "participant"))[:32]
                lang = "Hindi" if message.get("target_language") == "Hindi" else "English"
                async with CALL_LOCK:
                    room = CALL_ROOMS.get(key)
                    if room:
                        participants = room["participants"]
                        participants[websocket]["role"] = role
                        participants[websocket]["target_language"] = lang
                        peers = tuple(participants.keys())
                        roster = list(participants.values())
                    else:
                        peers = ()
                await _broadcast(
                    peers,
                    websocket,
                    {
                        "type": "participant_joined",
                        "participant": {"participant_id": participant_id, "role": role, "target_language": lang},
                        "participants": roster,
                    },
                )
                continue

            if msg_type in {"caption_interim", "caption_final"}:
                raw_tokens = message.get("tokens")
                tokens = [str(t).strip()[:64] for t in raw_tokens[:64]] if isinstance(raw_tokens, list) else []
                text = str(message.get("text", ""))[:512]
                utterance_id = str(message.get("utterance_id", ""))[:32]
                translation = (
                    translator.gloss_to_text(tokens, target_language="English")
                    if tokens
                    else {"english_text": text, "hindi_text": text, "translated_text": text}
                )
                payload = {
                    "type": msg_type,
                    "from_participant": participant_id,
                    "utterance_id": utterance_id,
                    "tokens": tokens,
                    "text": text or translation["english_text"],
                    "english_text": translation["english_text"],
                    "hindi_text": translation["hindi_text"],
                    "is_final": msg_type == "caption_final",
                }
                async with CALL_LOCK:
                    room = CALL_ROOMS.get(key)
                    if room:
                        room["latest_caption"] = payload
                        peers = tuple(room["participants"].keys())
                    else:
                        peers = ()
                await _broadcast(peers, websocket, payload)
                continue

            if msg_type == "speech_transcript":
                text = str(message.get("text", ""))[:512]
                source_lang = "Hindi" if message.get("source_language") == "Hindi" else "English"
                avatar_payload = translator.text_to_isl_sequence(text, source_language=source_lang)
                event = {
                    "type": "avatar_sequence",
                    "from_participant": participant_id,
                    **avatar_payload,
                }
                async with CALL_LOCK:
                    room = CALL_ROOMS.get(key)
                    if room:
                        room["latest_avatar"] = event
                        peers = tuple(room["participants"].keys())
                    else:
                        peers = ()
                await _broadcast(peers, None, event)
                continue

            if msg_type == "avatar_sequence":
                event = {
                    "type": "avatar_sequence",
                    "from_participant": participant_id,
                    "text": str(message.get("text", ""))[:512],
                    "isl_glosses": list(message.get("isl_glosses", []))[:64],
                    "avatar_cues": list(message.get("avatar_cues", []))[:64],
                }
                async with CALL_LOCK:
                    room = CALL_ROOMS.get(key)
                    peers = tuple(room["participants"].keys()) if room else ()
                await _broadcast(peers, websocket, event)
                continue

            if msg_type == "invite":
                async with CALL_LOCK:
                    room = CALL_ROOMS.get(key)
                    peers = tuple(room["participants"].keys()) if room else ()
                notified = await _broadcast(
                    peers,
                    websocket,
                    {"type": "invite", "from_participant": participant_id, "language": "English"},
                )
                await websocket.send_json({"type": "invite_sent", "peers_notified": notified})
                continue

            if msg_type == "invite_accepted":
                async with CALL_LOCK:
                    room = CALL_ROOMS.get(key)
                    peers = tuple(room["participants"].keys()) if room else ()
                await _broadcast(peers, websocket, {"type": "invite_accepted", "from_participant": participant_id})
                continue
    except WebSocketDisconnect:
        pass
    finally:
        left_peers: tuple[WebSocket, ...] = ()
        async with CALL_LOCK:
            room = CALL_ROOMS.get(key)
            if room:
                participants = room["participants"]
                assert isinstance(participants, dict)
                participants.pop(websocket, None)
                if not participants:
                    CALL_ROOMS.pop(key, None)
                else:
                    left_peers = tuple(participants.keys())
        if left_peers:
            await _broadcast(left_peers, None, {"type": "participant_left", "participant_id": participant_id})
