from __future__ import annotations

import asyncio
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

router = APIRouter(prefix="/api/captions", tags=["captions"])
ROOMS: dict[str, dict[str, object]] = {}
ROOM_LOCK = asyncio.Lock()


@router.websocket("/auto/{room_id}")
async def automatic_captions_socket(websocket: WebSocket, room_id: str) -> None:
    """Pair call participants by a shared hash of the call URL."""
    if len(room_id) != 64 or any(char not in "0123456789abcdef" for char in room_id):
        await websocket.close(code=1008, reason="Invalid call room")
        return
    async with ROOM_LOCK:
        room = ROOMS.setdefault(room_id, {"connections": set(), "text": ""})
        connections = room["connections"]
        assert isinstance(connections, set)
        connections.add(websocket)
        current_text = str(room.get("text", ""))
    await websocket.accept()
    try:
        if current_text:
            await websocket.send_json({"type": "caption", "text": current_text})
        while True:
            message = await websocket.receive_json()
            if not isinstance(message, dict):
                continue
            msg_type = message.get("type")
            if msg_type == "invite":
                payload = {"type": "invite", "language": "English"}
                async with ROOM_LOCK:
                    room = ROOMS.get(room_id)
                    peers = tuple(room["connections"]) if room else ()
                notified = 0
                for peer in peers:
                    if peer is not websocket:
                        try:
                            await peer.send_json(payload)
                            notified += 1
                        except Exception:
                            pass
                await websocket.send_json({"type": "invite_sent", "peers_notified": notified})
                continue
            if msg_type == "invite_accepted":
                async with ROOM_LOCK:
                    room = ROOMS.get(room_id)
                    peers = tuple(room["connections"]) if room else ()
                for peer in peers:
                    if peer is not websocket:
                        try:
                            await peer.send_json({"type": "invite_accepted"})
                        except Exception:
                            pass
                continue
            if msg_type != "caption":
                continue
            payload = {"type": "caption", "text": str(message.get("text", ""))[:512]}
            async with ROOM_LOCK:
                room = ROOMS.get(room_id)
                if room:
                    room["text"] = payload["text"]
                    peers = tuple(room["connections"])
                else:
                    peers = ()
            for peer in peers:
                if peer is not websocket:
                    try:
                        await peer.send_json(payload)
                    except Exception:
                        pass
    except WebSocketDisconnect:
        pass
    finally:
        async with ROOM_LOCK:
            room = ROOMS.get(room_id)
            if room:
                room["connections"].discard(websocket)
                if not room["connections"]:
                    ROOMS.pop(room_id, None)
