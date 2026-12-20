from __future__ import annotations

import csv
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool


router = APIRouter(prefix="/api/recognize", tags=["recognition"])
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ROOT = Path(__file__).resolve().parents[3]
SAMPLES_ROOT = ROOT / "data" / "interim" / "webcam_samples"
FEATURES_CSV = SAMPLES_ROOT / "features.csv"
FEATURE_COLUMNS = [f"f{i:03d}" for i in range(128)]
SAMPLE_WRITE_LOCK = threading.Lock()


@router.post("/static")
async def recognize_static(
    request: Request,
    file: UploadFile = File(...),
) -> dict[str, object]:
    """Recognize one static alphabet pose in an uploaded image."""
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Upload an image file.")
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image must be 10 MB or smaller.")
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    recognizer = request.app.state.static_recognizer
    try:
        return await run_in_threadpool(recognizer.predict, data)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.post("/static-samples")
async def save_static_sample(
    request: Request,
    label: str = Form(...),
    signer_id: str = Form(...),
    session_id: str = Form(...),
    file: UploadFile = File(...),
) -> dict[str, object]:
    """Save one explicitly labeled image and its landmark features locally."""
    if not re.fullmatch(r"[A-Z]", label):
        raise HTTPException(status_code=422, detail="Choose one alphabet label from A to Z.")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", signer_id):
        raise HTTPException(status_code=422, detail="Signer ID must use 1–32 letters, numbers, underscores, or hyphens.")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", session_id):
        raise HTTPException(status_code=422, detail="Session ID must use 1–32 letters, numbers, underscores, or hyphens.")
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Upload an image file.")
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image must be 10 MB or smaller.")
    if not data:
        raise HTTPException(status_code=400, detail="The captured image is empty.")

    recognizer = request.app.state.static_recognizer

    def save() -> dict[str, object]:
        vector, hand_count = recognizer.extract_features(data)
        if vector is None:
            raise ValueError("No hand found in this frame. Move closer or improve the lighting, then try again.")

        sample_id = uuid.uuid4().hex
        sample_dir = SAMPLES_ROOT / signer_id / session_id / label
        sample_dir.mkdir(parents=True, exist_ok=True)
        image_path = sample_dir / f"{sample_id}.jpg"
        relative_path = image_path.relative_to(ROOT).as_posix()
        now = datetime.now(timezone.utc).isoformat()
        row = {
            "path": relative_path,
            "label": label,
            "signer_id": signer_id,
            "session_id": session_id,
            "captured_at_utc": now,
            **{column: value for column, value in zip(FEATURE_COLUMNS, vector)},
        }
        with SAMPLE_WRITE_LOCK:
            image_path.write_bytes(data)
            has_header = FEATURES_CSV.exists() and FEATURES_CSV.stat().st_size > 0
            with FEATURES_CSV.open("a", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=("path", "label", "signer_id", "session_id", "captured_at_utc", *FEATURE_COLUMNS))
                if not has_header:
                    writer.writeheader()
                writer.writerow(row)
            count = sum(1 for _ in sample_dir.glob("*.jpg"))
        return {"saved": True, "label": label, "session_sample_count": count, "detected_hands": hand_count}

    try:
        return await run_in_threadpool(save)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.websocket("/live")
async def recognize_live(websocket: WebSocket) -> None:
    """Receive sampled JPEG frames and return a prediction for each frame."""
    await websocket.accept()
    recognizer = websocket.app.state.static_recognizer
    try:
        while True:
            frame = await websocket.receive_bytes()
            if len(frame) > MAX_UPLOAD_BYTES:
                await websocket.send_json({
                    "detected": False,
                    "label": None,
                    "message": "Frame is too large. Reduce the camera resolution and try again.",
                })
                continue
            try:
                result = await run_in_threadpool(recognizer.predict, frame)
                await websocket.send_json(result)
            except ValueError as error:
                await websocket.send_json({"detected": False, "label": None, "message": str(error)})
    except WebSocketDisconnect:
        return
