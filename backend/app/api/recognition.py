from __future__ import annotations

import csv
import json
import re
import threading
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool

from backend.app.services.translation import UtteranceSegmenter

router = APIRouter(prefix="/api/recognize", tags=["recognition"])
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ROOT = Path(__file__).resolve().parents[3]
SAMPLES_ROOT = ROOT / "datasets" / "interim" / "webcam_samples"
FEATURES_CSV = SAMPLES_ROOT / "features.csv"
WORD_FEATURES_NPZ = SAMPLES_ROOT / "confirmed_word_features.npz"
FEATURE_COLUMNS = [f"f{i:03d}" for i in range(128)]
SAMPLE_WRITE_LOCK = threading.Lock()
WORD_SAMPLE_WRITE_LOCK = threading.Lock()


@router.get("/vocabulary")
async def get_vocabulary(request: Request) -> dict[str, object]:
    """Return active alphabet and word vocabularies served by the recognition models."""
    static_labels = [str(x) for x in request.app.state.static_recognizer.labels]
    word_labels = [str(x) for x in request.app.state.word_recognizer.labels]
    return {
        "alphabet": static_labels,
        "words": word_labels,
        "alphabet_count": len(static_labels),
        "word_count": len(word_labels),
    }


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
                writer = csv.DictWriter(
                    stream,
                    fieldnames=("path", "label", "signer_id", "session_id", "captured_at_utc", *FEATURE_COLUMNS),
                )
                if not has_header:
                    writer.writeheader()
                writer.writerow(row)
            count = sum(1 for _ in sample_dir.glob("*.jpg"))
        return {"saved": True, "label": label, "session_sample_count": count, "detected_hands": hand_count}

    try:
        return await run_in_threadpool(save)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.post("/word-samples")
async def save_word_sample(
    request: Request,
    label: str = Form(...),
    signer_id: str = Form(...),
    session_id: str = Form(...),
    frames_json: str = Form(...),
) -> dict[str, object]:
    """Save one explicitly labeled 12-frame word landmark sequence locally for personalization."""
    cleaned_label = re.sub(r"\s+", " ", label.strip().lower())
    if not re.fullmatch(r"[a-z0-9 ()_-]{1,64}", cleaned_label):
        raise HTTPException(status_code=422, detail="Provide a valid word label (1–64 characters).")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", signer_id):
        raise HTTPException(status_code=422, detail="Signer ID must use 1–32 letters, numbers, underscores, or hyphens.")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", session_id):
        raise HTTPException(status_code=422, detail="Session ID must use 1–32 letters, numbers, underscores, or hyphens.")

    expected_frames = request.app.state.word_recognizer.frames
    expected_features = request.app.state.word_recognizer.feature_count
    try:
        raw_frames = json.loads(frames_json)
        arr = np.asarray(raw_frames, dtype=np.float32)
    except Exception as exc:
        raise HTTPException(status_code=422, detail="frames_json must be a JSON 2D array of landmarks.") from exc

    if arr.ndim != 2 or arr.shape != (expected_frames, expected_features):
        raise HTTPException(
            status_code=422,
            detail=f"Expected landmark sequence shape ({expected_frames}, {expected_features}), got {tuple(arr.shape)}.",
        )
    if not np.isfinite(arr).all() or not np.any(arr):
        raise HTTPException(status_code=422, detail="Landmark sequence must contain finite non-zero hand features.")

    flat = arr.reshape(1, -1)

    def save() -> dict[str, object]:
        SAMPLES_ROOT.mkdir(parents=True, exist_ok=True)
        meta_path = SAMPLES_ROOT / "word_samples_metadata.csv"
        now = datetime.now(timezone.utc).isoformat()
        with WORD_SAMPLE_WRITE_LOCK:
            if WORD_FEATURES_NPZ.is_file():
                existing = np.load(WORD_FEATURES_NPZ, allow_pickle=False)
                X_all = np.concatenate((np.asarray(existing["X"], dtype=np.float32), flat))
                y_all = np.concatenate((np.asarray(existing["y"]).astype(str), np.asarray([cleaned_label], dtype=str)))
            else:
                X_all = flat
                y_all = np.asarray([cleaned_label], dtype=str)
            np.savez_compressed(WORD_FEATURES_NPZ, X=X_all, y=y_all)

            has_header = meta_path.exists() and meta_path.stat().st_size > 0
            with meta_path.open("a", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=("label", "signer_id", "session_id", "captured_at_utc"))
                if not has_header:
                    writer.writeheader()
                writer.writerow(
                    {
                        "label": cleaned_label,
                        "signer_id": signer_id,
                        "session_id": session_id,
                        "captured_at_utc": now,
                    }
                )
            label_total = int((y_all == cleaned_label).sum())
        return {
            "saved": True,
            "label": cleaned_label,
            "label_sample_count": label_total,
            "total_word_samples": int(len(y_all)),
        }

    return await run_in_threadpool(save)


@router.websocket("/live")
async def recognize_live(websocket: WebSocket) -> None:
    """Receive sampled JPEG frames or JSON landmark vectors and return a prediction."""
    await websocket.accept()
    recognizer = websocket.app.state.static_recognizer
    try:
        while True:
            packet = await websocket.receive()
            if packet.get("type") == "websocket.disconnect":
                break
            text_payload = packet.get("text")
            if text_payload is not None:
                try:
                    msg = json.loads(text_payload)
                except ValueError:
                    await websocket.send_json({"detected": False, "label": None, "message": "Invalid JSON frame."})
                    continue
                if msg.get("type") == "landmark_frame":
                    vec = msg.get("vector")
                    hands = int(msg.get("detected_hands", 1 if vec is not None else 0))
                    try:
                        result = await run_in_threadpool(recognizer.predict_features, vec, hands)
                        await websocket.send_json(result)
                    except ValueError as error:
                        await websocket.send_json({"detected": False, "label": None, "message": str(error)})
                continue

            frame = packet.get("bytes")
            if frame is None:
                continue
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


def _attach_utterance_translation(
    payload: dict[str, object],
    utterance: dict[str, object] | None,
    translator: object,
) -> dict[str, object]:
    if utterance is None:
        return payload
    tokens = list(utterance.get("utterance_tokens", []))
    translated = translator.gloss_to_text(tokens, target_language="English")
    payload.update(utterance)
    payload["english_text"] = translated["english_text"]
    payload["hindi_text"] = translated["hindi_text"]
    return payload


@router.websocket("/live-words")
async def recognize_live_words(websocket: WebSocket) -> None:
    """Recognize rolling 12-frame windows (JPEG bytes or JSON landmarks) with pause-based utterance segmentation."""
    await websocket.accept()
    static = websocket.app.state.static_recognizer
    word_model = websocket.app.state.word_recognizer
    translator = websocket.app.state.translator

    max_history = word_model.frames * 2
    min_flush_frames = max(6, word_model.frames // 2)
    window: deque[list[float]] = deque(maxlen=max_history)
    misses = 0
    emitted_in_segment = 0
    segmenter = UtteranceSegmenter(pause_frames=8)

    def sample_window(frames_list: list[list[float]]) -> list[list[float]]:
        indices = np.linspace(0, len(frames_list) - 1, word_model.frames, dtype=int)
        return [frames_list[int(i)] for i in indices]

    async def process_frame_features(features: list[float] | None, hands: int) -> None:
        nonlocal misses, emitted_in_segment
        if features is None:
            misses += 1
            if misses < 3 and window:
                await websocket.send_json({"ready": False, "detected": False, "label": None, "detected_hands": 0})
                return
            if emitted_in_segment < 2 and len(window) >= min_flush_frames:
                prediction = await run_in_threadpool(word_model.predict, sample_window(list(window)))
                prediction["detected_hands"] = 0
                prediction["final"] = True
                window.clear()
                misses = 0
                emitted_in_segment = 0
                if prediction.get("detected") and prediction.get("label"):
                    utt = segmenter.add_token(str(prediction["label"]))
                    _attach_utterance_translation(prediction, utt, translator)
                await websocket.send_json(prediction)
                return
            window.clear()
            emitted_in_segment = 0
            final_utt = segmenter.mark_idle()
            resp: dict[str, object] = {"ready": True, "detected": False, "label": None, "detected_hands": 0}
            _attach_utterance_translation(resp, final_utt, translator)
            await websocket.send_json(resp)
            return

        if len(features) != word_model.feature_count:
            raise ValueError(f"Expected {word_model.feature_count} landmark features, got {len(features)}.")
        misses = 0
        window.append(features)
        if len(window) < word_model.frames:
            await websocket.send_json({"ready": False, "detected": True, "label": None, "detected_hands": hands})
            return
        prediction = await run_in_threadpool(word_model.predict, sample_window(list(window)))
        if prediction.get("detected") and prediction.get("label"):
            emitted_in_segment += 1
            utt = segmenter.add_token(str(prediction["label"]))
            _attach_utterance_translation(prediction, utt, translator)
        prediction["detected_hands"] = hands
        await websocket.send_json(prediction)

    try:
        while True:
            packet = await websocket.receive()
            if packet.get("type") == "websocket.disconnect":
                break

            text_payload = packet.get("text")
            if text_payload is not None:
                try:
                    msg = json.loads(text_payload)
                except ValueError:
                    await websocket.send_json({"ready": True, "detected": False, "label": None, "message": "Invalid JSON message."})
                    continue
                msg_type = msg.get("type")
                if msg_type == "reset":
                    window.clear()
                    misses = 0
                    emitted_in_segment = 0
                    segmenter.reset()
                    await websocket.send_json({"ready": True, "detected": False, "label": None, "utterance_reset": True})
                    continue
                if msg_type == "flush":
                    final_utt = segmenter.flush()
                    resp = {"ready": True, "detected": False, "label": None}
                    _attach_utterance_translation(resp, final_utt, translator)
                    await websocket.send_json(resp)
                    continue
                if msg_type == "landmark_frame":
                    vec = msg.get("vector")
                    hands = int(msg.get("detected_hands", 1 if vec is not None else 0))
                    try:
                        await process_frame_features(vec, hands)
                    except ValueError as error:
                        window.clear()
                        misses = 0
                        emitted_in_segment = 0
                        await websocket.send_json({"ready": True, "detected": False, "label": None, "message": str(error)})
                    continue
                if msg_type == "landmarks":
                    raw_seq = msg.get("frames")
                    try:
                        seq_arr = np.asarray(raw_seq, dtype=np.float32)
                        if seq_arr.shape != (word_model.frames, word_model.feature_count):
                            raise ValueError("Invalid landmark shape.")
                    except ValueError:
                        await websocket.send_json({"ready": True, "detected": False, "label": None, "message": "Invalid landmark sequence."})
                        continue
                    prediction = await run_in_threadpool(word_model.predict, seq_arr.tolist())
                    prediction["detected_hands"] = int(msg.get("detected_hands", 2))
                    if prediction.get("detected") and prediction.get("label"):
                        utt = segmenter.add_token(str(prediction["label"]))
                        _attach_utterance_translation(prediction, utt, translator)
                    else:
                        utt = segmenter.mark_idle()
                        _attach_utterance_translation(prediction, utt, translator)
                    await websocket.send_json(prediction)
                    continue
                continue

            frame = packet.get("bytes")
            if frame is None:
                continue
            if len(frame) > MAX_UPLOAD_BYTES:
                await websocket.send_json({"ready": False, "detected": False, "label": None, "message": "Frame too large."})
                continue
            try:
                features, hands = await run_in_threadpool(static.extract_features, frame)
                await process_frame_features(features, hands)
            except ValueError as error:
                window.clear()
                misses = 0
                emitted_in_segment = 0
                await websocket.send_json({"ready": True, "detected": False, "label": None, "message": str(error)})
    except WebSocketDisconnect:
        return
