from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.recognition import router as recognition_router
from backend.app.api.captions import router as captions_router
from backend.app.services.static_recognition import StaticRecognizer
from backend.app.services.word_recognition import WordRecognizer


ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "datasets" / "processed" / "realsign_static" / "landmark_linear_svm.joblib"
LANDMARKER_PATH = ROOT / "ai" / "assets" / "hand_landmarker.task"
WORD_MODEL_PATH = ROOT / "datasets" / "processed" / "isl_words" / "isl_word_svm_all_words.joblib"


@asynccontextmanager
async def lifespan(app: FastAPI):
    missing = [str(path) for path in (MODEL_PATH, LANDMARKER_PATH, WORD_MODEL_PATH) if not path.is_file()]
    if missing:
        raise RuntimeError(
            "Static recognition assets are missing: " + ", ".join(missing)
            + ". Train the model and download the Hand Landmarker bundle first."
        )
    app.state.static_recognizer = StaticRecognizer(MODEL_PATH, LANDMARKER_PATH)
    app.state.word_recognizer = WordRecognizer(WORD_MODEL_PATH)
    try:
        yield
    finally:
        app.state.static_recognizer.close()


app = FastAPI(title="SignBridge API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
app.include_router(recognition_router)
app.include_router(captions_router)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
