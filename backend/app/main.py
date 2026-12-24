from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.auth import router as auth_router
from backend.app.api.calls import router as calls_router
from backend.app.api.captions import router as captions_router
from backend.app.api.recognition import router as recognition_router
from backend.app.api.translation import router as translation_router
from backend.app.api.users import router as users_router
from backend.app.config import Settings, load_settings
from backend.app.services.static_recognition import StaticRecognizer
from backend.app.services.translation import TranslationService
from backend.app.services.word_recognition import WordRecognizer
from backend.app.storage.store import SignBridgeStore


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        missing = [
            str(path)
            for path in (cfg.static_model_path, cfg.landmarker_path, cfg.word_model_path)
            if not path.is_file()
        ]
        if missing:
            raise RuntimeError(
                "Recognition assets are missing: "
                + ", ".join(missing)
                + ". Train the models and download the Hand Landmarker bundle first."
            )
        app.state.settings = cfg
        app.state.store = SignBridgeStore(cfg.db_path)
        app.state.static_recognizer = StaticRecognizer(cfg.static_model_path, cfg.landmarker_path)
        app.state.word_recognizer = WordRecognizer(cfg.word_model_path)
        app.state.translator = TranslationService(app.state.word_recognizer.labels)
        try:
            yield
        finally:
            app.state.static_recognizer.close()
            app.state.store.close()

    application = FastAPI(title="SignBridge API", version="0.2.0", lifespan=lifespan)
    cors_kwargs: dict[str, object] = {
        "allow_origins": cfg.allowed_origins,
        "allow_credentials": True,
        "allow_methods": ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        "allow_headers": ["*"],
    }
    if cfg.allow_extension_origins:
        cors_kwargs["allow_origin_regex"] = r"^chrome-extension://[a-z]{32}$"
    application.add_middleware(CORSMiddleware, **cors_kwargs)

    application.include_router(auth_router)
    application.include_router(users_router)
    application.include_router(recognition_router)
    application.include_router(captions_router)
    application.include_router(calls_router)
    application.include_router(translation_router)

    @application.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return application


app = create_app()
