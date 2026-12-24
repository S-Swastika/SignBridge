"""Environment-backed runtime configuration for the SignBridge backend."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]


def _parse_origins(raw: str | None) -> list[str]:
    if not raw:
        return list(DEFAULT_ORIGINS)
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins or list(DEFAULT_ORIGINS)


@dataclass(frozen=True)
class Settings:
    root_dir: Path = ROOT
    db_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get("SIGNBRIDGE_DB_PATH", str(ROOT / "datasets" / "interim" / "signbridge.db"))
        )
    )
    static_model_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get(
                "SIGNBRIDGE_STATIC_MODEL_PATH",
                str(ROOT / "datasets" / "processed" / "realsign_static" / "landmark_linear_svm.joblib"),
            )
        )
    )
    landmarker_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get("SIGNBRIDGE_LANDMARKER_PATH", str(ROOT / "ai" / "assets" / "hand_landmarker.task"))
        )
    )
    word_model_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get(
                "SIGNBRIDGE_WORD_MODEL_PATH",
                str(ROOT / "datasets" / "processed" / "isl_words" / "isl_word_svm_all_words.joblib"),
            )
        )
    )
    jwt_secret: str = field(
        default_factory=lambda: os.environ.get(
            "SIGNBRIDGE_JWT_SECRET",
            "signbridge-local-dev-secret-change-in-production",
        )
    )
    token_ttl_seconds: int = field(
        default_factory=lambda: int(os.environ.get("SIGNBRIDGE_TOKEN_TTL_SECONDS", "604800"))
    )
    allowed_origins: list[str] = field(
        default_factory=lambda: _parse_origins(os.environ.get("SIGNBRIDGE_ALLOWED_ORIGINS"))
    )
    allow_extension_origins: bool = field(
        default_factory=lambda: os.environ.get("SIGNBRIDGE_ALLOW_EXTENSION_ORIGINS", "true").lower()
        in {"1", "true", "yes"}
    )


def load_settings() -> Settings:
    return Settings()
