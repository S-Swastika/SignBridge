"""Pydantic request and response schemas for SignBridge backend APIs."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

LanguageChoice = Literal["English", "Hindi"]
RecognitionMode = Literal["words", "alphabet"]
MessageDirection = Literal["isl_to_text", "text_to_isl"]


class RegisterRequest(BaseModel):
    email: str = Field(min_length=5, max_length=160)
    display_name: str = Field(min_length=1, max_length=80)
    password: str = Field(min_length=8, max_length=128)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if "@" not in cleaned or "." not in cleaned.split("@", 1)[-1]:
            raise ValueError("Enter a valid email address.")
        return cleaned

    @field_validator("display_name")
    @classmethod
    def normalize_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Display name cannot be empty.")
        return cleaned


class LoginRequest(BaseModel):
    email: str = Field(min_length=5, max_length=160)
    password: str = Field(min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        return value.strip().lower()


class UserPublic(BaseModel):
    id: str
    email: str
    display_name: str
    created_at: str


class AuthResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int
    user: UserPublic


class UserSettings(BaseModel):
    user_id: str
    target_language: LanguageChoice = "English"
    recognition_mode: RecognitionMode = "words"
    caption_speed: float = Field(default=1.0, ge=0.5, le=2.0)
    save_history: bool = False
    tts_enabled: bool = False
    updated_at: str


class UserSettingsUpdate(BaseModel):
    target_language: LanguageChoice | None = None
    recognition_mode: RecognitionMode | None = None
    caption_speed: float | None = Field(default=None, ge=0.5, le=2.0)
    save_history: bool | None = None
    tts_enabled: bool | None = None


class DictionaryEntryCreate(BaseModel):
    word: str = Field(min_length=1, max_length=64)
    meaning: str = Field(min_length=1, max_length=256)
    language: LanguageChoice = "English"
    notes: str = Field(default="", max_length=256)

    @field_validator("word", "meaning", "notes")
    @classmethod
    def strip_text(cls, value: str) -> str:
        return value.strip()


class DictionaryEntryUpdate(BaseModel):
    word: str | None = Field(default=None, min_length=1, max_length=64)
    meaning: str | None = Field(default=None, min_length=1, max_length=256)
    language: LanguageChoice | None = None
    notes: str | None = Field(default=None, max_length=256)

    @field_validator("word", "meaning", "notes")
    @classmethod
    def strip_optional_text(cls, value: str | None) -> str | None:
        return value.strip() if value is not None else None


class DictionaryEntry(BaseModel):
    id: str
    user_id: str
    word: str
    meaning: str
    language: LanguageChoice
    notes: str
    created_at: str
    updated_at: str


class HistoryEntryCreate(BaseModel):
    session_id: str | None = Field(default=None, max_length=64)
    room_id: str = Field(default="", max_length=64)
    title: str = Field(default="Call conversation", max_length=120)
    direction: MessageDirection = "isl_to_text"
    source_text: str = Field(min_length=1, max_length=1024)
    translated_text: str = Field(default="", max_length=1024)
    glosses: list[str] = Field(default_factory=list, max_length=64)


class HistoryEntry(BaseModel):
    id: str
    session_id: str
    direction: MessageDirection
    source_text: str
    translated_text: str
    glosses: list[str]
    created_at: str


class HistorySessionSummary(BaseModel):
    id: str
    room_id: str
    title: str
    entry_count: int
    created_at: str
    updated_at: str


class HistorySessionDetail(BaseModel):
    id: str
    room_id: str
    title: str
    created_at: str
    updated_at: str
    entries: list[HistoryEntry]


class CreateCallRoomRequest(BaseModel):
    label: str = Field(default="", max_length=80)


class CreateCallRoomResponse(BaseModel):
    room_id: str
    room_code: str
    ws_path: str
    created_at: str


class CallRoomInfo(BaseModel):
    room_id: str
    room_code: str
    label: str
    active_participants: int
    created_at: str


class TranslateGlossRequest(BaseModel):
    glosses: list[str] = Field(min_length=1, max_length=64)
    target_language: LanguageChoice = "English"


class TranslateGlossResponse(BaseModel):
    glosses: list[str]
    target_language: LanguageChoice
    english_text: str
    hindi_text: str
    translated_text: str
    source: str = "rule-based-baseline"


class SpeechToIslRequest(BaseModel):
    text: str = Field(min_length=1, max_length=512)
    source_language: LanguageChoice = "English"


class SpeechToIslResponse(BaseModel):
    text: str
    source_language: LanguageChoice
    isl_glosses: list[str]
    supported_glosses: list[str]
    unsupported_tokens: list[str]
    avatar_cues: list[dict[str, object]]
