"""Translation endpoints: ISL glosses -> English/Hindi and English/Hindi -> ISL avatar sequence."""
from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from backend.app.auth.security import get_optional_user
from backend.app.models.schemas import (
    SpeechToIslRequest,
    SpeechToIslResponse,
    TranslateGlossRequest,
    TranslateGlossResponse,
    UserPublic,
)

router = APIRouter(prefix="/api/translate", tags=["translation"])


@router.post("/gloss-to-text", response_model=TranslateGlossResponse)
async def translate_gloss_to_text(
    request: Request,
    payload: TranslateGlossRequest,
    user: Annotated[UserPublic | None, Depends(get_optional_user)],
) -> TranslateGlossResponse:
    translator = request.app.state.translator
    custom_dict: dict[str, str] | None = None
    if user is not None:
        entries = request.app.state.store.list_dictionary(user.id)
        custom_dict = {
            entry.word: entry.meaning
            for entry in entries
            if entry.language == payload.target_language
        }
    result = translator.gloss_to_text(
        payload.glosses,
        target_language=payload.target_language,
        custom_dictionary=custom_dict,
    )
    return TranslateGlossResponse(
        glosses=[g.strip().lower() for g in payload.glosses if g.strip()],
        target_language=payload.target_language,
        **result,
    )


@router.post("/text-to-isl", response_model=SpeechToIslResponse)
async def translate_text_to_isl(
    request: Request,
    payload: SpeechToIslRequest,
) -> SpeechToIslResponse:
    translator = request.app.state.translator
    result = translator.text_to_isl_sequence(payload.text, source_language=payload.source_language)
    return SpeechToIslResponse(**result)
