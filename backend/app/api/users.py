"""Authenticated user endpoints for settings, personal dictionary, and opt-in history."""
from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request

from backend.app.auth.security import get_current_user
from backend.app.models.schemas import (
    DictionaryEntry,
    DictionaryEntryCreate,
    DictionaryEntryUpdate,
    HistoryEntry,
    HistoryEntryCreate,
    HistorySessionDetail,
    HistorySessionSummary,
    UserPublic,
    UserSettings,
    UserSettingsUpdate,
)

router = APIRouter(prefix="/api/me", tags=["user"])


@router.get("/settings", response_model=UserSettings)
async def get_settings(
    request: Request,
    user: Annotated[UserPublic, Depends(get_current_user)],
) -> UserSettings:
    return request.app.state.store.get_settings(user.id)


@router.put("/settings", response_model=UserSettings)
async def update_settings(
    request: Request,
    payload: UserSettingsUpdate,
    user: Annotated[UserPublic, Depends(get_current_user)],
) -> UserSettings:
    return request.app.state.store.update_settings(user.id, payload)


@router.get("/dictionary", response_model=list[DictionaryEntry])
async def list_dictionary(
    request: Request,
    user: Annotated[UserPublic, Depends(get_current_user)],
) -> list[DictionaryEntry]:
    return request.app.state.store.list_dictionary(user.id)


@router.post("/dictionary", response_model=DictionaryEntry, status_code=201)
async def create_dictionary_entry(
    request: Request,
    payload: DictionaryEntryCreate,
    user: Annotated[UserPublic, Depends(get_current_user)],
) -> DictionaryEntry:
    return request.app.state.store.create_dictionary_entry(user.id, payload)


@router.patch("/dictionary/{entry_id}", response_model=DictionaryEntry)
async def update_dictionary_entry(
    request: Request,
    entry_id: str,
    payload: DictionaryEntryUpdate,
    user: Annotated[UserPublic, Depends(get_current_user)],
) -> DictionaryEntry:
    updated = request.app.state.store.update_dictionary_entry(user.id, entry_id, payload)
    if updated is None:
        raise HTTPException(status_code=404, detail="Dictionary entry not found.")
    return updated


@router.delete("/dictionary/{entry_id}")
async def delete_dictionary_entry(
    request: Request,
    entry_id: str,
    user: Annotated[UserPublic, Depends(get_current_user)],
) -> dict[str, bool]:
    deleted = request.app.state.store.delete_dictionary_entry(user.id, entry_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Dictionary entry not found.")
    return {"deleted": True}


@router.get("/history", response_model=list[HistorySessionSummary])
async def list_history(
    request: Request,
    user: Annotated[UserPublic, Depends(get_current_user)],
) -> list[HistorySessionSummary]:
    return request.app.state.store.list_history_sessions(user.id)


@router.post("/history", response_model=HistoryEntry, status_code=201)
async def append_history(
    request: Request,
    payload: HistoryEntryCreate,
    user: Annotated[UserPublic, Depends(get_current_user)],
) -> HistoryEntry:
    store = request.app.state.store
    settings = store.get_settings(user.id)
    if not settings.save_history:
        raise HTTPException(
            status_code=403,
            detail="Conversation history is opt-in. Enable save_history in settings to record sessions.",
        )
    _, entry = store.add_history_entry(user.id, payload)
    return entry


@router.get("/history/{session_id}", response_model=HistorySessionDetail)
async def get_history_session(
    request: Request,
    session_id: str,
    user: Annotated[UserPublic, Depends(get_current_user)],
) -> HistorySessionDetail:
    detail = request.app.state.store.get_history_session(user.id, session_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="History session not found.")
    return detail


@router.delete("/history/{session_id}")
async def delete_history_session(
    request: Request,
    session_id: str,
    user: Annotated[UserPublic, Depends(get_current_user)],
) -> dict[str, bool]:
    deleted = request.app.state.store.delete_history_session(user.id, session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="History session not found.")
    return {"deleted": True}


@router.delete("/history")
async def purge_history(
    request: Request,
    user: Annotated[UserPublic, Depends(get_current_user)],
) -> dict[str, int]:
    deleted_sessions = request.app.state.store.purge_history(user.id)
    return {"deleted_sessions": deleted_sessions}
