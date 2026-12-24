"""Authentication endpoints: register, login, and current user."""
from __future__ import annotations

import sqlite3
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request

from backend.app.auth.security import (
    create_access_token,
    get_current_user,
    hash_password,
    verify_password,
)
from backend.app.models.schemas import AuthResponse, LoginRequest, RegisterRequest, UserPublic

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/register", response_model=AuthResponse, status_code=201)
async def register(request: Request, payload: RegisterRequest) -> AuthResponse:
    store = request.app.state.store
    settings = request.app.state.settings
    password_hash = hash_password(payload.password)
    try:
        user = store.create_user(payload.email, payload.display_name, password_hash)
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail="An account with this email already exists.") from exc
    token = create_access_token(user.id, user.email, settings.jwt_secret, settings.token_ttl_seconds)
    return AuthResponse(access_token=token, expires_in=settings.token_ttl_seconds, user=user)


@router.post("/login", response_model=AuthResponse)
async def login(request: Request, payload: LoginRequest) -> AuthResponse:
    store = request.app.state.store
    settings = request.app.state.settings
    found = store.get_user_auth_row(payload.email)
    if found is None:
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    user, password_hash = found
    if not verify_password(payload.password, password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    token = create_access_token(user.id, user.email, settings.jwt_secret, settings.token_ttl_seconds)
    return AuthResponse(access_token=token, expires_in=settings.token_ttl_seconds, user=user)


@router.get("/me", response_model=UserPublic)
async def current_user(user: Annotated[UserPublic, Depends(get_current_user)]) -> UserPublic:
    return user
