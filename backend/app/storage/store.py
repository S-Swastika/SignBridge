"""SQLite persistence repository for users, settings, dictionary, rooms, and history."""
from __future__ import annotations

import json
import secrets
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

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


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SignBridgeStore:
    """Thread-safe persistence layer backed by SQLite (WAL mode)."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                email TEXT UNIQUE NOT NULL,
                display_name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS user_settings (
                user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
                target_language TEXT NOT NULL DEFAULT 'English',
                recognition_mode TEXT NOT NULL DEFAULT 'words',
                caption_speed REAL NOT NULL DEFAULT 1.0,
                save_history INTEGER NOT NULL DEFAULT 0,
                tts_enabled INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS dictionary_entries (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                word TEXT NOT NULL,
                meaning TEXT NOT NULL,
                language TEXT NOT NULL DEFAULT 'English',
                notes TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_dictionary_user ON dictionary_entries(user_id);
            CREATE TABLE IF NOT EXISTS call_rooms (
                room_id TEXT PRIMARY KEY,
                room_code TEXT UNIQUE NOT NULL,
                label TEXT NOT NULL DEFAULT '',
                created_by TEXT REFERENCES users(id) ON DELETE SET NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS history_sessions (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                room_id TEXT NOT NULL DEFAULT '',
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_history_sessions_user ON history_sessions(user_id);
            CREATE TABLE IF NOT EXISTS history_entries (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL REFERENCES history_sessions(id) ON DELETE CASCADE,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                direction TEXT NOT NULL,
                source_text TEXT NOT NULL,
                translated_text TEXT NOT NULL,
                glosses_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_history_entries_session ON history_entries(session_id);
            """
        )
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # --- Users ---
    def create_user(self, email: str, display_name: str, password_hash: str) -> UserPublic:
        now = _utc_now()
        user_id = uuid.uuid4().hex
        with self._lock:
            self._conn.execute(
                "INSERT INTO users (id, email, display_name, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                (user_id, email, display_name, password_hash, now),
            )
            self._conn.execute(
                "INSERT INTO user_settings (user_id, updated_at) VALUES (?, ?)",
                (user_id, now),
            )
            self._conn.commit()
        return UserPublic(id=user_id, email=email, display_name=display_name, created_at=now)

    def get_user_auth_row(self, email: str) -> tuple[UserPublic, str] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, email, display_name, password_hash, created_at FROM users WHERE email = ?",
                (email,),
            ).fetchone()
        if row is None:
            return None
        user = UserPublic(
            id=row["id"],
            email=row["email"],
            display_name=row["display_name"],
            created_at=row["created_at"],
        )
        return user, str(row["password_hash"])

    def get_user_by_id(self, user_id: str) -> UserPublic | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, email, display_name, created_at FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
        if row is None:
            return None
        return UserPublic(
            id=row["id"],
            email=row["email"],
            display_name=row["display_name"],
            created_at=row["created_at"],
        )

    # --- Settings ---
    def get_settings(self, user_id: str) -> UserSettings:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM user_settings WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            if row is None:
                now = _utc_now()
                self._conn.execute("INSERT INTO user_settings (user_id, updated_at) VALUES (?, ?)", (user_id, now))
                self._conn.commit()
                row = self._conn.execute("SELECT * FROM user_settings WHERE user_id = ?", (user_id,)).fetchone()
        return UserSettings(
            user_id=row["user_id"],
            target_language=row["target_language"],
            recognition_mode=row["recognition_mode"],
            caption_speed=float(row["caption_speed"]),
            save_history=bool(row["save_history"]),
            tts_enabled=bool(row["tts_enabled"]),
            updated_at=row["updated_at"],
        )

    def update_settings(self, user_id: str, patch: UserSettingsUpdate) -> UserSettings:
        current = self.get_settings(user_id)
        now = _utc_now()
        updated = UserSettings(
            user_id=user_id,
            target_language=patch.target_language or current.target_language,
            recognition_mode=patch.recognition_mode or current.recognition_mode,
            caption_speed=patch.caption_speed if patch.caption_speed is not None else current.caption_speed,
            save_history=patch.save_history if patch.save_history is not None else current.save_history,
            tts_enabled=patch.tts_enabled if patch.tts_enabled is not None else current.tts_enabled,
            updated_at=now,
        )
        with self._lock:
            self._conn.execute(
                """
                UPDATE user_settings
                SET target_language = ?, recognition_mode = ?, caption_speed = ?,
                    save_history = ?, tts_enabled = ?, updated_at = ?
                WHERE user_id = ?
                """,
                (
                    updated.target_language,
                    updated.recognition_mode,
                    updated.caption_speed,
                    int(updated.save_history),
                    int(updated.tts_enabled),
                    now,
                    user_id,
                ),
            )
            self._conn.commit()
        return updated

    # --- Personal Dictionary ---
    def list_dictionary(self, user_id: str) -> list[DictionaryEntry]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM dictionary_entries WHERE user_id = ? ORDER BY word ASC, created_at ASC",
                (user_id,),
            ).fetchall()
        return [
            DictionaryEntry(
                id=r["id"],
                user_id=r["user_id"],
                word=r["word"],
                meaning=r["meaning"],
                language=r["language"],
                notes=r["notes"],
                created_at=r["created_at"],
                updated_at=r["updated_at"],
            )
            for r in rows
        ]

    def create_dictionary_entry(self, user_id: str, payload: DictionaryEntryCreate) -> DictionaryEntry:
        now = _utc_now()
        entry_id = uuid.uuid4().hex
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO dictionary_entries (id, user_id, word, meaning, language, notes, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (entry_id, user_id, payload.word.lower(), payload.meaning, payload.language, payload.notes, now, now),
            )
            self._conn.commit()
        return DictionaryEntry(
            id=entry_id,
            user_id=user_id,
            word=payload.word.lower(),
            meaning=payload.meaning,
            language=payload.language,
            notes=payload.notes,
            created_at=now,
            updated_at=now,
        )

    def update_dictionary_entry(
        self, user_id: str, entry_id: str, patch: DictionaryEntryUpdate
    ) -> DictionaryEntry | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM dictionary_entries WHERE id = ? AND user_id = ?",
                (entry_id, user_id),
            ).fetchone()
            if row is None:
                return None
            now = _utc_now()
            word = patch.word.lower() if patch.word is not None else row["word"]
            meaning = patch.meaning if patch.meaning is not None else row["meaning"]
            language = patch.language if patch.language is not None else row["language"]
            notes = patch.notes if patch.notes is not None else row["notes"]
            self._conn.execute(
                """
                UPDATE dictionary_entries
                SET word = ?, meaning = ?, language = ?, notes = ?, updated_at = ?
                WHERE id = ? AND user_id = ?
                """,
                (word, meaning, language, notes, now, entry_id, user_id),
            )
            self._conn.commit()
        return DictionaryEntry(
            id=entry_id,
            user_id=user_id,
            word=word,
            meaning=meaning,
            language=language,
            notes=notes,
            created_at=row["created_at"],
            updated_at=now,
        )

    def delete_dictionary_entry(self, user_id: str, entry_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM dictionary_entries WHERE id = ? AND user_id = ?",
                (entry_id, user_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    # --- Call Rooms ---
    def create_call_room(self, label: str = "", created_by: str | None = None) -> dict[str, str]:
        now = _utc_now()
        alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
        with self._lock:
            for _ in range(10):
                code = "".join(secrets.choice(alphabet) for _ in range(6))
                room_id = code.lower()
                existing = self._conn.execute("SELECT 1 FROM call_rooms WHERE room_code = ?", (code,)).fetchone()
                if existing is None:
                    self._conn.execute(
                        "INSERT INTO call_rooms (room_id, room_code, label, created_by, created_at) VALUES (?, ?, ?, ?, ?)",
                        (room_id, code, label.strip(), created_by, now),
                    )
                    self._conn.commit()
                    return {"room_id": room_id, "room_code": code, "label": label.strip(), "created_at": now}
        raise RuntimeError("Could not allocate unique call room code.")

    def get_call_room(self, room_ref: str) -> dict[str, str] | None:
        normalized = room_ref.strip().upper()
        with self._lock:
            row = self._conn.execute(
                "SELECT room_id, room_code, label, created_at FROM call_rooms WHERE room_code = ? OR room_id = ?",
                (normalized, room_ref.strip().lower()),
            ).fetchone()
        if row is None:
            return None
        return {
            "room_id": row["room_id"],
            "room_code": row["room_code"],
            "label": row["label"],
            "created_at": row["created_at"],
        }

    # --- Opt-in Conversation History ---
    def add_history_entry(self, user_id: str, payload: HistoryEntryCreate) -> tuple[str, HistoryEntry]:
        now = _utc_now()
        session_id = payload.session_id or uuid.uuid4().hex
        entry_id = uuid.uuid4().hex
        with self._lock:
            existing = self._conn.execute(
                "SELECT id FROM history_sessions WHERE id = ? AND user_id = ?",
                (session_id, user_id),
            ).fetchone()
            if existing is None:
                self._conn.execute(
                    """
                    INSERT INTO history_sessions (id, user_id, room_id, title, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (session_id, user_id, payload.room_id, payload.title, now, now),
                )
            else:
                self._conn.execute(
                    "UPDATE history_sessions SET updated_at = ? WHERE id = ?",
                    (now, session_id),
                )
            self._conn.execute(
                """
                INSERT INTO history_entries
                (id, session_id, user_id, direction, source_text, translated_text, glosses_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry_id,
                    session_id,
                    user_id,
                    payload.direction,
                    payload.source_text,
                    payload.translated_text,
                    json.dumps(payload.glosses),
                    now,
                ),
            )
            self._conn.commit()
        return session_id, HistoryEntry(
            id=entry_id,
            session_id=session_id,
            direction=payload.direction,
            source_text=payload.source_text,
            translated_text=payload.translated_text,
            glosses=payload.glosses,
            created_at=now,
        )

    def list_history_sessions(self, user_id: str) -> list[HistorySessionSummary]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT s.id, s.room_id, s.title, s.created_at, s.updated_at, COUNT(e.id) AS entry_count
                FROM history_sessions s
                LEFT JOIN history_entries e ON e.session_id = s.id
                WHERE s.user_id = ?
                GROUP BY s.id
                ORDER BY s.updated_at DESC
                """,
                (user_id,),
            ).fetchall()
        return [
            HistorySessionSummary(
                id=r["id"],
                room_id=r["room_id"],
                title=r["title"],
                entry_count=int(r["entry_count"]),
                created_at=r["created_at"],
                updated_at=r["updated_at"],
            )
            for r in rows
        ]

    def get_history_session(self, user_id: str, session_id: str) -> HistorySessionDetail | None:
        with self._lock:
            session_row = self._conn.execute(
                "SELECT * FROM history_sessions WHERE id = ? AND user_id = ?",
                (session_id, user_id),
            ).fetchone()
            if session_row is None:
                return None
            entry_rows = self._conn.execute(
                "SELECT * FROM history_entries WHERE session_id = ? AND user_id = ? ORDER BY created_at ASC",
                (session_id, user_id),
            ).fetchall()
        entries = [
            HistoryEntry(
                id=r["id"],
                session_id=r["session_id"],
                direction=r["direction"],
                source_text=r["source_text"],
                translated_text=r["translated_text"],
                glosses=json.loads(r["glosses_json"]),
                created_at=r["created_at"],
            )
            for r in entry_rows
        ]
        return HistorySessionDetail(
            id=session_row["id"],
            room_id=session_row["room_id"],
            title=session_row["title"],
            created_at=session_row["created_at"],
            updated_at=session_row["updated_at"],
            entries=entries,
        )

    def delete_history_session(self, user_id: str, session_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM history_sessions WHERE id = ? AND user_id = ?",
                (session_id, user_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def purge_history(self, user_id: str) -> int:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM history_sessions WHERE user_id = ?",
                (user_id,),
            )
            self._conn.commit()
            return int(cur.rowcount)
