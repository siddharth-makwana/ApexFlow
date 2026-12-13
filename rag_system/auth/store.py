"""SQLite user and refresh-token store. One file, no extra service (fits a single free container)."""
from __future__ import annotations

import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class User:
    id: str
    email: str
    role: str  # "admin" | "user"
    password_hash: str
    created_at: float


class AuthStore:
    def __init__(self, path: str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._db.executescript(
                """
                CREATE TABLE IF NOT EXISTS users(
                    id TEXT PRIMARY KEY, email TEXT UNIQUE NOT NULL, role TEXT NOT NULL,
                    password_hash TEXT NOT NULL, created_at REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS refresh_tokens(
                    token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL, family TEXT NOT NULL,
                    expires_at REAL NOT NULL, used INTEGER NOT NULL DEFAULT 0, revoked INTEGER NOT NULL DEFAULT 0);
                CREATE INDEX IF NOT EXISTS idx_refresh_family ON refresh_tokens(family);
                """
            )
            self._db.commit()

    @staticmethod
    def _user(row) -> Optional[User]:
        return User(**dict(row)) if row else None

    def create_user(self, email: str, role: str, password_hash: str) -> User:
        user = User(str(uuid.uuid4()), email.lower(), role, password_hash, time.time())
        with self._lock:
            self._db.execute("INSERT INTO users VALUES(?,?,?,?,?)", tuple(user.__dict__.values()))
            self._db.commit()
        return user

    def get_by_email(self, email: str) -> Optional[User]:
        with self._lock:
            return self._user(self._db.execute("SELECT * FROM users WHERE email=?", (email.lower(),)).fetchone())

    def get(self, user_id: str) -> Optional[User]:
        with self._lock:
            return self._user(self._db.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone())

    def update_password(self, user_id: str, password_hash: str, role: Optional[str] = None) -> None:
        with self._lock:
            self._db.execute("UPDATE users SET password_hash=? WHERE id=?", (password_hash, user_id))
            if role:
                self._db.execute("UPDATE users SET role=? WHERE id=?", (role, user_id))
            self._db.commit()

    def count_users(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM users").fetchone()[0]

    # -- refresh tokens (stored as sha256 only; rotated on every use)
    def add_refresh(self, token_hash: str, user_id: str, family: str, expires_at: float) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO refresh_tokens(token_hash,user_id,family,expires_at) VALUES(?,?,?,?)",
                (token_hash, user_id, family, expires_at),
            )
            self._db.commit()

    def get_refresh(self, token_hash: str):
        with self._lock:
            return self._db.execute("SELECT * FROM refresh_tokens WHERE token_hash=?", (token_hash,)).fetchone()

    def mark_refresh_used(self, token_hash: str) -> bool:
        """Atomically flip used 0->1; False if it was already used (replay)."""
        with self._lock:
            cur = self._db.execute(
                "UPDATE refresh_tokens SET used=1 WHERE token_hash=? AND used=0 AND revoked=0", (token_hash,)
            )
            self._db.commit()
            return cur.rowcount == 1

    def revoke_family(self, family: str) -> None:
        with self._lock:
            self._db.execute("UPDATE refresh_tokens SET revoked=1 WHERE family=?", (family,))
            self._db.commit()

    def purge_expired(self) -> None:
        with self._lock:
            self._db.execute("DELETE FROM refresh_tokens WHERE expires_at<?", (time.time(),))
            self._db.commit()
