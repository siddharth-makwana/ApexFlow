"""MongoDB user and refresh-token store (collections auth_users, auth_refresh). Same methods the SQLite store had."""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Optional

from rag_system.db.mongo import AUTH_REFRESH, AUTH_USERS


@dataclass(frozen=True)
class User:
    id: str
    email: str
    role: str  # "admin" | "user"
    password_hash: str
    created_at: float


class AuthStore:
    def __init__(self, db: Any, user_cache_seconds: float = 5.0):
        self._users = db[AUTH_USERS]
        self._refresh = db[AUTH_REFRESH]
        self._users.create_index("email", unique=True)
        self._refresh.create_index("family")
        self._refresh.create_index("expires_at")
        # A user is re-read on every authenticated request (so a deleted account or role change bites at once);
        # a few seconds of cache keeps that off the Atlas round trip. Role changes and password resets clear it.
        self._ttl = user_cache_seconds
        self._cache: Dict[str, tuple] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _user(doc) -> Optional[User]:
        if not doc:
            return None
        return User(doc["_id"], doc["email"], doc["role"], doc["password_hash"], doc["created_at"])

    def _forget(self, user_id: str) -> None:
        with self._lock:
            self._cache.pop(user_id, None)

    def create_user(self, email: str, role: str, password_hash: str) -> User:
        user = User(str(uuid.uuid4()), email.lower(), role, password_hash, time.time())
        self._users.insert_one({"_id": user.id, "email": user.email, "role": role, "password_hash": password_hash,
                                "created_at": user.created_at})
        return user

    def get_by_email(self, email: str) -> Optional[User]:
        return self._user(self._users.find_one({"email": email.lower()}))

    def get(self, user_id: str) -> Optional[User]:
        now = time.monotonic()
        with self._lock:
            hit = self._cache.get(user_id)
            if hit and hit[0] > now:
                return hit[1]
        user = self._user(self._users.find_one({"_id": user_id}))
        with self._lock:
            if user is not None and self._ttl > 0:
                self._cache[user_id] = (now + self._ttl, user)
            else:
                self._cache.pop(user_id, None)
        return user

    def update_password(self, user_id: str, password_hash: str, role: Optional[str] = None) -> None:
        fields = {"password_hash": password_hash}
        if role:
            fields["role"] = role
        self._users.update_one({"_id": user_id}, {"$set": fields})
        self._forget(user_id)

    def delete_user(self, user_id: str) -> None:
        self._users.delete_one({"_id": user_id})
        self._forget(user_id)

    def count_users(self) -> int:
        return self._users.count_documents({})

    # -- refresh tokens (stored as sha256 only; rotated on every use)
    def add_refresh(self, token_hash: str, user_id: str, family: str, expires_at: float) -> None:
        self._refresh.insert_one({"_id": token_hash, "user_id": user_id, "family": family, "expires_at": expires_at,
                                  "used": False, "revoked": False})

    def get_refresh(self, token_hash: str) -> Optional[Dict[str, Any]]:
        doc = self._refresh.find_one({"_id": token_hash})
        if doc is None:
            return None
        doc["token_hash"] = doc.pop("_id")
        return doc

    def mark_refresh_used(self, token_hash: str) -> bool:
        """Atomically flip used False->True; False if it was already used or revoked (replay)."""
        res = self._refresh.update_one({"_id": token_hash, "used": False, "revoked": False}, {"$set": {"used": True}})
        return res.modified_count == 1

    def revoke_family(self, family: str) -> None:
        self._refresh.update_many({"family": family}, {"$set": {"revoked": True}})

    def purge_expired(self) -> None:
        self._refresh.delete_many({"expires_at": {"$lt": time.time()}})
