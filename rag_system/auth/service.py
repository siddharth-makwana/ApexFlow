"""Password hashing (argon2id), short-lived JWT access tokens, rotating refresh tokens."""
from __future__ import annotations

import hashlib
import re
import secrets
import time
import uuid
from dataclasses import dataclass
from typing import Optional

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

from rag_system.auth.store import AuthStore, User

ROLES = {"admin", "user"}
_EMAIL = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,255}\.[^@\s]{2,}$")
MIN_PASSWORD = 10


class AuthError(Exception):
    """Invalid credentials / token. The message is safe to show the client."""


@dataclass(frozen=True)
class Identity:
    id: str
    email: str
    role: str

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


class AuthService:
    def __init__(self, store: AuthStore, secret: str, access_ttl: int = 900, refresh_ttl: int = 7 * 86400,
                 issuer: str = "apexflow", hasher: Optional[PasswordHasher] = None):
        if len(secret) < 32:
            raise ValueError("JWT secret must be at least 32 characters")
        self.store, self._secret = store, secret
        self.access_ttl, self.refresh_ttl, self.issuer = access_ttl, refresh_ttl, issuer
        # argon2id with the library defaults (RFC 9106 low-memory profile)
        self._hasher = hasher or PasswordHasher()
        self._dummy_hash = self._hasher.hash("not-a-real-password")  # equalises timing for unknown emails

    # ---------------------------------------------------------------- users
    def create_user(self, email: str, password: str, role: str = "user") -> User:
        email = (email or "").strip().lower()
        if not _EMAIL.match(email):
            raise ValueError("Invalid email")
        if role not in ROLES:
            raise ValueError("Invalid role")
        if len(password or "") < MIN_PASSWORD:
            raise ValueError(f"Password must be at least {MIN_PASSWORD} characters")
        return self.store.create_user(email, role, self._hasher.hash(password))

    def upsert_user(self, email: str, password: str, role: str) -> User:
        """Used by the seed script: create, or reset password and role of an existing account."""
        existing = self.store.get_by_email(email)
        if existing is None:
            return self.create_user(email, password, role)
        if len(password) < MIN_PASSWORD:
            raise ValueError(f"Password must be at least {MIN_PASSWORD} characters")
        self.store.update_password(existing.id, self._hasher.hash(password), role)
        return self.store.get(existing.id)

    def authenticate(self, email: str, password: str) -> User:
        user = self.store.get_by_email((email or "").strip())
        try:
            self._hasher.verify(user.password_hash if user else self._dummy_hash, password or "")
        except (VerificationError, InvalidHashError):
            raise AuthError("Invalid email or password") from None
        if user is None:
            raise AuthError("Invalid email or password")
        if self._hasher.check_needs_rehash(user.password_hash):
            self.store.update_password(user.id, self._hasher.hash(password))
        return user

    # ---------------------------------------------------------------- tokens
    def issue_access(self, user: User, now: Optional[float] = None) -> str:
        now = now if now is not None else time.time()
        return jwt.encode(
            {"sub": user.id, "role": user.role, "email": user.email, "typ": "access", "iss": self.issuer,
             "iat": int(now), "exp": int(now) + self.access_ttl, "jti": uuid.uuid4().hex},
            self._secret, algorithm="HS256",
        )

    def verify_access(self, token: str) -> Identity:
        try:
            claims = jwt.decode(token, self._secret, algorithms=["HS256"], issuer=self.issuer,
                                options={"require": ["exp", "sub", "iss", "typ"]})
        except jwt.PyJWTError:
            raise AuthError("Invalid or expired token") from None
        if claims.get("typ") != "access":
            raise AuthError("Invalid or expired token")
        # Re-read the user so a deleted account or a role change takes effect before the token expires.
        user = self.store.get(claims["sub"])
        if user is None:
            raise AuthError("Invalid or expired token")
        return Identity(user.id, user.email, user.role)

    @staticmethod
    def _hash(token: str) -> str:
        return hashlib.sha256(token.encode()).hexdigest()

    def issue_refresh(self, user: User, family: Optional[str] = None) -> str:
        token = secrets.token_urlsafe(48)
        self.store.add_refresh(self._hash(token), user.id, family or uuid.uuid4().hex, time.time() + self.refresh_ttl)
        return token

    def rotate_refresh(self, token: str) -> tuple[User, str]:
        """Single-use refresh tokens. Presenting an already-used one means it was stolen or replayed:
        the whole family is revoked."""
        row = self.store.get_refresh(self._hash(token or ""))
        if row is None or row["revoked"] or row["expires_at"] < time.time():
            raise AuthError("Invalid or expired token")
        if not self.store.mark_refresh_used(row["token_hash"]):
            self.store.revoke_family(row["family"])
            raise AuthError("Invalid or expired token")
        user = self.store.get(row["user_id"])
        if user is None:
            raise AuthError("Invalid or expired token")
        return user, self.issue_refresh(user, row["family"])

    def revoke_refresh(self, token: str) -> None:
        row = self.store.get_refresh(self._hash(token or ""))
        if row is not None:
            self.store.revoke_family(row["family"])

    # ---------------------------------------------------------------- seeding
    def seed(self, spec: str) -> list[str]:
        """Create or refresh accounts from `email:password:role` entries separated by `;` or newlines.
        This is the ONLY way accounts come into being while open sign-up is off. Returns the emails seeded."""
        done = []
        for raw in re.split(r"[;\n]", spec or ""):
            raw = raw.strip()
            if not raw:
                continue
            email, _, rest = raw.partition(":")
            password, _, role = rest.rpartition(":")
            self.upsert_user(email.strip(), password, role.strip() or "user")
            done.append(email.strip().lower())
        return done
