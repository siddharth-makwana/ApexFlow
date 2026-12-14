"""Short-lived, single-use tickets for the voice WebSocket. A browser cannot set an Authorization header on a WebSocket and
the access cookie may not be sent cross-origin, so the page first asks (authenticated) for a ticket and puts it in the URL.
The URL is the weak spot, so the ticket is worth 30 seconds and one connection."""
from __future__ import annotations

import threading
import time
import uuid
from typing import Optional

from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer


class TicketError(Exception):
    pass


class VoiceTickets:
    def __init__(self, secret: str, ttl_seconds: int = 30, redis_client=None, clock=time.time):
        self._ser = URLSafeTimedSerializer(secret, salt="apexflow-voice-ticket")
        self.ttl = ttl_seconds
        self._redis = redis_client
        self._used: dict = {}
        self._lock = threading.Lock()
        self._clock = clock

    def issue(self, user_id: Optional[str]) -> str:
        return self._ser.dumps({"u": user_id, "j": uuid.uuid4().hex})

    def redeem(self, token: str) -> Optional[str]:
        """Returns the user id the ticket was issued to; raises TicketError if invalid, expired or already used."""
        try:
            data = self._ser.loads(token, max_age=self.ttl)
        except SignatureExpired as exc:
            raise TicketError("ticket expired") from exc
        except BadSignature as exc:
            raise TicketError("invalid ticket") from exc
        jti = data["j"]
        if self._redis is not None:
            try:
                if not self._redis.set(f"apexflow:voice:ticket:{jti}", "1", nx=True, ex=self.ttl + 5):
                    raise TicketError("ticket already used")
                return data["u"]
            except TicketError:
                raise
            except Exception:  # noqa: BLE001 - Redis down: fall back to this process's memory
                pass
        now = self._clock()
        with self._lock:
            for k in [k for k, exp in self._used.items() if exp < now]:
                del self._used[k]
            if jti in self._used:
                raise TicketError("ticket already used")
            self._used[jti] = now + self.ttl + 5
        return data["u"]
