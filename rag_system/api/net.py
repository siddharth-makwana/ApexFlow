"""Client address behind reverse proxies, without trusting a spoofable header."""
from __future__ import annotations

from flask import Request


def client_ip(req: Request, trusted_hops: int) -> str:
    """With `trusted_hops` proxies in front of us, each appends the address it saw to X-Forwarded-For.
    The real client is therefore the entry `trusted_hops` from the END; anything the client put earlier
    in the header is ignored. With 0 trusted proxies the header is not used at all."""
    remote = req.remote_addr or "unknown"
    if trusted_hops <= 0:
        return remote
    hops = [h.strip() for h in req.headers.get("X-Forwarded-For", "").split(",") if h.strip()]
    if len(hops) >= trusted_hops:
        return hops[-trusted_hops]
    return remote
