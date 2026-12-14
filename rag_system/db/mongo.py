"""The one MongoDB connection (pymongo). The connection string comes from MONGO_URI and is never logged, printed or put in an
error message: failures report only the exception type.

Collections
  accounts      auth_users, auth_refresh
  chat          chat_sessions (owner + messages), chat_memory (rolling summary + turns)
  tool data     teammembers, investments, sectors, consultations   (the names the old Express/Mongoose API used)
Special value MONGO_URI=memory:// uses an in-process fake (mongomock, a dev dependency) for offline smoke tests; it is never a default."""
from __future__ import annotations

from typing import Any, Optional

from loguru import logger

AUTH_USERS = "auth_users"
AUTH_REFRESH = "auth_refresh"
CHAT_SESSIONS = "chat_sessions"
CHAT_MEMORY = "chat_memory"
TOOL_COLLECTIONS = ("teammembers", "investments", "sectors", "consultations")


class MongoUnavailable(RuntimeError):
    pass


def connect(settings: Any) -> Optional[Any]:
    """The Database, or None when MONGO_URI is not set. Raises MongoUnavailable (no URI in the message) if it is set but unreachable."""
    uri = (getattr(settings, "mongo_uri", "") or "").strip()
    if not uri:
        return None
    if uri == "memory://":
        import mongomock

        client = mongomock.MongoClient()
        db = client[getattr(settings, "mongo_db", "") or "rag_db"]
        from rag_system.db.seed import seed_tool_data

        seed_tool_data(db)  # an offline smoke database starts with the demo tool data
        logger.info("MongoDB: in-memory fake (memory://), db={}", db.name)
        return db
    import pymongo

    try:
        client = pymongo.MongoClient(uri, serverSelectionTimeoutMS=int(getattr(settings, "mongo_timeout_ms", 5000)),
                                     connectTimeoutMS=int(getattr(settings, "mongo_timeout_ms", 5000)), appname="apexflow",
                                     tz_aware=True)
        name = getattr(settings, "mongo_db", "") or client.get_default_database(default="rag_db").name
        db = client[name]
        client.admin.command("ping")
    except Exception as exc:  # noqa: BLE001 - never include the exception text: it can carry the host list
        raise MongoUnavailable(
            f"cannot connect to MongoDB ({type(exc).__name__}); check MONGO_URI in .env and that this machine's IP is allowed in Atlas"
        ) from None
    logger.info("MongoDB connected, db={}", db.name)
    return db
