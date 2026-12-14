"""Chat sessions in MongoDB (collection chat_sessions): owner + messages, so who owns a session survives a restart.
Same methods as InMemorySessionStore. Without this a restart would let the first caller to send a session id become its owner,
and read that session's persisted summary."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pymongo.errors import DuplicateKeyError

from rag_system.db.mongo import CHAT_SESSIONS


class MongoSessionStore:
    def __init__(self, db: Any, max_messages: int = 100):
        self._c = db[CHAT_SESSIONS]
        self._c.create_index("owner")
        self._max_messages = max_messages

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    def create_session(self, owner: Optional[str] = None) -> Dict[str, Any]:
        sid, now = str(uuid.uuid4()), self._now_iso()
        self._c.insert_one({"_id": sid, "created_at": now, "messages": [], "owner": owner})
        return {"session_id": sid, "created_at": now, "messages": []}

    def _ensure(self, session_id: str, owner: Optional[str]) -> Dict[str, Any]:
        doc = self._c.find_one({"_id": session_id})
        if doc is None:
            doc = {"_id": session_id, "created_at": self._now_iso(), "messages": [], "owner": owner}
            try:
                self._c.insert_one(dict(doc))
            except DuplicateKeyError:  # someone created it between our read and write
                doc = self._c.find_one({"_id": session_id}) or doc
        return doc

    def claim(self, session_id: str, owner: Optional[str]) -> None:
        """Bind a session to its first user. Raises PermissionError if it belongs to someone else.
        With no owner (auth off) nothing is enforced."""
        if owner is None:
            return
        doc = self._ensure(session_id, owner)
        current = doc.get("owner")
        if current is None:
            res = self._c.update_one({"_id": session_id, "owner": None}, {"$set": {"owner": owner}})
            if res.matched_count == 0:  # lost a race: re-read who won
                current = (self._c.find_one({"_id": session_id}) or {}).get("owner")
                if current not in (None, owner):
                    raise PermissionError("session belongs to another user")
        elif current != owner:
            raise PermissionError("session belongs to another user")

    def owns(self, session_id: str, owner: Optional[str]) -> bool:
        if owner is None:
            return True
        doc = self._c.find_one({"_id": session_id}, {"owner": 1})
        return doc is not None and doc.get("owner") == owner

    def get_session(self, session_id: str, owner: Optional[str] = None) -> Optional[Dict[str, Any]]:
        doc = self._c.find_one({"_id": session_id})
        if not doc or (owner is not None and doc.get("owner") != owner):
            return None
        return {"created_at": doc["created_at"], "messages": list(doc.get("messages", []))}

    def append_message(self, session_id: str, query: str, response: str, strategy: str) -> None:
        self._ensure(session_id, None)
        self._c.update_one(
            {"_id": session_id},
            {"$push": {"messages": {"$each": [{"timestamp": self._now_iso(), "query": query, "response": response,
                                               "strategy": strategy}], "$slice": -self._max_messages}}},
        )

    def delete_session(self, session_id: str, owner: Optional[str] = None) -> bool:
        flt: Dict[str, Any] = {"_id": session_id}
        if owner is not None:
            flt["owner"] = owner
        return self._c.delete_one(flt).deleted_count == 1

    def list_sessions(self, owner: Optional[str] = None) -> List[Dict[str, Any]]:
        flt = {} if owner is None else {"owner": owner}
        return [{"session_id": d["_id"], "created_at": d["created_at"], "message_count": len(d.get("messages", []))}
                for d in self._c.find(flt, {"created_at": 1, "messages": 1})]

    def count(self) -> int:
        return self._c.count_documents({})
