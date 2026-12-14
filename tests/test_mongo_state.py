"""Accounts, chat sessions and rolling summaries in MongoDB (mongomock): what must survive a restart."""
import mongomock
import pytest

from rag_system.auth import AuthStore
from rag_system.memory.service import MemoryService
from rag_system.storage import MongoSessionStore


@pytest.fixture()
def db():
    return mongomock.MongoClient()["t"]


def test_users_survive_a_new_store_and_email_is_unique(db):
    u = AuthStore(db).create_user("A@x.test", "user", "h")
    again = AuthStore(db)  # a "restart"
    assert again.get_by_email("a@x.test").id == u.id and again.count_users() == 1
    with pytest.raises(Exception):
        again.create_user("a@x.test", "user", "h2")


def test_refresh_token_single_use_and_family_revocation(db):
    s = AuthStore(db)
    s.add_refresh("h1", "u", "fam", 9e12)
    assert s.get_refresh("h1")["token_hash"] == "h1"
    assert s.mark_refresh_used("h1") is True
    assert s.mark_refresh_used("h1") is False  # replay
    s.revoke_family("fam")
    assert s.get_refresh("h1")["revoked"] is True


def test_role_change_and_delete_bite_despite_cache(db):
    s = AuthStore(db)
    u = s.create_user("a@x.test", "user", "h")
    assert s.get(u.id).role == "user"
    s.update_password(u.id, "h2", "admin")
    assert s.get(u.id).role == "admin"
    s.delete_user(u.id)
    assert s.get(u.id) is None


def test_session_owner_survives_restart_and_is_enforced(db):
    a = MongoSessionStore(db)
    sid = a.create_session("alice")["session_id"]
    a.append_message(sid, "q", "r", "hybrid")
    b = MongoSessionStore(db)  # restart
    assert b.owns(sid, "alice") and not b.owns(sid, "bob")
    with pytest.raises(PermissionError):
        b.claim(sid, "bob")
    b.claim(sid, "alice")
    assert b.get_session(sid, "bob") is None and len(b.get_session(sid, "alice")["messages"]) == 1
    assert b.delete_session(sid, "bob") is False and b.delete_session(sid, "alice") is True


def test_first_claim_binds_an_unowned_session(db):
    s = MongoSessionStore(db)
    s.claim("fresh", "alice")
    with pytest.raises(PermissionError):
        s.claim("fresh", "bob")


def _mem(db, complete=None):
    return MemoryService(mode="rolling", history_token_budget=30, complete=complete, background=False, db=db)


def test_summary_and_turns_survive_a_restart(db):
    summarise = lambda p: "SUMMARY: the user asked about sectors"  # noqa: E731
    m1 = _mem(db, summarise)
    for i in range(4):
        m1.record_turn("s1", f"question number {i} " * 6, f"answer number {i} " * 6)
        m1.after_turn("s1", None, "q")
    assert m1.context("s1", None, "q").summary.startswith("SUMMARY")
    m2 = _mem(db, summarise)  # restart: empty LRU, same database
    assert m2.has_history("s1")  # read-through, so the answer cache cannot treat it as context-free
    ctx = m2.context("s1", None, "q")
    assert ctx.summary.startswith("SUMMARY") and ctx.has_history
    m2.forget("s1")
    assert not _mem(db).has_history("s1")


def test_unknown_session_has_no_history(db):
    assert _mem(db).has_history("never") is False


def test_mongo_failure_is_fail_open():
    class Boom:
        def __getitem__(self, k):
            return self

        def find_one(self, *a, **k):
            raise RuntimeError("down")

        replace_one = delete_one = find_one

    m = MemoryService(mode="rolling", complete=None, background=False, db=Boom())
    m.record_turn("s", "q", "a")
    assert m.has_history("s")  # still works in process
