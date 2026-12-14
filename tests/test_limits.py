import threading
from datetime import datetime, timezone

import fakeredis
import pytest

from rag_system.limits import LimitService, MemoryWindow, RedisWindow, seconds_to_utc_midnight
from tests.auth_helpers import login, make_app


class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture(params=["memory", "redis"])
def window(request):
    clock = Clock()
    if request.param == "memory":
        w = MemoryWindow(clock)
    else:
        w = RedisWindow(fakeredis.FakeRedis(decode_responses=True), clock=clock)
    return w, clock


def test_window_allows_up_to_limit_then_blocks_with_retry_after(window):
    w, clock = window
    got = [w.allow("k", 3, 60) for _ in range(5)]
    assert [d.allowed for d in got] == [True, True, True, False, False]
    assert got[2].remaining == 0 and 1 <= got[3].retry_after <= 60


def test_window_slides(window):
    w, clock = window
    for _ in range(3):
        assert w.allow("k", 3, 60).allowed
        clock.t += 10
    assert not w.allow("k", 3, 60).allowed  # t=+30: oldest hit is 30 s old
    clock.t += 31  # oldest (t0) is now 61 s old and drops out, the others still count
    assert w.allow("k", 3, 60).allowed
    assert not w.allow("k", 3, 60).allowed


def test_window_keys_are_independent(window):
    w, _ = window
    assert w.allow("a", 1, 60).allowed and not w.allow("a", 1, 60).allowed
    assert w.allow("b", 1, 60).allowed


def test_redis_script_is_atomic_under_concurrency():
    w = RedisWindow(fakeredis.FakeRedis(decode_responses=True), clock=Clock())
    results = []

    def worker():
        results.append(w.allow("race", 10, 60).allowed)

    threads = [threading.Thread(target=worker) for _ in range(60)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sum(results) == 10


def test_seconds_to_midnight():
    assert seconds_to_utc_midnight(datetime(2026, 12, 13, 23, 59, 0, tzinfo=timezone.utc)) == 60


def svc(redis=None, **kw):
    from rag_system.config import AppSettings
    return LimitService(AppSettings(_env_file=None, **kw), redis, clock=Clock())


def test_cloud_is_stricter_than_local():
    s = svc(chat_cloud_per_user_per_minute=2, chat_local_per_user_per_minute=5)
    assert [s.check_rate("u", "1.1.1.1", cloud=True).allowed for _ in range(3)] == [True, True, False]
    assert all(s.check_rate("u", "1.1.1.1", cloud=False).allowed for _ in range(5))


def test_ip_limit_spans_users():
    s = svc(chat_cloud_per_ip_per_minute=3, chat_cloud_per_user_per_minute=50)
    assert [s.check_rate(f"u{i}", "9.9.9.9", cloud=True).allowed for i in range(4)] == [True, True, True, False]
    assert s.check_rate("u9", "8.8.8.8", cloud=True).allowed


def test_daily_global_budget_and_refund_for_blocked_user():
    s = svc(cloud_daily_budget=3, cloud_daily_per_user=10, cloud_global_per_minute=100)
    assert all(s.spend_cloud(f"u{i}").allowed for i in range(3))
    v = s.spend_cloud("late")
    assert not v.allowed and v.scope == "daily_global" and v.retry_after >= 1
    # the refused call was not charged to the user either
    assert s._counters[[k for k in s._counters if "late" in k][0]] == 0


def test_daily_per_user_budget():
    s = svc(cloud_daily_budget=100, cloud_daily_per_user=2, cloud_global_per_minute=100)
    assert [s.spend_cloud("a").allowed for _ in range(3)] == [True, True, False]
    assert s.spend_cloud("b").allowed


def test_global_per_minute_guard_protects_the_provider_limit():
    s = svc(cloud_global_per_minute=2, cloud_daily_budget=100, cloud_daily_per_user=100)
    assert [s.spend_cloud(f"u{i}").allowed for i in range(3)] == [True, True, False]


def test_cloud_fails_closed_when_redis_is_down_but_local_keeps_working():
    server = fakeredis.FakeServer()
    r = fakeredis.FakeRedis(server=server, decode_responses=True)
    s = svc(r)
    assert s.check_rate("u", "1.1.1.1", cloud=True).allowed
    server.connected = False
    assert not s.check_rate("u", "1.1.1.1", cloud=True).allowed       # cloud: refuse
    assert not s.spend_cloud("u").allowed
    assert s.check_rate("u", "1.1.1.1", cloud=False).allowed          # local: in-process fallback
    assert s.check_api("1.1.1.1").allowed


# ---- through the HTTP API ---------------------------------------------------
def chat(c, **body):
    return c.post("/api/chat", json={"query": "hi", **body})


def test_api_429_with_retry_after_for_cloud_model(tmp_path):
    app, _, _, engine, _ = make_app(tmp_path, chat_cloud_per_user_per_minute=2, cloud_global_per_minute=100)
    c = app.test_client()
    login(c, "alice@x.test", "alicepass-12345")
    assert [chat(c, model="groq-gpt-oss", query=f"question {i}").status_code for i in range(2)] == [200, 200]
    r = chat(c, model="groq-gpt-oss", query="question 3")
    assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1
    assert r.get_json()["limit"] == "user" and r.get_json()["retry_after"] >= 1
    assert chat(c, model="llama-local").status_code == 200  # local model has its own, looser window
    assert len(engine.calls) == 3  # the blocked request never reached the engine


def test_api_daily_budget_429_names_the_reset(tmp_path):
    app, _, _, engine, _ = make_app(tmp_path, cloud_daily_budget=2, cloud_global_per_minute=100,
                                    chat_cloud_per_user_per_minute=100, chat_cloud_per_ip_per_minute=100)
    c = app.test_client()
    login(c, "alice@x.test", "alicepass-12345")
    assert [chat(c, model="groq-gpt-oss", query=f"q{i}").status_code for i in range(2)] == [200, 200]
    r = chat(c, model="groq-gpt-oss", query="q3")
    assert r.status_code == 429 and r.get_json()["limit"] == "daily_global"
    assert "00:00 UTC" in r.get_json()["error"]
    assert chat(c, model="llama-local").status_code == 200  # local answers are not metered


def test_api_stream_refusal_is_a_plain_429_before_any_event(tmp_path):
    app, *_ = make_app(tmp_path, cloud_daily_budget=0, cloud_global_per_minute=100)
    c = app.test_client()
    login(c, "alice@x.test", "alicepass-12345")
    r = c.post("/api/chat/stream", json={"query": "hi", "model": "groq-gpt-oss"})
    assert r.status_code == 429 and r.mimetype == "application/json"


def test_api_ip_limit_not_dodged_by_forwarded_for(tmp_path):
    app, *_ = make_app(tmp_path, rate_limit_requests_per_minute=3, enable_rate_limit=True)
    c = app.test_client()
    login(c, "alice@x.test", "alicepass-12345")
    codes = [c.get("/api/models", headers={"X-Forwarded-For": f"7.7.7.{i}"}).status_code for i in range(5)]
    assert codes == [200, 200, 200, 429, 429]


def test_api_uses_shared_redis_when_given(tmp_path):
    shared = fakeredis.FakeRedis(decode_responses=True)
    a = make_app(tmp_path, redis_client=shared, chat_cloud_per_ip_per_minute=2, chat_cloud_per_user_per_minute=50,
                 cloud_global_per_minute=100)[0]
    b = make_app(tmp_path, redis_client=shared, chat_cloud_per_ip_per_minute=2, chat_cloud_per_user_per_minute=50,
                 cloud_global_per_minute=100)[0]
    ca, cb = a.test_client(), b.test_client()
    login(ca, "alice@x.test", "alicepass-12345")
    login(cb, "bob@x.test", "bobpass-123456")
    assert chat(ca, model="groq-gpt-oss").status_code == 200
    assert chat(cb, model="groq-gpt-oss").status_code == 200
    assert chat(ca, model="groq-gpt-oss").status_code == 429  # two "workers", one shared window
