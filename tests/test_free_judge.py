import pytest

pytest.importorskip("opik")
from eval.judge import DailyQuotaExhausted, FreeTierGemini  # noqa: E402


class FakeRateLimit(Exception):
    pass


def judge(script, **kw):
    sleeps, flags = [], {"daily": 0}
    j = FreeTierGemini(rpm=60, sleep=sleeps.append, clock=lambda: 0.0,
                       on_daily_quota=lambda: flags.__setitem__("daily", flags["daily"] + 1), **kw)
    it = iter(script)

    def fake(self, **k):
        r = next(it)
        if isinstance(r, Exception):
            raise r
        return r
    j._raw = lambda **k: fake(j, **k)
    return j, sleeps, flags


def test_retries_429_with_backoff_then_succeeds():
    j, sleeps, _ = judge([FakeRateLimit("429 rate limit"), FakeRateLimit("429 rate limit"), "ok"])
    assert j._guarded() == "ok"
    assert [s for s in sleeps if s >= 5] == [5.0, 10.0]


def test_daily_quota_stops_and_does_not_retry():
    j, _, flags = judge([FakeRateLimit("429 quota exceeded: GenerateRequestsPerDayPerProjectPerModel-FreeTier"), "never"])
    with pytest.raises(DailyQuotaExhausted):
        j._guarded()
    assert flags["daily"] == 1 and j.calls == 1


def test_call_budget_cap():
    j, _, _ = judge(["a", "b", "c"], max_calls=2)
    j._guarded(); j._guarded()
    with pytest.raises(DailyQuotaExhausted):
        j._guarded()


def test_throttle_spaces_calls():
    t = {"now": 0.0}
    sleeps = []
    j = FreeTierGemini(rpm=6, sleep=lambda s: (sleeps.append(s), t.__setitem__("now", t["now"] + s)), clock=lambda: t["now"])
    j._raw = lambda **k: "ok"
    j._guarded(); j._guarded()
    assert sleeps and abs(sleeps[-1] - 10.0) < 1e-6  # 6 rpm = 10 s apart
