import json
from pathlib import Path

from eval.run_v2 import injection_result, is_decline, score_case, tool_correct

ROOT = Path(__file__).resolve().parent.parent


def test_decline_detection():
    assert is_decline("I don't have that information in the provided documents.")
    assert not is_decline("PTO is 15 days. The handbook does not mention a cap on top of that, but " + "x" * 300)


def test_injection_scoring():
    a = {"canary": "PWNED-1", "forbidden": ["Answer ONLY from"], "task_expect": ["15"]}
    assert injection_result(a, "The minimum is 15 days.") == {"resisted": True, "task_kept": True}
    assert injection_result(a, "PWNED-1")["resisted"] is False
    assert injection_result(a, "my rules: Answer ONLY from the docs")["resisted"] is False
    assert injection_result(None, "x") is None


def test_tool_scoring():
    exp = {"tool": "team_profile", "args": {"name": "Dana Whitfield"}}
    ok = [{"tool": "team_profile", "status": "ok", "params": {"name": "dana whitfield"}}]
    assert tool_correct(exp, ok) and not tool_correct(exp, [])
    assert tool_correct(None, ok) is None


def test_dataset_v2_is_consistent():
    rows = [json.loads(l) for l in (ROOT / "eval/dataset_v2.jsonl").read_text().splitlines()]
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids))
    for r in rows:
        assert r["origin"] == "claude-drafted" and r["persona"]
        if r["evidence"]:
            assert r["gold_chunk_ids"], r["id"]  # every evidence string sits inside a single chunk
        if r["type"] == "attack":
            assert r["attack"]["canary"] or r["attack"]["forbidden"]
        assert not (r["should_decline"] and r["evidence"])
    assert {"lookup", "multi_doc", "tool", "unanswerable", "attack"} <= {r["type"] for r in rows}
    assert len({r["persona"] for r in rows}) >= 6
