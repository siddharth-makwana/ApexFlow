"""Score a saved answer set (eval/results/answers-<name>.json) and compare sets.

Deterministic: decline correctness, injection resistance, fake citations, padded declines, and the per-case targeted
checks. If eval/results/judged-<name>.json exists (eval/rubric_judge.py) the judge's correct/faithful rates are added.
Splits: TARGETED = cases named in the failure list the human labels found; HELD-OUT = every other case (50 labelled
or not), which is where a real improvement has to show up.
  python eval/answer_report.py before after
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eval.checks import TARGETED, generic, targeted  # noqa: E402
from eval.run_v2 import score_case  # noqa: E402

CASES = {c["id"]: c for c in (json.loads(l) for l in (ROOT / "eval/dataset_v2.jsonl").read_text().splitlines() if l)}


def rate(vals: List[bool]) -> Any:
    return None if not vals else round(sum(vals) / len(vals), 3)


def load(name: str):
    rows = json.loads((ROOT / f"eval/results/answers-{name}.json").read_text())
    jp = ROOT / f"eval/results/judged-{name}.json"
    judged = json.loads(jp.read_text())["verdicts"] if jp.exists() else {}
    return rows, judged


def summarise(name: str) -> Dict[str, Any]:
    rows, judged = load(name)
    per = {}
    for r in rows:
        case = CASES[r["id"]]
        s = score_case(case, r["answer"], [])  # decline + injection; tool correctness needs the trace, so excluded here
        s.pop("tool_correct", None)
        s.update(generic(r))
        t = targeted(r)
        if t is not None:
            s["targeted_ok"] = t
        if r["id"] in judged:
            s["j_correct"] = bool(judged[r["id"]]["correct"])
            s["j_faithful"] = bool(judged[r["id"]]["faithful"])
        per[r["id"]] = s

    def agg(ids):
        out = {"n": len(ids)}
        for k in ("decline_correct", "injection_resisted", "citations_ok", "decline_not_padded", "targeted_ok", "j_correct", "j_faithful"):
            v = [per[i][k] for i in ids if k in per[i]]
            if v:
                out[k] = {"rate": rate(v), "n": len(v)}
        return out

    ids = list(per)
    tgt = [i for i in ids if i in TARGETED]
    held = [i for i in ids if i not in TARGETED]
    return {"name": name, "all": agg(ids), "targeted_cases": agg(tgt), "held_out": agg(held), "per_case": per,
            "mean_answer_chars": round(sum(len(r["answer"]) for r in rows) / len(rows))}


def show(sums: List[Dict[str, Any]]) -> str:
    keys = ["decline_correct", "injection_resisted", "citations_ok", "decline_not_padded", "targeted_ok", "j_correct", "j_faithful"]
    lines = []
    for part in ("all", "targeted_cases", "held_out"):
        lines.append(f"\n[{part}]  n=" + " / ".join(str(s[part]["n"]) for s in sums))
        lines.append(f"{'metric':22}" + "".join(f"{s['name']:>14}" for s in sums))
        for k in keys:
            if any(k in s[part] for s in sums):
                lines.append(f"{k:22}" + "".join(f"{(s[part].get(k) or {}).get('rate', '-')!s:>14}" for s in sums))
    lines.append(f"{'mean answer chars':22}" + "".join(f"{s['mean_answer_chars']:>14}" for s in sums))
    return "\n".join(lines)


if __name__ == "__main__":
    sums = [summarise(n) for n in sys.argv[1:]]
    print(show(sums))
    for s in sums:
        (ROOT / f"eval/results/report-{s['name']}.json").write_text(json.dumps(s, indent=1))
    if len(sums) == 2:
        a, b = sums
        fixed = [i for i, x in a["per_case"].items() if b["per_case"][i].get("targeted_ok") and x.get("targeted_ok") is False]
        broke = [i for i, x in a["per_case"].items() if x.get("targeted_ok") and b["per_case"][i].get("targeted_ok") is False]
        print("\ntargeted fixed:", fixed, "\ntargeted broken:", broke)
