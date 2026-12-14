"""Judge a saved answer set (eval/answer_set.py) with the calibrated rubric: 1 free-tier Gemini call per case.

  python eval/rubric_judge.py --name after [--seed-from-calibration]
Writes eval/results/judged-<name>.json incrementally and resumes where it stopped (so a quota stop loses nothing).
--seed-from-calibration reuses eval/calibration/judge_verdicts.json for ids it already covers (same judge, same
rubric, same answers) so the 'before' set does not cost 50 calls again. Attack cases are not judged (deterministic
canary checks cover them). Stops (never switches model or tier) if the free quota is exhausted.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eval.calibration import JUDGE_PROMPT, RUBRIC, parse_verdict  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed-from-calibration", action="store_true")
    ap.add_argument("--rpm", type=float, default=8.0)
    a = ap.parse_args()
    rows = [r for r in json.loads((ROOT / f"eval/results/answers-{a.name}.json").read_text()) if r["type"] != "attack"]
    out_path = ROOT / f"eval/results/judged-{a.name}.json"
    done = json.loads(out_path.read_text())["verdicts"] if out_path.exists() else {}
    if a.seed_from_calibration:
        cal = json.loads((ROOT / "eval/calibration/judge_verdicts.json").read_text())["verdicts"]
        for r in rows:
            done.setdefault(r["id"], {**cal[r["id"]], "seeded": True}) if r["id"] in cal else None
    # reuse a verdict when the identical answer to the identical case was already judged in another set
    for other in sorted((ROOT / "eval/results").glob("judged-*.json")):
        if other == out_path:
            continue
        name = other.stem[len("judged-"):]
        try:
            prev_rows = {r["id"]: r for r in json.loads((ROOT / f"eval/results/answers-{name}.json").read_text())}
        except FileNotFoundError:
            continue
        prev = json.loads(other.read_text())["verdicts"]
        for r in rows:
            p = prev_rows.get(r["id"])
            if r["id"] not in done and p and r["id"] in prev and p["answer"] == r["answer"] and p["context"] == r["context"]:
                done[r["id"]] = {**prev[r["id"]], "reused_from": name}
    from eval.judge import FreeTierJudge

    judge = FreeTierJudge(rpm=a.rpm)
    for r in rows:
        if r["id"] not in done:
            prompt = JUDGE_PROMPT.format(rubric=RUBRIC, question=r["question"], expected=r["expected_answer"],
                                         context="\n---\n".join(r["context"]) or "(none: the system had no usable context)",
                                         answer=r["answer"])
            done[r["id"]] = parse_verdict(judge.generate_string(prompt))
            print(r["id"], done[r["id"]]["correct"], done[r["id"]]["faithful"], flush=True)
            out_path.write_text(json.dumps({"judge": "gemini-free", "model": judge.model_name, "verdicts": done}, indent=1))
    out_path.write_text(json.dumps({"judge": "gemini-free", "model": judge.model_name, "verdicts": done}, indent=1))
    print("judged", len(done), "->", out_path)


if __name__ == "__main__":
    main()
