"""Judge calibration: do the LLM judge's verdicts agree with a human's?

  python eval/calibration.py prepare            # run the system (local model) on 50 cases; writes items + a label sheet
  # ... a human fills eval/calibration/labels.csv (human_correct, human_faithful: 1/0) using eval/rubric.md ...
  python eval/calibration.py judge --judge groq-free|gemini-free   # judge the same items (FREE tier, one call per item)
  python eval/calibration.py agree              # agreement %, Cohen's kappa, confusion matrix per question

`prepare` and `agree` make no judge calls. Nothing here has been labelled yet: calibration is pending the human labels.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
CAL = ROOT / "eval/calibration"
ITEMS, LABELS, JUDGED = CAL / "items.jsonl", CAL / "labels.csv", CAL / "judge_verdicts.json"
RUBRIC = (ROOT / "eval/rubric.md").read_text() if (ROOT / "eval/rubric.md").exists() else ""

JUDGE_PROMPT = """{rubric}

Question: {question}
Expected answer: {expected}
Context:
{context}
Answer to grade: {answer}

JSON:"""


def cohen_kappa(a: Sequence[int], b: Sequence[int]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa1, pb1 = sum(a) / n, sum(b) / n
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def agreement(human: Sequence[int], judge: Sequence[int]) -> Dict[str, Any]:
    n = len(human)
    cm = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}  # positive = 1 (correct / faithful); human is the reference
    for h, j in zip(human, judge):
        cm["tp" if h and j else "tn" if not h and not j else "fp" if j else "fn"] += 1
    return {"n": n, "agreement": round(sum(h == j for h, j in zip(human, judge)) / n, 3) if n else None,
            "kappa": round(cohen_kappa(human, judge), 3) if n else None, "confusion_judge_vs_human": cm}


def parse_verdict(text: str) -> Dict[str, Any]:
    import re

    m = re.search(r"\{.*\}", text, re.S)
    d = json.loads(m.group(0)) if m else {}
    return {"correct": int(bool(int(d.get("correct", 0)))), "faithful": int(bool(int(d.get("faithful", 0)))), "reason": str(d.get("reason", ""))[:200]}


def cmd_prepare() -> None:
    os.environ.setdefault("API_BASE_URL", "http://127.0.0.1:5099")
    os.environ.setdefault("API_TIMEOUT_SECONDS", "3")
    from rag_system.config import get_settings
    from rag_system.llm.langchain_adapter import RequestContext, set_request_context
    from rag_system.models import RetrievalStrategy
    from rag_system.services.chat_service import ChatService

    cases = [json.loads(l) for l in (ROOT / "eval/dataset_v2.jsonl").read_text().splitlines() if l]
    pick = [c for c in cases if c["type"] in ("lookup", "multi_doc", "unanswerable")] + [c for c in cases if c["id"] == "t01"]
    engine = ChatService(get_settings()).get_engine()
    set_request_context(RequestContext(model_id=None, private=True))
    CAL.mkdir(exist_ok=True)
    rows = []
    for c in pick[:50]:
        r = engine.retrieve_documents(c["question"], RetrievalStrategy.HYBRID)
        texts = [d.page_content for d in r.documents]
        api, trace = engine.call_api_chain(c["question"], engine.extract_entities(c["question"]), "")
        ans = engine.generate_response(c["question"], r, api, api_trace=trace)
        ctx = texts[:5] + [f"[{k}] {json.dumps(v)[:600]}" for k, v in api.items()]
        rows.append({"id": c["id"], "question": c["question"], "expected_answer": c["expected_answer"], "context": ctx, "answer": ans})
        print(c["id"], ans[:70].replace("\n", " "), flush=True)
    ITEMS.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    with LABELS.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "expected_answer", "answer", "human_correct", "human_faithful", "notes"])
        for r in rows:
            w.writerow([r["id"], r["question"], r["expected_answer"], r["answer"].replace("\n", " "), "", "", ""])
    print(f"wrote {len(rows)} items; fill human_correct / human_faithful (1 or 0) in {LABELS} using eval/rubric.md")


def cmd_judge(which: str) -> None:
    from eval.judge import FreeTierJudge

    if which == "groq-free":
        j = FreeTierJudge(model_name="groq/openai/gpt-oss-20b", provider="Groq", rpm=8, max_429_retries=8, reasoning_effort="low")
    else:
        j = FreeTierJudge(rpm=8)
    out = {}
    for line in ITEMS.read_text().splitlines():
        it = json.loads(line)
        prompt = JUDGE_PROMPT.format(rubric=RUBRIC, question=it["question"], expected=it["expected_answer"],
                                     context="\n---\n".join(it["context"]) or "(none)", answer=it["answer"])
        out[it["id"]] = parse_verdict(j.generate_string(prompt))
        print(it["id"], out[it["id"]], flush=True)
    JUDGED.write_text(json.dumps({"judge": which, "model": j.model_name, "verdicts": out}, indent=2))


def cmd_agree() -> None:
    judged = json.loads(JUDGED.read_text())
    human: Dict[str, Dict[str, int]] = {}
    for r in csv.DictReader(LABELS.open()):
        if r["human_correct"].strip() in ("0", "1") and r["human_faithful"].strip() in ("0", "1"):
            human[r["id"]] = {"correct": int(r["human_correct"]), "faithful": int(r["human_faithful"])}
    ids = [i for i in judged["verdicts"] if i in human]
    report = {"judge": judged["judge"], "n_labelled": len(ids)}
    for q in ("correct", "faithful"):
        report[q] = agreement([human[i][q] for i in ids], [judged["verdicts"][i][q] for i in ids])
    (CAL / "agreement.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "judge", "agree"])
    ap.add_argument("--judge", default="groq-free")
    a = ap.parse_args()
    {"prepare": cmd_prepare, "judge": lambda: cmd_judge(a.judge), "agree": cmd_agree}[a.cmd]()
