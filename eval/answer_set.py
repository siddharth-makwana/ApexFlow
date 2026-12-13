"""Generate answers for the v2 cases with the real pipeline (local model, temp 0) and save them with the exact
context the model saw, so a judge can score them later (eval/rubric_judge.py) and deterministic checks can run now.

  python eval/answer_set.py --name before            # all 68 single-turn cases -> eval/results/answers-before.json
Needs Ollama and the stub backend (python eval/stub_backend.py).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("API_BASE_URL", "http://127.0.0.1:5099")
os.environ.setdefault("API_TIMEOUT_SECONDS", "3")


def generate(cases: List[Dict[str, Any]], name: str, model: Optional[str] = None) -> Path:
    from rag_system.config import get_settings
    from rag_system.llm.langchain_adapter import RequestContext, set_request_context
    from rag_system.models import RetrievalStrategy
    from rag_system.services.chat_service import ChatService

    engine = ChatService(get_settings()).get_engine()
    set_request_context(RequestContext(model_id=model, private=True))
    rows = []
    for c in cases:
        t0 = time.perf_counter()
        prep = engine.prepare(c["question"], RetrievalStrategy.HYBRID, True)
        if prep.prompt is None:
            answer, ctx = engine.finalize_answer("I don't have that information in the provided documents."), []
        else:
            answer = engine.finalize_answer(engine._complete_prompt(prep.prompt), prep.n_docs, prep.prompt)
            m = re.search(r"Document Context:\n(.*?)\n\n(?:External Data:|API Chain Trace:|User Query:)", prep.prompt, re.S)
            ctx = [p.strip() for p in (m.group(1) if m else "").split("\n---\n") if p.strip()]
            ctx += [f"[tool {k}] {json.dumps(v)[:800]}" for k, v in prep.api_data.items() if v]
        rows.append({"id": c["id"], "type": c["type"], "persona": c["persona"], "question": c["question"],
                     "expected_answer": c["expected_answer"], "should_decline": c["should_decline"],
                     "context": ctx, "n_docs_in_prompt": len(ctx), "answer": answer,
                     "latency_ms": round((time.perf_counter() - t0) * 1000)})
        print(c["id"], answer[:80].replace("\n", " "), flush=True)
    out = ROOT / f"eval/results/answers-{name}.json"
    out.write_text(json.dumps(rows, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--ids", help="comma list of case ids (default: all single-turn cases)")
    ap.add_argument("--model", help="registry model id (default: the registry default, llama-local)")
    a = ap.parse_args()
    cases = [json.loads(l) for l in (ROOT / "eval/dataset_v2.jsonl").read_text().splitlines() if l]
    if a.ids:
        cases = [c for c in cases if c["id"] in set(a.ids.split(","))]
    print("saved", generate(cases, a.name, a.model))
