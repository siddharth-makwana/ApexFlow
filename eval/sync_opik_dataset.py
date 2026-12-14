"""Sync eval/dataset_v2.jsonl into an Opik dataset (idempotent by case id). No judge calls.
OPIK_URL_OVERRIDE=http://localhost:5173/api python eval/sync_opik_dataset.py [--name apexflow-eval-v2]"""
import argparse
import json
from pathlib import Path

import opik

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--name", default="apexflow-eval-v2")
a = ap.parse_args()
cases = [json.loads(l) for l in (ROOT / "eval/dataset_v2.jsonl").read_text().splitlines() if l]
ds = opik.Opik().get_or_create_dataset(name=a.name)
existing = {i.get("case_id") for i in ds.get_items()}
new = [{"input": c["question"], "expected_output": c["expected_answer"], "case_id": c["id"], "type": c["type"],
        "persona": c["persona"], "evidence": c["evidence"], "gold_chunk_ids": c["gold_chunk_ids"],
        "expected_tool": c["expected_tool"], "should_decline": c["should_decline"], "attack": c["attack"],
        "origin": c["origin"], "verified": c["verified"]} for c in cases if c["id"] not in existing]
if new:
    ds.insert(new)
print(f"dataset {a.name}: {len(existing)} existing, {len(new)} inserted, {len(cases)} cases total")
