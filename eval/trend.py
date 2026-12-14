"""Print the metric trend across saved runs: python eval/trend.py [name] (default: smoke)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
name = sys.argv[1] if len(sys.argv) > 1 else "smoke"
cols = ["recall@5", "recall@3", "mrr", "gate_false_decline_rate", "gate_unanswerable_caught"]
print("timestamp".ljust(18), "sha".ljust(9), *[c[:14].ljust(14) for c in cols])
for f in sorted((ROOT / "eval/results/runs").glob(f"*-{name}.json")):
    d = json.loads(f.read_text())
    print(d["timestamp"].ljust(18), str(d.get("git_sha", "?")).ljust(9), *[str(d["summary"].get(c)).ljust(14) for c in cols])
