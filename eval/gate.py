"""Regression gate: compare a run's metrics to absolute thresholds and to the previous saved run.

thresholds.json: {"smoke": {"recall@5": {"min": 0.97}, "gate_false_decline_rate": {"max": 0.08}, ...},
                  "max_drop": 0.05}
A metric fails when it breaks its absolute min/max, or drops by more than max_drop (min-type) / rises by more
than max_drop (max-type) versus the most recent earlier run with the same name in eval/results/runs/.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "eval/results/runs"
THRESHOLDS = ROOT / "eval/thresholds.json"


def previous_run(name: str, before_stamp: Optional[str] = None) -> Optional[Dict[str, Any]]:
    files = sorted(RUNS.glob(f"*-{name}.json"))
    for f in reversed(files):
        d = json.loads(f.read_text())
        if before_stamp is None or d["timestamp"] < before_stamp:
            return d
    return None


def check(name: str, summary: Dict[str, Any], thresholds: Dict[str, Any], previous: Optional[Dict[str, Any]] = None) -> List[str]:
    failures: List[str] = []
    drop = thresholds.get("max_drop", 0.05)
    for metric, rule in thresholds.get(name, {}).items():
        value = summary.get(metric)
        if value is None:
            failures.append(f"{metric}: missing from results")
            continue
        if "min" in rule and value < rule["min"]:
            failures.append(f"{metric} = {value} is below the minimum {rule['min']}")
        if "max" in rule and value > rule["max"]:
            failures.append(f"{metric} = {value} is above the maximum {rule['max']}")
        old = (previous or {}).get("summary", {}).get(metric)
        if old is not None:
            if "min" in rule and value < old - drop:
                failures.append(f"{metric} dropped {old} -> {value} (more than {drop}) since the previous run")
            if "max" in rule and value > old + drop:
                failures.append(f"{metric} rose {old} -> {value} (more than {drop}) since the previous run")
    return failures


def load_thresholds() -> Dict[str, Any]:
    return json.loads(THRESHOLDS.read_text())
