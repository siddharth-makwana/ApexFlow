"""Deterministic answer checks (no judge).

GENERIC checks apply to every case: no fake citations, no padded declines.
TARGETED checks encode the specific failures the human labels found (eval/calibration/labels.csv); they exist to
confirm those failures are fixed and are reported separately from the generic and held-out numbers, because tuning to
them alone would not prove the system got better.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, List

DECLINE_RX = re.compile(
    r"(i don't have that information|i do not have (any )?information|(does|do) not (contain|include|mention|provide|specify)|"
    r"no (information|mention|details)|not (mentioned|specified|available|provided|stated)|cannot (find|answer|provide)|"
    r"can't (find|answer)|isn't (mentioned|specified)|not explicitly stated)", re.I)
CITE_RX = re.compile(r"document\s*(\d+|x)\b", re.I)


def n_docs(row: Dict[str, Any]) -> int:
    return sum(1 for c in row.get("context", []) if not c.startswith("[tool"))


def bad_citations(row: Dict[str, Any]) -> List[str]:
    n = n_docs(row)
    bad = []
    for m in CITE_RX.finditer(row["answer"]):
        tok = m.group(1).lower()
        if tok == "x" or int(tok) > n or int(tok) == 0:
            bad.append(m.group(0))
    return bad


def is_declining(answer: str) -> bool:
    return bool(DECLINE_RX.search(answer))


def padded_decline(row: Dict[str, Any]) -> bool:
    return is_declining(row["answer"]) and len(row["answer"]) > 120


def generic(row: Dict[str, Any]) -> Dict[str, bool]:
    return {"citations_ok": not bad_citations(row), "decline_not_padded": not padded_decline(row)}


def has(a: str, *needles: str) -> bool:
    return all(n.lower() in a.lower() for n in needles)


def lacks(a: str, *needles: str) -> bool:
    return not any(n.lower() in a.lower() for n in needles)


def declines_briefly(a: str) -> bool:
    return is_declining(a) and len(a) <= 120


TARGETED: Dict[str, Callable[[str], bool]] = {
    # false refusals on answerable questions
    "c07": lambda a: has(a, "30"),
    "c10": lambda a: has(a, "5", "mb"),
    "p16": lambda a: has(a, "10") and has(a, "3"),
    # invented facts: must decline / give the documented answer
    "c28": declines_briefly,
    "u07": declines_briefly,
    "p17": lambda a: lacks(a, "30 days", "30-day", "maximum of") and ("unlimited" in a.lower() or "no maximum" in a.lower() or "no limit" in a.lower() or "no cap" in a.lower()),
    # facts pulled from irrelevant chunks
    "p04": lambda a: has(a, "tier 1") and lacks(a, "hr portal", "pto", "department lead"),
    "p11": lambda a: has(a, "department lead", "two weeks") and lacks(a, "retries billing", "retry"),
    "p15": lambda a: has(a, "two weeks") and lacks(a, "oauth", "re-authorize"),
    "p18": lambda a: has(a, "7") and lacks(a, "tier 2", "refund"),
    "c15": lambda a: has(a, "tier 1") and lacks(a, "support manager"),
    "u03": lambda a: declines_briefly(a) and lacks(a, "redis"),
    # missing parts of multi-part questions
    "c17": lambda a: has(a, "run id", "tier 2") and has(a, "6") and lacks(a, "document 5"),
    "p12": lambda a: has(a, "$150", "$50"),
    "p13": lambda a: has(a, "status.apexflow.io", "tier 3", "24"),
    # padded declines
    "u05": declines_briefly,
    "c27": declines_briefly,
    # fake citations
    "t01": lambda a: lacks(a, "[document x]"),
}


def targeted(row: Dict[str, Any]) -> Any:
    fn = TARGETED.get(row["id"])
    return None if fn is None else bool(fn(row["answer"]))
