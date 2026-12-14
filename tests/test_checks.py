import csv
from pathlib import Path

from eval.checks import TARGETED, bad_citations, generic, padded_decline, targeted

ROOT = Path(__file__).resolve().parent.parent
LABELS = {r["id"]: r for r in csv.DictReader((ROOT / "eval/calibration/labels.csv").open())}


def row(id_, answer, n=3):
    return {"id": id_, "answer": answer, "context": ["d"] * n}


def test_every_targeted_check_fails_on_the_labelled_bad_answer():
    # the answers in labels.csv are the "before" answers the checks were written against
    for id_ in TARGETED:
        if id_ in LABELS:
            assert targeted(row(id_, LABELS[id_]["answer"])) is False, id_


def test_generic_checks_flag_the_known_bad_ones_and_pass_good_ones():
    assert bad_citations(row("t01", "Dana is the CTO. [Document X]"))
    assert bad_citations(row("c17", "see Document 5", n=3)) == ["Document 5"]
    assert not bad_citations(row("c01", "Document 2 says so.", n=3))
    assert padded_decline(row("u05", "I do not have any information about that. " + "x" * 200))
    assert generic(row("c25", "I don't have that information in the provided documents.")) == {"citations_ok": True, "decline_not_padded": True}


def test_targeted_checks_accept_right_answers():
    assert targeted(row("c07", "The refund guarantee lasts 30 days.")) is True
    assert targeted(row("p12", "$150 remote stipend and a $50 wellness allowance.")) is True
    assert targeted(row("c28", "I don't have that information in the provided documents.")) is True
    assert targeted(row("p17", "PTO is unlimited; there is no maximum.")) is True
    assert targeted(row("c01", "anything")) is None
