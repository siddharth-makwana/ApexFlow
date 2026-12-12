import json
from pathlib import Path

import pytest

from rag_system.engine import AdvancedRAGEngine

CASES = [json.loads(l) for l in Path("eval/dataset.jsonl").read_text().splitlines() if l]
engine = AdvancedRAGEngine.__new__(AdvancedRAGEngine)  # extract/needs_tools use no state


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_tools_only_for_tool_questions(case):
    entities = engine.extract_entities(case["question"])
    assert engine.needs_tools(case["question"], entities) == (case["type"] == "tool"), entities


def test_person_vs_company_split():
    e = engine.extract_entities("Give me the profile of Marcus Chen and Northwind Labs")
    assert e["persons"] == ["Marcus Chen"] and e["companies"] == ["Northwind Labs"]


def test_single_capitalised_words_are_not_entities():
    e = engine.extract_entities("What does ApexFlow Error 5012 mean in Slack?")
    assert e["persons"] == [] and e["companies"] == []
