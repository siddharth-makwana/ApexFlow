from types import SimpleNamespace

from rag_system.engine import AdvancedRAGEngine


def chunk(text, src="a.txt"):
    return SimpleNamespace(page_content=text, metadata={"source": src})


def test_ids_are_stable_across_runs():
    chunks = [chunk("one"), chunk("two")]
    assert AdvancedRAGEngine.chunk_ids(chunks) == AdvancedRAGEngine.chunk_ids([chunk("one"), chunk("two")])


def test_ids_differ_by_content_and_source():
    ids = AdvancedRAGEngine.chunk_ids([chunk("one"), chunk("two"), chunk("one", "b.txt")])
    assert len(set(ids)) == 3


def test_identical_chunks_in_one_batch_get_distinct_ids():
    ids = AdvancedRAGEngine.chunk_ids([chunk("same"), chunk("same")])
    assert len(set(ids)) == 2
