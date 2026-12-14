"""Per-user document access: a user must never retrieve a document they cannot open, through any retrieval path."""
import pytest
from langchain.schema import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from rag_system.engine import PUBLIC_OWNER, AdvancedRAGEngine, RAGConfig
from rag_system.models import RetrievalStrategy

A, B = "user-a", "user-b"
SECRET = "ZEBRA-4417"


def build_engine(tmp_path):
    eng = AdvancedRAGEngine.__new__(AdvancedRAGEngine)  # skip loading real models; the access logic is model-free
    eng.config = RAGConfig(persist_directory=str(tmp_path / "chroma"), collection_name="acl_test",
                           enable_reranking=False, top_k=20)  # >= corpus, so dense search returns everything it is allowed to
    eng.embeddings = DeterministicFakeEmbedding(size=32)
    eng.reranker = None
    eng.vector_store = eng.bm25_retriever = eng.ensemble_retriever = None
    eng._indexed_chunks = []
    eng.index_version = 0
    eng._scoped_bm25 = {}
    import threading
    eng._scope_lock = threading.Lock()
    eng.generate_multi_queries = lambda q, n=3: [q]
    eng.decompose_query = lambda q: [q]
    public = [Document(page_content=f"Public handbook page {i}: holiday policy number {i} and support hours.",
                       metadata={"source": f"handbook{i}.txt"}) for i in range(12)]
    eng.initialize_with_documents(public)
    eng.add_documents(eng.chunk_documents([Document(
        page_content=f"Alice's private notes. The launch code word is {SECRET}.",
        metadata={"source": "alice.txt", "type": "uploaded_document", "owner": A})]))
    eng.add_documents(eng.chunk_documents([Document(
        page_content="Bob's private notes. The budget figure is 1234567 dollars.",
        metadata={"source": "bob.txt", "type": "uploaded_document", "owner": B})]))
    return eng


@pytest.fixture
def eng(tmp_path):
    return build_engine(tmp_path)


STRATEGIES = [RetrievalStrategy.SEMANTIC, RetrievalStrategy.HYBRID,
              RetrievalStrategy.MULTI_QUERY, RetrievalStrategy.DECOMPOSED]


def texts(result):
    return " ".join(d.page_content for d in result.documents)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_other_users_private_chunk_is_never_retrieved(eng, strategy):
    # B asks with the exact secret token and also with generic queries that would pull every chunk
    for q in (SECRET, f"What is the launch code word {SECRET}?", "private notes", "holiday policy"):
        res = eng.retrieve_documents(q, strategy, scope=B)
        assert SECRET not in texts(res), (strategy, q)
        assert all(d.metadata.get("owner") in (PUBLIC_OWNER, B) for d in res.documents)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_owner_does_retrieve_their_own_private_chunk(eng, strategy):
    res = eng.retrieve_documents(SECRET, strategy, scope=A)
    assert SECRET in texts(res), strategy


def test_a_user_with_one_private_doc_still_gets_public_answers(eng):
    res = eng.retrieve_documents("holiday policy number 3", RetrievalStrategy.HYBRID, scope=B)
    assert res.documents and any("holiday policy" in d.page_content for d in res.documents)


def test_unscoped_retrieval_is_unchanged_for_local_dev(eng):
    res = eng.retrieve_documents(SECRET, RetrievalStrategy.HYBRID, scope=None)
    assert SECRET in texts(res)  # auth off: no filtering, as before


def test_new_upload_is_visible_to_owner_only_without_restart(eng):
    assert "1234567" not in texts(eng.retrieve_documents("budget figure", RetrievalStrategy.HYBRID, scope=A))
    assert "1234567" in texts(eng.retrieve_documents("budget figure 1234567", RetrievalStrategy.HYBRID, scope=B))
    v = eng.index_version
    eng.add_documents(eng.chunk_documents([Document(
        page_content="Alice's second private file mentions QUOKKA-9001.",
        metadata={"source": "alice2.txt", "type": "uploaded_document", "owner": A})]))
    assert eng.index_version > v  # caches keyed on the version are invalidated
    assert "QUOKKA-9001" in texts(eng.retrieve_documents("QUOKKA-9001", RetrievalStrategy.HYBRID, scope=A))
    assert "QUOKKA-9001" not in texts(eng.retrieve_documents("QUOKKA-9001", RetrievalStrategy.HYBRID, scope=B))


def test_same_file_uploaded_by_two_users_stays_separate(eng):
    for owner in (A, B):
        eng.add_documents(eng.chunk_documents([Document(
            page_content="Identical contract text with clause AXOLOTL-77.",
            metadata={"source": "contract.txt", "type": "uploaded_document", "owner": owner})]))
    for who in (A, B):
        res = eng.retrieve_documents("AXOLOTL-77", RetrievalStrategy.HYBRID, scope=who)
        owners = [d.metadata["owner"] for d in res.documents if "AXOLOTL-77" in d.page_content]
        assert owners == [who]


def test_private_chunks_survive_a_restart_with_their_tags(tmp_path):
    first = build_engine(tmp_path)
    again = AdvancedRAGEngine.__new__(AdvancedRAGEngine)
    again.__dict__.update({k: v for k, v in first.__dict__.items() if k not in ("vector_store", "_indexed_chunks")})
    again._indexed_chunks, again._scoped_bm25 = [], {}
    again.index_version = 0
    public = [Document(page_content=f"Public handbook page {i}: holiday policy number {i} and support hours.",
                       metadata={"source": f"handbook{i}.txt"}) for i in range(12)]
    again.initialize_with_documents(public)  # fresh process: only the seed documents are loaded
    assert SECRET in texts(again.retrieve_documents(SECRET, RetrievalStrategy.HYBRID, scope=A))
    assert SECRET not in texts(again.retrieve_documents(SECRET, RetrievalStrategy.HYBRID, scope=B))


def test_old_chunks_without_a_tag_are_treated_as_public(tmp_path):
    eng = build_engine(tmp_path)
    got = eng.vector_store.get(include=["metadatas"])
    legacy = [i for i, m in zip(got["ids"], got["metadatas"]) if m.get("owner") == PUBLIC_OWNER][:3]
    eng.vector_store._collection.update(ids=legacy, metadatas=[{"source": "legacy.txt"}] * 3)  # strip the tag
    eng._restore_uploads()
    after = eng.vector_store.get(ids=legacy, include=["metadatas"])
    assert all(m["owner"] == PUBLIC_OWNER for m in after["metadatas"])
