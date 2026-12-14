"""Gold chunk ids for the eval corpus, computed for any chunking configuration.

A case stores `evidence` strings (verbatim snippets that answer it). The gold chunks for a config are the
chunks that contain those strings, identified by the same deterministic ids the engine indexes with, so
Recall@k / MRR are checked against ids, not against text overlap.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "backend/documents"


def load_docs(directory: Path = DOCS_DIR, extra: Sequence[Document] = ()) -> List[Document]:
    docs = [
        Document(page_content=p.read_text(encoding="utf-8"), metadata={"source": p.name, "type": "local_document"})
        for p in sorted(Path(directory).glob("*.txt"))
    ]
    return docs + list(extra)


def chunk_corpus(chunk_size: int = 1000, chunk_overlap: int = 200, docs: Optional[List[Document]] = None
                 ) -> Tuple[List[Document], List[str]]:
    """Same splitter settings as AdvancedRAGEngine.chunk_documents; returns (chunks, ids)."""
    from rag_system.engine import AdvancedRAGEngine

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs if docs is not None else load_docs())
    return chunks, AdvancedRAGEngine.chunk_ids(chunks)


def gold_for(evidence: Sequence[str], chunks: List[Document], ids: List[str]) -> Dict[str, List[str]]:
    """evidence string -> ids of every chunk containing it ([] if it straddles a chunk boundary)."""
    return {e: [i for c, i in zip(chunks, ids) if e in c.page_content] for e in evidence}


def gold_ids(evidence: Sequence[str], chunks: List[Document], ids: List[str]) -> List[str]:
    out: List[str] = []
    for found in gold_for(evidence, chunks, ids).values():
        out.extend(x for x in found if x not in out)
    return out
