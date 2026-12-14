from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, TYPE_CHECKING

if TYPE_CHECKING:
    from langchain.schema import Document
else:
    try:
        from langchain.schema import Document
    except Exception:  # pragma: no cover - fallback for lightweight test environments
        Document = Any  # type: ignore[misc,assignment]


class RetrievalStrategy(str, Enum):
    """Supported retrieval strategies."""

    SEMANTIC = "semantic"
    HYBRID = "hybrid"
    MULTI_QUERY = "multi_query"
    DECOMPOSED = "decomposed"
    # Step 6: selectable per chat. "hybrid" stays the default and is the current pipeline (hybrid + rerank as configured).
    BASE = "base"
    BM25 = "bm25"
    HYBRID_BM25 = "hybrid_bm25"
    RERANKER = "reranker"
    HYDE = "hyde"
    SUMMARIZATION = "summarization"

    @classmethod
    def from_value(
        cls,
        value: str | None,
        default: "RetrievalStrategy | str" = HYBRID,
    ) -> "RetrievalStrategy":
        if not value:
            return cls(default)
        try:
            return cls(value.strip().lower())
        except ValueError:
            return cls(default)


@dataclass
class RetrievalResult:
    """Result payload for a retrieval operation."""

    documents: List[Document]
    scores: List[float]
    query: str
    strategy: RetrievalStrategy
    metadata: Dict[str, Any] = field(default_factory=dict)


STRATEGY_DESCRIPTIONS = {
    RetrievalStrategy.SEMANTIC: "Pure vector similarity search using embeddings",
    RetrievalStrategy.HYBRID: "Default: semantic + BM25 fusion, then cross-encoder rerank (our current pipeline)",
    RetrievalStrategy.MULTI_QUERY: "Generates query variations for comprehensive retrieval",
    RetrievalStrategy.DECOMPOSED: "Breaks complex queries into simpler sub-queries",
    RetrievalStrategy.BASE: "Base RAG: plain vector similarity, no keyword search, no rerank",
    RetrievalStrategy.BM25: "BM25 keyword search only, no embeddings, no rerank",
    RetrievalStrategy.HYBRID_BM25: "Semantic + BM25 fusion without the rerank step",
    RetrievalStrategy.RERANKER: "Vector search over a wider pool, then cross-encoder rerank",
    RetrievalStrategy.HYDE: "HyDE: the model drafts a hypothetical answer and we search with it",
    RetrievalStrategy.SUMMARIZATION: "Searches short extractive summaries of each chunk, answers from the original chunks",
}

STRATEGY_LABELS = {
    RetrievalStrategy.HYBRID: "Default (hybrid + rerank)",
    RetrievalStrategy.SEMANTIC: "Semantic (+ rerank)",
    RetrievalStrategy.MULTI_QUERY: "Multi-query",
    RetrievalStrategy.DECOMPOSED: "Decomposed",
    RetrievalStrategy.BASE: "Base RAG",
    RetrievalStrategy.BM25: "BM25",
    RetrievalStrategy.HYBRID_BM25: "Hybrid BM25",
    RetrievalStrategy.RERANKER: "Reranker",
    RetrievalStrategy.HYDE: "HyDE",
    RetrievalStrategy.SUMMARIZATION: "Summarization",
}

# Strategies that decide their own reranking; every other strategy follows the ENABLE_RERANKING setting as before.
STRATEGY_RERANK = {
    RetrievalStrategy.BASE: False,
    RetrievalStrategy.BM25: False,
    RetrievalStrategy.HYBRID_BM25: False,
    RetrievalStrategy.HYDE: False,
    RetrievalStrategy.SUMMARIZATION: False,
    RetrievalStrategy.RERANKER: True,
}
