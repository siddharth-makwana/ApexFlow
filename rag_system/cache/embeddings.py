"""Embedding cache: identical text is never embedded twice (queries, semantic-cache lookups, re-indexing at boot)."""
from __future__ import annotations

import base64
import hashlib
import threading
from typing import List

import numpy as np
from langchain_core.embeddings import Embeddings

from rag_system import metrics
from rag_system.cache.kv import MemoryKV


class CachedEmbeddings(Embeddings):
    def __init__(self, inner, kv=None, model_name: str = "", ttl_seconds: int = 7 * 86400):
        self.inner = inner
        self.kv = kv if kv is not None else MemoryKV(max_items=20000)
        self._model, self._ttl = model_name, ttl_seconds
        self.hits = self.misses = 0
        self._lock = threading.Lock()

    def _key(self, text: str) -> str:
        return "emb:" + hashlib.sha1(f"{self._model}\x00{text}".encode()).hexdigest()

    @staticmethod
    def _pack(vec: List[float]) -> str:
        return base64.b64encode(np.asarray(vec, dtype=np.float32).tobytes()).decode()

    @staticmethod
    def _unpack(raw: str) -> List[float]:
        return np.frombuffer(base64.b64decode(raw), dtype=np.float32).astype(float).tolist()

    def _count(self, hit: bool, n: int = 1) -> None:
        with self._lock:
            if hit:
                self.hits += n
            else:
                self.misses += n
        metrics.CACHE_EVENTS.labels(cache="embedding", result="hit" if hit else "miss").inc(n)

    def embed_query(self, text: str) -> List[float]:
        raw = self.kv.get(self._key(text))
        if raw is not None:
            self._count(True)
            return self._unpack(raw)
        self._count(False)
        vec = self.inner.embed_query(text)
        self.kv.set(self._key(text), self._pack(vec), self._ttl)
        return vec

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        out: List[List[float] | None] = [None] * len(texts)
        missing: dict[str, list[int]] = {}
        for i, t in enumerate(texts):
            raw = self.kv.get(self._key(t))
            if raw is not None:
                out[i] = self._unpack(raw)
            else:
                missing.setdefault(t, []).append(i)
        self._count(True, len(texts) - sum(len(v) for v in missing.values()))
        if missing:
            self._count(False, sum(len(v) for v in missing.values()))
            uniq = list(missing)
            vecs = self.inner.embed_documents(uniq)
            for t, vec in zip(uniq, vecs):
                self.kv.set(self._key(t), self._pack(vec), self._ttl)
                for i in missing[t]:
                    out[i] = vec
        return out  # type: ignore[return-value]

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {"hits": self.hits, "misses": self.misses, "hit_rate": round(self.hits / total, 3) if total else 0.0}
