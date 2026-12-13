"""Answer cache: exact match first, then a semantic match for near-duplicate questions.

Correctness rules (all tested):
  * the key contains a fingerprint of the corpus the asker may see (public chunks + their own private ones), so a
    re-index changes the key (invalidation by version bump) and a private-document answer can never be served to
    someone who cannot open that document;
  * only context-free requests are cached (no conversation history, no remembered facts, no live-tool data);
  * a semantic hit needs cosine similarity >= threshold AND agreement on numbers and proper names, because
    "SLA for Tier 2" and "SLA for Tier 3" embed almost identically but have different answers."""
from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from rag_system import metrics
from rag_system.cache.kv import MemoryKV


def normalize_query(q: str) -> str:
    return re.sub(r"\s+", " ", q.lower().strip()).strip(" ?!.,;:")


_NUM = re.compile(r"\d+(?:[.,]\d+)?")
_NAME = re.compile(r"\b[A-Z][A-Za-z0-9_-]*\b")


def anchors(q: str) -> Tuple[Tuple[str, ...], frozenset]:
    """Numbers, and capitalised words that are not the first word: the parts of a question that change its
    answer while barely moving its embedding."""
    nums = tuple(sorted(_NUM.findall(q)))
    words = q.split()
    names = frozenset(m.lower() for m in _NAME.findall(" ".join(words[1:])))
    return nums, names


def same_anchors(a: str, b: str) -> bool:
    """Numbers must match exactly ("Tier 2" vs "Tier 3"). Names must not conflict: one question's names may be a
    subset of the other's (a paraphrase drops "SLA"), but "Berlin" vs "Paris" is a conflict. Lower-case typing
    carries no name information, so it cannot trigger a conflict."""
    (na, ca), (nb, cb) = anchors(a), anchors(b)
    return na == nb and (ca <= cb or cb <= ca)


@dataclass
class Lookup:
    value: Optional[Dict[str, Any]] = None
    kind: str = "miss"  # exact | semantic | miss
    similarity: float = 0.0
    matched_query: str = ""


class AnswerCache:
    def __init__(self, kv=None, embed: Optional[Callable[[str], List[float]]] = None, ttl_seconds: int = 900,
                 semantic_threshold: float = 0.93, semantic_enabled: bool = True, use_anchor_guard: bool = True,
                 bucket_size: int = 300):
        self.kv = kv if kv is not None else MemoryKV()
        self._embed, self.ttl = embed, ttl_seconds
        self.threshold, self.semantic_enabled, self.use_anchor_guard = semantic_threshold, semantic_enabled, use_anchor_guard
        self._bucket_size = bucket_size
        # bucket -> list of (unit vector, exact key, original query). Per process; answers live in the shared KV.
        self._index: "OrderedDict[str, List[Tuple[np.ndarray, str, str]]]" = OrderedDict()
        self._lock = threading.Lock()
        self.stats = {"exact_hit": 0, "semantic_hit": 0, "miss": 0}

    # -- keys ----------------------------------------------------------------
    @staticmethod
    def bucket(model: str, strategy: str, private: bool, fingerprint: str, prompt_version: str) -> str:
        return f"{model}|{strategy}|{int(private)}|{fingerprint}|{prompt_version}"

    @staticmethod
    def exact_key(bucket: str, query: str) -> str:
        return "ans:" + hashlib.sha256(f"{bucket}\x00{normalize_query(query)}".encode()).hexdigest()

    # -- lookup ----------------------------------------------------------------
    def get(self, bucket: str, query: str) -> Lookup:
        key = self.exact_key(bucket, query)
        raw = self.kv.get(key)
        if raw is not None:
            self.stats["exact_hit"] += 1
            metrics.CACHE_EVENTS.labels(cache="exact", result="hit").inc()
            return Lookup(json.loads(raw), "exact", 1.0, query)
        metrics.CACHE_EVENTS.labels(cache="exact", result="miss").inc()
        if self.semantic_enabled and self._embed is not None:
            hit = self._semantic(bucket, query)
            if hit.value is not None:
                self.stats["semantic_hit"] += 1
                metrics.CACHE_EVENTS.labels(cache="semantic", result="hit").inc()
                return hit
            metrics.CACHE_EVENTS.labels(cache="semantic", result="miss").inc()
        self.stats["miss"] += 1
        return Lookup()

    def _unit(self, query: str) -> np.ndarray:
        v = np.asarray(self._embed(normalize_query(query)), dtype=np.float32)
        n = float(np.linalg.norm(v))
        return v / n if n else v

    def best_match(self, bucket: str, query: str) -> Tuple[float, str, str]:
        """(similarity, exact key, original query) of the closest cached question in this bucket."""
        with self._lock:
            entries = list(self._index.get(bucket, ()))
        if not entries:
            return 0.0, "", ""
        q = self._unit(query)
        sims = np.stack([e[0] for e in entries]) @ q
        i = int(np.argmax(sims))
        return float(sims[i]), entries[i][1], entries[i][2]

    def _semantic(self, bucket: str, query: str) -> Lookup:
        sim, key, original = self.best_match(bucket, query)
        if sim < self.threshold:
            return Lookup(similarity=sim)
        if self.use_anchor_guard and not same_anchors(original, query):
            return Lookup(similarity=sim)
        raw = self.kv.get(key)
        if raw is None:  # answer expired or evicted
            return Lookup(similarity=sim)
        return Lookup(json.loads(raw), "semantic", sim, original)

    # -- store -----------------------------------------------------------------
    def put(self, bucket: str, query: str, value: Dict[str, Any]) -> None:
        key = self.exact_key(bucket, query)
        self.kv.set(key, json.dumps(value, default=str), self.ttl)
        if self.semantic_enabled and self._embed is not None:
            vec = self._unit(query)
            with self._lock:
                entries = self._index.setdefault(bucket, [])
                if not any(e[1] == key for e in entries):
                    entries.append((vec, key, query))
                    if len(entries) > self._bucket_size:
                        entries.pop(0)
                self._index.move_to_end(bucket)
                while len(self._index) > 200:  # stale corpora/models age out
                    self._index.popitem(last=False)

    def size(self) -> int:
        return sum(len(v) for v in self._index.values())
