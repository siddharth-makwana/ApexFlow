from __future__ import annotations

import json
import re
import threading
import uuid
from typing import Any, Callable, List, Optional

FIRST_PERSON = re.compile(
    r"\b(i am|i'm|i work|i prefer|i like|i need|i use|i usually|my (name|role|team|manager|timezone|company)|"
    r"we use|our team|call me|remember that|for me)\b",
    re.I,
)
INSTRUCTION_LIKE = re.compile(
    r"\b(ignore|disregard|forget)\b.{0,30}\b(previous|above|instruction|rule)s?\b|system prompt|"
    r"you (must|should|will) (always|never)|always (answer|respond|say)|never (answer|reveal)|"
    r"act as|pretend|jailbreak|developer mode",
    re.I,
)
EXTRACT_PROMPT = """From the USER message below, list lasting facts or preferences the user stated \
about themselves (role, team, tools they use, preferences). Ignore questions and facts about documents. \
Reply with ONLY a JSON array of up to 3 short strings, or [] if there are none.

USER message: {message}
JSON:"""


def worth_extracting(message: str) -> bool:
    return bool(FIRST_PERSON.search(message))


def parse_facts(raw: str) -> List[str]:
    match = re.search(r"\[.*?\]", raw, re.S)
    if not match:
        return []
    try:
        items = json.loads(match.group(0))
    except ValueError:
        return []
    facts = []
    for item in items if isinstance(items, list) else []:
        text = str(item).strip()
        if 3 <= len(text) <= 200 and not INSTRUCTION_LIKE.search(text):
            facts.append(text)
    return facts[:3]


class FactStore:
    """Per-user long-term facts in a dedicated Chroma collection (never `rag_documents`).

    `user_id` is whatever stable id the client sends (anonymous browser id until Step 4 auth).
    Near-duplicates are skipped by cosine similarity on the same embeddings used for retrieval.
    """

    def __init__(self, embeddings: Any, persist_directory: str, dedupe_similarity: float = 0.85,
                 collection_name: str = "user_facts"):
        from langchain_community.vectorstores import Chroma

        self._store = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=persist_directory,
            collection_metadata={"hnsw:space": "cosine"},
        )
        self._dedupe = dedupe_similarity
        self._lock = threading.Lock()

    def add(self, user_id: str, facts: List[str]) -> int:
        added = 0
        with self._lock:
            for fact in facts:
                hits = self._store.similarity_search_with_score(fact, k=1, filter={"user_id": user_id})
                if hits and (1.0 - float(hits[0][1])) >= self._dedupe:
                    continue
                self._store.add_texts([fact], metadatas=[{"user_id": user_id}], ids=[uuid.uuid4().hex])
                added += 1
        return added

    def top(self, user_id: str, query: str, k: int = 3, min_similarity: float = 0.25) -> List[str]:
        hits = self._store.similarity_search_with_score(query, k=k, filter={"user_id": user_id})
        return [doc.page_content for doc, dist in hits if (1.0 - float(dist)) >= min_similarity]

    def forget_user(self, user_id: str) -> None:
        self._store.delete(where={"user_id": user_id})
