from __future__ import annotations

import hashlib
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from loguru import logger
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

from rag_system import metrics
from rag_system.cache import AnswerCache, MemoryKV, RedisKV
from rag_system.guardrails import StreamGuard, collect_literals, guard_answer, redact
from rag_system.limits import QuotaExceeded
from rag_system.clients import MongoToolClient
from rag_system.config import AppSettings
from rag_system.engine import ERROR_ANSWER_TEXT, AdvancedRAGEngine, RAGConfig
from rag_system import profiling, tracing
from rag_system.llm import ModelRouter, NoModelAvailable
from rag_system.llm.langchain_adapter import (
    RequestContext,
    reset_request_context,
    set_request_context,
)
from rag_system.models import RetrievalStrategy, STRATEGY_DESCRIPTIONS, STRATEGY_LABELS
from rag_system.storage import InMemorySessionStore, MongoSessionStore, ResponseCache


class ChatService:
    """Application service for RAG chat operations."""

    limits = None  # LimitService, set by the API factory; None = no budget (library use, tests)
    _answers = None
    _kv = None
    _tracer_obj = None

    def __init__(self, settings: AppSettings, db=None):
        self._settings = settings
        self._db = db  # MongoDB database, or None (then sessions and summaries live in process memory only)
        self._session_store = (
            MongoSessionStore(db, max_messages=settings.max_session_messages) if db is not None
            else InMemorySessionStore(max_messages=settings.max_session_messages)
        )
        self._response_cache = ResponseCache(max_size=settings.response_cache_size)  # legacy, unused
        self._redis = None
        if settings.redis_url:
            import redis

            self._redis = redis.Redis.from_url(settings.redis_url, decode_responses=True,
                                               socket_timeout=settings.redis_timeout_seconds,
                                               socket_connect_timeout=settings.redis_timeout_seconds)
        self._kv = RedisKV(self._redis) if self._redis is not None else MemoryKV()
        self._answers: AnswerCache | None = None
        self._backend_client = MongoToolClient(db) if db is not None else None
        self._router = ModelRouter()

        self._engine_lock = threading.Lock()
        self._engine: Optional[AdvancedRAGEngine] = None

    @property
    def session_store(self) -> InMemorySessionStore:
        return self._session_store

    def _cache_key(
        self,
        session_id: str | None,
        query: str,
        strategy: RetrievalStrategy,
        model_id: str = "",
    ) -> tuple[str, str, str, str]:
        normalized_query = " ".join(query.lower().split())
        query_hash = hashlib.sha256(normalized_query.encode("utf-8")).hexdigest()
        return (session_id or "anonymous", strategy.value, model_id, query_hash)

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    def attach_redis(self, client) -> None:
        """Use a shared Redis for answer and embedding caches (the API factory passes its client in)."""
        self._redis = client
        self._kv = RedisKV(client)
        self._answers = None

    def _answer_cache(self, engine) -> AnswerCache | None:
        if not self._settings.answer_cache_enabled:
            return None
        if self._answers is None:
            embeddings = getattr(engine, "embeddings", None)
            self._answers = AnswerCache(
                kv=self._kv if self._kv is not None else MemoryKV(),
                embed=embeddings.embed_query if embeddings is not None else None,
                ttl_seconds=self._settings.answer_cache_ttl_seconds,
                semantic_threshold=self._settings.semantic_cache_threshold,
                semantic_enabled=self._settings.semantic_cache_enabled and embeddings is not None,
            )
        return self._answers

    def _cache_bucket(self, engine, session_id, user_id, query, strategy, model_id, private, voice=False) -> str | None:
        """Cache bucket for this request, or None when it must not be cached. Only context-free requests
        qualify: no conversation history, no remembered facts for this user. The bucket embeds a fingerprint of
        exactly the documents this user may see, so a re-index invalidates it and a private-document answer
        cannot reach anyone else."""
        cache = self._answer_cache(engine)
        if cache is None:
            return None
        memory = getattr(engine, "memory", None)
        if session_id and memory is not None:
            if memory.has_history(session_id):
                return None
            if user_id and hasattr(memory, "context") and memory.context(session_id, user_id, query).facts:
                return None
        scope = user_id if self._settings.auth_required else None
        fingerprint = engine.corpus_fingerprint(scope) if hasattr(engine, "corpus_fingerprint") else "nofp"
        version = self._settings.answer_prompt_version + ("+voice" if voice else "")  # spoken text is worded differently
        return cache.bucket(model_id, strategy.value, private, fingerprint, version)

    @staticmethod
    def _cacheable_result(result: Dict[str, Any]) -> bool:
        """Answers built on live tool data go stale in seconds; declined/empty answers are fine to cache."""
        # A model outage must never be remembered: the error text is not an answer.
        return (bool(result.get("response")) and result.get("response") != ERROR_ANSWER_TEXT
                and not result.get("api_chain_trace"))

    def get_engine(self) -> AdvancedRAGEngine:
        if self._engine is None:
            with self._engine_lock:
                if self._engine is None:
                    logger.info("Initializing RAG engine instance")
                    config = RAGConfig.from_settings(self._settings)
                    self._engine = AdvancedRAGEngine(
                        config=config,
                        backend_client=self._backend_client,
                        db=self._db,
                        router=self._router,
                        embedding_kv=self._kv,
                    )
                    self._engine.initialize_from_api()
        return self._engine

    def is_ready(self) -> bool:
        try:
            return bool(self.get_engine().is_ready)  # a property on the engine (not a method)
        except Exception:
            return False

    def health(self) -> Dict[str, Any]:
        return {
            "status": "healthy",
            "timestamp": self._now_iso(),
            "app_name": self._settings.app_name,
            "environment": self._settings.environment,
            "rag_engine_initialized": self._engine is not None,
            "rag_engine_ready": self.is_ready(),
            "backend_api_available": bool(self._backend_client and self._backend_client.is_available()),
            "active_sessions": self._session_store.count(),
            "response_cache_size": self._answers.size() if self._answers is not None else 0,
        }

    def create_session(self, owner: str | None = None) -> Dict[str, Any]:
        return self._session_store.create_session(owner)

    def get_session(self, session_id: str, owner: str | None = None) -> Optional[Dict[str, Any]]:
        return self._session_store.get_session(session_id, owner)

    def claim_session(self, session_id: str, owner: str | None) -> None:
        self._session_store.claim(session_id, owner)

    def delete_session(self, session_id: str, owner: str | None = None) -> bool:
        if not self._session_store.owns(session_id, owner):
            return False
        if self._engine is not None:
            self._engine.forget_session(session_id)
        elif self._db is not None:  # engine not built yet (fresh restart): still drop the persisted summary
            self._db["chat_memory"].delete_one({"_id": session_id})
        return self._session_store.delete_session(session_id, owner)

    def list_sessions(self, owner: str | None = None) -> Dict[str, Any]:
        sessions = self._session_store.list_sessions(owner)
        return {
            "sessions": sessions,
            "total": len(sessions),
        }

    def process_chat(
        self,
        query: str,
        strategy: str = "hybrid",
        session_id: str | None = None,
        use_cache: bool = True,
        model: str | None = None,
        private: bool = False,
        user_id: str | None = None,
    ) -> Dict[str, Any]:
        clean_query = (query or "").strip()
        if not clean_query:
            raise ValueError("Query is required")

        if len(clean_query) > self._settings.max_query_chars:
            metrics.GUARDRAIL_BLOCKS.labels(kind="input_too_long").inc()
            raise ValueError(
                f"Query exceeds max length ({self._settings.max_query_chars} characters)"
            )
        if self._CONTROL.search(clean_query):
            metrics.GUARDRAIL_BLOCKS.labels(kind="input_control_chars").inc()
            raise ValueError("Query contains invalid characters")

        retrieval_strategy = RetrievalStrategy.from_value(strategy)
        model_id = self._pick_model(model, private)
        spec = self._router.registry.get(model_id)
        if spec is None:
            raise ValueError(f"Unknown model '{model_id}'")
        if private and not spec.local:
            raise ValueError(f"'{model_id}' is a cloud model; Private mode is on")
        if session_id:
            self._session_store.claim(session_id, user_id)  # PermissionError if it is someone else's
        cache_key = self._cache_key(
            session_id, clean_query, retrieval_strategy, f"{model_id}|{private}"
        )

        start = time.perf_counter()
        engine = self.get_engine()
        bucket = None
        if use_cache:
            bucket = self._cache_bucket(engine, session_id, user_id, clean_query, retrieval_strategy, model_id, private)
        if bucket:
            hit = self._answer_cache(engine).get(bucket, clean_query)
            if hit.value is not None:
                return self._serve_cached_rest(hit, clean_query, retrieval_strategy, session_id, user_id, model_id,
                                               private, start)

        self._spend_quota(model_id, user_id)
        start = time.perf_counter()
        ctx = RequestContext(model_id=model_id, private=private)
        timings = profiling.start()
        token = set_request_context(ctx)
        try:
            result = engine.query(
                clean_query, strategy=retrieval_strategy, session_id=session_id, user_id=user_id,
                **self._scope_kwargs(user_id),
            )
        except NoModelAvailable as exc:
            raise ValueError(f"No model available: {exc}") from exc
        finally:
            reset_request_context(token)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

        result["metadata"] = {
            **result.get("metadata", {}),
            "cache_hit": False,
            "latency_ms": elapsed_ms,
            "timestamp": self._now_iso(),
            "api_chain_calls": len(result.get("api_chain_trace", [])),
            "timings": timings.as_dict(),
            "model": {
                "requested": model_id,
                "used": sorted(set(ctx.models_used)),
                "fallbacks_used": sorted(set(ctx.fallbacks_used)),
                "private": private,
                "input_tokens": ctx.input_tokens,
                "output_tokens": ctx.output_tokens,
                "cost": round(ctx.cost, 6),
            },
        }

        result["response"], guard_events = self._guard(result["response"])
        result["metadata"]["guardrails"] = guard_events
        self._count_llm_call(model_id, ctx)
        self._observe(timings=timings, model_id=model_id, kind="miss", latency_ms=elapsed_ms, ttft_ms=None, ctx=ctx,
                      user_id=user_id, query=clean_query, strategy=retrieval_strategy.value,
                      answer=result["response"], sources=result.get("sources"), path="rest", session_id=session_id,
                      guardrails=guard_events)
        if bucket and self._cacheable_result(result):
            self._answer_cache(engine).put(bucket, clean_query, {k: v for k, v in result.items() if k != "metadata"})

        if session_id:
            self._session_store.append_message(
                session_id=session_id,
                query=clean_query,
                response=result["response"],
                strategy=retrieval_strategy.value,
            )

        return {
            "session_id": session_id,
            "result": result,
        }

    def _count_llm_call(self, model_id: str, ctx) -> None:
        """One count per model call, labelled with the model that ANSWERED (a fallback is not the requested model).
        Tokens and cost go to the last model used, which produced the final answer."""
        used = list(getattr(ctx, "models_used", None) or [model_id])
        for name in used:
            spec = self._router.registry.get(name)
            metrics.LLM_CALLS.labels(model=name, tier="local" if (spec and spec.local) else "cloud").inc()
        last = used[-1]
        metrics.LLM_TOKENS.labels(model=last, direction="input").inc(ctx.input_tokens or 0)
        metrics.LLM_TOKENS.labels(model=last, direction="output").inc(ctx.output_tokens or 0)
        metrics.LLM_COST.labels(model=last).inc(ctx.cost or 0)

    def _cached_metadata(self, hit, start, model_id, private) -> Dict[str, Any]:
        return {
            "cache_hit": True, "cache_kind": hit.kind, "cache_similarity": round(hit.similarity, 4),
            "cache_matched_query": hit.matched_query if hit.kind == "semantic" else None,
            "latency_ms": round((time.perf_counter() - start) * 1000, 2), "timestamp": self._now_iso(),
            "api_chain_calls": 0, "timings": {},
            "model": {"requested": model_id, "used": [], "fallbacks_used": [], "private": private, "cached": True,
                      "input_tokens": 0, "output_tokens": 0, "cost": 0.0},
        }

    def _serve_cached_rest(self, hit, query, strategy, session_id, user_id, model_id, private, start):
        result = dict(hit.value)
        result["metadata"] = self._cached_metadata(hit, start, model_id, private)
        self._observe(timings=None, model_id=model_id, kind=hit.kind, latency_ms=result["metadata"]["latency_ms"],
                      ttft_ms=None, ctx=None, user_id=user_id, query=query, strategy=strategy.value,
                      answer=result["response"], sources=result.get("sources"), path="rest", session_id=session_id,
                      similarity=round(hit.similarity, 4))
        engine = self.get_engine()
        engine.commit_turn(session_id, user_id, query, result["response"])  # the turn still counts as conversation
        if session_id:
            self._session_store.append_message(session_id=session_id, query=query, response=result["response"],
                                               strategy=strategy.value)
        return {"session_id": session_id, "result": result}

    def _replay(self, hit, query, strategy, session_id, user_id, model_id, private, start):
        """A cached answer replayed through the same typed SSE events a live answer uses, in paced chunks."""
        value, engine = hit.value, self.get_engine()
        text = value["response"]
        yield "sources", {"sources": value.get("sources", []), "search_query": value.get("search_query", query),
                          "rewritten": False}
        step, delay = max(1, self._settings.cache_replay_chunk_chars), self._settings.cache_replay_delay_ms / 1000
        ttft_ms = None
        for i in range(0, len(text), step):
            if ttft_ms is None:
                ttft_ms = round((time.perf_counter() - start) * 1000, 2)
            yield "token", {"text": text[i:i + step]}
            if delay and i + step < len(text):
                time.sleep(delay)
        if ttft_ms is None:
            ttft_ms = round((time.perf_counter() - start) * 1000, 2)
        engine.commit_turn(session_id, user_id, query, text)
        if session_id:
            self._session_store.append_message(session_id=session_id, query=query, response=text,
                                               strategy=strategy.value)
        meta = self._cached_metadata(hit, start, model_id, private)
        self._observe(timings=None, model_id=model_id, kind=hit.kind, latency_ms=meta["latency_ms"], ttft_ms=ttft_ms,
                      ctx=None, user_id=user_id, query=query, strategy=strategy.value, answer=text,
                      sources=value.get("sources"), path="stream", session_id=session_id,
                      similarity=round(hit.similarity, 4))
        meta.update({"ttft_ms": ttft_ms, "search_query": value.get("search_query", query), "rewritten": False,
                     "memory": value.get("memory", {}), "num_documents": value.get("num_documents", 0)})
        yield "done", {"final_text": text, "metadata": meta}

    # ------------------------------------------------------------------ streaming
    def _validated(self, query, strategy, model, private):
        clean_query = (query or "").strip()
        if not clean_query:
            raise ValueError("Query is required")
        if len(clean_query) > self._settings.max_query_chars:
            metrics.GUARDRAIL_BLOCKS.labels(kind="input_too_long").inc()
            raise ValueError(f"Query exceeds max length ({self._settings.max_query_chars} characters)")
        if self._CONTROL.search(clean_query):
            metrics.GUARDRAIL_BLOCKS.labels(kind="input_control_chars").inc()
            raise ValueError("Query contains invalid characters")
        retrieval_strategy = RetrievalStrategy.from_value(strategy)
        model_id = self._pick_model(model, private)
        spec = self._router.registry.get(model_id)
        if spec is None:
            raise ValueError(f"Unknown model '{model_id}'")
        if private and not spec.local:
            raise ValueError(f"'{model_id}' is a cloud model; Private mode is on")
        return clean_query, retrieval_strategy, model_id

    def stream_chat(
        self,
        query: str,
        strategy: str = "hybrid",
        session_id: str | None = None,
        model: str | None = None,
        private: bool = False,
        user_id: str | None = None,
        voice: bool = False,
    ):
        """Validate eagerly (so bad input is a plain 400), then return a generator of
        (event, data) pairs: tool_call*, sources, token*, done | error.

        The request context is set INSIDE the generator body. A lazily iterated generator runs
        after the view returns, so a context set around the call would already be reset and the
        tool-planning call would silently fall back to the default model, ignoring Private mode."""
        clean_query, retrieval_strategy, model_id = self._validated(query, strategy, model, private)
        if session_id:
            self._session_store.claim(session_id, user_id)
        start = time.perf_counter()
        engine = self.get_engine()
        bucket = self._cache_bucket(engine, session_id, user_id, clean_query, retrieval_strategy, model_id, private, voice)
        if bucket:
            hit = self._answer_cache(engine).get(bucket, clean_query)
            if hit.value is not None:  # a cache hit costs no model call and no free quota
                return self._replay(hit, clean_query, retrieval_strategy, session_id, user_id, model_id, private, start)
        self._spend_quota(model_id, user_id)  # eager: a refused call is a plain 429 before any stream starts
        return self._stream(clean_query, retrieval_strategy, session_id, model_id, private, user_id, bucket, voice)

    def _stream(self, query, strategy, session_id, model_id, private, user_id, bucket=None, voice=False):
        start = time.perf_counter()
        ctx = RequestContext(model_id=model_id, private=private)
        timings = profiling.start()
        token = set_request_context(ctx)
        gen = None
        try:
            engine = self.get_engine()
            extra = {"voice": True} if voice else {}
            prep = engine.prepare(query, strategy, True, session_id, user_id, **extra, **self._scope_kwargs(user_id))
            for item in prep.api_trace:
                yield "tool_call", {"tool": item.get("tool"), "params": item.get("params"),
                                    "status": item.get("status")}
            described = engine.describe(prep, strategy)
            sources_event = {"sources": described["sources"], "search_query": prep.search_query,
                             "rewritten": prep.rewritten}
            if voice:  # internal: the voice session checks each sentence against the same evidence before speaking it
                sources_event["_evidence"], sources_event["_n_docs"] = prep.prompt, prep.n_docs
            yield "sources", sources_event

            ttft_ms = None
            if prep.prompt is None:
                text = prep.early_answer or ""
                ttft_ms = round((time.perf_counter() - start) * 1000, 2)
                yield "token", {"text": text}
            else:
                parts = []
                sg = StreamGuard(self._literals(), self._settings.max_answer_chars)
                gen = self._router.stream_with_spec(
                    [{"role": "user", "content": prep.prompt}], model_id, private=private,
                    temperature=self._settings.llm_temperature,
                )
                with profiling.stage("llm_call") as h_llm:
                    for spec, chunk in gen:
                        if ctx.models_used[-1:] != [spec.id]:
                            ctx.models_used.append(spec.id)
                            if spec.id != model_id:
                                ctx.fallbacks_used.append(model_id)
                        if chunk.usage:
                            ctx.input_tokens += chunk.usage.input_tokens
                            ctx.output_tokens += chunk.usage.output_tokens
                            ctx.cost += (chunk.usage.input_tokens * spec.cost_per_1k_input
                                         + chunk.usage.output_tokens * spec.cost_per_1k_output) / 1000
                        if chunk.text:
                            parts.append(chunk.text)
                            safe = sg.feed(chunk.text)  # secrets are caught before they reach the client
                            if safe:
                                if ttft_ms is None:
                                    ttft_ms = round((time.perf_counter() - start) * 1000, 2)
                                yield "token", {"text": safe}
                            if sg.truncated:
                                break  # answer length cap: stop the model (the finally closes its stream)
                h_llm.set(model=(ctx.models_used[-1] if ctx.models_used else model_id), requested=model_id,
                          fallbacks=sorted(set(ctx.fallbacks_used)), input_tokens=ctx.input_tokens,
                          output_tokens=ctx.output_tokens, cost=round(ctx.cost, 6), ttft_ms=ttft_ms)
                tail = sg.flush()
                if tail:
                    if ttft_ms is None:
                        ttft_ms = round((time.perf_counter() - start) * 1000, 2)
                    yield "token", {"text": tail}
                if sg.redactions:
                    metrics.GUARDRAIL_BLOCKS.labels(kind="secret_redacted").inc(sg.redactions)
                text = "".join(parts)

            # Only a completed answer is remembered/saved: a cancelled stream never gets here.
            final_text = engine.finalize_answer(text, prep.n_docs, prep.prompt)
            final_text, guard_events = self._guard(final_text)
            engine.commit_turn(session_id, user_id, query, final_text)
            self._count_llm_call(model_id, ctx)
            self._observe(timings=timings, model_id=model_id, kind="miss",
                          latency_ms=round((time.perf_counter() - start) * 1000, 2), ttft_ms=ttft_ms, ctx=ctx,
                          user_id=user_id, query=query, strategy=strategy.value, answer=final_text,
                          sources=described["sources"], path="stream", session_id=session_id, guardrails=guard_events)
            if bucket and not prep.api_trace and final_text:
                self._answer_cache(engine).put(bucket, query, {**described, "response": final_text})
            if session_id:
                self._session_store.append_message(
                    session_id=session_id, query=query, response=final_text, strategy=strategy.value
                )
            yield "done", {
                "final_text": final_text,  # canonical: the client replaces its buffer with this
                "metadata": {
                    "latency_ms": round((time.perf_counter() - start) * 1000, 2),
                    "ttft_ms": ttft_ms,
                    "timestamp": self._now_iso(),
                    "timings": timings.as_dict(),
                    "search_query": prep.search_query,
                    "rewritten": prep.rewritten,
                    "guardrails": guard_events,
                    "memory": described["memory"],
                    "num_documents": described["num_documents"],
                    "api_chain_calls": len(prep.api_trace),
                    "model": {
                        "requested": model_id,
                        "used": sorted(set(ctx.models_used)),
                        "fallbacks_used": sorted(set(ctx.fallbacks_used)),
                        "private": private,
                        "input_tokens": ctx.input_tokens,
                        "output_tokens": ctx.output_tokens,
                        "cost": round(ctx.cost, 6),
                    },
                },
            }
        except GeneratorExit:
            raise  # client pressed Stop / disconnected; finally closes the model stream
        except NoModelAvailable as exc:
            yield "error", {"message": f"No model available: {exc}"}
        except Exception as exc:  # noqa: BLE001
            logger.exception("stream_chat failed")
            yield "error", {"message": str(exc)}
        finally:
            if gen is not None:
                gen.close()  # closes the provider HTTP response so the model stops generating
            try:
                reset_request_context(token)
            except ValueError:  # resumed on another context; nothing leaks, the var is per-request
                pass

    def process_openai_completion(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        session_id: str | None = None,
        strategy: str = "hybrid",
        user_id: str | None = None,
    ) -> Dict[str, Any]:
        if not messages:
            raise ValueError("messages is required")

        last_user_message = ""
        for item in reversed(messages):
            if item.get("role") == "user":
                last_user_message = str(item.get("content", "")).strip()
                break

        if not last_user_message:
            raise ValueError("No user message found in messages")

        result = self.process_chat(
            query=last_user_message,
            strategy=strategy,
            session_id=session_id,
            user_id=user_id,
        )["result"]

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        # Approximate token count for compatibility payload.
        completion_tokens = max(1, len(result["response"]) // 4)
        prompt_tokens = max(1, len(last_user_message) // 4)

        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": model or self._settings.llm_model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": result["response"],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "metadata": {
                "session_id": session_id,
                "strategy": result.get("strategy"),
                "sources": result.get("sources", []),
                "api_data_keys": result.get("api_data_keys", []),
                "api_chain_trace": result.get("api_chain_trace", []),
            },
        }

    def is_cloud(self, model: str | None, private: bool) -> bool:
        spec = self._router.registry.get(self._pick_model(model, private))
        return bool(spec is not None and not spec.local)

    def _spend_quota(self, model_id: str, user_id: str | None) -> None:
        """Count one cloud call against the free-tier budget, just before the model is used."""
        spec = self._router.registry.get(model_id)
        if self.limits is None or spec is None or spec.local:
            return
        verdict = self.limits.spend_cloud(user_id)
        if not verdict.allowed:
            raise QuotaExceeded(verdict)

    _CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

    def _literals(self):
        lits = getattr(self, "_lits", None)
        if lits is None:
            lits = self._lits = collect_literals(self._settings)
        return lits

    @property
    def tracer(self) -> "tracing.Tracer":
        if self._tracer_obj is None:
            self._tracer_obj = tracing.from_settings(
                self._settings, sanitize=lambda t: redact(t, self._literals())[0])
        return self._tracer_obj

    def _guard(self, text: str) -> tuple[str, list[str]]:
        return guard_answer(text, self._literals(), self._settings.max_answer_chars)

    def _observe(self, *, timings, model_id, kind, latency_ms, ttft_ms, ctx, user_id, query, strategy,
                 answer=None, sources=None, path="rest", session_id=None, guardrails=None, similarity=None):
        """Prometheus histograms, one structured log line, and one Opik trace per answered question."""
        stages = timings.as_dict() if timings is not None else {}
        for name, v in stages.items():
            metrics.STAGE_SECONDS.labels(stage=name).observe(v["ms"] / 1000)
        if ttft_ms is not None:
            metrics.FIRST_TOKEN_SECONDS.observe(ttft_ms / 1000)
        logger.bind(event="chat", model=model_id, cache=kind, latency_ms=latency_ms, ttft_ms=ttft_ms,
                    stages_ms={k: v["ms"] for k, v in stages.items()},
                    input_tokens=getattr(ctx, "input_tokens", 0), output_tokens=getattr(ctx, "output_tokens", 0),
                    cost=round(getattr(ctx, "cost", 0.0) or 0.0, 6), strategy=strategy,
                    query_chars=len(query)).info("chat answered")
        try:
            self._trace(timings=timings, model_id=model_id, kind=kind, latency_ms=latency_ms, ttft_ms=ttft_ms, ctx=ctx,
                        user_id=user_id, query=query, strategy=strategy, answer=answer, sources=sources, path=path,
                        session_id=session_id, guardrails=guardrails, similarity=similarity)
        except Exception as exc:  # noqa: BLE001 - tracing must never break an answer
            logger.debug("trace not built: {}", exc)

    def _trace(self, *, timings, model_id, kind, latency_ms, ttft_ms, ctx, user_id, query, strategy, answer, sources, path,
               session_id, guardrails, similarity):
        tracer = self.tracer
        ext = tracing.external.get()
        if not tracer.enabled and ext is None:
            return
        now = time.time()
        start = now - (latency_ms or 0) / 1000
        events = list(timings.events) if timings is not None else []
        if events:
            start = min(start, min(e.start for e in events))
        meta = {"model": model_id, "strategy": strategy, "cache": kind, "path": path, "latency_ms": latency_ms,
                "ttft_ms": ttft_ms, "user_id": user_id, "session_id": session_id, "guardrails": guardrails or [],
                "input_tokens": getattr(ctx, "input_tokens", 0), "output_tokens": getattr(ctx, "output_tokens", 0),
                "cost": round(getattr(ctx, "cost", 0.0) or 0.0, 6),
                "models_used": list(getattr(ctx, "models_used", []) or []),
                "fallbacks_used": list(getattr(ctx, "fallbacks_used", []) or [])}
        if similarity is not None:
            meta["cache_similarity"] = similarity
        out = {"answer": answer, "sources": [s.get("source") for s in (sources or [])][:5]}
        if ext is not None:  # a voice turn owns the trace; our stages nest under its "rag" span
            builder, parent = ext
            if kind != "miss":
                builder.span("cache_lookup", start, now, parent=parent, output={"result": "hit", "kind": kind,
                                                                                 "similarity": similarity})
            builder.add_stage_events(events, parent=parent)
            builder.metadata.update({"rag": meta})
            return
        b = tracer.builder("chat", input={"query": query}, metadata=meta, start=start,
                           tags=[path, f"cache:{kind}", model_id], thread_id=session_id)
        if kind != "miss":
            b.span("cache_lookup", start, now, output={"result": "hit", "kind": kind, "similarity": similarity})
        b.add_stage_events(events)
        b.finish(out, end=now)

    def _scope_kwargs(self, user_id: str | None) -> Dict[str, Any]:
        """Document access scope for retrieval. With auth on, the verified user id limits retrieval to public
        chunks plus that user's own; with auth off (local dev, eval scripts) nothing is filtered."""
        if self._settings.auth_required:
            if not user_id:
                raise PermissionError("authentication required")
            return {"scope": user_id}
        return {}

    def _pick_model(self, model: str | None, private: bool) -> str:
        """Public demo: local models are hidden and refused, the cloud model is the default.
        Self-hosted (public_demo off): the registry default applies, as before."""
        if not self._settings.public_demo:
            return model or self._router.registry.default_id or ""
        if private:
            raise ValueError("Private (local-only) mode is not available on the public demo; run it yourself to use it")
        model_id = model or self._settings.public_demo_model
        spec = self._router.registry.get(model_id)
        if spec is not None and spec.local:
            raise ValueError("Local models are not available on the public demo")
        return model_id

    def list_models(self, private: bool = False) -> Dict[str, Any]:
        models = self._router.available(private=private)
        default = self._router.registry.default_id
        if self._settings.public_demo:
            models = [m for m in models if not m.get("local")]
            default = self._settings.public_demo_model
        return {"models": models, "default": default, "private": private,
                "public_demo": self._settings.public_demo}

    def reload_models(self) -> Dict[str, Any]:
        self._router.registry.reload()
        return self.list_models()

    def get_strategies(self) -> Dict[str, Any]:
        items = []
        default = RetrievalStrategy.from_value(None)  # the current pipeline goes first in the dropdown
        for strategy in sorted(RetrievalStrategy, key=lambda x: x is not default):
            items.append(
                {
                    "id": strategy.value,
                    "name": STRATEGY_LABELS.get(strategy, strategy.value.replace("_", " ").title()),
                    "description": STRATEGY_DESCRIPTIONS[strategy],
                }
            )
        return {"strategies": items}

    def system_info(self) -> Dict[str, Any]:
        return {
            "app_name": self._settings.app_name,
            "api_version": self._settings.api_version,
            "environment": self._settings.environment,
            "llm_model": self._settings.llm_model,
            "embedding_model": self._settings.embedding_model,
            "rerank_model": self._settings.rerank_model,
            "max_query_chars": self._settings.max_query_chars,
            "available_strategies": [
                item["id"] for item in self.get_strategies()["strategies"]
            ],
            "backend_tools": self._backend_client.tool_names() if self._backend_client else [],
        }

    def upload_document(self, file_storage: FileStorage, owner: str | None = None) -> Dict[str, Any]:
        """owner None = a shared (public) document; a user id = private to that user."""
        if not file_storage or not file_storage.filename:
            raise ValueError("No file selected")

        extension = Path(file_storage.filename).suffix.lower().lstrip(".")
        if extension not in self._settings.allowed_upload_extensions:
            raise ValueError(
                "File type not allowed. "
                f"Allowed: {sorted(self._settings.allowed_upload_extensions)}"
            )

        safe_name = secure_filename(file_storage.filename)
        unique_name = f"{uuid.uuid4().hex[:12]}_{safe_name}"
        target_path = Path(self._settings.upload_folder) / unique_name
        file_storage.save(target_path)

        engine = self.get_engine()
        added_chunks = (engine.ingest_uploaded_file(str(target_path), owner=owner) if owner
                        else engine.ingest_uploaded_file(str(target_path)))

        return {
            "filename": safe_name,
            "stored_as": unique_name,
            "added_chunks": added_chunks,
            "visibility": "private" if owner else "public",
            "message": "File uploaded and indexed successfully.",
        }
