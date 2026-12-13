from __future__ import annotations

import hashlib
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from loguru import logger
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

from rag_system.limits import QuotaExceeded
from rag_system.clients import BackendApiClient
from rag_system.config import AppSettings
from rag_system.engine import AdvancedRAGEngine, RAGConfig
from rag_system import profiling
from rag_system.llm import ModelRouter, NoModelAvailable
from rag_system.llm.langchain_adapter import (
    RequestContext,
    reset_request_context,
    set_request_context,
)
from rag_system.models import RetrievalStrategy, STRATEGY_DESCRIPTIONS
from rag_system.storage import InMemorySessionStore, ResponseCache


class ChatService:
    """Application service for RAG chat operations."""

    limits = None  # LimitService, set by the API factory; None = no budget (library use, tests)

    def __init__(self, settings: AppSettings):
        self._settings = settings
        self._session_store = InMemorySessionStore(
            max_messages=settings.max_session_messages
        )
        self._response_cache = ResponseCache(max_size=settings.response_cache_size)
        self._backend_client = BackendApiClient(settings)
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

    def get_engine(self) -> AdvancedRAGEngine:
        if self._engine is None:
            with self._engine_lock:
                if self._engine is None:
                    logger.info("Initializing RAG engine instance")
                    config = RAGConfig.from_settings(self._settings)
                    self._engine = AdvancedRAGEngine(
                        config=config,
                        backend_client=self._backend_client,
                        router=self._router,
                    )
                    self._engine.initialize_from_api()
        return self._engine

    def is_ready(self) -> bool:
        try:
            return self.get_engine().is_ready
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
            "backend_api_available": self._backend_client.is_available(),
            "active_sessions": self._session_store.count(),
            "response_cache_size": self._response_cache.size(),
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
            raise ValueError(
                f"Query exceeds max length ({self._settings.max_query_chars} characters)"
            )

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

        # A follow-up's text means something different each turn ("and for Tier 3?"), and facts
        # change answers: only cache context-free requests.
        engine = self._engine
        use_cache = use_cache and not user_id and not (engine and engine.memory.has_history(session_id))
        if use_cache:
            cached = self._response_cache.get(cache_key)
            if cached is not None:
                cached["metadata"] = {**cached.get("metadata", {}), "cache_hit": True}
                return {
                    "session_id": session_id,
                    "result": cached,
                }

        self._spend_quota(model_id, user_id)
        start = time.perf_counter()
        ctx = RequestContext(model_id=model_id, private=private)
        timings = profiling.start()
        token = set_request_context(ctx)
        try:
            result = self.get_engine().query(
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

        if use_cache:
            self._response_cache.set(cache_key, result)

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

    # ------------------------------------------------------------------ streaming
    def _validated(self, query, strategy, model, private):
        clean_query = (query or "").strip()
        if not clean_query:
            raise ValueError("Query is required")
        if len(clean_query) > self._settings.max_query_chars:
            raise ValueError(f"Query exceeds max length ({self._settings.max_query_chars} characters)")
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
    ):
        """Validate eagerly (so bad input is a plain 400), then return a generator of
        (event, data) pairs: tool_call*, sources, token*, done | error.

        The request context is set INSIDE the generator body. A lazily iterated generator runs
        after the view returns, so a context set around the call would already be reset and the
        tool-planning call would silently fall back to the default model, ignoring Private mode."""
        clean_query, retrieval_strategy, model_id = self._validated(query, strategy, model, private)
        if session_id:
            self._session_store.claim(session_id, user_id)
        self._spend_quota(model_id, user_id)  # eager: a refused call is a plain 429 before any stream starts
        return self._stream(clean_query, retrieval_strategy, session_id, model_id, private, user_id)

    def _stream(self, query, strategy, session_id, model_id, private, user_id):
        start = time.perf_counter()
        ctx = RequestContext(model_id=model_id, private=private)
        timings = profiling.start()
        token = set_request_context(ctx)
        gen = None
        try:
            engine = self.get_engine()
            prep = engine.prepare(query, strategy, True, session_id, user_id, **self._scope_kwargs(user_id))
            for item in prep.api_trace:
                yield "tool_call", {"tool": item.get("tool"), "params": item.get("params"),
                                    "status": item.get("status")}
            described = engine.describe(prep, strategy)
            yield "sources", {"sources": described["sources"], "search_query": prep.search_query,
                              "rewritten": prep.rewritten}

            ttft_ms = None
            if prep.prompt is None:
                text = prep.early_answer or ""
                ttft_ms = round((time.perf_counter() - start) * 1000, 2)
                yield "token", {"text": text}
            else:
                parts = []
                gen = self._router.stream_with_spec(
                    [{"role": "user", "content": prep.prompt}], model_id, private=private,
                    temperature=self._settings.llm_temperature,
                )
                with profiling.stage("llm_call"):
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
                            if ttft_ms is None:
                                ttft_ms = round((time.perf_counter() - start) * 1000, 2)
                            parts.append(chunk.text)
                            yield "token", {"text": chunk.text}
                text = "".join(parts)

            # Only a completed answer is remembered/saved: a cancelled stream never gets here.
            final_text = engine.finalize_answer(text, prep.n_docs, prep.prompt)
            engine.commit_turn(session_id, user_id, query, final_text)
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
        for strategy in RetrievalStrategy:
            items.append(
                {
                    "id": strategy.value,
                    "name": strategy.value.replace("_", " ").title(),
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
            "backend_tools": self._backend_client.tool_names(),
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
