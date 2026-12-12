from __future__ import annotations

import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from loguru import logger

from rag_system.llm.providers import PROVIDER_TYPES, Message, ModelProvider, ToolSchema
from rag_system.llm.registry import ModelRegistry
from rag_system.llm.types import (
    Chunk,
    Completion,
    ModelSpec,
    NoModelAvailable,
    ProviderError,
    ToolCall,
    Usage,
)


class CircuitBreaker:
    """Opens after `threshold` consecutive failures; half-opens after `cooldown`."""

    def __init__(self, threshold: int = 3, cooldown: float = 30.0, clock=time.monotonic):
        self.threshold, self.cooldown, self._clock = threshold, cooldown, clock
        self._failures = 0
        self._opened_at: Optional[float] = None

    def allow(self) -> bool:
        if self._opened_at is None:
            return True
        return self._clock() - self._opened_at >= self.cooldown  # half-open probe

    def success(self) -> None:
        self._failures, self._opened_at = 0, None

    def failure(self) -> None:
        self._failures += 1
        if self._failures >= self.threshold:
            self._opened_at = self._clock()

    @property
    def is_open(self) -> bool:
        return not self.allow()


class ModelRouter:
    """Resolves a model id to providers, with retry, fallback and breakers."""

    def __init__(
        self,
        registry: Optional[ModelRegistry] = None,
        *,
        sleep: Callable[[float], None] = time.sleep,
        backoff_seconds: float = 0.5,
        breaker_threshold: int = 3,
        breaker_cooldown: float = 30.0,
        provider_factory: Optional[Callable[[str, Dict[str, Any]], ModelProvider]] = None,
    ):
        self.registry = registry or ModelRegistry()
        self._sleep, self._backoff = sleep, backoff_seconds
        self._breaker_args = (breaker_threshold, breaker_cooldown)
        self._breakers: Dict[str, CircuitBreaker] = {}
        self._providers: Dict[str, ModelProvider] = {}
        self._factory = provider_factory or self._default_factory
        self._lock = threading.Lock()

    # -- wiring ------------------------------------------------------------
    @staticmethod
    def _default_factory(name: str, cfg: Dict[str, Any]) -> ModelProvider:
        try:
            return PROVIDER_TYPES[cfg["type"]](name, cfg)
        except KeyError as exc:
            raise ProviderError(f"unknown provider type for '{name}'", retryable=False) from exc

    def _provider(self, name: str) -> ModelProvider:
        with self._lock:
            if name not in self._providers:
                self._providers[name] = self._factory(name, self.registry.provider_config(name))
            return self._providers[name]

    def breaker(self, provider: str) -> CircuitBreaker:
        with self._lock:
            return self._breakers.setdefault(provider, CircuitBreaker(*self._breaker_args))

    def _chain(self, model_id: Optional[str], private: bool) -> List[ModelSpec]:
        """Requested model first, then its fallbacks; private mode drops cloud."""
        first = self.registry.get(model_id or self.registry.default_id or "")
        if first is None:
            raise NoModelAvailable(f"unknown model '{model_id}'")
        if private and not first.local:
            raise NoModelAvailable(f"'{first.id}' is a cloud model; Private mode is on")
        chain: List[ModelSpec] = []
        for spec in [first] + [self.registry.get(i) for i in first.fallbacks]:
            if spec and spec.enabled and (spec.local or not private) and spec not in chain:
                chain.append(spec)
        return chain

    # -- calls -------------------------------------------------------------
    def _run(self, chain, messages, tools, temperature) -> Iterator[Tuple[ModelSpec, Chunk]]:
        """Try each spec in order; retry once; fall back only before first chunk."""
        errors: List[str] = []
        for spec in chain:
            br = self.breaker(spec.provider)
            if not br.allow():
                errors.append(f"{spec.id}: circuit open")
                continue
            for attempt in (1, 2):
                started = False
                try:
                    provider = self._provider(spec.provider)
                    gen = provider.stream(spec, messages, tools, temperature)
                    try:
                        for chunk in gen:
                            started = True
                            yield spec, chunk
                    finally:
                        gen.close()  # on client abort this closes the HTTP response promptly
                    br.success()
                    return
                except ProviderError as exc:
                    if started:  # can't un-send tokens; surface the failure
                        br.failure()
                        raise
                    errors.append(f"{spec.id}: {exc}")
                    logger.warning("model {} attempt {} failed: {}", spec.id, attempt, exc)
                    if exc.retryable and attempt == 1:
                        self._sleep(self._backoff)
                        continue
                    br.failure()
                    break
        raise NoModelAvailable("; ".join(errors) or "no enabled model")

    def stream_with_spec(
        self,
        messages: List[Message],
        model_id: Optional[str] = None,
        *,
        private: bool = False,
        tools: Optional[List[ToolSchema]] = None,
        temperature: float = 0.7,
    ) -> Iterator[Tuple[ModelSpec, Chunk]]:
        """Like stream() but also says which model produced each chunk (fallbacks change it)."""
        run = self._run(self._chain(model_id, private), messages, tools, temperature)
        try:
            yield from run
        finally:
            run.close()  # propagate an abort down to the provider's HTTP response

    def stream(
        self,
        messages: List[Message],
        model_id: Optional[str] = None,
        *,
        private: bool = False,
        tools: Optional[List[ToolSchema]] = None,
        temperature: float = 0.7,
    ) -> Iterator[Chunk]:
        for _, chunk in self.stream_with_spec(
            messages, model_id, private=private, tools=tools, temperature=temperature
        ):
            yield chunk

    def complete(
        self,
        messages: List[Message],
        model_id: Optional[str] = None,
        *,
        private: bool = False,
        tools: Optional[List[ToolSchema]] = None,
        temperature: float = 0.7,
    ) -> Completion:
        chain = self._chain(model_id, private)
        parts: List[str] = []
        calls: List[ToolCall] = []
        usage = Usage()
        answered = chain[0]
        for spec, ch in self._run(chain, messages, tools, temperature):
            answered = spec
            parts.append(ch.text)
            calls.extend(ch.tool_calls)
            usage = ch.usage or usage
        cost = (usage.input_tokens * answered.cost_per_1k_input
                + usage.output_tokens * answered.cost_per_1k_output) / 1000
        return Completion(
            text="".join(parts), tool_calls=calls, usage=usage, model_id=answered.id,
            cost=cost,
            fallbacks_used=[chain[0].id] if answered.id != chain[0].id else [],
        )

    def available(self, private: bool = False) -> List[Dict[str, Any]]:
        out = []
        for spec in self.registry.list(private=private):
            info = spec.public_dict()
            info["healthy"] = not self.breaker(spec.provider).is_open
            out.append(info)
        return out
