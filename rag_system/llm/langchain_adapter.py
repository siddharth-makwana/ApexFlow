"""LangChain bridge: lets the existing LLMChain code run on any registry model."""
from __future__ import annotations

import contextvars
from dataclasses import dataclass, field
from typing import Any, List, Optional

from langchain_core.language_models.llms import LLM

from rag_system.profiling import stage


@dataclass
class RequestContext:
    """Per-request model choice plus what actually ran (for metadata/cost)."""

    model_id: Optional[str] = None
    private: bool = False
    models_used: List[str] = field(default_factory=list)
    fallbacks_used: List[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0


_ctx: contextvars.ContextVar[Optional[RequestContext]] = contextvars.ContextVar(
    "llm_request_ctx", default=None
)


def set_request_context(ctx: RequestContext) -> contextvars.Token:
    return _ctx.set(ctx)


def reset_request_context(token: contextvars.Token) -> None:
    _ctx.reset(token)


class RegistryLLM(LLM):
    router: Any  # ModelRouter
    temperature: float = 0.7

    @property
    def _llm_type(self) -> str:
        return "apexflow-registry"

    def _call(self, prompt: str, stop: Optional[List[str]] = None, run_manager=None, **kw) -> str:
        ctx = _ctx.get() or RequestContext()
        with stage("llm_call") as h:
            result = self.router.complete(
                [{"role": "user", "content": prompt}],
                ctx.model_id,
                private=ctx.private,
                temperature=self.temperature,
            )
            h.set(model=result.model_id, requested=ctx.model_id, fallbacks=list(result.fallbacks_used),
                  input_tokens=result.usage.input_tokens, output_tokens=result.usage.output_tokens, cost=result.cost)
        ctx.models_used.append(result.model_id)
        ctx.fallbacks_used.extend(result.fallbacks_used)
        ctx.input_tokens += result.usage.input_tokens
        ctx.output_tokens += result.usage.output_tokens
        ctx.cost += result.cost
        return result.text
