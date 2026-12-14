from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class ModelSpec:
    """One registry entry. Everything needed to call a model lives here."""

    id: str
    provider: str
    model: str  # provider-side model name
    display_name: str
    context_window: int = 4096
    cost_per_1k_input: float = 0.0
    cost_per_1k_output: float = 0.0
    supports_tools: bool = False
    local: bool = False
    enabled: bool = True
    fallbacks: List[str] = field(default_factory=list)
    timeout_seconds: float = 60.0

    def public_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "provider": self.provider,
            "context_window": self.context_window,
            "supports_tools": self.supports_tools,
            "local": self.local,
            "badge": "Local" if self.local else "Cloud",
            "cost_per_1k_input": self.cost_per_1k_input,
            "cost_per_1k_output": self.cost_per_1k_output,
        }


@dataclass
class ToolCall:
    """Provider-neutral tool call: every adapter maps to/from this shape."""

    name: str
    arguments: Dict[str, Any]
    id: str = ""


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class Completion:
    text: str
    tool_calls: List[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    model_id: str = ""
    cost: float = 0.0
    fallbacks_used: List[str] = field(default_factory=list)


@dataclass
class Chunk:
    text: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    usage: Optional[Usage] = None


class ProviderError(Exception):
    """Raised by adapters. `retryable` covers timeouts, 429 and 5xx."""

    def __init__(self, message: str, retryable: bool = True, status: int | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.status = status


class NoModelAvailable(Exception):
    pass
