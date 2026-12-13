from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, Iterator, List, Optional

import requests

from rag_system.llm.types import (
    Chunk,
    Completion,
    ModelSpec,
    ProviderError,
    ToolCall,
    Usage,
)

Message = Dict[str, str]  # {"role": "system|user|assistant", "content": "..."}
ToolSchema = Dict[str, Any]  # {"name","description","parameters": JSON schema}


class ModelProvider(ABC):
    """The one contract the rest of the app sees."""

    def __init__(self, name: str, cfg: Dict[str, Any], session: Any = None):
        self.name = name
        self.cfg = cfg
        self._http = session or requests

    @abstractmethod
    def stream(
        self,
        spec: ModelSpec,
        messages: List[Message],
        tools: Optional[List[ToolSchema]] = None,
        temperature: float = 0.7,
    ) -> Iterator[Chunk]: ...

    def complete(
        self,
        spec: ModelSpec,
        messages: List[Message],
        tools: Optional[List[ToolSchema]] = None,
        temperature: float = 0.7,
    ) -> Completion:
        text, calls, usage = [], [], Usage()
        for chunk in self.stream(spec, messages, tools, temperature):
            text.append(chunk.text)
            calls.extend(chunk.tool_calls)
            if chunk.usage:
                usage = chunk.usage
        return Completion(text="".join(text), tool_calls=calls, usage=usage)

    def count_tokens(self, spec: ModelSpec, messages: List[Message]) -> int:
        # Cheap, provider-agnostic estimate (~4 chars/token); adapters may override.
        return sum(len(m.get("content", "")) for m in messages) // 4 + 1

    # -- helpers -----------------------------------------------------------
    def _post(self, url: str, *, headers=None, body: Dict[str, Any], timeout: float):
        try:
            resp = self._http.post(
                url, headers=headers, json=body, timeout=timeout, stream=True
            )
        except (requests.Timeout, requests.ConnectionError) as exc:
            raise ProviderError(f"{self.name}: {exc}", retryable=True) from exc
        if resp.status_code >= 400:
            retryable = resp.status_code == 429 or resp.status_code >= 500
            detail = str(getattr(resp, "text", ""))[:200].replace("\n", " ")
            raise ProviderError(
                f"{self.name}: HTTP {resp.status_code} {detail}".strip(),
                retryable=retryable,
                status=resp.status_code,
            )
        return resp

    def _api_key(self) -> str:
        env = self.cfg.get("api_key_env")
        key = os.environ.get(env, "") if env else ""
        if env and not key:
            raise ProviderError(f"{self.name}: {env} is not set", retryable=False)
        return key


def _close(resp: Any) -> None:
    close = getattr(resp, "close", None)
    if close:
        try:
            close()
        except Exception:  # noqa: BLE001 - best effort on teardown
            pass


def _tool_calls(raw: Any, key_args: str = "arguments") -> List[ToolCall]:
    out = []
    for item in raw or []:
        fn = item.get("function", item)
        args = fn.get(key_args, {})
        if isinstance(args, str):
            try:
                args = json.loads(args or "{}")
            except ValueError:
                args = {}
        out.append(ToolCall(name=fn.get("name", ""), arguments=args, id=item.get("id", "")))
    return out


class OllamaProvider(ModelProvider):
    def stream(self, spec, messages, tools=None, temperature=0.7):
        base = self.cfg.get("base_url", "http://localhost:11434").rstrip("/")
        body: Dict[str, Any] = {
            "model": spec.model,
            "messages": messages,
            "stream": True,
            # Ollama silently truncates the *front* of an over-long prompt (our grounding rules),
            # so always tell it the real window.
            "options": {"temperature": temperature, "num_ctx": spec.context_window},
        }
        if tools and spec.supports_tools:
            body["tools"] = [{"type": "function", "function": t} for t in tools]
        resp = self._post(f"{base}/api/chat", body=body, timeout=spec.timeout_seconds)
        try:
            for line in resp.iter_lines():
                if not line:
                    continue
                data = json.loads(line)
                msg = data.get("message", {})
                usage = None
                if data.get("done"):
                    usage = Usage(data.get("prompt_eval_count", 0), data.get("eval_count", 0))
                yield Chunk(
                    text=msg.get("content", ""),
                    tool_calls=_tool_calls(msg.get("tool_calls")),
                    usage=usage,
                )
        finally:
            _close(resp)  # closing the socket is what makes the server stop generating


class OpenAICompatProvider(ModelProvider):
    """Covers OpenAI, Groq, Gemini's OpenAI endpoint and any compatible server."""

    def stream(self, spec, messages, tools=None, temperature=0.7):
        base = self.cfg["base_url"].rstrip("/")
        body: Dict[str, Any] = {
            "model": spec.model,
            "messages": messages,
            "stream": True,
            "temperature": temperature,
            "stream_options": {"include_usage": True},
        }
        if tools and spec.supports_tools:
            body["tools"] = [{"type": "function", "function": t} for t in tools]
        headers = {"Authorization": f"Bearer {self._api_key()}"}
        resp = self._post(
            f"{base}/chat/completions", headers=headers, body=body,
            timeout=spec.timeout_seconds,
        )
        partial: Dict[int, Dict[str, Any]] = {}
        try:
            for raw in resp.iter_lines():
                line = raw.decode() if isinstance(raw, bytes) else raw
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                data = json.loads(payload)
                usage = None
                if data.get("usage"):
                    usage = Usage(
                        data["usage"].get("prompt_tokens", 0),
                        data["usage"].get("completion_tokens", 0),
                    )
                choice = (data.get("choices") or [{}])[0]
                delta = choice.get("delta", {})
                for tc in delta.get("tool_calls") or []:  # arguments arrive in fragments
                    slot = partial.setdefault(tc.get("index", 0), {"name": "", "args": "", "id": ""})
                    fn = tc.get("function", {})
                    slot["name"] += fn.get("name") or ""
                    slot["args"] += fn.get("arguments") or ""
                    slot["id"] = tc.get("id") or slot["id"]
                yield Chunk(text=delta.get("content") or "", usage=usage)
            if partial:
                yield Chunk(tool_calls=_tool_calls(
                    [{"id": x["id"], "function": {"name": x["name"], "arguments": x["args"]}}
                     for _, x in sorted(partial.items())]
                ))
        finally:
            _close(resp)


class AnthropicProvider(ModelProvider):
    def stream(self, spec, messages, tools=None, temperature=0.7):
        base = self.cfg.get("base_url", "https://api.anthropic.com").rstrip("/")
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        convo = [m for m in messages if m["role"] != "system"]
        body: Dict[str, Any] = {
            "model": spec.model,
            "max_tokens": int(self.cfg.get("max_tokens", 1024)),
            "messages": convo,
            "stream": True,
            "temperature": temperature,
        }
        if system:
            body["system"] = system
        if tools and spec.supports_tools:
            body["tools"] = [
                {"name": t["name"], "description": t.get("description", ""),
                 "input_schema": t.get("parameters", {"type": "object"})}
                for t in tools
            ]
        headers = {"x-api-key": self._api_key(), "anthropic-version": "2023-06-01"}
        resp = self._post(f"{base}/v1/messages", headers=headers, body=body,
                          timeout=spec.timeout_seconds)
        try:
            blocks: Dict[int, Dict[str, str]] = {}
            in_tok = out_tok = 0
            for raw in resp.iter_lines():
                line = raw.decode() if isinstance(raw, bytes) else raw
                if not line.startswith("data:"):
                    continue
                data = json.loads(line[5:].strip())
                kind = data.get("type")
                if kind == "message_start":
                    in_tok = data["message"].get("usage", {}).get("input_tokens", 0)
                elif kind == "content_block_start":
                    cb = data["content_block"]
                    if cb.get("type") == "tool_use":
                        blocks[data["index"]] = {"name": cb["name"], "id": cb["id"], "args": ""}
                elif kind == "content_block_delta":
                    d = data["delta"]
                    if d.get("type") == "text_delta":
                        yield Chunk(text=d["text"])
                    elif d.get("type") == "input_json_delta" and data["index"] in blocks:
                        blocks[data["index"]]["args"] += d.get("partial_json", "")
                elif kind == "message_delta":
                    out_tok = data.get("usage", {}).get("output_tokens", out_tok)
                elif kind == "error":
                    raise ProviderError(f"{self.name}: {data.get('error')}", retryable=True)
            calls = _tool_calls(
                [{"id": b["id"], "function": {"name": b["name"], "arguments": b["args"]}}
                 for _, b in sorted(blocks.items())]
            )
            yield Chunk(tool_calls=calls, usage=Usage(in_tok, out_tok))
        finally:
            _close(resp)


class StubProvider(ModelProvider):
    """Deterministic fake model for load tests and offline demos. It never leaves the process, so it spends no
    free-tier quota. Config: first_token_ms, token_ms (simulated latency), reply."""

    def stream(self, spec, messages, tools=None, temperature=0.7):
        import time

        time.sleep(float(self.cfg.get("first_token_ms", 150)) / 1000)
        reply = self.cfg.get("reply", "This is a stub answer used for load testing, based on [Document 1].")
        words = reply.split(" ")
        for i, w in enumerate(words):
            yield Chunk(text=w + (" " if i < len(words) - 1 else ""))
            time.sleep(float(self.cfg.get("token_ms", 8)) / 1000)
        yield Chunk(usage=Usage(self.count_tokens(spec, messages), len(words)))


PROVIDER_TYPES: Dict[str, Callable[..., ModelProvider]] = {
    "stub": StubProvider,
    "ollama": OllamaProvider,
    "openai_compat": OpenAICompatProvider,
    "anthropic": AnthropicProvider,
}
