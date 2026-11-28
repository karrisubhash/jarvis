"""Local model provider via Ollama's native /api/chat endpoint (README §33, §49).

Runs fully offline once a tool-capable model is pulled, e.g. `ollama pull qwen3:8b`.
Uses only the standard library so it adds no dependencies.
"""

from __future__ import annotations

import json
import re
import socket
import time
import urllib.error
import urllib.request
import uuid
from typing import Any, Sequence

from app.config.settings import OllamaSettings
from app.llm.base import (
    AssistantMessage,
    LLMError,
    LLMProvider,
    LLMResponse,
    Message,
    StopReason,
    ToolCall,
    ToolResultsMessage,
    ToolSpec,
    UserMessage,
)

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(self, settings: OllamaSettings, opener: Any = None):
        self.settings = settings
        self._open = opener or urllib.request.urlopen

    def describe(self) -> str:
        return f"ollama:{self.settings.model} at {self.settings.base_url}"

    def check(self) -> tuple[bool, str]:
        try:
            with self._open(self.settings.base_url.rstrip("/") + "/api/tags", timeout=3) as resp:
                models = [m.get("name", "") for m in json.load(resp).get("models", [])]
        except (urllib.error.URLError, OSError):
            return False, f"Ollama is not reachable at {self.settings.base_url}"
        base = self.settings.model.split(":")[0]
        if not any(m == self.settings.model or m.split(":")[0] == base for m in models):
            return False, f"model '{self.settings.model}' not pulled (run: ollama pull {self.settings.model})"
        return True, "reachable, model available"

    @staticmethod
    def to_api_messages(system: str, messages: Sequence[Message]) -> list[dict[str, Any]]:
        api: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for message in messages:
            if isinstance(message, UserMessage):
                api.append({"role": "user", "content": message.text})
            elif isinstance(message, AssistantMessage):
                entry: dict[str, Any] = {"role": "assistant", "content": message.text}
                if message.tool_calls:
                    entry["tool_calls"] = [
                        {"function": {"name": c.name, "arguments": c.arguments}} for c in message.tool_calls
                    ]
                api.append(entry)
            elif isinstance(message, ToolResultsMessage):
                for result in message.results:
                    api.append({"role": "tool", "content": result.content, "tool_name": result.tool_name})
        return api

    def generate(self, system: str, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> LLMResponse:
        body = {
            "model": self.settings.model,
            "messages": self.to_api_messages(system, messages),
            "tools": [
                {"type": "function",
                 "function": {"name": t.name, "description": t.description, "parameters": t.input_schema}}
                for t in tools
            ],
            "stream": False,
        }
        request = urllib.request.Request(
            self.settings.base_url.rstrip("/") + "/api/chat",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        started = time.perf_counter()
        try:
            with self._open(request, timeout=self.settings.timeout_s) as resp:
                data = json.load(resp)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            if exc.code == 404:
                raise LLMError(f"model '{self.settings.model}' not found; run `ollama pull {self.settings.model}`",
                               "bad_request") from exc
            raise LLMError(f"Ollama HTTP {exc.code}: {detail}", "server" if exc.code >= 500 else "bad_request") from exc
        except (socket.timeout, TimeoutError) as exc:
            raise LLMError("Ollama request timed out", "timeout", retryable=True) from exc
        except urllib.error.URLError as exc:
            raise LLMError(f"Ollama is not reachable at {self.settings.base_url}", "network", retryable=True) from exc
        except ValueError as exc:
            raise LLMError("Ollama returned an unreadable reply", "server", retryable=True) from exc
        except OSError as exc:
            raise LLMError(f"Ollama dropped the connection: {exc}", "network", retryable=True) from exc

        message = data.get("message") or {}
        text = _THINK.sub("", message.get("content") or "").strip()
        calls = []
        for index, raw_call in enumerate(message.get("tool_calls") or []):
            function = raw_call.get("function") or {}
            arguments = function.get("arguments") or {}
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {"_unparseable": arguments}
            calls.append(ToolCall(
                id=raw_call.get("id") or f"call_{index}_{uuid.uuid4().hex[:8]}",
                name=function.get("name", ""),
                arguments=arguments if isinstance(arguments, dict) else {},
            ))
        if calls:
            stop = StopReason.TOOL_USE
        elif data.get("done_reason") == "length":
            stop = StopReason.MAX_TOKENS
        else:
            stop = StopReason.END_TURN
        return LLMResponse(
            text=text,
            tool_calls=calls,
            stop_reason=stop,
            provider=self.name,
            model=data.get("model", self.settings.model),
            usage={"input_tokens": data.get("prompt_eval_count", 0), "output_tokens": data.get("eval_count", 0)},
            latency_ms=int((time.perf_counter() - started) * 1000),
        )
