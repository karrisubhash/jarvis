"""Several model services behind one provider, tried in order (README §33).

Free API tiers each allow only so many tokens per minute and requests per day. When the
current service is rate-limited, out of credit or unreachable, the request goes to the next
one, and the failed service is skipped for a while (its cool-down) so later requests don't
waste a call on it. The cool-down is what the service itself asked for (its retry hint) when
it gave one. Responses keep the name of the service that produced them, so each service only
ever has its own turns replayed verbatim; the others get neutral text.
"""

from __future__ import annotations

import logging
import time
from typing import Callable, Sequence

from app.llm.base import LLMError, LLMProvider, LLMResponse, Message, ToolSpec

log = logging.getLogger("jarvis.llm.chain")

# How long to skip a service after each kind of failure (seconds), when it gave no hint.
_COOLDOWN_S = {"rate_limit": 60, "billing": 3600, "auth": 3600, "network": 15, "timeout": 15,
               "server": 30, "unavailable": 60, "bad_request": 0}
# A service that rejected our credentials or has no credit can't succeed by trying again.
_HOPELESS = {"auth", "billing"}
# Failures that another model of the same service may get around (it has its own allowance).
_CAPACITY = {"rate_limit", "server", "unavailable"}
_MAX_COOLDOWN_S = 3600.0


class ChainProvider(LLMProvider):
    name = "chain"

    def __init__(self, providers: Sequence[LLMProvider], clock: Callable[[], float] = time.monotonic):
        if not providers:
            raise ValueError("a provider chain needs at least one provider")
        self.providers = list(providers)
        self._clock = clock
        self._skip_until: dict[int, float] = {}
        self._skip_kind: dict[int, str] = {}
        for provider in self.providers[:-1]:
            if hasattr(provider, "patient"):
                provider.patient = False  # move on instead of waiting out a long rate limit

    def describe(self) -> str:
        return " -> ".join(p.describe() for p in self.providers)

    def check(self) -> tuple[bool, str]:
        results = [(p.describe(), *p.check()) for p in self.providers]
        ok = any(r[1] for r in results)
        return ok, "; ".join(f"{name}: {detail}" for name, _, detail in results)

    def _order(self) -> list[int]:
        """Services that are ready, then - rather than give up - those that are cooling down
        (soonest first), except ones that can't succeed at all (bad key, no credit)."""
        now = self._clock()
        ready = [i for i in range(len(self.providers)) if self._skip_until.get(i, 0) <= now]
        cooling = sorted((i for i in range(len(self.providers)) if i not in ready
                          and self._skip_kind.get(i) not in _HOPELESS), key=lambda i: self._skip_until[i])
        order = ready + cooling
        return order or list(range(len(self.providers)))

    def generate(self, system: str, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> LLMResponse:
        """Two passes. First every service with its main model, without waiting for any allowance; then,
        if none could answer, the services that have alternate models (Groq's smaller one) the usual way.
        So with Groq and Cerebras both set up, a busy Groq passes the request to Cerebras's identical
        gpt-oss-120b at once, instead of waiting for Groq or answering with Groq's weaker model."""
        errors: list[LLMError] = []
        order = self._order()
        staged = [i for i in order if getattr(self.providers[i], "has_alternates", False)]
        attempts = [(i, bool(staged) and i in staged) for i in order] + [(i, False) for i in staged]
        first_failure: dict[int, str] = {}
        for index, main_only in attempts:
            provider = self.providers[index]
            if not main_only and first_failure.get(index, "rate_limit") not in _CAPACITY:
                continue  # a bad key or a dead network won't be cured by a smaller model
            try:
                if main_only:
                    response = provider.generate(system, messages, tools, main_only=True)
                else:
                    response = provider.generate(system, messages, tools)
            except LLMError as exc:
                errors.append(exc)
                if exc.retry_after is not None:
                    cooldown = float(exc.retry_after) + 0.5  # the service said when; a hair of margin
                else:
                    cooldown = float(_COOLDOWN_S.get(exc.kind, 30))
                self._skip_until[index] = self._clock() + min(cooldown, _MAX_COOLDOWN_S)
                self._skip_kind[index] = exc.kind
                if main_only:
                    first_failure[index] = exc.kind
                    if exc.kind == "rate_limit":
                        log.info("%s: main model busy (%s); asking the next service", provider.describe(), exc)
                        continue
                log.warning("%s failed (%s: %s); trying the next service", provider.describe(), exc.kind, exc)
                continue
            self._skip_until.pop(index, None)
            self._skip_kind.pop(index, None)
            return response
        # Report the most telling failure: a rate limit explains "try again shortly" best.
        raise next((e for e in errors if e.kind == "rate_limit"), errors[-1])
