"""More capacity from several free services: a busy main model hands the request to the next service's
main model at once, and a weaker model is used only when no service's main model can answer.

From real use, 2026-12-02: with only Groq, requests waited up to 9 s for Groq's per-minute token
allowance or were answered by the smaller gpt-oss-20b, which then closed the wrong window."""

from __future__ import annotations

import json

import pytest

from app.config.settings import CerebrasSettings, GroqSettings
from app.llm.base import LLMError, UserMessage
from app.llm.chain import ChainProvider
from app.llm.openai_compat_provider import OpenAICompatProvider
from tests.test_providers import FakeResponse, completion, http_error


class Opener:
    """Replies in order; each reply may carry rate-limit headers. Records the model of each request."""

    def __init__(self, *items, remaining="7000", limit="8000"):
        self.items = list(items)
        self.models: list[str] = []
        self.headers = {"x-ratelimit-remaining-tokens": remaining, "x-ratelimit-limit-tokens": limit}

    def __call__(self, request, timeout):
        self.models.append(json.loads(request.data)["model"])
        item = self.items.pop(0)
        if isinstance(item, BaseException):
            raise item
        response = FakeResponse(json.dumps(item).encode())
        response.headers = dict(self.headers)
        return response


OK = completion({"role": "assistant", "content": "Done."})


@pytest.fixture
def keys(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_" + "x" * 40)
    monkeypatch.setenv("CEREBRAS_API_KEY", "csk-" + "y" * 40)


def services(groq_opener, cerebras_opener, waits):
    groq = OpenAICompatProvider("groq", GroqSettings(), opener=groq_opener, sleep=waits.append)
    cerebras = OpenAICompatProvider("cerebras", CerebrasSettings(), opener=cerebras_opener, sleep=waits.append)
    return groq, cerebras, ChainProvider([groq, cerebras])


def test_groq_out_of_tokens_goes_to_cerebras_main_model_without_waiting(keys):
    waits: list[float] = []
    groq_net = Opener(OK, OK, remaining="500")        # after the first call Groq has 500 of 8000 tokens left
    cerebras_net = Opener(OK)
    groq, cerebras, chain = services(groq_net, cerebras_net, waits)
    chain.generate("s", [UserMessage("x")], [])
    chain.generate("s", [UserMessage("x" * 8000)], [])  # needs ~2000 tokens: Groq would wait ~11 s
    assert groq_net.models == ["openai/gpt-oss-120b"]
    assert cerebras_net.models == [CerebrasSettings().model]
    assert waits == []


def test_the_weaker_model_is_used_only_when_no_main_model_can_answer(keys):
    waits: list[float] = []
    groq_net = Opener(OK, OK, remaining="500")
    cerebras_net = Opener(http_error(429, {"error": {"message": "slow down"}}, headers={"Retry-After": "30"}))
    groq, cerebras, chain = services(groq_net, cerebras_net, waits)
    chain.generate("s", [UserMessage("x")], [])
    reply = chain.generate("s", [UserMessage("x" * 16000)], [])  # ~4000 tokens: Groq's 120b needs ~26 s
    assert reply.text == "Done."
    # Pass 1: Groq's main model can't take it (no call made), Cerebras refuses; pass 2: Groq's alternate.
    assert groq_net.models == ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
    assert waits == []


def test_with_every_main_model_busy_a_short_wait_for_the_strong_model_still_beats_the_weak_one(keys):
    waits: list[float] = []
    groq_net = Opener(OK, OK, remaining="500")
    cerebras_net = Opener(http_error(429, {"error": {"message": "slow down"}}, headers={"Retry-After": "30"}))
    groq, cerebras, chain = services(groq_net, cerebras_net, waits)
    chain.generate("s", [UserMessage("x")], [])
    chain.generate("s", [UserMessage("x" * 8000)], [])  # ~2000 tokens: ~11 s of refill, under the 12 s limit
    assert groq_net.models == ["openai/gpt-oss-120b"] * 2 and len(waits) == 1


def test_a_service_with_a_bad_key_is_not_retried_with_a_smaller_model(keys):
    waits: list[float] = []
    groq_net = Opener(http_error(401, {"error": {"message": "bad key"}}))
    cerebras_net = Opener(http_error(500, {"error": {"message": "down"}}), http_error(500, {"error": {"message": "down"}}),
                          http_error(500, {"error": {"message": "down"}}))
    groq, cerebras, chain = services(groq_net, cerebras_net, waits)
    with pytest.raises(LLMError):
        chain.generate("s", [UserMessage("x")], [])
    assert groq_net.models == ["openai/gpt-oss-120b"]  # not tried again with gpt-oss-20b


def test_main_only_on_its_own(keys):
    waits: list[float] = []
    net = Opener(OK, remaining="100")
    groq = OpenAICompatProvider("groq", GroqSettings(), opener=net, sleep=waits.append)
    assert groq.has_alternates
    groq.generate("s", [UserMessage("x")], [], main_only=True)  # no limits known yet: sent
    with pytest.raises(LLMError) as raised:
        groq.generate("s", [UserMessage("x" * 4000)], [], main_only=True)
    assert raised.value.kind == "rate_limit" and raised.value.retry_after and waits == []
    assert net.models == ["openai/gpt-oss-120b"]


def test_a_single_service_behaves_as_before(keys):
    """No chain (only one key): Groq still waits a few seconds for its allowance, as it always did."""
    waits: list[float] = []
    net = Opener(OK, OK, remaining="500")
    groq = OpenAICompatProvider("groq", GroqSettings(), opener=net, sleep=waits.append)
    groq.generate("s", [UserMessage("x")], [])
    groq.generate("s", [UserMessage("x" * 4000)], [])
    assert net.models == ["openai/gpt-oss-120b"] * 2 and len(waits) == 1
