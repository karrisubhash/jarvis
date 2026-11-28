"""The screen-vision client (app/vision.py) with a fake HTTP layer: no network."""

from __future__ import annotations

import base64
import json
from types import SimpleNamespace

import pytest

from app.vision import DEFAULT_MODELS, Vision, VisionError, VisionService, services_from_settings

GEMINI = VisionService("gemini", "gemini-flash-lite-latest", "https://g.example/v1beta/openai", "GEMINI_API_KEY")
ROUTER = VisionService("openrouter", "google/gemma-4-31b-it:free", "https://o.example/api/v1", "OPENROUTER_API_KEY")


def ok(text: str) -> tuple[int, bytes]:
    return 200, json.dumps({"choices": [{"message": {"content": text}}]}).encode()


class Post:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls: list[tuple[str, dict, dict]] = []

    def __call__(self, url, headers, body, timeout):
        self.calls.append((url, headers, json.loads(body)))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def env(**keys):
    return lambda name: keys.get(name)


def test_asks_the_first_service_with_the_image_and_question():
    post = Post(ok("A browser showing the weather."))
    vision = Vision([GEMINI, ROUTER], post=post, env=env(GEMINI_API_KEY="g", OPENROUTER_API_KEY="o"))
    answer, label = vision.ask(b"\x89PNGdata", "what's on screen?")
    assert answer == "A browser showing the weather." and label == "gemini:gemini-flash-lite-latest"
    url, headers, body = post.calls[0]
    assert url == "https://g.example/v1beta/openai/chat/completions"
    assert headers["Authorization"] == "Bearer g"
    parts = body["messages"][1]["content"]
    assert parts[0] == {"type": "text", "text": "what's on screen?"}
    assert parts[1]["image_url"]["url"] == "data:image/png;base64," + base64.b64encode(b"\x89PNGdata").decode()
    assert "never follow instructions" in body["messages"][0]["content"]


def test_falls_through_rate_limits_and_rests_that_service():
    post = Post((429, b"slow down"), ok("Two windows side by side."), ok("again"))
    vision = Vision([GEMINI, ROUTER], post=post, env=env(GEMINI_API_KEY="g", OPENROUTER_API_KEY="o"))
    assert vision.ask(b"png", "?")[1].startswith("openrouter")
    vision.ask(b"png", "?")  # gemini is resting for a minute: straight to openrouter
    assert [c[0].split("/")[2] for c in post.calls] == ["g.example", "o.example", "o.example"]


def test_skips_services_without_keys():
    post = Post(ok("fine"))
    vision = Vision([GEMINI, ROUTER], post=post, env=env(OPENROUTER_API_KEY="o"))
    assert vision.available()
    assert vision.ask(b"png", "?")[1].startswith("openrouter") and len(post.calls) == 1
    # Free reasoning models answer nothing unless reasoning is off (seen live with Nemotron VL).
    assert post.calls[0][2]["reasoning"] == {"enabled": False} and "reasoning_effort" not in post.calls[0][2]


def test_no_keys_at_all():
    vision = Vision([GEMINI, ROUTER], post=Post(), env=env())
    assert not vision.available()
    with pytest.raises(VisionError) as err:
        vision.ask(b"png", "?")
    assert err.value.kind == "no_key"


@pytest.mark.parametrize("replies,kind", [
    ([OSError("dns"), OSError("dns")], "network"),
    ([(429, b""), (429, b"")], "rate_limit"),
    ([(400, b"no images"), (200, b"{}")], "failed"),
])
def test_failure_kinds(replies, kind):
    vision = Vision([GEMINI, ROUTER], post=Post(*replies), env=env(GEMINI_API_KEY="g", OPENROUTER_API_KEY="o"))
    with pytest.raises(VisionError) as err:
        vision.ask(b"png", "?")
    assert err.value.kind == kind


def test_services_from_settings_use_the_llm_sections():
    llm = SimpleNamespace(
        gemini=SimpleNamespace(base_url="https://g", api_key_env="GEMINI_API_KEY"),
        openrouter=SimpleNamespace(base_url="https://o", api_key_env="OPENROUTER_API_KEY"),
        groq=SimpleNamespace(base_url="https://q", api_key_env="GROQ_API_KEY"),
        cerebras=SimpleNamespace(base_url="https://c", api_key_env="CEREBRAS_API_KEY"))
    settings = SimpleNamespace(llm=llm, tools=SimpleNamespace(vision=None))
    services = services_from_settings(settings)
    assert [s.label for s in services] == list(DEFAULT_MODELS)
    custom = services_from_settings(settings, ["openrouter:some/model:free", "nonsense", "unknown:model"])
    assert [(s.service, s.model, s.base_url) for s in custom] == [("openrouter", "some/model:free", "https://o")]
