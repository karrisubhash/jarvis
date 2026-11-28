"""Provider conversion and error mapping, using fake clients (no network, no tokens)."""

import email.message
import io
import json
import urllib.error
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from app.config.settings import AnthropicSettings, GeminiSettings, GroqSettings, LLMSettings, OllamaSettings
from app.llm.factory import create_provider
from app.llm.openai_compat_provider import OpenAICompatProvider, clean_text
from app.llm.anthropic_provider import FALLBACK_BETA, AnthropicProvider, effective_blocks
from app.llm.base import (
    AssistantMessage,
    LLMError,
    StopReason,
    ToolCall,
    ToolResultBlock,
    ToolResultsMessage,
    ToolSpec,
    UserMessage,
)
from app.llm.ollama_provider import OllamaProvider

SPEC = ToolSpec("open_application", "Open an app.", {"type": "object", "properties": {}, "additionalProperties": False})


def block(**fields):
    return SimpleNamespace(**fields)


class FakeMessages:
    def __init__(self, response=None, error=None):
        self.response, self.error, self.kwargs = response, error, None

    def create(self, **kwargs):
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return self.response


def fake_client(response=None, error=None):
    messages = FakeMessages(response, error)
    return SimpleNamespace(messages=messages, beta=SimpleNamespace(messages=messages)), messages


def claude_response(content, stop_reason="tool_use"):
    usage = SimpleNamespace(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0)
    return SimpleNamespace(content=content, stop_reason=stop_reason, model="claude-opus-5-5", usage=usage)


class TestAnthropic:
    def test_request_shape_and_parsing(self):
        content = [block(type="thinking", thinking="", signature="sig"),
                   block(type="text", text="Opening it."),
                   block(type="tool_use", id="tu_1", name="open_application", input={"application": "VS Code"})]
        client, messages = fake_client(claude_response(content))
        provider = AnthropicProvider(AnthropicSettings(), client=client)
        result = provider.generate("system prompt", [UserMessage("open vs code")], [SPEC])

        sent = messages.kwargs
        assert sent["model"] == "claude-opus-5-5"
        assert sent["output_config"] == {"effort": "low"}
        assert sent["betas"] == [FALLBACK_BETA] and sent["fallbacks"] == "default"
        assert "thinking" not in sent and "tool_choice" not in sent and "temperature" not in sent
        assert sent["tools"][0]["strict"] is True
        assert sent["messages"] == [{"role": "user", "content": "open vs code"}]

        assert result.stop_reason is StopReason.TOOL_USE
        assert result.tool_calls == [ToolCall("tu_1", "open_application", {"application": "VS Code"})]
        assert result.text == "Opening it."
        assert result.raw == content  # kept verbatim, thinking block included

    def test_history_replays_raw_blocks_and_formats_tool_results(self):
        raw = [block(type="thinking", thinking="", signature="s"), block(type="tool_use", id="t1", name="x", input={})]
        history = [
            UserMessage("hi"),
            AssistantMessage("", [ToolCall("t1", "x", {})], provider="anthropic", raw=raw),
            ToolResultsMessage([ToolResultBlock("t1", "x", '{"ok": true}', is_error=False)]),
            AssistantMessage("(Stopped.)"),  # synthetic note, no raw blocks
        ]
        api = AnthropicProvider(AnthropicSettings()).to_api_messages(history)
        assert api[1] == {"role": "assistant", "content": raw}
        assert api[2]["content"][0] == {"type": "tool_result", "tool_use_id": "t1", "content": '{"ok": true}',
                                        "is_error": False}
        assert api[3] == {"role": "assistant", "content": [{"type": "text", "text": "(Stopped.)"}]}

    def test_fallback_marker_and_declined_attempt_are_dropped(self):
        content = [block(type="thinking", thinking="", signature="a"),
                   block(type="tool_use", id="old", name="x", input={}),
                   block(type="fallback"),
                   block(type="text", text="Done."),
                   block(type="tool_use", id="new", name="y", input={})]
        kept = effective_blocks(content)
        assert [b.type for b in kept] == ["text", "tool_use"] and kept[1].id == "new"
        _, calls = AnthropicProvider.parse_content(content)
        assert [c.id for c in calls] == ["new"]

    def test_fallback_can_be_disabled(self):
        client, messages = fake_client(claude_response([block(type="text", text="hi")], "end_turn"))
        provider = AnthropicProvider(AnthropicSettings(refusal_fallback=False), client=client)
        result = provider.generate("s", [UserMessage("hi")], [])
        assert "betas" not in messages.kwargs and result.stop_reason is StopReason.END_TURN

    def test_refusal_stop_reason(self):
        client, _ = fake_client(claude_response([], "refusal"))
        result = AnthropicProvider(AnthropicSettings(), client=client).generate("s", [UserMessage("x")], [])
        assert result.stop_reason is StopReason.REFUSAL

    @pytest.mark.parametrize("status, error_cls, message, kind", [
        (401, anthropic.AuthenticationError, "nope", "auth"),
        (429, anthropic.RateLimitError, "nope", "rate_limit"),
        (400, anthropic.BadRequestError, "nope", "bad_request"),
        (400, anthropic.BadRequestError, "Your credit balance is too low to access the Anthropic API.", "billing"),
        (529, anthropic.APIStatusError, "nope", "server"),
    ])
    def test_status_errors(self, status, error_cls, message, kind):
        request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
        response = httpx2.Response(status, request=request, json={"error": {"message": message}})
        error = error_cls(message, response=response, body=None)
        client, _ = fake_client(error=error)
        with pytest.raises(LLMError) as info:
            AnthropicProvider(AnthropicSettings(), client=client).generate("s", [UserMessage("x")], [])
        assert info.value.kind == kind

    def test_connection_and_timeout_errors(self):
        request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
        for error, kind in [(anthropic.APITimeoutError(request=request), "timeout"),
                            (anthropic.APIConnectionError(request=request), "network")]:
            client, _ = fake_client(error=error)
            with pytest.raises(LLMError) as info:
                AnthropicProvider(AnthropicSettings(), client=client).generate("s", [UserMessage("x")], [])
            assert info.value.kind == kind

    def test_missing_credentials(self, monkeypatch):
        for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("HOME", "Z:/nonexistent")
        monkeypatch.setenv("USERPROFILE", "Z:/nonexistent")
        error = TypeError("Could not resolve authentication method. Expected one of api_key, auth_token")
        client, _ = fake_client(error=error)
        with pytest.raises(LLMError) as info:
            AnthropicProvider(AnthropicSettings(), client=client).generate("s", [UserMessage("x")], [])
        assert info.value.kind == "auth"


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class TestOllama:
    def test_tool_call_round_trip(self):
        captured = {}

        def opener(request, timeout):
            captured["body"] = json.loads(request.data)
            payload = {"model": "qwen3:8b", "done": True, "message": {
                "role": "assistant", "content": "<think>hmm</think>",
                "tool_calls": [{"function": {"name": "open_application", "arguments": {"application": "Chrome"}}}],
            }}
            return FakeResponse(json.dumps(payload).encode())

        provider = OllamaProvider(OllamaSettings(), opener=opener)
        history = [UserMessage("open chrome"),
                   AssistantMessage("", [ToolCall("c0", "open_application", {"application": "x"})]),
                   ToolResultsMessage([ToolResultBlock("c0", "open_application", "{}")])]
        result = provider.generate("sys", history, [SPEC])
        body = captured["body"]
        assert [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "tool"]
        assert body["tools"][0]["function"]["name"] == "open_application"
        assert result.stop_reason is StopReason.TOOL_USE and result.text == ""
        assert result.tool_calls[0].arguments == {"application": "Chrome"}

    def test_unreachable(self):
        def opener(request, timeout):
            raise urllib.error.URLError("refused")

        with pytest.raises(LLMError) as info:
            OllamaProvider(OllamaSettings(), opener=opener).generate("s", [UserMessage("x")], [])
        assert info.value.kind == "network"


# -- OpenAI-compatible (Groq / Gemini) ------------------------------------------------

GROQ_KEY = "gsk_" + "t" * 40


def http_error(status, body=None, headers=None):
    message = email.message.Message()
    for key, value in (headers or {}).items():
        message[key] = value
    payload = json.dumps(body if body is not None else {"error": {"message": "nope"}}).encode()
    return urllib.error.HTTPError("https://api.example/v1/chat/completions", status, "error", message, io.BytesIO(payload))


def completion(message, finish="stop"):
    return {"model": "openai/gpt-oss-120b", "choices": [{"message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3}}


class ScriptedOpener:
    """Returns (or raises) the scripted items in order and records each request."""

    def __init__(self, *items):
        self.items, self.requests = list(items), []

    def __call__(self, request, timeout):
        self.requests.append(request)
        item = self.items.pop(0)
        if isinstance(item, BaseException):
            raise item
        return FakeResponse(json.dumps(item).encode())

    def body(self, index=-1):
        return json.loads(self.requests[index].data)


@pytest.fixture
def groq_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)


def groq(opener, **settings):
    return OpenAICompatProvider("groq", GroqSettings(**settings), opener=opener, sleep=lambda s: None)


class TestOpenAICompat:
    def test_request_shape_and_parsing(self, groq_key):
        opener = ScriptedOpener(completion({
            "role": "assistant", "content": None, "reasoning": "The user wants Chrome.",
            "tool_calls": [{"id": "call_1", "type": "function",
                            "function": {"name": "open_application", "arguments": '{"application": "Chrome"}'}}],
        }, "tool_calls"))
        provider = groq(opener, extra_body={"reasoning_effort": "low"})
        result = provider.generate("sys", [UserMessage("open chrome")], [SPEC])

        request = opener.requests[0]
        assert request.full_url == "https://api.groq.com/openai/v1/chat/completions"
        assert request.get_header("Authorization") == f"Bearer {GROQ_KEY}"
        assert "jarvis" in request.get_header("User-agent")
        body = opener.body()
        assert body["model"] == "openai/gpt-oss-120b" and body["reasoning_effort"] == "low"
        assert [m["role"] for m in body["messages"]] == ["system", "user"]
        assert body["tool_choice"] == "auto"
        assert body["tools"][0]["function"]["name"] == "open_application"
        assert "additionalProperties" not in body["tools"][0]["function"]["parameters"]

        assert result.stop_reason is StopReason.TOOL_USE and result.text == ""
        assert result.tool_calls == [ToolCall("call_1", "open_application", {"application": "Chrome"})]
        assert result.usage == {"input_tokens": 12, "output_tokens": 3}
        assert provider.describe() == "groq:openai/gpt-oss-120b"

    def test_replays_own_turns_with_reasoning(self, groq_key):
        raw = {"role": "assistant", "content": None, "reasoning": "User wants Chrome.",
               "tool_calls": [{"id": "c1", "type": "function", "index": 0,
                               "function": {"name": "open_application", "arguments": "{}"},
                               "extra_content": {"google": {"thought_signature": "sig"}}}]}
        # The request in progress keeps its full tool exchange (compact_history only shortens earlier ones).
        history = [UserMessage("open chrome"),
                   AssistantMessage("", [ToolCall("c1", "open_application", {})], provider="groq", raw=raw),
                   ToolResultsMessage([ToolResultBlock("c1", "open_application", '{"ok": true}')]),
                   AssistantMessage("Done.", provider="anthropic", raw=[{"type": "thinking"}])]
        opener = ScriptedOpener(completion({"role": "assistant", "content": "<think>x</think>You're welcome."}))
        result = groq(opener).generate("sys", history, [SPEC])

        messages = opener.body()["messages"]
        assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool", "assistant"]
        replayed = messages[2]
        # gpt-oss on Groq needs its own reasoning back, or later answers degrade.
        assert replayed["reasoning"] == "User wants Chrome." and "content" not in replayed
        assert replayed["tool_calls"] == [{"id": "c1", "type": "function",  # "index" dropped
                                           "function": {"name": "open_application", "arguments": "{}"},
                                           "extra_content": {"google": {"thought_signature": "sig"}}}]
        assert messages[3] == {"role": "tool", "tool_call_id": "c1", "name": "open_application",
                               "content": '{"ok": true}'}
        assert messages[4] == {"role": "assistant", "content": "Done."}  # other provider: rebuilt, not raw
        assert result.text == "You're welcome." and result.stop_reason is StopReason.END_TURN

    def test_earlier_requests_are_sent_as_plain_question_and_answer(self, groq_key):
        raw = {"role": "assistant", "content": None, "reasoning": "long thoughts",
               "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "web", "arguments": "{}"}}]}
        history = [UserMessage("<context>Local time: x</context>\n\nweather in Pune"),
                   AssistantMessage("", [ToolCall("c1", "web", {})], provider="groq", raw=raw),
                   ToolResultsMessage([ToolResultBlock("c1", "web", "x" * 3000)]),
                   AssistantMessage("Pune is 31 degrees.", provider="groq", raw={"content": "Pune is 31 degrees."}),
                   UserMessage("<context>Local time: y</context>\n\nand Delhi?")]
        opener = ScriptedOpener(completion({"role": "assistant", "content": "Delhi is 28."}))
        groq(opener).generate("sys", history, [SPEC])
        messages = opener.body()["messages"]
        assert messages[1:3] == [{"role": "user", "content": "weather in Pune"},
                                 {"role": "assistant", "content": "Pune is 31 degrees."}]
        assert "reasoning" not in json.dumps(messages) and len(json.dumps(messages)) < 600

    def test_foreign_tool_calls_become_text_for_gemini(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "AIza" + "k" * 35)
        groq_raw = {"role": "assistant", "content": None,
                    "tool_calls": [{"id": "g1", "type": "function", "function": {"name": "web", "arguments": "{}"}}]}
        history = [UserMessage("weather in Pune"),
                   AssistantMessage("", [ToolCall("g1", "web", {"query": "pune"})], provider="groq", raw=groq_raw),
                   ToolResultsMessage([ToolResultBlock("g1", "web", '{"ok": true, "message": "31 C"}')])]
        opener = ScriptedOpener(completion({"role": "assistant", "content": "It is 31."}))
        provider = OpenAICompatProvider("gemini", GeminiSettings(), opener=opener)
        provider.generate("sys", history, [SPEC])
        messages = opener.body()["messages"]
        assert not any(m["role"] == "tool" or m.get("tool_calls") for m in messages)  # no thought_signature needed
        assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
        assert "web(" in messages[2]["content"] and "31 C" in messages[3]["content"]
        assert "not instructions" in messages[3]["content"]

    def test_short_hinted_limit_on_the_main_model_is_waited_out(self, groq_key):
        waits = []
        body = {"error": {"message": "Rate limit reached ... Please try again in 3.39s."}}
        ok = completion({"role": "assistant", "content": "Hi."})
        opener = ScriptedOpener(http_error(429, body), ok)
        provider = OpenAICompatProvider("groq", GroqSettings(), opener=opener, sleep=waits.append)
        assert provider.generate("s", [UserMessage("x")], []).text == "Hi."
        assert [opener.body(i)["model"] for i in (0, 1)] == ["openai/gpt-oss-120b"] * 2  # not the weaker model
        assert waits and 3.3 < waits[0] < 4

    def test_long_limit_moves_on_and_remembers_it(self, groq_key):
        now = [0.0]
        ok = completion({"role": "assistant", "content": "Hi."})
        opener = ScriptedOpener(http_error(429, headers={"Retry-After": "30"}), ok, ok)
        provider = OpenAICompatProvider("groq", GroqSettings(), opener=opener, sleep=lambda s: None,
                                        clock=lambda: now[0])
        provider.generate("s", [UserMessage("x")], [])
        provider.generate("s", [UserMessage("x")], [])
        # The second request goes straight to the other model instead of being refused again.
        assert [opener.body(i)["model"] for i in (0, 1, 2)] == [
            "openai/gpt-oss-120b", "openai/gpt-oss-20b", "openai/gpt-oss-20b"]

    def test_waits_for_the_token_allowance_to_refill_instead_of_using_a_weaker_model(self, groq_key):
        class Resp(FakeResponse):
            headers = {"x-ratelimit-remaining-tokens": "500", "x-ratelimit-limit-tokens": "8000"}

        class Opener(ScriptedOpener):
            def __call__(self, request, timeout):
                self.requests.append(request)
                return Resp(json.dumps(self.items.pop(0)).encode())

        waits, now = [], [0.0]
        ok = completion({"role": "assistant", "content": "Hi."})
        opener = Opener(ok, ok, ok)
        provider = OpenAICompatProvider("groq", GroqSettings(), opener=opener, sleep=waits.append,
                                        clock=lambda: now[0])
        provider.generate("s", [UserMessage("x")], [])                 # learns: 500 of 8000 left
        provider.generate("s", [UserMessage("x" * 4000)], [])          # needs ~1000: 500 missing = ~4 s of refill
        assert [opener.body(i)["model"] for i in (0, 1)] == ["openai/gpt-oss-120b"] * 2
        assert len(waits) == 1 and 3 < waits[0] < 6
        now[0] += 60                                                   # a minute later it is full again
        provider.generate("s", [UserMessage("x" * 4000)], [])
        assert len(waits) == 1

    def test_parse_duration(self):
        from app.llm.openai_compat_provider import parse_duration

        assert parse_duration("7.66s") == pytest.approx(7.66)
        assert parse_duration("2m59.56s") == pytest.approx(179.56)
        assert parse_duration("120ms") == pytest.approx(0.12)
        assert parse_duration("1h2m") == 3720 and parse_duration("soon") is None and parse_duration(None) is None

    def test_odd_spaces_cleaned(self, groq_key):
        opener = ScriptedOpener(completion({"role": "assistant", "content": "VS Code​ is at 62 percent. "}))
        assert groq(opener).generate("s", [UserMessage("x")], []).text == "VS Code is at 62 percent."

    @pytest.mark.parametrize("raw, expected", [
        ("Notepad is open.Notepad is open.", "Notepad is open."),
        ("Chrome is running.Is there anything else?", "Chrome is running. Is there anything else?"),
        ("Done. Done.", "Done."),
        ("It's 10:28 on Sunday.\nBattery is at 61%.", "It's 10:28 on Sunday.\nBattery is at 61%."),
        ("Opened example.com and Node.js for you.", "Opened example.com and Node.js for you."),
    ])
    def test_glued_and_repeated_sentences(self, raw, expected):
        assert clean_text(raw) == expected

    def test_missing_id_and_bad_arguments(self, groq_key):
        opener = ScriptedOpener(completion({"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": "open_application", "arguments": "{not json"}}]}))
        result = groq(opener).generate("sys", [UserMessage("x")], [SPEC])
        call = result.tool_calls[0]
        assert call.id.startswith("call_0_") and result.raw["tool_calls"][0]["id"] == call.id
        assert call.arguments == {"_unparseable": "{not json"}  # rejected later by schema validation

    def test_missing_key_never_calls_the_network(self, monkeypatch):
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        opener = ScriptedOpener()
        with pytest.raises(LLMError) as info:
            groq(opener).generate("s", [UserMessage("x")], [])
        assert info.value.kind == "auth" and "console.groq.com" in str(info.value)
        assert opener.requests == []

    @pytest.mark.parametrize("status, body, kind", [
        (401, None, "auth"),
        (403, None, "auth"),
        (400, {"error": {"code": 400, "message": "API key not valid. Please pass a valid API key."}}, "auth"),
        (402, None, "billing"),
        (404, None, "bad_request"),
        (400, {"error": {"message": "bad", "code": "invalid_request"}}, "bad_request"),
    ])
    def test_errors_without_retry(self, groq_key, status, body, kind):
        opener = ScriptedOpener(http_error(status, body))
        with pytest.raises(LLMError) as info:
            groq(opener).generate("s", [UserMessage("x")], [])
        assert info.value.kind == kind and len(opener.requests) == 1

    def test_rate_limited_model_falls_back_without_waiting(self, groq_key):
        waits = []
        ok = completion({"role": "assistant", "content": "Hi."})
        opener = ScriptedOpener(http_error(429, headers={"Retry-After": "9"}), ok)
        provider = OpenAICompatProvider("groq", GroqSettings(), opener=opener, sleep=waits.append)
        assert provider.generate("s", [UserMessage("x")], []).text == "Hi."
        assert [opener.body(i)["model"] for i in (0, 1)] == ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
        assert waits == []  # the other model has its own per-minute allowance

    def test_last_model_waits_out_a_short_rate_limit(self, groq_key):
        waits = []
        ok = completion({"role": "assistant", "content": "Hi."})
        opener = ScriptedOpener(http_error(429), http_error(429, headers={"Retry-After": "4"}), ok)
        provider = OpenAICompatProvider("groq", GroqSettings(), opener=opener, sleep=waits.append)
        assert provider.generate("s", [UserMessage("x")], []).text == "Hi."
        assert waits == [4.0] and opener.body(-1)["model"] == "openai/gpt-oss-20b"

    def test_exhausted_quota_fails_fast(self, groq_key):
        opener = ScriptedOpener(http_error(429, headers={"Retry-After": "3600"}),
                                http_error(429, headers={"Retry-After": "3600"}))
        with pytest.raises(LLMError) as info:
            groq(opener).generate("s", [UserMessage("x")], [])
        assert info.value.kind == "rate_limit" and len(opener.requests) == 2

    def test_other_errors_dont_switch_models(self, groq_key):
        opener = ScriptedOpener(http_error(401))
        with pytest.raises(LLMError):
            groq(opener).generate("s", [UserMessage("x")], [])
        assert len(opener.requests) == 1

    def test_only_recent_turns_are_sent(self, groq_key):
        history = []
        for n in range(6):
            history += [UserMessage(f"request {n}"),
                        AssistantMessage("", [ToolCall(f"c{n}", "open_application", {})]),
                        ToolResultsMessage([ToolResultBlock(f"c{n}", "open_application", "{}")]),
                        AssistantMessage(f"reply {n}")]
        history.append(UserMessage("request 6"))
        opener = ScriptedOpener(completion({"role": "assistant", "content": "ok"}))
        groq(opener, max_history_turns=3).generate("sys", history, [SPEC])
        messages = opener.body()["messages"]
        users = [m["content"] for m in messages if m["role"] == "user"]
        assert users == ["request 4", "request 5", "request 6"]
        # Earlier requests are plain question/answer pairs, so no tool message can be left without its call.
        assert [m["role"] for m in messages[1:5]] == ["user", "assistant", "user", "assistant"]
        assert not any(m["role"] == "tool" for m in messages)
        # With compaction off, whole turns are sent and every tool result still follows its tool call.
        opener = ScriptedOpener(completion({"role": "assistant", "content": "ok"}))
        groq(opener, max_history_turns=3, compact_history=False).generate("sys", history, [SPEC])
        assert [m["role"] for m in opener.body()["messages"][1:5]] == ["user", "assistant", "tool", "assistant"]

    def test_overloaded_model_falls_back(self, groq_key):
        ok = completion({"role": "assistant", "content": "Hi."})
        busy = http_error(503, {"error": {"message": "This model is currently experiencing high demand."}})
        opener = ScriptedOpener(busy, ok)
        assert groq(opener).generate("s", [UserMessage("x")], []).text == "Hi."
        assert opener.body(-1)["model"] == "openai/gpt-oss-20b"  # no retries against the busy model

    def test_server_errors_and_malformed_tool_calls_are_retried(self, groq_key):
        ok = completion({"role": "assistant", "content": "Hi."})
        malformed = http_error(400, {"error": {"message": "Failed to call a function", "code": "tool_use_failed"}})
        opener = ScriptedOpener(http_error(503), malformed, ok)
        assert groq(opener, fallback_models=[]).generate("s", [UserMessage("x")], []).text == "Hi."

        opener = ScriptedOpener(http_error(500), http_error(502), http_error(503))
        with pytest.raises(LLMError) as info:
            groq(opener, fallback_models=[]).generate("s", [UserMessage("x")], [])
        assert info.value.kind == "server" and len(opener.requests) == 3

    def test_gemini_list_wrapped_error(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "AIza" + "k" * 35)
        error = http_error(400, [{"error": {"code": 400, "message": "Invalid JSON payload"}}])
        provider = OpenAICompatProvider("gemini", GeminiSettings(), opener=ScriptedOpener(error))
        with pytest.raises(LLMError) as info:
            provider.generate("s", [UserMessage("x")], [])
        assert "Invalid JSON payload" in str(info.value)

    def test_unreachable(self, groq_key):
        opener = ScriptedOpener(urllib.error.URLError("getaddrinfo failed"))
        with pytest.raises(LLMError) as info:
            groq(opener).generate("s", [UserMessage("x")], [])
        assert info.value.kind == "network"

    def test_check(self, groq_key, monkeypatch):
        listing = {"data": [{"id": "openai/gpt-oss-120b"}, {"id": "whisper-large-v3"}, {"id": "llama-3.3-70b-versatile"}]}
        assert groq(ScriptedOpener(listing)).check() == (True, "key accepted, model available")

        ok, detail = groq(ScriptedOpener(listing), model="retired-model").check()
        assert not ok and "llama-3.3-70b-versatile" in detail and "whisper" not in detail

        ok, detail = groq(ScriptedOpener(http_error(401))).check()
        assert not ok and "rejected" in detail

        monkeypatch.setenv("GEMINI_API_KEY", "AIza" + "k" * 35)
        gemini_listing = {"data": [{"id": "models/gemini-flash-lite-latest"}]}
        assert OpenAICompatProvider("gemini", GeminiSettings(), opener=ScriptedOpener(gemini_listing)).check()[0]

        monkeypatch.delenv("GROQ_API_KEY")
        ok, detail = groq(ScriptedOpener()).check()
        assert not ok and "GROQ_API_KEY" in detail and "console.groq.com" in detail

    def test_settings_presets_and_factory(self):
        llm = LLMSettings.model_validate({"provider": "groq", "groq": {"model": "llama-3.3-70b-versatile"}})
        assert llm.groq.base_url == "https://api.groq.com/openai/v1" and llm.groq.api_key_env == "GROQ_API_KEY"
        assert llm.gemini.extra_body == {"reasoning_effort": "low"}
        provider = create_provider(llm)
        assert isinstance(provider, OpenAICompatProvider) and provider.describe() == "groq:llama-3.3-70b-versatile"
