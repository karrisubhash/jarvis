"""Live accuracy check: the real model on real prompts with harmless stub tools.

It measures what matters for "accurate, precise, efficient": did the model pick the right tool
with the right arguments on its first decision, how many model calls and tokens did that cost,
how long did it take, and how often did a call fall back to a smaller model. No tool runs, so
nothing on the computer is clicked, typed or sent.

It spends free-tier tokens, so calls are paced to stay under the per-minute limit.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

import yaml

from app.agent.brain import Agent
from app.agent.cancellation import CancelToken
from app.agent.executor import ToolExecutor
from app.config.settings import Settings
from app.llm.base import LLMError, LLMProvider, LLMResponse, Message, ToolSpec
from app.security.permissions import PermissionPolicy
from app.security.risk import RiskLevel
from app.tools.base import Tool, ToolResult
from app.tools.registry import ToolRegistry, build_default_registry

log = logging.getLogger("jarvis.eval")

CASES_FILE = Path(__file__).with_name("cases_live.yaml")
_WINDOW_S = 60.0


def load_cases(path: Path = CASES_FILE) -> list[dict[str, Any]]:
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("cases", [])


# -- stub tools ----------------------------------------------------------------------------------

def _stub_result(name: str, args: dict[str, Any]) -> ToolResult:
    a = {k: v for k, v in args.items() if v is not None}
    app = a.get("application", "the app")
    table: dict[str, Callable[[], ToolResult]] = {
        "open_application": lambda: ToolResult.success(f"{app} is open.", verified=True, focused=True),
        "close_application": lambda: ToolResult.success(f"{app} was closed."),
        "is_application_running": lambda: ToolResult.success(f"{app} is running."),
        "type_text": lambda: ToolResult.success(f"Typed {len(str(a.get('text', '')))} characters into {app}."),
        "press_keys": lambda: ToolResult.success(f"Pressed {a.get('keys', 'the keys')} in {app}."),
        "open_website": lambda: ToolResult.success("Opened the page in the browser."),
        "open_settings": lambda: ToolResult.success("Opened Settings."),
        "system_control": lambda: ToolResult.success(
            f"Volume is {a['level']}%." if a.get("action") == "set_volume" else "Done."),
        "system_info": lambda: ToolResult.success(
            "It is 16:33 on Tuesday 17 November." if a.get("category") == "time"
            else "Battery is 89% and discharging."),
        "web": lambda: ToolResult(True, f"Results for {a.get('query') or a.get('url') or a.get('queries')}: "
                                        "1) Weather today: 31 degrees C, sunny, humidity 55 percent. "
                                        "2) Forecast: light haze through the evening.", untrusted=True),
        "weather": lambda: ToolResult.success("31 degrees Celsius, sunny, humidity 55 percent."),
        "play_media": lambda: ToolResult.success("Playing the top YouTube result."),
        "files": lambda: ToolResult.success("Done. The file is on the Desktop."),
        "run_command": lambda: ToolResult(True, "IPv4 Address . . . : 192.168.1.23", untrusted=True),
        "email": lambda: ToolResult(True, "2 unread: 1) Priya - Lunch tomorrow? 2) GitHub - New sign-in.",
                                    untrusted=True),
        "whatsapp": lambda: ToolResult.success("Message sent."),
        "screen": lambda: ToolResult(True, "Window 'Chrome': address bar, tabs, a page titled GeeksforGeeks.",
                                     untrusted=True),
        "memory": lambda: (ToolResult.success("I remember: sister's birthday is on 4 March.")
                           if a.get("action") == "search" else ToolResult.success("Saved.")),
        "calendar": lambda: ToolResult(True, "Tomorrow you have 2 events: 10 AM Standup; 4 PM Dentist.",
                                       untrusted=True),
        "lookup": lambda: ToolResult(True, "Infosys Limited (INFY.NS, NSE): 1,156.00 rupees, down 1.76 percent "
                                           "today.", untrusted=True),
        "calculate": lambda: ToolResult.success("5000 INR is about 56.40 USD."),
        "chance": lambda: ToolResult.success("Heads."),
        "contacts": lambda: ToolResult.success("Chandu: +91 98765 43210."),
    }
    return table.get(name, lambda: ToolResult.success("Done."))()


def stub_registry(real: ToolRegistry) -> ToolRegistry:
    """The real tools' names, descriptions and schemas (what the model sees), with no effects.
    `more_tools` stays real: it only reports which tool group to offer next."""
    stubbed = ToolRegistry()
    for tool in real:
        if tool.name == "more_tools":
            stubbed.register(tool)
            continue

        def execute(self, args, ctx, _name=tool.name):
            return _stub_result(_name, args.model_dump())

        stubbed.register(type(f"Stub_{tool.name}", (Tool,), {
            "name": tool.name, "description": tool.description, "risk_level": RiskLevel.READ_ONLY,
            "Args": tool.Args, "execute": execute, "parallel_safe": tool.parallel_safe})())
    return stubbed


class _Approve:
    def confirm(self, request) -> bool:  # stub tools change nothing, so there is nothing to refuse
        return True


# -- measuring wrapper ---------------------------------------------------------------------------

@dataclass
class Call:
    tools: list[dict[str, Any]]
    model: str
    provider: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    stamp: float = 0.0


class Recorder(LLMProvider):
    """Wraps the real provider (or chain) and notes every model call."""

    name = "recorder"

    def __init__(self, inner: LLMProvider):
        self.inner = inner
        self.calls: list[Call] = []
        self.history: list[Call] = []   # across cases, for pacing

    def describe(self) -> str:
        return self.inner.describe()

    def generate(self, system: str, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> LLMResponse:
        response = self.inner.generate(system, messages, tools)
        call = Call(tools=[{"name": c.name, "arguments": c.arguments} for c in response.tool_calls],
                    model=response.model, provider=response.provider,
                    input_tokens=response.usage.get("input_tokens", 0),
                    output_tokens=response.usage.get("output_tokens", 0),
                    latency_ms=response.latency_ms, stamp=time.monotonic())
        self.calls.append(call)
        self.history.append(call)
        return response

    def tokens_in_window(self, now: float) -> int:
        return sum(c.input_tokens + c.output_tokens for c in self.history if now - c.stamp < _WINDOW_S)

    def oldest_in_window(self, now: float) -> float:
        stamps = [c.stamp for c in self.history if now - c.stamp < _WINDOW_S]
        return min(stamps) if stamps else now


# -- scoring -------------------------------------------------------------------------------------

@dataclass
class CaseResult:
    id: str
    say: str
    passed: bool
    problems: list[str] = field(default_factory=list)
    reply: str = ""
    rounds: int = 0
    tools: list[str] = field(default_factory=list)
    tokens: int = 0
    latency_ms: int = 0
    models: list[str] = field(default_factory=list)


def score(case: dict[str, Any], calls: list[Call], reply: str) -> list[str]:
    problems: list[str] = []
    all_tools = [t for c in calls for t in c.tools]
    first_round = calls[0].tools if calls else []
    names = [t["name"] for t in all_tools]

    if case.get("none") and names:
        problems.append(f"called tools {sorted(set(names))} but should answer directly")
    if case.get("first"):
        first = first_round[0]["name"] if first_round else None
        if first not in case["first"]:
            problems.append(f"first tool {first!r}, wanted one of {case['first']}")
    for tool in case.get("must_call", []):
        if tool not in names:
            problems.append(f"never called {tool}")
    for tool, needles in (case.get("args") or {}).items():
        blobs = [json.dumps(t["arguments"], ensure_ascii=False).lower() for t in all_tools if t["name"] == tool]
        if not blobs:
            if tool not in case.get("must_call", []):
                problems.append(f"never called {tool}")
            continue
        for needle in needles:
            if not any(str(needle).lower() in b for b in blobs):
                problems.append(f"{tool} arguments lack {needle!r}")
    if case.get("max_rounds") and len(calls) > case["max_rounds"]:
        problems.append(f"{len(calls)} model calls (limit {case['max_rounds']})")
    words = len(reply.split())
    if words > case.get("max_words", 35):
        problems.append(f"reply is {words} words (limit {case.get('max_words', 35)})")
    low = reply.lower()
    for needle in case.get("reply_has", []):
        if needle.lower() not in low:
            problems.append(f"reply lacks {needle!r}")
    for needle in case.get("reply_lacks", []):
        if needle.lower() in low:
            problems.append(f"reply contains {needle!r}")
    return problems


# -- runner --------------------------------------------------------------------------------------

def run_live(settings: Settings, only: str | None = None, out: Callable[[str], None] = print,
             token_budget: int = 800, sleep: Callable[[float], None] = time.sleep) -> int:
    from app.llm.factory import create_provider

    cases = load_cases()
    if only and only != "all":
        wanted = {x.strip() for x in only.split(",")}
        cases = [c for c in cases if c["id"] in wanted]
    elif not only:
        cases = [c for c in cases if c.get("default")]
    if not cases:
        out("No matching cases.")
        return 1

    recorder = Recorder(create_provider(settings.llm))
    registry = stub_registry(build_default_registry(settings))
    cancel = CancelToken()
    executor = ToolExecutor(registry, PermissionPolicy(), _Approve(), cancel, None, settings.tools.default_timeout_s)
    agent = Agent(recorder, registry, executor, settings, cancel, None, None, None)

    out(f"Live check: {len(cases)} cases on {recorder.describe()}  (tools are stubs; nothing runs)")
    results: list[CaseResult] = []
    for case in cases:
        # Stay under the per-minute token limit: wait until the last minute has room.
        while recorder.tokens_in_window(time.monotonic()) > token_budget:
            now = time.monotonic()
            sleep(max(1.0, _WINDOW_S - (now - recorder.oldest_in_window(now)) + 0.5))
        agent.reset_conversation()
        for earlier in case.get("before", []):  # earlier requests of the same conversation (not scored)
            try:
                agent.handle(earlier)
            except LLMError:
                pass
        recorder.calls = []
        started = time.perf_counter()
        try:
            reply = agent.handle(case["say"], ambient=bool(case.get("ambient"))).text
            error = ""
        except LLMError as exc:  # the agent maps these itself; kept as a safety net
            reply, error = "", f"model error: {exc}"
        calls = list(recorder.calls)
        problems = ([error] if error else []) + score(case, calls, reply)
        result = CaseResult(
            id=case["id"], say=case["say"], passed=not problems, problems=problems, reply=reply,
            rounds=len(calls), tools=[t["name"] for c in calls for t in c.tools],
            tokens=sum(c.input_tokens + c.output_tokens for c in calls),
            latency_ms=int((time.perf_counter() - started) * 1000), models=[c.model for c in calls])
        results.append(result)
        mark = "PASS" if result.passed else "FAIL"
        out(f"  {mark} {case['id']:<20} {result.rounds} calls {result.tokens:>5} tok {result.latency_ms:>5} ms  "
            f"tools={result.tools or '-'}")
        for problem in problems:
            out(f"         - {problem}")
        if not result.passed and reply:
            out(f"         reply: {reply[:140]}")

    passed = sum(r.passed for r in results)
    calls_total = sum(r.rounds for r in results) or 1
    primary = settings.llm.groq.model if settings.llm.provider == "groq" else settings.llm.provider
    small = sum(1 for r in results for m in r.models if primary not in m)
    summary = {
        "passed": passed, "total": len(results), "tokens": sum(r.tokens for r in results),
        "tokens_per_call": round(sum(r.tokens for r in results) / calls_total),
        "calls": calls_total, "calls_on_fallback_model": small,
        "median_latency_ms": sorted(r.latency_ms for r in results)[len(results) // 2],
    }
    out(f"\n  {passed}/{len(results)} passed; {summary['calls']} model calls, {summary['tokens']} tokens "
        f"({summary['tokens_per_call']}/call), {small} calls on a fallback model, "
        f"median {summary['median_latency_ms']} ms")

    previous = _latest_previous(settings.log_dir)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = settings.log_dir / f"eval-live-{stamp}.json"
    try:
        path.write_text(json.dumps({"summary": summary, "cases": [asdict(r) for r in results]}, indent=2),
                        encoding="utf-8")
        out(f"  saved {path}")
    except OSError as exc:
        out(f"  could not save the scorecard: {exc}")
    if previous:
        before = previous["summary"]
        out(f"  previous run: {before['passed']}/{before['total']} passed, {before['tokens_per_call']} tokens/call, "
            f"{before['calls_on_fallback_model']} fallback calls")
    return 0 if passed == len(results) else 1


def _latest_previous(log_dir: Path) -> dict[str, Any] | None:
    files = sorted(log_dir.glob("eval-live-*.json"))
    if not files:
        return None
    try:
        return json.loads(files[-1].read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
