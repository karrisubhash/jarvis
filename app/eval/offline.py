"""Offline accuracy checks: no model, no network, nothing touches the desktop.

Each case in cases_offline.yaml states what Jarvis SHOULD do with a phrase (taken from real
logs). The runner calls the real code - quick path, tool router, confirmation parser,
transcript clean-up, voice control phrases, background-speech filter - and reports which cases
pass, so a change that helps one phrase and breaks another shows up immediately.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

from app.config.settings import Settings

CASES_FILE = Path(__file__).with_name("cases_offline.yaml")

# Tools the quick path may use in these checks (the real registry's names, plus ones added later).
QUICK_TOOLS = {"open_application", "close_application", "is_application_running", "system_info",
               "system_control", "open_settings", "open_website", "type_text", "press_keys",
               "play_media", "weather", "web", "memory", "reminder", "lists", "calculate", "news", "briefing", "voice",
               "whatsapp", "files", "browser", "vscode"}
# Start-menu apps a typical laptop has, so results don't depend on what is installed here.
FAKE_INSTALLED_APPS = [("WhatsApp", "5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App"),
                       ("Camera", "Microsoft.WindowsCamera_8wekyb3d8bbwe!App"),
                       ("Microsoft Store", "Microsoft.WindowsStore_8wekyb3d8bbwe!App")]


@dataclass
class Outcome:
    category: str
    case: dict[str, Any]
    passed: bool
    detail: str = ""


@dataclass
class Report:
    outcomes: list[Outcome] = field(default_factory=list)

    @property
    def failures(self) -> list[Outcome]:
        return [o for o in self.outcomes if not o.passed]

    def summary(self) -> dict[str, tuple[int, int]]:
        table: dict[str, list[int]] = {}
        for o in self.outcomes:
            row = table.setdefault(o.category, [0, 0])
            row[0] += o.passed
            row[1] += 1
        return {k: (v[0], v[1]) for k, v in table.items()}


def load_cases(path: Path = CASES_FILE) -> dict[str, list[dict[str, Any]]]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


class _Env:
    """The objects the checks need, built once and only when a category asks for them."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._quick = None
        self._router = None

    @property
    def quick(self):
        if self._quick is None:
            from app.agent.quick import QuickCommands
            from app.tools.applications import AppResolver

            resolver = AppResolver(self.settings.tools.applications.catalog, start_menu_dirs=[],
                                   use_system_lookup=False, installed_apps=lambda: list(FAKE_INSTALLED_APPS))
            self._quick = QuickCommands(resolver, set(QUICK_TOOLS))
        return self._quick

    @property
    def router(self):
        if self._router is None:
            from app.agent.routing import GROUPS, ToolRouter
            from app.security.risk import RiskLevel
            from app.tools.base import Tool, ToolArgs, ToolResult
            from app.tools.registry import ToolRegistry

            registry = ToolRegistry()
            grouped = {n for names in GROUPS.values() for n in names}
            for name in sorted(grouped | {"open_application", "type_text", "system_control", "more_tools"}):
                registry.register(type(f"Stub_{name}", (Tool,), {
                    "name": name, "description": name, "risk_level": RiskLevel.READ_ONLY, "Args": ToolArgs,
                    "execute": lambda self, args, ctx: ToolResult.success("ok")})())
            self._router = ToolRouter(registry)
        return self._router


def _subset(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
    def same(a: Any, b: Any) -> bool:
        return str(a).strip().lower() == str(b).strip().lower()

    return all(k in actual and same(v, actual[k]) for k, v in expected.items())


def check_quick(env: _Env, case: dict[str, Any]) -> tuple[bool, str]:
    call = env.quick.match(case["say"])
    want = case.get("tool")
    if want is None:
        return call is None, "" if call is None else f"expected the model, got {call.name} {call.arguments}"
    if call is None:
        return False, f"expected {want}, got the model"
    ok = call.name == want and _subset(case.get("args") or {}, call.arguments)
    return ok, "" if ok else f"expected {want} {case.get('args') or ''}, got {call.name} {call.arguments}"


def check_routing(env: _Env, case: dict[str, Any]) -> tuple[bool, str]:
    groups = env.router.initial_groups(case["say"])
    missing = [g for g in case.get("needs", []) if g not in groups]
    extra = [g for g in case.get("forbids", []) if g in groups]
    ok = not missing and not extra
    return ok, "" if ok else f"offered {sorted(groups) or 'core only'}; missing {missing}, unwanted {extra}"


def _answer(text: str) -> tuple[str, bool]:
    from app.security import confirmation

    interpret = getattr(confirmation, "interpret_answer", None)
    if interpret is not None:
        result = interpret(text)
        return result.verdict, bool(result.extra)
    verdict = confirmation.parse_yes_no(text)
    return {True: "yes", False: "no", None: "unclear"}[verdict], False


def check_confirm(env: _Env, case: dict[str, Any]) -> tuple[bool, str]:
    verdict, extra = _answer(case["say"])
    ok = verdict == case["verdict"] and extra == bool(case.get("extra", False))
    return ok, "" if ok else f"got {verdict}{' + correction' if extra else ''}, wanted {case['verdict']}" \
        f"{' + correction' if case.get('extra') else ''}"


def check_transcript(env: _Env, case: dict[str, Any]) -> tuple[bool, str]:
    from app.voice import stt

    fix: Callable[..., str] | None = getattr(stt, "normalize_transcript", None)
    corrections = env.settings.voice.corrections
    fixed = fix(case["raw"], corrections) if fix else stt.apply_corrections(case["raw"], corrections)
    ok = fixed == case["fixed"]
    return ok, "" if ok else f"got {fixed!r}"


def check_control(env: _Env, case: dict[str, Any]) -> tuple[bool, str]:
    from app.voice.assistant import control_command

    got = control_command(case["say"])
    ok = got == case.get("command")
    return ok, "" if ok else f"got {got!r}"


def check_overheard(env: _Env, case: dict[str, Any]) -> tuple[bool, str]:
    from app.voice import assistant

    local = getattr(assistant, "overheard_local_verdict", None)
    if local is not None:
        got = local(case["say"])  # "ignore" | "pass" | "ask" (needs the small classifier model)
        got = "pass" if got == "ask" and case["verdict"] == "pass" else got
    else:
        got = "ignore" if assistant.looks_like_chatter(case["say"]) else "pass"
    ok = got == case["verdict"]
    return ok, "" if ok else f"got {got}"


CHECKS: dict[str, Callable[[_Env, dict[str, Any]], tuple[bool, str]]] = {
    "quick": check_quick,
    "routing": check_routing,
    "confirm": check_confirm,
    "transcript": check_transcript,
    "control": check_control,
    "overheard": check_overheard,
}


def run_cases(settings: Settings, cases: dict[str, list[dict[str, Any]]] | None = None) -> Report:
    cases = cases if cases is not None else load_cases()
    env = _Env(settings)
    report = Report()
    for category, items in cases.items():
        check = CHECKS.get(category)
        if check is None:
            raise ValueError(f"unknown eval category {category!r}")
        for case in items:
            try:
                passed, detail = check(env, case)
            except Exception as exc:  # a crash is a failure of that case, not of the whole run
                passed, detail = False, f"raised {type(exc).__name__}: {exc}"
            report.outcomes.append(Outcome(category, case, passed, detail))
    return report


def run_offline(settings: Settings, out: Callable[[str], None] = print) -> int:
    """Print the scorecard; the exit code is the number of failing cases (0 = all good)."""
    report = run_cases(settings)
    out("Offline accuracy checks")
    for category, (passed, total) in report.summary().items():
        out(f"  {category:<11} {passed:>3}/{total:<3}")
    total = len(report.outcomes)
    out(f"  {'TOTAL':<11} {total - len(report.failures):>3}/{total:<3}")
    if report.failures:
        out("\nFailing cases:")
        for o in report.failures:
            subject = o.case.get("say") or o.case.get("raw")
            out(f"  [{o.category}] {subject!r}: {o.detail}")
    return len(report.failures)
