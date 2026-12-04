"""Tool registry (README §52). New capabilities are added by registering a Tool."""

from __future__ import annotations

import logging
import os
import re
from typing import Iterator

from app.llm.base import ToolSpec
from app.tools.base import Tool

log = logging.getLogger("jarvis.tools")

_NAME = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if not _NAME.match(tool.name):
            raise ValueError(f"invalid tool name: {tool.name!r}")
        if tool.name in self._tools:
            raise ValueError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __iter__(self) -> Iterator[Tool]:
        return iter(sorted(self._tools.values(), key=lambda t: t.name))

    def __len__(self) -> int:
        return len(self._tools)

    def specs(self) -> list[ToolSpec]:
        # Sorted, so the tool list is byte-identical between requests (prompt caching).
        return [tool.spec() for tool in self]


def build_default_registry(settings) -> ToolRegistry:
    from app.tools.applications import (
        AppResolver,
        CloseApplicationTool,
        IsApplicationRunningTool,
        OpenApplicationTool,
    )
    from app.tools.controls import OpenSettingsTool, OpenWebsiteTool, SystemControlTool
    from app.tools.keyboard import PressKeysTool, TypeTextTool
    from app.tools.more import MoreToolsTool
    from app.tools.system import SystemInfoTool

    app_settings = settings.tools.applications
    resolver = AppResolver(app_settings.catalog)
    registry = ToolRegistry()
    registry.register(OpenApplicationTool(resolver, app_settings))
    registry.register(CloseApplicationTool(resolver, app_settings))
    registry.register(IsApplicationRunningTool(resolver, app_settings))
    registry.register(TypeTextTool(resolver, settings.tools.keyboard))
    registry.register(PressKeysTool(resolver, settings.tools.keyboard))
    registry.register(OpenWebsiteTool(settings.tools.web))
    registry.register(OpenSettingsTool())
    registry.register(SystemControlTool())
    registry.register(SystemInfoTool())
    registry.register(MoreToolsTool())

    # What Jarvis remembers about the user across sessions. Always offered (it is tiny): a fact
    # the user states must never be lost because a keyword wasn't matched.
    memory_store = None
    try:
        from app.memory import MemoryStore
        from app.tools.memory import MemoryTool

        memory_store = MemoryStore(settings.data_dir / "memory.json")
        registry.register(MemoryTool(memory_store))
    except Exception as exc:
        log.warning("Memory is unavailable: %s", exc)

    # Timers, alarms, reminders, lists, maths, news and the daily briefing: the everyday assistant tools.
    # They are small and local (the briefing and news use the free Google News feed).
    try:
        from app.organizer import Organizer
        from app.tools.briefing import BriefingTool, NewsTool
        from app.tools.organizer import CalculateTool, ListsTool, ReminderTool
        from app.tools.weather import WeatherTool

        from app.tools.voice import VoiceTool
        from app.voice.edge_voice import get_choice

        from app.currency import Rates
        from app.tools.chance import ChanceTool

        organizer = Organizer(settings.data_dir / "organizer.json")
        registry.register(ReminderTool(organizer))
        registry.register(ListsTool(organizer))
        registry.register(CalculateTool(Rates(settings.data_dir / "exchange_rates.json")))
        registry.register(ChanceTool())
        registry.register(NewsTool())
        registry.register(VoiceTool(get_choice(settings), settings.voice.tts_engine))
        registry.register(BriefingTool(
            organizer, WeatherTool(default_city=memory_store.home_city if memory_store else None)))
    except Exception as exc:
        log.warning("The organizer tools are unavailable: %s", exc)

    # Larger capability groups. Each is optional: if one can't load (a missing package, a broken
    # install), Jarvis starts without it and says why in the log instead of failing to start.
    def web():
        from app.tools.lookup import LookupTool
        from app.tools.weather import WeatherTool
        from app.tools.web import PlayMediaTool, WebTool

        return [WebTool(), PlayMediaTool(), LookupTool(),
                WeatherTool(default_city=memory_store.home_city if memory_store else None)]

    def files():
        from app.tools.files import FilesTool

        return [FilesTool(resolver=resolver)]  # the resolver finds the app for "open X in VS Code"

    def vscode():
        from app.tools.vscode import VsCodeTool

        # Drives VS Code's own window (Claude Code panel, command palette, terminal); finds folders by name
        # through the files tool.
        return [VsCodeTool(resolver=resolver, files=registry.get("files"))]

    def terminal():
        from app.tools.terminal import ClaudeCodeTool, RunCommandTool

        return [RunCommandTool(), ClaudeCodeTool()]

    def desktop():
        from app.tools.desktop import ClipboardTool, ScreenTool, WindowTool

        vision = None
        if settings.tools.vision.enabled:
            from app.vision import Vision

            vision = Vision.from_settings(settings)
        return [ScreenTool(resolver, vision=vision), WindowTool(resolver), ClipboardTool()]

    def pc():
        from app.tools.pc import PcTool

        return [PcTool(resolver=resolver, protected_processes=app_settings.protected_processes)]

    def browser():
        from app.tools.browser import BrowserTool

        keys, typer = registry.get("press_keys"), registry.get("type_text")
        if not (keys and typer):
            return []
        # The browser types into its own address and find bars, never into the page: no page check there.
        return [BrowserTool(keys=keys, typer=TypeTextTool(resolver, settings.tools.keyboard, check_pages=False))]

    def documents():
        from app.tools.document import DocumentTool

        return [DocumentTool()]

    def phone():
        from app.integrations.telegram import store_for
        from app.tools.phone import PhoneTool

        # Sends files and messages to the user's phone through their paired Telegram bot.
        return [PhoneTool(lambda: store_for(settings).load(), files=registry.get("files"))]

    def routines():
        from app.routines import RoutineStore
        from app.tools.routine import RoutineTool

        # The runner (each step as its own request) is attached by the agent once it exists.
        return [RoutineTool(RoutineStore(settings.data_dir / "routines.json"))]

    def accounts():
        from app.integrations.contacts import ContactBook
        from app.integrations.google import GoogleClient
        from app.tools.contacts import ContactsTool
        from app.tools.email import EmailTool
        from app.tools.keyboard import PressKeysArgs
        from app.tools.social import SocialTool
        from app.tools.whatsapp import WhatsAppTool
        from app.tools.whatsapp_names import NameBook
        from app.tools.youtube import YouTubeTool

        integrations = settings.integrations
        google = GoogleClient.from_settings(settings)
        book = ContactBook(settings.resolve_path(integrations.contacts_file), google)
        keys = registry.get("press_keys")  # WhatsApp presses Enter through the real keyboard tool

        def press_enter(ctx):
            return keys.execute(PressKeysArgs(application="WhatsApp", keys="enter"), ctx)

        # WhatsApp is driven through the screen tool (reads its window), type_text and press_keys.
        screen, typer = registry.get("screen"), registry.get("type_text")
        ui = None
        if screen and typer and keys:
            from app.tools.whatsapp_ui import UiaWhatsAppUi

            ui = UiaWhatsAppUi(screen, typer, keys, launch=lambda: os.startfile("whatsapp:"),
                               wait_s=max(8.0, integrations.whatsapp.open_wait_s))

        from app.tools.calendar import CalendarTool

        return [EmailTool(google, book), YouTubeTool(google), CalendarTool(google),
                ContactsTool(book, integrations.whatsapp.default_country_code),
                WhatsAppTool(integrations.whatsapp, ui=ui, press_enter=press_enter if keys else None,
                             names=NameBook(settings.data_dir / "whatsapp_names.json")),
                SocialTool(integrations.profiles)]

    for group, build in (("web", web), ("files", files), ("vscode", vscode), ("terminal", terminal), ("desktop", desktop),
                         ("accounts", accounts), ("pc", pc), ("browser", browser), ("documents", documents),
                         ("routines", routines), ("phone", phone)):
        try:
            for tool in build():
                registry.register(tool)
        except Exception as exc:
            log.warning("Tool group '%s' is unavailable: %s", group, exc)
    # The briefing reads today's calendar when Google Calendar is connected.
    briefing, calendar = registry.get("briefing"), registry.get("calendar")
    if briefing is not None and calendar is not None:
        briefing.calendar = calendar
    return registry
