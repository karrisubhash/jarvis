"""Quick commands: common single-step requests handled without the language model.

"Open WhatsApp", "volume 30", "mute", "next song", "brightness up", "what time is it",
"open Bluetooth settings", "search the web for ...", "lock the computer" are recognised
with fixed patterns and turned straight into a tool call. That costs no API tokens (free
tiers limit tokens per minute), answers instantly and works offline.

The tool call still goes through the executor: schema validation, the permission policy,
confirmations and the audit log apply exactly as for model-chosen calls. Anything that
isn't a clear match - several steps ("open Notepad and write ..."), pronouns ("close it"),
app names that only resolve by a spelling guess - goes to the model as before.
"""

from __future__ import annotations

import re
import uuid
from typing import Any, Callable

from app.agent.messaging import parse as parse_message
from app.calc import CalcError, known_unit
from app.calc import evaluate as calc_evaluate
from app.currency import currency_code
from app.errors import ErrorType, ToolError
from app.llm.base import ToolCall
from app.organizer import parse_duration, parse_when
from app.voice.edge_voice import persona_key
from app.tools.applications import AppResolver, normalize
from app.tools.base import ToolResult
from app.tools.controls import normalize_url, settings_page

_LEAD = re.compile(
    r"^(?:(?:hey|hi|ok|okay)\s+)?(?:jarvis\s+)?"
    r"(?:(?:please|kindly|just|now|then|also|go ahead and|let's|lets|i'll|i will|i need you to|can you|could you|"
    r"would you|will you|i want you to|i'd like you to)\s+)*"
)
# Sentences that are only filler ("Okay.", "Now.") don't change what was asked.
_FILLER_SENTENCES = {"okay", "ok", "alright", "all right", "now", "so", "hey", "please", "yes", "yeah", "right",
                     "well", "uh", "um", "sure", "go ahead", "thanks", "thank you"}
# Things "play"/"google" are followed by that aren't a thing to search for or play.
_VAGUE_PLAY = {"some music", "music", "something", "anything", "some songs", "songs", "a song", "some",
               "some video", "a video"}
_GOOGLE_PRODUCTS = {"maps", "drive", "docs", "sheets", "slides", "meet", "calendar", "photos", "translate",
                    "chrome", "gmail", "classroom", "keep", "earth", "forms", "play", "news", "scholar", "lens",
                    "assistant", "pay", "fit", "home", "one", "voice", "workspace", "cloud"}
_TRAIL = re.compile(r"(?:\s+(?:please|for me|now|jarvis|sir|thanks|thank you|right now))+$")
# Requests with several steps or references to earlier context need the model.
_NEEDS_MODEL = re.compile(r"\b(and|then|after|also|it|this|that|them|those|these)\b")

_NUM = r"(?P<n>\d{1,3})\s*(?:%|percent)?"
# Folders the files tool knows by name ("open my Downloads folder" is just Downloads).
_KNOWN_FOLDERS = {"desktop", "documents", "downloads", "pictures", "music", "videos", "home"}
# Websites people close as if they were apps ("close YouTube"): they are browser tabs.
_SITES = (r"youtube|gmail|google|instagram|facebook|linkedin|twitter|netflix|amazon|flipkart|chat ?gpt|claude|"
          r"github|leetcode|wikipedia|reddit|hotstar|prime video|google docs|google drive|google meet|"
          r"geeks ?for ?geeks|stack ?overflow|coursera|udemy|naukri")


def clean(text: str) -> str:
    """'Hey Jarvis, could you open WhatsApp, please?' -> 'open whatsapp'."""
    phrase = text.lower().replace("’", "'")
    phrase = re.sub(r"[^a-z0-9.%' /-]+", " ", phrase)
    phrase = " ".join(phrase.split()).strip(" .")
    return _TRAIL.sub("", _LEAD.sub("", phrase)).strip(" .")


def sentences(text: str) -> list[str]:
    """The distinct, non-filler sentences of what was said, cleaned: 'Okay. Open WhatsApp. Open
    WhatsApp.' -> ['open whatsapp'] (speech recognition often doubles a phrase)."""
    parts = [clean(p) for p in re.split(r"(?<=[.!?])\s+", text.strip())]
    return list(dict.fromkeys(p for p in parts if p and p not in _FILLER_SENTENCES))


class QuickCommands:
    def __init__(self, resolver: AppResolver, available_tools: set[str],
                 names: Any = None, contextual: Callable[[str], dict | None] | None = None,
                 routines: Callable[[str], str | None] | None = None):
        self.resolver = resolver
        self.tools = available_tools
        self.names = names                  # known WhatsApp names (app.tools.whatsapp_names.NameBook), or None
        # contextual(text, origin) -> whatsapp arguments when `text` answers a question Jarvis just asked
        # ("Which one?" -> "the first one") where `text` came from, else None. Checked before anything else.
        self.contextual = contextual
        # routines(phrase) -> the name of the user's routine that phrase runs ("work mode"), else None
        self.routines = routines
        r = re.compile
        self._rules: list[tuple[re.Pattern[str], Callable[[re.Match[str]], ToolCall | None]]] = [
            # the time somewhere else ("what time is it in London")
            (r(r"(?:what(?:'s| is) the (?:current )?time|what time is it|tell me the time|(?:the |current )?time|"
               r"what(?:'s| is) the date) (?:right now |now )?(?:in|at) (?P<place>[a-z][a-z .'-]*)"), self._world_time),
            # system info
            (r(r"(?:what(?:'s| is) the time|what time is it|tell me the time|time|the time|what(?:'s| is) the date|"
               r"what(?:'s| is) today's date|what day is it|what(?:'s| is) today)"),
             lambda m: self._call("system_info", category="time")),
            (r(r"(?:battery|battery level|battery status|what(?:'s| is) (?:my |the )?battery(?: level| percentage)?|"
               r"how much battery(?: do i have| is left| left)?)"),
             lambda m: self._call("system_info", category="battery")),
            # weather: no model needed ("what's the weather in Pune", "weather tomorrow")
            (r(r"(?:(?:what(?:'s| is)|how(?:'s| is)) the |tell me the |show me the |check the |what(?:'s| is) )?"
               r"weather(?: like)?(?: (?P<when>today|tomorrow|tonight|now|right now))?"
               r"(?: (?:in|at|for) (?P<city>[a-z][a-z .'-]*?))?(?: (?P<when2>today|tomorrow|tonight|now|right now))?"),
             self._weather),
            # personal assistant: timers, alarms, reminders, lists, maths, news (no model needed)
            *self._assistant_rules(r),
            *self._chance_rules(r),
            # folders by name ("open the Projects folder (in VS Code)"), before "go to <app>"
            *self._folder_rules(r),
            # VS Code's own commands ("save all in VS Code", "zen mode"), before "open <app>" and "go to <app>"
            *self._vscode_rules(r),
            # browser tabs and pages, before "go back a song" and "switch to <app>"
            *self._browser_rules(r),
            # volume
            # a direction with a number changes the volume by that much; only "to"/"at"/no direction is a level
            (r(r"(?:turn )?(?:the )?volume (?P<d>up|down)(?: by)? " + _NUM), self._volume_by),
            (r(r"turn (?P<d>up|down) (?:the )?volume(?: by)? " + _NUM), self._volume_by),
            (r(r"(?P<d>increase|raise|decrease|lower|reduce) (?:the )?volume(?: by)? " + _NUM), self._volume_by),
            (r(r"(?:set |turn )?(?:the )?volume (?:(?:up |down )?(?:to |at ))?" + _NUM),
             lambda m: self._level("set_volume", m)),
            (r(r"turn (?:up|down) (?:the )?volume (?:to |at )" + _NUM), lambda m: self._level("set_volume", m)),
            (r(r"(?:volume up|turn (?:the )?volume up|turn up (?:the )?volume|(?:increase|raise) (?:the )?volume|louder)"),
             lambda m: self._call("system_control", action="volume_up")),
            (r(r"(?:volume down|turn (?:the )?volume down|turn down (?:the )?volume|"
               r"(?:decrease|lower|reduce) (?:the )?volume|quieter|softer)"),
             lambda m: self._call("system_control", action="volume_down")),
            (r(r"mute(?: (?:the )?(?:sound|volume|audio))?"), lambda m: self._call("system_control", action="mute")),
            (r(r"unmute(?: (?:the )?(?:sound|volume|audio))?"), lambda m: self._call("system_control", action="unmute")),
            (r(r"what(?:'s| is) (?:the |my )?(?:volume|brightness)(?: level)?"),
             lambda m: self._call("system_control", action="status")),
            # brightness
            (r(r"(?:set )?(?:the )?(?:screen )?brightness (?:to |at )?" + _NUM), lambda m: self._level("set_brightness", m)),
            (r(r"(?:brightness up|(?:increase|raise) (?:the )?(?:screen )?brightness|make (?:the screen|it) brighter|brighter)"),
             lambda m: self._call("system_control", action="brightness_up")),
            (r(r"(?:brightness down|(?:decrease|lower|reduce) (?:the )?(?:screen )?brightness|"
               r"make (?:the screen|it) darker|dim (?:the )?screen|darker)"),
             lambda m: self._call("system_control", action="brightness_down")),
            # media
            # One toggle key: "play" while something plays pauses it, as on a keyboard.
            (r(r"(?:play|pause|resume|play pause)(?: (?:the |this )?(?:music|song|video|media|playback))?"),
             lambda m: self._call("system_control", action="play_pause")),
            # before "play <song>", which would otherwise search for a song called "next song"
            (r(r"(?:next|skip)(?: (?:the |this )?(?:song|track|video))?|play (?:the )?next (?:song|track)"),
             lambda m: self._call("system_control", action="next_track")),
            (r(r"(?:previous|last)(?: (?:song|track|video))?|play (?:the )?previous (?:song|track)|go back a (?:song|track)"),
             lambda m: self._call("system_control", action="previous_track")),
            # "play Believer by Imagine Dragons (on spotify)": a request for that song, not the key.
            (r(r"play (?P<song>.+?)(?: on (?P<svc>youtube|spotify))?"), self._play),
            (r(r"lock(?: (?:the |my )?(?:computer|screen|laptop|pc|system))?"),
             lambda m: self._call("system_control", action="lock_screen")),
            # the computer itself (power, theme, screenshots, Wi-Fi...), before "shut down <app>" below
            *self._pc_rules(r),
            # seeing the screen
            (r(r"(?:what(?:'s| is) on (?:my |the |this )?screen(?: right now)?|what do you see(?: on (?:my |the )?screen)?|"
               r"look at (?:my |the |this )?screen|describe (?:my |the |this )?screen|what am i looking at)"),
             lambda m: self._call("screen", action="look", text="What is on the screen? Say it briefly.")),
            # settings pages, before apps: "open bluetooth settings" is a page, not an app
            (r(r"(?:open |show |go to )?(?:the |my )?(?P<page>[a-z -]+?) settings?"), self._settings),
            # web
            (r(r"(?:search|look up|google)(?: on)? (?:the )?(?:web|internet|online|google) for (?P<q>.+)"),
             lambda m: self._call("open_website", search=m["q"])),
            (r(r"google (?P<q>.+)"),
             lambda m: None if m["q"].split()[0] in _GOOGLE_PRODUCTS and len(m["q"].split()) <= 2
             else self._call("open_website", search=m["q"])),
            # "go to File Explorer" / "switch to Chrome" (web addresses were handled above)
            (r(r"(?:go to|switch to|navigate to) (?:the |my )?(?P<app>.+)"),
             lambda m: self._app("open_application", m["app"])),
            (r(r"(?:open|go to|visit|launch) (?P<url>[a-z0-9-]+(?:\.[a-z0-9-]+)+(?:/\S*)?)"), self._website),
            # apps
            (r(r"is (?:the |my )?(?P<app>.+?) (?:running|open|opened|on)"),
             lambda m: self._app("is_application_running", m["app"])),
            (r(r"(?:close|quit|exit|shut down|shut) (?:the |my )?(?P<app>.+)"),
             lambda m: self._app("close_application", m["app"])),
            (r(r"(?:open|launch|start|run|bring up|switch to|show) (?:the |my |up )?(?P<app>.+)"),
             lambda m: self._app("open_application", m["app"])),
        ]

    # -- the computer, the browser, chance -------------------------------------------

    def _pc_rules(self, r):
        pc = r"(?:the |my |this )?(?:computer|pc|laptop|system|machine)"
        radio = r"(?P<radio>wi-?fi|wifi|wireless|bluetooth)"
        return [
            (r(rf"(?:shut ?down|turn off|power off|switch off) {pc}(?: in (?P<dur>.+))?"),
             lambda m: self._power("shutdown", m)),
            (r(rf"(?:restart|reboot) {pc}(?: in (?P<dur>.+))?"), lambda m: self._power("restart", m)),
            (r(rf"(?:put {pc} to sleep|(?:sleep|suspend) {pc}|make {pc} sleep)"),
             lambda m: self._call("pc", action="sleep")),
            (r(r"(?:sign|log) (?:me )?(?:out|off)(?: (?:of|from) (?:windows|the computer|my account|this pc))?"),
             lambda m: self._call("pc", action="sign_out")),
            (r(r"(?:cancel|abort|stop|don't) (?:the )?(?:shutdown|shut down|restart|reboot)(?: (?:the )?(?:computer|pc|laptop))?"),
             lambda m: self._call("pc", action="cancel_shutdown")),
            (r(r"(?:take|grab|capture|make) (?:a )?(?:screenshot|screen ?shot|screen capture|picture of (?:the|my) screen)"
               r"(?P<win> of (?:this|the|my) (?:window|app))?(?P<open> and (?:open|show) it)?|screenshot(?: this)?"),
             self._screenshot),
            (r(r"(?:turn on|switch (?:on|to)|enable|use|activate|go to|change to|put on) (?:the )?dark (?:mode|theme)|"
               r"dark (?:mode|theme)(?: on)?|turn off (?:the )?light (?:mode|theme)"),
             lambda m: self._call("pc", action="dark_mode")),
            (r(r"(?:turn on|switch (?:on|to)|enable|use|activate|go to|change to|put on) (?:the )?light (?:mode|theme)|"
               r"light (?:mode|theme)(?: on)?|turn off (?:the )?dark (?:mode|theme)"),
             lambda m: self._call("pc", action="light_mode")),
            (r(r"(?:empty|clear|clean(?: out)?) (?:the |my )?(?:recycle bin|trash|bin)"),
             lambda m: self._call("pc", action="empty_recycle_bin")),
            (r(rf"(?:turn|switch) (?P<s>on|off) (?:the |my )?{radio}"), self._radio),
            (r(rf"(?:turn|switch) (?:the |my )?{radio} (?P<s>on|off)"), self._radio),
            (r(rf"{radio} (?P<s>on|off)"), self._radio),
            (r(rf"(?P<s>enable|disable) (?:the |my )?{radio}"), self._radio),
            (r(rf"is (?:the |my )?{radio} (?:on|off|enabled|disabled|working)"),
             lambda m: self._call("pc", action=self._radio_action(m["radio"]), state="status")),
            (r(r"what(?:'s| is) my (?:ip|ip address|local ip)|what (?:wi-?fi|wifi|network) am i (?:connected to|on)|"
               r"which (?:wi-?fi|wifi|network) am i (?:connected to|on)|(?:check|show) (?:my |the )?(?:network|"
               r"wi-?fi|wifi|internet connection|wi-?fi signal)|how(?:'s| is) (?:my |the )?(?:wi-?fi|wifi) signal"),
             lambda m: self._call("pc", action="network")),
            (r(rf"what(?:'s| is) (?:slowing (?:down )?|using (?:up )?|eating (?:up )?|hogging )(?:all )?(?:my |the )?"
               rf"(?:pc|computer|laptop|cpu|memory|ram)(?: down)?|why is {pc} (?:so |running )?(?:slow|laggy|lagging)|"
               rf"(?:show|check|what are) (?:the |my )?(?:top|busiest|running) (?:processes|apps|programs)"),
             lambda m: self._call("pc", action="top_processes")),
            (r(r"(?:force (?:quit|close|stop)|kill|end (?:the )?task(?: (?:on|for))?) (?:the |my )?(?P<app>.+)"),
             self._force_quit),
        ]

    def _folder_rules(self, r):
        name = r"(?:the |my |our )?(?P<name>[a-z0-9][a-z0-9 ._'-]{0,40}?)"
        editor = r"(?P<app>vs code|visual studio code|vscode|v s code|code|file explorer|explorer)"
        return [
            (r(rf"(?:open|show|go to|take me to|navigate to|open up) {name} (?:folder|directory)(?: in {editor})?"),
             lambda m: self._folder(m, kind_word=True)),
            (r(rf"open {name} (?:folder |project )?in {editor}"), lambda m: self._folder(m, kind_word=False)),
        ]

    def _vscode_rules(self, r):
        editor = r"(?:vs ?code|v s code|visual studio code)"
        return [
            (r(rf"(?P<cmd>.+?) (?:in|on|for|of) (?:the )?{editor}"), self._vscode_command),
            (r(rf"{editor},? (?P<cmd>.+)"), self._vscode_command),
        ]

    def _vscode_command(self, m: re.Match[str]) -> ToolCall | None:
        """"save all in VS Code": only phrases the vscode tool knows; anything else goes on to the model."""
        from app.tools.vscode import known_command

        text = m["cmd"].strip()
        return self._call("vscode", action="command", text=text) if known_command(text) else None

    def _folder(self, m: re.Match[str], kind_word: bool) -> ToolCall | None:
        """"open the Projects folder" -> files open "Projects folder": the files tool finds it by name."""
        name = m["name"].strip(" .'")
        if not name:
            return None
        path = name if name in _KNOWN_FOLDERS or not kind_word else f"{name} folder"
        app = m["app"]
        if app in ("file explorer", "explorer") or app is None:
            return self._call("files", action="open", path=path)
        return self._call("files", action="open", path=path, app="VS Code")

    def _close_site(self, m: re.Match[str]) -> ToolCall | None:
        """"close YouTube": a tab, unless that site is installed as an app."""
        site = m["site"]
        if self.resolver.confident(site) is not None:
            return self._call("close_application", application=site)
        return self._call("browser", action="close_tab", target=site)

    def _browser_rules(self, r):
        tab = r"(?:the |this |my |current |a )*tab"
        page = r"(?:this|the|current) (?:page|website|site|web ?page|article)"
        b = lambda action, **kw: (lambda m: self._call("browser", action=action, **kw))  # noqa: E731
        return [
            (r(rf"(?:open )?(?:a )?new tab"), b("new_tab")),
            (r(rf"open (?P<text>.+?) in (?:a )?new tab"), lambda m: self._call("browser", action="new_tab", text=m["text"])),
            (r(rf"close {tab}"), b("close_tab")),
            (r(r"close the (?P<t>.+?) tab"), lambda m: self._call("browser", action="close_tab", target=m["t"])),
            (r(rf"close (?:the |my )?(?P<site>{_SITES})(?: (?:tab|page|website|site|window))?"), self._close_site),
            (r(r"(?:switch|go|change) (?:back )?to (?:the )?(?P<t>.+?) tab"),
             lambda m: self._call("browser", action="switch", target=m["t"])),
            (r(rf"(?:go back|back)(?: (?:a |one )?page)?|previous page|go back to the (?:last|previous) page"), b("back")),
            (r(r"go forward(?: (?:a |one )?page)?|next page"), b("forward")),
            (r(rf"(?:reload|refresh)(?: {page})?"), b("reload")),
            (r(rf"(?:read|read out|read me) {page}|what(?:'s| is| does) (?:on )?{page}(?: say| about)?|"
               rf"summari[sz]e {page}"), b("read_page")),
            (r(r"what (?:tab|page|site|website) am i on|what(?:'s| is) this (?:tab|page)"), b("current")),
            (r(r"(?:what|which) tabs (?:are|do i have) open|list (?:my |the )?(?:open )?tabs|how many tabs(?: are open| do i have)?"),
             b("tabs")),
            (r(rf"(?:find|search for|look for) (?P<text>.+?) on {page}"),
             lambda m: self._call("browser", action="find", text=m["text"])),
            (r(r"zoom in(?: on (?:the )?page)?"), b("zoom_in")),
            (r(r"zoom out(?: on (?:the )?page)?"), b("zoom_out")),
            (r(r"(?:reset|normal) (?:the )?zoom|zoom (?:back )?to (?:normal|100(?: ?%| percent)?)"), b("zoom_reset")),
            (r(rf"bookmark {page}|bookmark this(?: tab)?|add (?:this )?(?:page )?to (?:my )?bookmarks"), b("bookmark")),
            (r(r"(?:show|open) (?:my |the )?downloads(?: page)?"), b("downloads")),
            (r(r"(?:show|open) (?:my |the )?(?:browser |browsing )?history"), b("history")),
            (r(r"(?:reopen|restore|bring back) (?:the |my )?(?:last |closed |last closed )*tab"), b("reopen_tab")),
            (r(r"(?:open )?(?:an? )?(?:incognito|private|in ?private)(?: browsing)? (?:window|tab|mode)|go incognito"),
             b("private")),
        ]

    def _chance_rules(self, r):
        return [
            (r(r"(?:flip|toss) (?:a |the )?coin|heads or tails"), lambda m: self._call("chance", action="coin")),
            (r(r"roll (?:a |the |one )?(?:die|dice)|roll (?P<n>\d+|two|three|four|five|six) dice"), self._dice),
            (r(r"(?:pick|choose|give me|tell me|say) a (?:random )?number (?:between|from) (?P<a>-?\d+) (?:and|to) (?P<b>-?\d+)|"
               r"random number (?:between|from) (?P<a2>-?\d+) (?:and|to) (?P<b2>-?\d+)"), self._number),
        ]

    def _world_time(self, m: re.Match[str]) -> ToolCall | None:
        from app.worldclock import zone_for

        place = m["place"].strip()
        return self._call("system_info", category="time", place=place.title()) if zone_for(place) else None

    def _power(self, action: str, m: re.Match[str]) -> ToolCall | None:
        args: dict[str, Any] = {"action": action}
        if m["dur"]:
            seconds = parse_duration(m["dur"])
            if seconds is None or seconds > 3600:
                return None  # "shut down at 11" or in three hours: the model explains or schedules it
            args["delay_s"] = seconds
        return self._call("pc", **args)

    def _screenshot(self, m: re.Match[str]) -> ToolCall | None:
        args: dict[str, Any] = {"action": "screenshot"}
        if m["win"]:
            args["target"] = "window"
        if m["open"]:
            args["open"] = True
        return self._call("pc", **args)

    @staticmethod
    def _radio_action(name: str) -> str:
        return "bluetooth" if name.startswith("blue") else "wifi"

    def _radio(self, m: re.Match[str]) -> ToolCall | None:
        groups = m.groupdict()
        state = groups.get("s") or groups.get("s2") or ""
        state = {"enable": "on", "disable": "off"}.get(state, state)
        return self._call("pc", action=self._radio_action(m["radio"]), state=state) if state in ("on", "off") else None

    def _force_quit(self, m: re.Match[str]) -> ToolCall | None:
        name = m["app"].strip()
        if not normalize(name) or self.resolver.confident(name) is None:
            return None  # "kill time" is not an app
        return self._call("pc", action="force_quit", application=name)

    def _dice(self, m: re.Match[str]) -> ToolCall | None:
        words = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
        raw = m["n"] or "1"
        count = words.get(raw) or int(raw)
        return self._call("chance", action="dice", count=count) if 1 <= count <= 10 else None

    def _number(self, m: re.Match[str]) -> ToolCall | None:
        low, high = int(m["a"] or m["a2"]), int(m["b"] or m["b2"])
        return self._call("chance", action="number", low=low, high=high)

    # -- timers, reminders, lists, maths, news ---------------------------------------

    def _assistant_rules(self, r):
        lists = r"(?:(?:[a-z-]+ ){0,2}list|todo|to do|to-do|shopping|groceries|grocery|tasks|notes)"
        kinds = r"(?P<kind>timers?|alarms?|reminders?)"
        return [
            # timers and alarms
            (r(r"(?:set |start |create |make )?(?:a |an )?(?:timer|countdown)(?: for| of)? (?P<dur>.+)"), self._timer),
            (r(r"(?:set |start |create )?(?:a |an )?(?P<dur>.+?) (?:timer|countdown)"), self._timer),
            (r(r"time me for (?P<dur>.+)"), self._timer),
            (r(r"(?:set |create )?(?:an? )?alarm (?:for |at )?(?P<when>.+)"), self._alarm),
            (r(r"wake me(?: up)? (?P<when>(?:at|in|tomorrow).+)"), self._alarm),
            # reminders: "remind me to call mom at 5", "remind me in 10 minutes to stretch"
            (r(r"remind me (?P<when>(?:in|at|tomorrow|today|tonight|on|next) .+?) (?:to|about|that) (?P<text>.+)"),
             self._remind_first),
            (r(r"remind me (?:to |about |that )?(?P<rest>.+)"), self._remind_last),
            (r(r"(?:what are|what's|what is|show|list|read|tell me) (?:my |the |all |any )?" + kinds +
               r"(?: i have| are set| do i have| are there)?"), self._reminders_list),
            (r(r"what " + kinds + r" do i have(?: set)?"), self._reminders_list),
            (r(r"(?:do i have|are there) any " + kinds + r"(?: set)?"), self._reminders_list),
            (r(r"(?:what(?:'s| is) on my (?:schedule|agenda|calendar)|what do i have (?:on )?today)"),
             lambda m: self._call("reminder", action="list")),
            (r(r"(?:cancel|stop|delete|clear|remove|turn off) (?P<all>all )?(?:of )?(?:the |my )?" + kinds),
             self._reminders_cancel),
            # lists and notes
            (r(r"(?:take a note|make a note|note down|jot down|add a note)(?: that| to| saying)? (?P<note>.+)"),
             lambda m: self._call("lists", action="add", list="notes", items=[m["note"]])),
            (r(r"(?:add|put) (?P<item>.+?) (?:to|on|onto|in) (?:my |the |our )?(?P<list>" + lists + r")"), self._list_add),
            (r(r"(?:tick off|check off|cross off|mark) (?P<item>.+?) (?:from|off|on|in) (?:my |the |our )?(?P<list>" + lists + r")"),
             lambda m: self._list_item("done", m)),
            (r(r"(?:remove|delete) (?P<item>.+?) (?:from) (?:my |the |our )?(?P<list>" + lists + r")"),
             lambda m: self._list_item("remove", m)),
            (r(r"(?:what(?:'s| is) (?:on|in)|show me|show|read me|read out|read|tell me) (?:my |the |our )?(?P<list>" + lists + r")"),
             lambda m: self._call("lists", action="show", list=self._list_name(m["list"]))),
            (r(r"clear (?:my |the |our )?(?P<list>" + lists + r")"),
             lambda m: self._call("lists", action="clear", list=self._list_name(m["list"]))),
            # conversions and maths
            (r(r"(?:convert |what(?:'s| is) |how much is )?(?P<v>-?\d+(?:\.\d+)?) (?P<a>[a-z/ ]+?) (?:to|in|into) "
               r"(?P<b>[a-z/ ]+)"), self._convert),
            (r(r"(?:what(?:'s| is) )?(?:the )?(?:current |today's |latest )?(?P<a>[a-z ]+?) to (?P<b>[a-z ]+?) "
               r"(?:exchange )?rate(?: today| now)?"), self._rate),
            (r(r"how many (?P<b>[a-z/ ]+?) (?:are |is )?in (?:a |an |one )?(?P<v>\d+(?:\.\d+)?)? ?(?P<a>[a-z/ ]+)"),
             self._convert_how_many),
            (r(r"(?:what(?:'s| is)|calculate|compute|how much is|work out) (?P<expr>.+)"), self._calculate),
            (r(r"(?P<expr>\d[\d.]*(?: ?%| percent)? (?:plus|minus|times|multiplied by|divided by|over|percent of|% of|"
               r"to the power of|x|mod) .+)"), self._calculate),
            # Jarvis's own voice
            (r(r"(?:change|switch|set|use|make)(?: your| the)? voice(?: to| as| into)? (?P<name>.+)"), self._voice_set),
            (r(r"(?:change|switch) (?:to |into )?(?:the |a |an )?(?P<name>.+?) voice"), self._voice_set),
            (r(r"(?:use|switch to|change to|talk like|sound like|speak like|talk in|speak in) "
               r"(?:the |a |an |your )?(?P<name>[a-z' _-]+?)(?: voice| accent)?"), self._voice_set),
            (r(r"(?:talk|speak)(?: a bit| a little| much)? (?P<d>faster|quicker|slower|more slowly|more quickly)"),
             lambda m: self._call("voice", action="slower" if "slow" in m["d"] else "faster")),
            (r(r"speed up|slow down"),
             lambda m: self._call("voice", action="faster" if m.string.startswith("speed") else "slower")),
            (r(r"what voices? (?:do you have|can you (?:use|do))|list (?:your )?voices"),
             lambda m: self._call("voice", action="list")),
            (r(r"what voice (?:are you using|is this|do you use)"), lambda m: self._call("voice", action="status")),
            # news and the daily briefing
            # "today's news update" is heard as "today's new update" (2026-12-08): it went to a web search
            (r(r"(?:what(?:'s| is| was| are) |tell me |give me |read me |show me |any )?(?:the )?"
               r"(?:(?:latest |top |today's )?(?:news|headlines)(?: updates?)?|(?:today's|the latest) (?:news |new )?updates?)"
               r"(?: today| headlines| for today)?"), lambda m: self._call("news")),
            (r(r"(?:the )?(?:latest |top )?(?:news|headlines) (?:about|on|for) (?P<topic>.+)"),
             lambda m: self._call("news", topic=m["topic"])),
            (r(r"(?:good (?:morning|afternoon|evening)|morning briefing|daily briefing|brief me|"
               r"give me (?:my |the )?(?:daily |morning )?(?:briefing|brief)|catch me up|what(?:'s| is) my day(?: like)?|"
               r"what(?:'s| is) happening today)"),
             lambda m: self._call("briefing")),
        ]

    def _voice_set(self, m: re.Match[str]) -> ToolCall | None:
        name = m["name"].strip()
        return self._call("voice", action="set", name=name) if persona_key(name) else None   # "switch to chrome": no

    def _timer(self, m: re.Match[str]) -> ToolCall | None:
        dur = m["dur"].strip()
        return self._call("reminder", action="set", kind="timer", when=dur) if parse_duration(dur) else None

    def _alarm(self, m: re.Match[str]) -> ToolCall | None:
        when = m["when"].strip()
        return self._call("reminder", action="set", kind="alarm", when=when) if parse_when(when) else None

    def _remind_first(self, m: re.Match[str]) -> ToolCall | None:
        when, text = m["when"].strip(), m["text"].strip()
        if " every " in f" {when} {text} " or not parse_when(when):
            return None
        return self._call("reminder", action="set", kind="reminder", when=when, text=text)

    def _remind_last(self, m: re.Match[str]) -> ToolCall | None:
        """'call mom at 5 pm': the time is the tail; try the latest split that parses."""
        rest = m["rest"].strip()
        if re.search(r"\bevery\b", rest):
            return None  # repeating reminders: the model sets the repeat
        for boundary in reversed(list(re.finditer(r" (?:in|at|tomorrow|today|tonight|on|next|this) ", " " + rest + " "))):
            text, when = rest[: max(boundary.start() - 1, 0)].strip(), rest[boundary.start():].strip()
            if text and parse_when(when):
                return self._call("reminder", action="set", kind="reminder", when=when, text=text)
        return None

    def _reminders_list(self, m: re.Match[str]) -> ToolCall | None:
        kind = m["kind"].rstrip("s")
        return self._call("reminder", action="list", kind=kind)

    def _reminders_cancel(self, m: re.Match[str]) -> ToolCall | None:
        return self._call("reminder", action="cancel", kind=m["kind"].rstrip("s"), all=bool(m["all"]))

    @staticmethod
    def _list_name(raw: str) -> str:
        name = re.sub(r" list$", "", raw.strip())
        return "todo" if name in ("", "list") else name

    def _list_add(self, m: re.Match[str]) -> ToolCall | None:
        item = m["item"].strip()
        if item in ("this", "that", "it", "these", "those") or re.search(r"\b(?:and|also)\b", item):
            return None  # several items or a pronoun: the model splits or resolves them
        return self._call("lists", action="add", list=self._list_name(m["list"]), items=[item])

    def _list_item(self, action: str, m: re.Match[str]) -> ToolCall | None:
        item = m["item"].strip()
        if item in ("this", "that", "it"):
            return None
        return self._call("lists", action=action, list=self._list_name(m["list"]), items=[item])

    def _calculate(self, m: re.Match[str]) -> ToolCall | None:
        expr = m["expr"].strip()
        try:
            calc_evaluate(expr)  # only when it really is arithmetic: "what is the time" is not
        except CalcError:
            return None
        return self._call("calculate", expression=expr)

    def _convert(self, m: re.Match[str]) -> ToolCall | None:
        a, b = m["a"].strip(), m["b"].strip()
        if not ((known_unit(a) and known_unit(b)) or (currency_code(a) and currency_code(b))):
            return None
        return self._call("calculate", value=float(m["v"]), from_unit=a, to_unit=b)

    def _rate(self, m: re.Match[str]) -> ToolCall | None:
        a, b = m["a"].strip(), m["b"].strip()
        if not (currency_code(a) and currency_code(b)):
            return None
        return self._call("calculate", value=1.0, from_unit=a, to_unit=b)

    def _convert_how_many(self, m: re.Match[str]) -> ToolCall | None:
        a, b = m["a"].strip(), m["b"].strip()
        if not (known_unit(a) and known_unit(b)):
            return None
        return self._call("calculate", value=float(m["v"] or 1), from_unit=a, to_unit=b)

    # -- matching ------------------------------------------------------------

    def match(self, text: str, ambient: bool = False, origin: str = "") -> ToolCall | None:
        """The tool call for a clear single-step request, or None to use the model. `ambient`: speech that was
        overheard rather than addressed to Jarvis; it can never answer a question Jarvis asked. `origin`:
        "telegram" for a request from the phone, which only answers a question asked there."""
        if self.contextual is not None and "whatsapp" in self.tools and not ambient:
            answer = self.contextual(text, origin)
            if answer is not None:
                return self._call("whatsapp", **answer)
        if "whatsapp" in self.tools:
            call = self._messaging(text)
            if call is not None:
                return call
        parts = sentences(text)
        if len(parts) != 1:  # nothing, or several different requests: the model decides
            return None
        phrase = parts[0]
        if self.routines is not None and "routine" in self.tools:
            name = self.routines(phrase)  # "work mode", "run my morning routine"
            if name:
                return self._call("routine", action="run", name=name)
        longer = phrase.startswith(("remind me", "take a note", "make a note", "note down", "jot down", "add a note"))
        if len(phrase.split()) > (24 if longer else 12):
            return None
        for pattern, build in self._rules:
            m = pattern.fullmatch(phrase)
            if not m:
                continue
            # Free-text names must be a single thing: "open Notepad and write..." or "close it"
            # need the model. (Fixed phrases like "skip this song" are matched whole.)
            if {"app", "page", "url", "song"} & set(m.groupdict()) and _NEEDS_MODEL.search(phrase):
                return None
            call = build(m)
            if call is not None:
                return call
        return None

    def _messaging(self, text: str) -> ToolCall | None:
        """"Send hi to Chandu", "call Hansa": one sentence, kept with its capitals (see messaging.py)."""
        parts = [p for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]
        kept: dict[str, str] = {}
        for part in parts:
            c = clean(part)
            if c and c not in _FILLER_SENTENCES:
                kept.setdefault(c, part)
        if len(kept) != 1:
            return None
        sentence = next(iter(kept.values()))
        if len(sentence.split()) > 45:
            return None
        if self.names is None:
            args = parse_message(sentence)
        else:
            args = parse_message(sentence, self.names.best_prefix, self._known_person)
        return self._call("whatsapp", **args) if args else None

    def _known_person(self, name: str) -> bool:
        """Is `name` somebody Jarvis has seen in WhatsApp, or a shortcut the user made?"""
        if self.names.alias(name):
            return True
        spoken = [w.casefold() for w in re.findall(r"[^\W_]+", name)]
        for known in self.names.names():
            parts = [p.casefold() for p in re.findall(r"[^\W_]+", known)]
            if spoken and all(any(p.startswith(s) for p in parts) for s in spoken):
                return True
        return False

    def _call(self, tool: str, **arguments: Any) -> ToolCall | None:
        if tool not in self.tools:
            return None
        return ToolCall(id=f"quick_{uuid.uuid4().hex[:12]}", name=tool, arguments=arguments)

    def _level(self, action: str, m: re.Match[str]) -> ToolCall | None:
        level = int(m["n"])
        return self._call("system_control", action=action, level=level) if 0 <= level <= 100 else None

    def _volume_by(self, m: re.Match[str]) -> ToolCall | None:
        amount = int(m["n"])
        direction = "up" if m["d"] in ("up", "increase", "raise") else "down"
        return self._call("system_control", action=f"volume_{direction}", level=amount) if 1 <= amount <= 100 else None

    def _play(self, m: re.Match[str]) -> ToolCall | None:
        query = m["song"].strip()
        if query in _VAGUE_PLAY:
            return None  # "play some music": which? the model can ask or choose
        args: dict[str, Any] = {"query": query}
        if m["svc"]:
            args["service"] = m["svc"]
        return self._call("play_media", **args)

    def _weather(self, m: re.Match[str]) -> ToolCall | None:
        when = {"tomorrow": "tomorrow", "today": "today", "tonight": "today"}.get(m["when"] or m["when2"] or "", "now")
        args: dict[str, Any] = {} if when == "now" else {"when": when}
        if m["city"]:
            args["city"] = m["city"].strip().title()
        return self._call("weather", **args)

    def _settings(self, m: re.Match[str]) -> ToolCall | None:
        page = settings_page(m["page"])
        return self._call("open_settings", page=page) if page else None

    def _website(self, m: re.Match[str]) -> ToolCall | None:
        try:
            normalize_url(m["url"])
        except ToolError:
            return None
        return self._call("open_website", url=m["url"])

    def _app(self, tool: str, raw: str) -> ToolCall | None:
        name = raw.strip()
        if not normalize(name) or self.resolver.confident(name) is None:
            return None  # not clearly an installed app: let the model work it out
        return self._call(tool, application=name)

    # -- replies ---------------------------------------------------------------

    @staticmethod
    def reply(call: ToolCall, result: ToolResult) -> str:
        """What Jarvis says. Tool messages are already short sentences; a few are reworded."""
        if result.error_type is ErrorType.PERMISSION_DENIED:
            return "Okay, I won't." if "declined" in result.message else "I'm not allowed to do that."
        if result.error_type is ErrorType.CANCELLED:
            return "Stopped."
        if result.ok and call.name == "calculate" and "expression" in call.arguments:
            return f"That's {result.message.rstrip('.')}."
        if result.ok and call.name == "system_control" and call.arguments.get("action") in (
                "play_pause", "next_track", "previous_track"):
            return "Done."
        # Tool messages can carry guidance meant for the model; the user hears only the outcome.
        message = result.message.replace("; nothing more is needed", "").rstrip()
        return message if message.endswith(("?", "!")) else message.rstrip(" .") + "."
