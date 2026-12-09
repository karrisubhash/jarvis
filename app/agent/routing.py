"""Tool routing: send the model only the tools a request is likely to need.

Every tool's description and schema is sent with every model call, and free API tiers cap
tokens per minute. The original nine tools (apps, keyboard, volume, ...) are always sent. The
larger groups - web, files, terminal, screen - are added when the request mentions them, and
stay for follow-ups. If a request needs a group the keywords missed, the model loads it itself
with the tiny `more_tools` tool, so a miss costs one extra round trip, never a failure.

Any tool that belongs to no group is always sent, so new tools are never hidden by accident.
"""

from __future__ import annotations

import re
from typing import Iterable, Sequence

from app.llm.base import AssistantMessage, Message, ToolSpec, UserMessage
from app.tools.registry import ToolRegistry

GROUPS: dict[str, tuple[str, ...]] = {
    "web": ("web", "play_media", "weather", "lookup"),
    "files": ("files",),
    "terminal": ("run_command", "claude_code"),
    "vscode": ("vscode",),
    "ui": ("screen", "window", "clipboard"),
    "accounts": ("email", "youtube", "whatsapp", "social", "contacts", "calendar"),
    "organizer": ("reminder", "lists", "calculate", "chance", "news", "briefing", "voice"),
    "browser": ("browser",),
    "pc": ("pc",),
    "docs": ("document",),
    "routines": ("routine",),
    "phone": ("phone",),
}

# Deliberately broad: loading a group that wasn't needed costs ~200 tokens; missing one costs a round trip.
_TRIGGERS: dict[str, re.Pattern[str]] = {
    "web": re.compile(
        r"\b(search|look ?up|google|bing|news|weather|forecast|rain(ing|y)?|snow(ing)?|temperature|humidity|latest|"
        r"price|stocks?|shares?|crypto|bitcoin|ethereum|nifty|sensex|nasdaq|dow jones|market|gold rate|"
        r"score|exchange rate|who('s| is| was| are)|what('s| is| are| was)|which|"
        r"how('s| to| do| does| did| many| much| old| tall| far| long)|why|when('s| is| was| did)|where('s| is| was)|"
        r"is it going to|explain|tell me about|define|definition|meaning|means|what does [\w' -]{1,40} mean|"
        r"synonyms?|wikipedia|wiki|"
        r"article|website|web ?page|"
        r"read (the |this |that )?(page|article|site)|research|"
        r"play|songs?|music|videos?|youtube|spotify|listen|watch|lyrics|podcast)\b", re.I),
    "files": re.compile(
        r"\b(files?|folders?|directory|directories|documents?|desktop|downloads?|downloaded|pictures|photos|"
        r"videos folder|rename|delete|remove|move|copy|save|create|make a|write|read|find|list|notes?|text file|zip|"
        r"pdfs?|resume|cv|spreadsheet|attachments?)\b"
        r"|\.(txt|pdf|docx?|xlsx?|pptx?|py|js|csv|md|json|png|jpe?g)\b", re.I),
    "terminal": re.compile(
        r"\b(commands?|terminal|powershell|cmd|shell|run|install|uninstall|git|github|pip|npm|node|python|script|build|"
        r"compile|tests?|claude code|coding|code|project|repo|repository|server|ping|ipconfig|process(es)?|update|"
        r"upgrade|version|folder|ip( address)?|wi-?fi|network|internet speed|disk space|cpu|ram)\b", re.I),
    "ui": re.compile(
        r"\b(screen|click|tap|press|button|window|windows|snap|minimi[sz]e|maximi[sz]e|restore|clipboard|copy|paste|"
        r"scroll|tab|tabs|menu|icon|select|chat|message|send|reply|search for|contact|see|read what|what's on|"
        r"what is on|show desktop|left|right|full ?screen|type (?:in|into)|fill|field|form|box|drop-?down|checkbox|"
        r"tick|untick|toggle|switch (?:on|off)|option|look at|selected|selection|highlighted|this text|"
        r"(?:explain|translate|summari[sz]e|rewrite|fix|improve|correct) (?:this|that|it|what i)|"
        r"in (?:the |this )?app|settings? (?:page|option)|open (?:the )?file menu|save as)\b", re.I),
    "browser": re.compile(
        r"\b(tabs?|browser|incognito|in ?private|private (?:window|tab|mode)|"
        r"bookmarks?|go (?:back|forward)|reload|refresh|zoom(?:ed)? (?:in|out)|this (?:page|site|website|article)|"
        r"the (?:page|website)|web ?page|address bar|url|downloads|browsing history|history)\b", re.I),
    "pc": re.compile(
        r"\b(shut ?(?:down|off)|turn off the (?:computer|pc|laptop|system)|restart|reboot|sleep|hibernate|"
        r"sign (?:me )?out|log ?(?:off|out)|dark mode|light mode|dark theme|light theme|theme|screenshots?|"
        r"screen ?shots?|screen capture|capture (?:the |my )?screen|recycle bin|trash|wallpaper|background|"
        r"wi-?fi|wifi|bluetooth|network|ip(?: address)?|internet|slow|lagging|laggy|hang(?:ing)?|frozen|freez(?:e|ing)|"
        r"not responding|force (?:quit|close)|kill|end task|cpu|ram|memory usage|processes)\b", re.I),
    "docs": re.compile(
        r"\b(word|ms word|excel|powerpoint|power point|ppt|slides?|presentation|deck|spreadsheet|sheet|workbook|"
        r"documents?|docx?|xlsx?|pptx?|pdfs?|csv|letter|essay|report|resume|cv|invoice|table|memo|wps)\b", re.I),
    "routines": re.compile(
        r"\b(routines?|macros?|(?:\w+ )?mode|automate|automation|when i say|"
        r"every (?:day|morning|evening|night|weekday|weekend|monday|tuesday|wednesday|thursday|friday|saturday|"
        r"sunday)|weekdays)\b", re.I),
}

_TRIGGERS["vscode"] = re.compile(
    r"\b(vs ?code|v s code|visual studio( code)?|claude(?: code)? (?:panel|extension|chat|session|sidebar|window|in)|"
    r"claude code|command palette|zen mode|side ?bar|split (?:the )?editor|format (?:the |this )?(?:document|file|code)|"
    r"git (?:pull|push|fetch|sync|stage)|new terminal|(?:ask|tell|prompt) claude|the editor)\b", re.I)

_TRIGGERS["phone"] = re.compile(r"\b(phone|mobile|telegram|send (?:it |this |that )?(?:to )?me|send me|"
                                r"share (?:it |this |that )?with me)\b", re.I)

# "youtube" alone is a request for a video (the web group); only account words load this big group.
_TRIGGERS["accounts"] = re.compile(
    r"\b(e-?mail(s|ed|ing)?|gmail|inbox|unread|mail|whats ?app|wh?att?s ?app|linkedin|instagram|insta|dms?|"
    r"(my|the) (youtube )?channel|subscribers?|subscriptions?|liked videos?|contacts?|phone numbers?|numbers?|"
    r"drafts?|repl(y|ies)|post|profile|text (?!file|files|box|editor|document|message)[a-z]+|message|messages|"
    r"calendar|meetings?|appointments?|agenda|schedule|events?|(?:am i|i'?m) (?:free|busy)|"
    r"(?:next|first) (?:meeting|call|event))\b",
    re.I)

_TRIGGERS["organizer"] = re.compile(
    r"\b(timers?|alarms?|remind(?:ers?)?|wake me|snooze|to-?do|tasks?|shopping|groceries|grocery|lists?|notes?|"
    r"note down|write down|jot|calculate|calculator|math|maths|plus|minus|times|multiplied|divided|percent|"
    r"percentage|square root|squared|convert|how many (?:km|miles|kg|pounds|litres|liters|meters|feet|inches)|"
    r"news|headlines|(?:today'?s|latest|daily) (?:new |news )?updates?|briefing|brief me|catch me up|"
    r"good (?:morning|afternoon|evening)|my day|schedule|agenda|"
    r"every (?:day|morning|evening|week)|tomorrow|tonight|voice|accent|sound like|talk (?:faster|slower)|"
    r"speak (?:faster|slower)|speed up|slow down|coin|dice|die|toss|random|pick (?:one|a number|for me)|"
    r"choose (?:between|for me)|currency|dollars?|rupees?|euros?|pounds|exchange)\b|\d\s*%", re.I)

# Groups used by the last few requests stay on for follow-ups ("now close it"). It matches the
# history the model is shown (the last 4 requests), so a tool it can still see is never withheld.
_RECENT_REQUESTS = 4


class ToolRouter:
    def __init__(self, registry: ToolRegistry):
        self._specs: dict[str, ToolSpec] = {t.name: t.spec() for t in registry}
        grouped = {name for names in GROUPS.values() for name in names}
        self.core = sorted(name for name in self._specs if name not in grouped)
        # Only groups with at least one registered tool are offered.
        self.groups = {g: tuple(n for n in names if n in self._specs) for g, names in GROUPS.items()}
        self.groups = {g: names for g, names in self.groups.items() if names}
        self._group_of = {name: g for g, names in self.groups.items() for name in names}

    def initial_groups(self, text: str, history: Sequence[Message] = ()) -> set[str]:
        """Groups to offer for a new request: keywords in it, plus whatever the last few
        messages already used (so "now close it" keeps the tools of the previous step)."""
        wanted = {g for g in self.groups if _TRIGGERS[g].search(text)}
        history = list(history)
        starts = [i for i, m in enumerate(history) if isinstance(m, UserMessage)]
        recent = history[starts[-_RECENT_REQUESTS]:] if len(starts) >= _RECENT_REQUESTS else history
        for message in recent:
            if isinstance(message, AssistantMessage):
                wanted.update(g for c in message.tool_calls if (g := self._group_of.get(c.name)))
        return wanted

    def specs(self, groups: Iterable[str]) -> list[ToolSpec]:
        names = set(self.core)
        for group in groups:
            names.update(self.groups.get(group, ()))
        return [self._specs[n] for n in sorted(names)]

    def tokens(self, groups: Iterable[str]) -> int:
        """Rough size (tokens) of the tool list for these groups."""
        import json

        return sum(len(s.description) + len(json.dumps(s.input_schema)) for s in self.specs(groups)) // 4
