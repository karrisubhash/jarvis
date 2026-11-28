"""Messages and calls by voice, understood without the language model.

"Send hi to Chandu", "message Chandu saying I'll be late", "tell Chandu I'm on my way", "call Hansa",
"video call Barath" become one `whatsapp` tool call straight away. Going through the model costs two or three
round trips (6-10 s when the free tier is busy) for what is a fixed pattern; here it costs nothing.

The message text is kept exactly as spoken (capitals, apostrophes): the quick path's usual clean-up lower-cases
everything, which is fine for "open Chrome" and wrong for a message someone will read. Anything that isn't
clearly "this text, to this person" is left to the model: it asks, or works it out.
"""

from __future__ import annotations

import re
from typing import Callable

_LEAD = re.compile(
    r"^\s*(?:(?:and|so|then|now|well|ok|okay|also)[\s,]+)*"
    r"(?:(?:hey|hi|ok|okay)[\s,]+jarvis[\s,]+|jarvis[\s,]+)?"
    r"(?:(?:please|kindly|just|now|then|can you|could you|would you|will you|i want you to|i need you to|"
    r"i'd like you to|go ahead and|let's|lets)[\s,]+)*"
    # "Open WhatsApp and send hi to Chandu": opening the app is part of how people say it
    r"(?:(?:open|go to|in)\s+wh?att?s\s?app[\s,]+(?:and\s+|then\s+)?)?", re.I)
_TAIL = re.compile(r"(?:[\s,]+(?:please|now|jarvis|sir|thanks|thank you))+[\s.!?,]*$|[\s.!?,]+$", re.I)
_PRONOUNS = {"it", "me", "him", "her", "them", "us", "this", "that", "back", "someone", "somebody", "everyone",
             "everybody", "anyone", "again", "one", "something", "a", "the", "my", "up", "what", "what's", "whats", "who",
             "who's", "how", "why", "when", "where", "which", "whether", "if", "is", "are", "do", "does", "can", "to"}
_NAME = r"[^\s,.!?]+(?:\s+[^\s,.!?]+){0,3}"
_SAYING = r"(?:saying that|saying|that says|which says|says|to say|and say|with the message|with message)"

_SEND_TO = re.compile(
    rf"^(?:send|text|message|whatsapp|shoot|drop)\s+(?:a\s+|an\s+)?(?:whatsapp\s+)?(?:message|text|msg)?\s*to\s+"
    rf"(?P<name>{_NAME}?)\s+{_SAYING}\s*[:,]?\s*(?P<text>.+)$", re.I)
_SEND_TEXT_TO = re.compile(
    rf"^(?:send|text|whatsapp|shoot|drop)\s+(?:a\s+|an\s+)?(?:whatsapp\s+)?(?:message|text|msg)?\s*"
    rf"(?P<text>.+)\s+to\s+(?P<name>{_NAME})$", re.I)
_NAME_TAIL = re.compile(r"\s+(?:again|too|also|there|now|please)$", re.I)
_NAME_FIRST = re.compile(r"^(?:message|text|whatsapp|tell)\s+(?P<rest>.+)$", re.I)
_CALL = re.compile(
    rf"^(?P<pre>(?:(?:video|voice|whatsapp|phone|normal)\s+)*)call\s+(?:to\s+)?(?P<name>{_NAME}?)"
    rf"(?:\s+(?:on|over|via|using|in)\s+whatsapp)?(?P<post>\s+(?:on\s+)?video(?:\s+call)?)?$", re.I)
_CALL_GIVE = re.compile(rf"^(?:give|ring)\s+(?P<name>{_NAME}?)\s+a\s+(?P<video>video\s+)?call$", re.I)
_CALL_START = re.compile(rf"^(?:start|make|place|do)\s+a\s+(?P<video>video\s+|voice\s+)?call\s+(?:to|with)\s+(?P<name>{_NAME})$",
                         re.I)
_RING = re.compile(rf"^ring\s+(?P<name>{_NAME})$", re.I)
# A word that starts the message text after the name in "tell Chandu that ..." / "message Chandu saying ...".
_DELIMITER = re.compile(rf"\s(?:{_SAYING}|that|:)\s+", re.I)

_GREETING_FIXES = {"high": "Hi", "hi": "Hi", "hey": "Hey", "hello": "Hello"}

# "send the report to Priya" / "send an email to John" name something to send, not words to say.
_DETERMINERS = {"the", "a", "an", "this", "that", "these", "those", "my", "your", "our", "his", "her", "their", "some",
                "any", "another", "each", "it", "them"}
_THINGS = {"email", "emails", "e-mail", "mail", "photo", "photos", "picture", "pictures", "pic", "pics", "image",
           "images", "file", "files", "document", "documents", "doc", "docs", "pdf", "video", "videos", "link", "links",
           "location", "screenshot", "attachment", "report", "invoice", "resume", "cv", "contact", "number", "audio",
           "song", "gif", "sticker", "form", "details", "address", "invite", "invitation", "ticket", "slides",
           "presentation", "notes", "list"}


def _names_a_thing(raw: str) -> bool:
    """True for "the report", "an email", "photo", "quarterly report"; a quoted body is always words to say."""
    raw = raw.strip()
    if len(raw) > 1 and raw[0] in "\"'“”" and raw[-1] in "\"'“”":
        return False
    words = re.findall(r"[\w'-]+", raw.lower())
    if not words:
        return False
    return words[0] in _DETERMINERS or words[0] in _THINGS or (len(words) <= 4 and words[-1] in _THINGS)


def _tidy_name(name: str) -> str | None:
    name = re.sub(r"\s+(?:on|in|via|over)\s+wh?att?s\s?app$", "", name.strip(" ,.!?"), flags=re.I).strip()
    name = _NAME_TAIL.sub("", name).strip()
    words = name.split()
    if not words or len(words) > 4 or words[0].lower() in _PRONOUNS or len(name) > 60:
        return None
    if any(w.lower() in {"message", "saying", "whatsapp", "text", "call", "video"} for w in words):
        return None
    return name


def _tidy_text(text: str) -> str | None:
    text = " ".join(text.split()).strip()
    text = re.sub(r"^[\"'“”]+|[\"'“”]+$", "", text).strip()
    # "send a hi message to X" / "send high message to X": the word "message" is the kind of thing sent, not text
    if len(text.split()) > 1:
        text = re.sub(r"\s+(?:message|text|msg)$", "", text, flags=re.I).strip()
    text = re.sub(r"\s*[.!]+$", "", text) if len(text) < 200 else text
    if not text or len(text) > 300 or text.lower() in {"message", "a message", "something", "text", "a text", "it"}:
        return None
    if text.lower().startswith("to "):
        return None                      # "send a message to Chandu to come": ambiguous, ask the model
    fixed = _GREETING_FIXES.get(text.lower().rstrip("?"))
    if fixed:
        return fixed + ("?" if text.endswith("?") else "")
    return text[0].upper() + text[1:]


def parse(sentence: str, split_name: Callable[[list[str]], int] = lambda words: 1,
          known_name: Callable[[str], bool] | None = None) -> dict | None:
    """The `whatsapp` arguments for a spoken message or call, or None if it isn't one.
    `split_name(words)` says how many leading words of "Chandu Clg hi there" are the person's name.
    `known_name(name)`, if given, must accept the person in "text Chandu hi there" (no "saying"/"that" between
    the name and the words): without it "text size bigger" would message somebody called Size."""
    text = _TAIL.sub("", _LEAD.sub("", sentence.strip(), count=1)).strip()
    text = re.sub(r"^(\w+),\s+", r"\1 ", text)           # "Call, Nogzai," -> "Call Nogzai"
    if not text:
        return None

    m = _CALL.match(text) or _CALL_GIVE.match(text) or _CALL_START.match(text)
    if m:
        name = _tidy_name(m["name"])
        if name is None:
            return None
        groups = m.groupdict()
        video = bool(re.search(r"video", " ".join(g or "" for g in (groups.get("pre"), groups.get("post"), groups.get("video"))),
                               re.I))
        return {"action": "call", "to": name, "video": video}
    m = _RING.match(text)
    if m and (name := _tidy_name(m["name"])):
        return {"action": "call", "to": name, "video": False}

    m = _SEND_TO.match(text)
    if m:
        name, body = _tidy_name(m["name"]), _tidy_text(m["text"])
        return {"action": "send", "to": name, "text": body} if name and body else None

    m = _SEND_TEXT_TO.match(text)
    if m:
        if _names_a_thing(m["text"]):
            return None
        name, body = _tidy_name(m["name"]), _tidy_text(m["text"])
        return {"action": "send", "to": name, "text": body} if name and body else None

    m = _NAME_FIRST.match(text)
    if m:
        rest = m["rest"].strip()
        delimiter = _DELIMITER.search(" " + rest)
        if delimiter and delimiter.start() > 0:
            padded = " " + rest
            name, body = _tidy_name(padded[: delimiter.start()]), _tidy_text(padded[delimiter.end():])
        else:
            words = rest.split()
            count = split_name(words)
            name, body = _tidy_name(" ".join(words[:count])), _tidy_text(" ".join(words[count:]))
            if name and known_name is not None and not known_name(name):
                return None
        return {"action": "send", "to": name, "text": body} if name and body else None
    return None
