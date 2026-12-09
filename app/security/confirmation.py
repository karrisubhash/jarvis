"""Human-in-the-loop confirmation (README §31, §58).

Anything the confirmer can't clearly interpret as "yes" counts as "no".
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from app.security.risk import RiskLevel


@dataclass(frozen=True)
class ConfirmationRequest:
    tool: str
    summary: str          # human-readable action, e.g. "close Notepad (2 open windows)"
    risk: RiskLevel
    reason: str
    ask: str = ""         # the exact question to speak, when the tool has a shorter one than the standard
    origin: str = ""      # "telegram" for a request sent from the phone: the question goes there

    @property
    def question(self) -> str:
        if self.ask:
            return self.ask
        prefix = "This is destructive. " if self.risk >= RiskLevel.DESTRUCTIVE else ""
        return f"{prefix}I'm about to {self.summary}. Should I go ahead?"


class Confirmer(Protocol):
    def confirm(self, request: ConfirmationRequest) -> "bool | Answer": ...


_NEGATIVE = re.compile(
    r"\b(no|nope|nah|don'?t|do not|stop|cancel|abort|negative|wait|hold on|never ?mind|not)\b"
)
_AFFIRMATIVE = re.compile(
    r"\b(yes|yeah|yep|yup|sure|confirm(ed)?|go ahead|do it|proceed|okay|ok|affirmative|please do|correct)\b"
)


@dataclass(frozen=True)
class Answer:
    """How the user answered "Should I go ahead?". Truthy only for a clear yes, so code and
    confirmers that just want a bool keep working."""

    verdict: str = "no"      # "yes" | "no" | "unclear"
    extra: str = ""          # what the user said besides yes/no, when it redirects the request
    remember: bool = False   # "...and don't ask me again": stop asking for this tool this session

    def __bool__(self) -> bool:
        return self.verdict == "yes"


_YES_WORDS = (
    r"yes|yeah|yep|yup|yea|sure|confirm(?:ed)?|go ahead|do it|do that|proceed|okay|ok|alright|all right|"
    r"affirmative|please do|correct|absolutely|definitely|of course|go for it|sounds good|fine|"
    r"(?:close|send|open|delete|remove|run|type|press|play|stop|post|reply|forward) (?:it|that|them)"
)
_NO_WORDS = (
    r"no|nope|nah|don'?t|do not|stop|cancel|abort|negative|wait|hold on|never ?mind|not|leave it|forget it|"
    r"not now|dont"
)
_YES = re.compile(rf"\b(?:{_YES_WORDS})\b")
_NO = re.compile(rf"\b(?:{_NO_WORDS})\b")
_REMEMBER = re.compile(r"\b(?:and |but |also |please )?(?:don'?t|do not|no need to|stop|quit) ask(?:ing)?(?: me)?(?: again| anymore| any more)?\b"
                       r"|\bno need to ask\b")
# Words that carry no instruction: what is left after removing yes/no words decides whether the
# user said something more.
_NOISE = {"please", "thanks", "thank", "you", "it", "that", "this", "now", "then", "just", "and", "the", "a", "an",
          "jarvis", "i", "am", "is", "its", "it's", "that's", "thats", "right", "sir", "again", "so", "well", "uh", "um",
          "hmm", "mm", "ah", "er", "oh", "me", "to", "do", "go", "but", "yes", "no", "on", "of", "ahead", "for"}
_MAX_CORRECTION_WORDS = 14
# After a yes, these words mean the user wants something else ("Yes. Search for Nogzai.", "Yes, but text him").
_REDIRECT = re.compile(
    r"\b(?:search|look|open|close|call|ring|dial|send|message|text|mail|email|play|type|write|delete|remove|run|"
    r"find|show|tell|ask|reply|forward|start|launch|switch|set|turn|make|create|save|copy|move|rename|install|"
    r"book|buy|pay|order|instead|rather|other|another|different|wrong|but|except|only|someone|somebody|else|"
    r"first|second|third|last|video|voice)\b")
_STARTS_YES = re.compile(rf"^(?:{_YES_WORDS})\b")
# Capitalised words that aren't names
_NOT_NAMES = {"i", "i'm", "im", "i'll", "i've", "i'd", "jarvis", "ok", "okay"}


def _just_a_yes(original: str, normalized: str) -> bool:
    """'Yes, I was saying that.' (2026-12-08, a misheard yes): a yes, and then words that ask for nothing else. Not
    when the words name someone ('Yes, Nagesh Office': maybe which person) or ask for something
    ('Yes. Search for Nogzai.')."""
    if not _STARTS_YES.match(normalized) or _REDIRECT.search(normalized):
        return False
    tokens = re.findall(r"[^\W\d_][\w']*|[.!?]", original)
    after_stop = True
    for token in tokens:
        if token in ".!?":
            after_stop = True
            continue
        if not after_stop and token[0].isupper() and token.lower() not in _NOT_NAMES:
            return False   # a name after the yes
        after_stop = False
    return True
# Not an answer at all: a greeting, someone else on the phone, or "what? / sorry? / say again" because the
# question wasn't heard. These ask the question again instead of counting as a correction (a "no").
_NOT_AN_ANSWER = {"hello", "hey", "hi", "hiya", "huh", "what", "whats", "what's", "sorry", "pardon", "excuse",
                  "come", "again", "say", "said", "repeat", "did", "can", "could", "would", "mean", "question",
                  "hear", "heard", "didn't", "catch", "missed", "one", "more", "time", "once"}


def interpret_answer(text: str | None) -> Answer:
    """Read a spoken or typed answer to a confirmation question.

    - A clear yes (or "close it", "alright") -> yes; a clear no -> no. Negatives win.
    - "...and don't ask me again" -> that answer, plus `remember`.
    - Yes/no *plus* a new instruction ("Yes. Search for Hanish.", "Not Honey, search for PDF.") is
      not an approval of what was asked: it is a no, with what was said passed on as `extra`. A yes followed
      by words that neither ask for anything nor name anyone ("Yes, I was saying that.") is still a yes.
    - Something that is neither ("It's Chandu.") is read as a correction: no, with `extra`.
    - Mumbling, "Hello?", "What? Say that again" or a long ramble with no yes/no -> unclear (ask again).
    """
    if not text or not text.strip():
        return Answer("unclear")
    original = " ".join(text.split())
    normalized = re.sub(r"[^a-z' ]+", " ", original.lower().replace("’", "'"))
    normalized = " ".join(normalized.split())
    remember = bool(_REMEMBER.search(normalized))
    normalized = " ".join(_REMEMBER.sub(" ", normalized).split())

    has_no, has_yes = bool(_NO.search(normalized)), bool(_YES.search(normalized))
    residue = _YES.sub(" ", _NO.sub(" ", normalized))
    content = [w for w in residue.split() if w not in _NOISE]
    meaningful = [w for w in content if w not in _NOT_AN_ANSWER]  # "What? No." is just a no

    if has_no:
        # "No." / "Don't." / "Not now." decline; "No, Chandu" / "Not Honey. Search for PDF." also correct.
        return Answer("no", original if meaningful else "")
    if has_yes:
        if len(meaningful) >= 2 and not _just_a_yes(original, normalized):
            return Answer("no", original)  # "Yes. Search for Nogzai.": a new request, not an approval
        return Answer("yes", remember=remember)
    if not meaningful:
        return Answer("unclear")  # "Hello?", "What?", "Sorry, say that again": ask again
    if len(content) > _MAX_CORRECTION_WORDS:
        return Answer("unclear")
    return Answer("no", original)  # "It's Chandu.": neither yes nor no, so don't act - pass it on


def parse_yes_no(text: str | None) -> bool | None:
    """Interpret a spoken/typed answer. Negatives win over affirmatives; unclear -> None."""
    if not text:
        return None
    normalized = re.sub(r"[^a-z' ]+", " ", text.lower()).strip()
    if _NEGATIVE.search(normalized):
        return False
    if _AFFIRMATIVE.search(normalized):
        return True
    return None


class ConsoleConfirmer:
    """Asks on the terminal (text mode)."""

    def confirm(self, request: ConfirmationRequest) -> bool:
        try:
            answer = input(f"\n  ! {request.question} [y/N] ")
        except (EOFError, KeyboardInterrupt):
            print()
            return False
        if answer.strip().lower() in {"y"}:
            return True
        return parse_yes_no(answer) is True


class DenyAllConfirmer:
    """For non-interactive contexts: anything that needs confirmation is declined."""

    def confirm(self, request: ConfirmationRequest) -> bool:
        return False
