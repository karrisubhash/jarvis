"""Turn a model reply into text that sounds right when read aloud (SAPI and Piper alike).

`speakable()` removes markup and expands symbols/abbreviations; `split_sentences()` cuts the
result into sentences for sentence-by-sentence synthesis. Plain words and numbers are never
rewritten beyond the explicit rules below."""

from __future__ import annotations

import re

# -- markdown / URLs / emoji ----------------------------------------------------------------

_CODE_FENCE = re.compile(r"```[^\n]*\n?(.*?)```", re.S)
_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\((?:[^()\s]|\([^)]*\))*(?:\s+\"[^\"]*\")?\)")
_URL = re.compile(r"(?:https?://|ftp://|www\.)[^\s<>()\"']+", re.I)
_BARE_DOMAIN_PATH = re.compile(r"\b[\w-]+(?:\.[\w-]+)*\.(?:com|org|net|io|dev|co\.uk|gov|edu)/[^\s<>()\"']*", re.I)
_HEADER = re.compile(r"^[ \t]{0,3}#{1,6}[ \t]+", re.M)
_BULLET = re.compile(r"^[ \t]*(?:[-*+•▪◦‣]|\d{1,3}[.)])[ \t]+", re.M)
_QUOTE = re.compile(r"^[ \t]*>[ \t]?", re.M)
_RULE = re.compile(r"^[ \t]*(?:[-*_=]{3,})[ \t]*$", re.M)
_TABLE_BAR = re.compile(r"^\s*\|?[\s:|-]+\|[\s:|-]*$", re.M)  # |---|---| separator rows
_BOLD = re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1", re.S)
_ITALIC_STAR = re.compile(r"(?<![\w*])\*(?=[^\s*])(.+?)(?<=[^\s*])\*(?![\w*])", re.S)
_ITALIC_UNDER = re.compile(r"(?<![\w_])_(?=[^\s_])(.+?)(?<=[^\s_])_(?![\w_])", re.S)
_STRIKE = re.compile(r"~~(.+?)~~", re.S)
_HTML_TAG = re.compile(r"</?[A-Za-z][^<>]{0,80}>")

_EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U00002B00-\U00002BFF\U0000FE00-\U0000FE0F"
    "\U0000200D\U000020E3\U0001F1E6-\U0001F1FF\U00002300-\U000023FF\U00002190-\U000021FF]+"
)

# -- numbers and symbols --------------------------------------------------------------------

_DEGREES = re.compile(r"(?<![\w])(-?\d+(?:\.\d+)?)\s*°\s*([CcFf])\b")
_DEGREES_ONLY = re.compile(r"(?<![\w])(-?\d+(?:\.\d+)?)\s*°(?!\s*[CcFf]\b)")
_PERCENT = re.compile(r"\s*%")
_AMP = re.compile(r"\s*&\s*")
_THOUSANDS = re.compile(r"(?<![\d,.])(\d{1,3}(?:,\d{3})+)(?![\d]|,\d)")
_TIME = re.compile(r"(?<![\d:.])([01]?\d|2[0-3]):([0-5]\d)(?![\d:])(?!\s*(?:[AaPp]\.?[Mm]\b))")
_RANGE = re.compile(r"(?<![\d.,:/\-])(\d+(?:\.\d+)?)(?:-|\s?[–—]\s?)(\d+(?:\.\d+)?)(?![\d:/\-])")
_TIME_RANGE = re.compile(r"(?<![\d:])(\d{1,2}:\d{2})\s?[-–—]\s?(\d{1,2}:\d{2})(?![\d:])")

_ABBREVIATIONS = [
    (re.compile(r"\be\.g\.,?", re.I), "for example,"),
    (re.compile(r"\bi\.e\.,?", re.I), "that is,"),
    (re.compile(r"\betc\.(?=\s+[a-z])"), "etcetera"),
    (re.compile(r"\betc\.", re.I), "etcetera."),
    (re.compile(r"\bvs\.?(?=\s)", re.I), "versus"),
    (re.compile(r"\bapprox\.(?=\s)", re.I), "approximately"),
    (re.compile(r"\bw/o\b", re.I), "without"),
    (re.compile(r"\bw/(?=\s)", re.I), "with"),
]
# Titles are left alone ("Dr." is read right by both engines); only make sure the period
# doesn't read as a sentence end in split_sentences().
_NO_BREAK_ABBR = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "mt", "vs", "approx", "inc", "ltd", "corp",
    "e.g", "i.e", "u.s", "u.k", "a.m", "p.m", "fig", "dept",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sept", "oct", "nov",
}

_SPACE = re.compile(r"[ \t   ]+")
_REPEAT_PUNCT = re.compile(r"([,;:])(?:\s*\1)+")
_DOTS = re.compile(r"(?<!\.)\.{2,}(?!\.)|…")
_ELLIPSIS_MID = re.compile(r"(?:\.{2,}|…)\s*(?=[a-z])")


# "at 3:45", "it's 3:45", "alarm for 7:30" are clock times; "The song is 3:45 long" and "Timer: 2:30 left" are not.
_CLOCK_BEFORE = re.compile(r"(?:\b(?:at|by|around|until|till|before|after|from|since|for|to)|\b(?:it|that)(?:'s| is))\s*$",
                           re.I)
_TIMER_BEFORE = re.compile(r"\b(?:timers?|countdown|stopwatch|duration)\b[^.!?]*$", re.I)
_DURATION_AFTER = re.compile(r"\s*(?:long|left|remaining|total|runtime|hours?|hrs?|minutes?|mins?|seconds?|secs?)\b", re.I)


def _is_clock_time(match: re.Match) -> bool:
    before = match.string[:match.start()]
    if _TIMER_BEFORE.search(before):
        return False
    if _CLOCK_BEFORE.search(before):
        return True
    return int(match.group(1)) >= 13 and not _DURATION_AFTER.match(match.string[match.end():])  # 24-hour time


def _time(match: re.Match) -> str:
    if not _is_clock_time(match):
        return match.group(0)
    hour, minute = int(match.group(1)), match.group(2)
    suffix = "AM" if hour < 12 else "PM"
    hour12 = hour % 12 or 12
    if minute == "00":
        return f"{hour12} {suffix}"      # "10:00" -> "10 AM", "00:00" -> "12 AM"
    return f"{hour12}:{minute} {suffix}"


def _range(match: re.Match) -> str:
    """'3-5' reads as 'three to five'; a phone number or ID ('555-1234', '98765-43210', '24-7') stays as it is."""
    low, high = match.group(1), match.group(2)
    whole = [side.split(".")[0] for side in (low, high)]
    years = all(len(side) == 4 and 1800 <= int(side) <= 2199 for side in whole) and int(whole[0]) < int(whole[1])
    if (any(len(side) >= 4 for side in whole) and not years) or (low, high) == ("24", "7"):
        return match.group(0)
    return f"{low} to {high}"


def _degrees(match: re.Match) -> str:
    unit = "Celsius" if match.group(2).upper() == "C" else "Fahrenheit"
    return f"{match.group(1)} degrees {unit}"


def _strip_markdown(text: str) -> str:
    text = _CODE_FENCE.sub(lambda m: "\n" + m.group(1).strip() + "\n", text)
    text = _IMAGE.sub(lambda m: m.group(1), text)
    text = _LINK.sub(lambda m: m.group(1), text)
    text = _HTML_TAG.sub("", text)
    text = _URL.sub("", text)
    text = _BARE_DOMAIN_PATH.sub("", text)
    text = _RULE.sub("", text)
    text = _TABLE_BAR.sub("", text)
    text = _HEADER.sub("", text)
    text = _QUOTE.sub("", text)
    text = _BULLET.sub("", text)
    for _ in range(2):  # nested emphasis like ***bold italic***
        text = _BOLD.sub(lambda m: m.group(2), text)
        text = _STRIKE.sub(lambda m: m.group(1), text)
    text = _ITALIC_STAR.sub(lambda m: m.group(1), text)
    text = _ITALIC_UNDER.sub(lambda m: m.group(1), text)
    text = text.replace("`", "")
    if "|" in text:  # table rows: "| a | b |" -> "a, b"
        text = "\n".join(re.sub(r"\s*\|\s*", ", ", line.strip().strip("|").strip()) if "|" in line else line
                         for line in text.split("\n"))
    return text


def _end_with_stop(line: str) -> str:
    line = line.strip()
    if line and line[-1] not in ".!?:;,":
        line += "."
    elif line and line[-1] in ":;,":
        line = line[:-1] + "."
    return line


def speakable(text: str) -> str:
    """Rewrite `text` so a speech engine reads it naturally. Empty input gives ''."""
    if not text:
        return ""
    text = _strip_markdown(text.replace("\r\n", "\n").replace("\r", "\n"))
    text = _EMOJI.sub("", text)
    # each line is its own sentence; blank lines are just breaks
    lines = [_end_with_stop(line) for line in text.split("\n")]
    text = " ".join(line for line in lines if line and re.search(r"\w", line))
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')

    text = _DEGREES.sub(_degrees, text)
    text = _DEGREES_ONLY.sub(lambda m: f"{m.group(1)} degrees", text)
    text = _PERCENT.sub(" percent", text)
    text = _AMP.sub(" and ", text)
    text = _THOUSANDS.sub(lambda m: m.group(1).replace(",", ""), text)
    text = _TIME_RANGE.sub(r"\1 to \2", text)
    text = _TIME.sub(_time, text)
    text = _RANGE.sub(_range, text)
    for pattern, replacement in _ABBREVIATIONS:
        text = pattern.sub(replacement, text)

    text = _ELLIPSIS_MID.sub(", ", text)  # a trailing-off pause mid-sentence
    text = _DOTS.sub(".", text)
    text = _REPEAT_PUNCT.sub(r"\1", text)
    text = re.sub(r"([!?])[!?]{2,}", r"\1", text)  # "?!?!" / "!!!" -> one mark
    text = re.sub(r"\.{2,}", ".", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([,;:])\s*\.", ".", text)
    text = re.sub(r"([.!?])\s*,", r"\1", text)
    text = _SPACE.sub(" ", text)
    return text.strip()


_SENTENCE_END = re.compile(r"[.!?]+[\"')\]]*(?=\s)")


def _ends_sentence(text: str, end: int, start: int) -> bool:
    """Is the terminator ending at `end` (exclusive) really the end of a sentence?"""
    chunk = text[start:end]
    if not chunk.rstrip("\"')]").endswith("."):
        return True  # "!" or "?"
    words = re.findall(r"[\w.]+", chunk)
    last = words[-1].rstrip(".").lower() if words else ""
    if last in _NO_BREAK_ABBR:
        # "No." followed by a capital is ambiguous, treat as an abbreviation only before a digit
        return False
    if re.fullmatch(r"[A-Za-z]", last):  # an initial: "J. Smith"
        return False
    if "." in last:  # "e.g", "U.S"
        return False
    return True


def split_sentences(text: str) -> list[str]:
    """Split into sentences, keeping decimals ("3.5"), abbreviations ("Dr.", "e.g.") and
    times intact. Concatenating the result with spaces gives back the text (whitespace aside)."""
    text = text.strip()
    if not text:
        return []
    sentences: list[str] = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        end = match.end()
        nxt = text[end:].lstrip()
        if not _ends_sentence(text, match.start() + len(match.group().rstrip("\"')]")), start):
            continue
        if nxt and nxt[0].islower() and match.group().startswith("."):
            continue  # ". and then" - almost surely not a boundary
        piece = text[start:end].strip()
        if piece:
            sentences.append(piece)
        start = end
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences
