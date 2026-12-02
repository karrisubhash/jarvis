"""Long-term memory: a few facts about the user that survive across conversations.

Stored in a small JSON file (`data/memory.json`): a profile (`name`, `home_city`) and up to 300 short
free-text notes. Secrets and credentials are refused. Everything stored comes from the user's speech,
so it is sanitised before it is saved and again when it is rendered into the system prompt.

Only a few hundred characters of it reach the model with each request, so the notes shown are the ones
that relate to what the user just asked (shared words), topped up with the newest. `search` finds notes
on a topic when the model needs to look further than that.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Literal

from app.observability.redaction import redact_text

log = logging.getLogger(__name__)

Topic = Literal["name", "home_city", "note"]


def write_json_atomic(path: Path, text: str, tries: int = 4) -> None:
    """Write `text` to `path` through a synced temp file. The previous good copy stays as `<name>.bak`.
    The final replace is retried: OneDrive or antivirus can hold the file for a moment."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        _keep_backup(path)
        for attempt in range(tries):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == tries - 1:
                    raise
                time.sleep(0.05 * (attempt + 1))
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _keep_backup(path: Path) -> None:
    try:
        data = path.read_bytes()
        json.loads(data)  # a corrupt file must never replace the last good backup
        path.with_name(path.name + ".bak").write_bytes(data)
    except (OSError, ValueError):
        pass


def read_json(path: Path) -> Any:
    """The parsed JSON in `path`; when the file is there but unreadable or corrupt, the `.bak` copy.
    None when there is nothing usable (including no file at all)."""
    path = Path(path)
    for candidate in (path, path.with_name(path.name + ".bak")):
        try:
            return json.loads(candidate.read_text(encoding="utf-8"))
        except FileNotFoundError:
            if candidate == path:
                return None
        except (OSError, ValueError) as exc:
            log.warning("Could not read %s (%s)%s", candidate, exc, "; trying the backup" if candidate == path else "")
    return None

MAX_NOTES = 300
MAX_NOTE_CHARS = 120
MAX_PROFILE_CHARS = 60
MAX_RENDER_CHARS = 800
LISTED_NOTES = 10        # `listing()` reads out this many (the newest) and counts the rest
PROFILE_KEYS = ("name", "home_city")

_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f​-‏ -‮⁦-⁩﻿]")
_TAG = re.compile(r"<[^>]{0,200}>")
_ODD_CHARS = re.compile(r"[<>`{}\[\]\\|]")
_RULES = re.compile(r"[#=*~_\-]{3,}")
_SPACE = re.compile(r"\s+")

_SECRET_WORDS = re.compile(
    r"\b(passwords?|passwd|pwd|passcodes?|pass\s?phrases?|pins?|otps?|api[\s_-]?keys?|access[\s_-]?keys?|"
    r"private[\s_-]?keys?|secret|secrets|tokens?|credentials?|cvv|cvc|card\s+(?:number|no)|credit\s+card|"
    r"debit\s+card|aadhaar|aadhar|ssn|social\s+security|bank\s+account|account\s+number|ifsc)\b",
    re.IGNORECASE,
)
_LONG_DIGITS = re.compile(r"\d(?:[\s\-.]?\d){8,}")
_DIGIT_WORDS = re.compile(
    r"\b(?:(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)\b[\s,.\-]*){6,}", re.IGNORECASE)
_KEY_LIKE = re.compile(
    r"(?<![A-Za-z0-9])(?=[A-Za-z0-9+/_\-]*\d)(?=[A-Za-z0-9+/_\-]*[A-Za-z])[A-Za-z0-9+/_\-=]{20,}(?![A-Za-z0-9])")
_LONG_BLOB = re.compile(r"(?<![A-Za-z0-9])[A-Za-z0-9+/_\-]{32,}(?![A-Za-z0-9])")

_CLEAR_ALL = {"everything", "all", "all of it", "everything about me", "all memory", "all memories"}
_PROFILE_ALIASES = {"name": "name", "my name": "name", "home city": "home_city", "home_city": "home_city",
                    "city": "home_city", "my city": "home_city", "my home city": "home_city",
                    "home": "home_city", "hometown": "home_city"}
_LABELS = {"name": "name", "home_city": "home city"}

_WORD = re.compile(r"[^\W_]{3,}")
_STOP = frozenset((
    "the and for are was were you your yours not but can has have had his her its our out all any "
    "how what when where who why which that this these those with from into about they them then "
    "than there here would could should will just like more some also does did doing get got "
    "tell please jarvis").split())


def _stems(text: str) -> set[str]:
    """Lower-cased content words of `text`, with a plural 's' and common endings trimmed, so
    "cats" matches "cat" and "playing" matches "play"."""
    out: set[str] = set()
    for word in _WORD.findall(text.casefold()):
        if word in _STOP:
            continue
        for suffix in ("ing", "ed", "es", "s"):
            if len(word) > len(suffix) + 2 and word.endswith(suffix):
                word = word[: -len(suffix)]
                break
        out.add(word)
    return out


def sanitize(text: str, limit: int | None = None) -> str:
    """Make user text safe to show to the model: one plain line, no control characters, no tags
    or delimiter-like markup."""
    text = _CONTROL.sub(" ", str(text))
    text = _TAG.sub(" ", text)
    text = _ODD_CHARS.sub(" ", text)
    text = _RULES.sub(" ", text)
    text = _SPACE.sub(" ", text).strip(" \t-:;,")
    if limit is not None and len(text) > limit:
        text = text[:limit].rstrip(" ,;:-.")
    return text


def reject_reason(text: str) -> str | None:
    """A speakable reason if `text` looks like a secret or credential, else None."""
    if redact_text(text) != text:
        return "I don't store passwords or secrets."
    if _SECRET_WORDS.search(text):
        return "I don't store passwords or secrets."
    if _LONG_DIGITS.search(text) or _DIGIT_WORDS.search(text):
        return "I don't store long numbers like card or account numbers."
    if _KEY_LIKE.search(text) or _LONG_BLOB.search(text):
        return "That looks like a key or secret, so I won't store it."
    return None


class MemoryStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._profile: dict[str, str] = {}
        self._notes: list[str] = []
        self._load()

    # --- persistence ---------------------------------------------------------------------------

    def _load(self) -> None:
        with self._lock:
            self._profile, self._notes = {}, []
            try:
                raw = self.path.read_text(encoding="utf-8")
            except FileNotFoundError:
                return
            except (OSError, UnicodeDecodeError) as e:
                log.warning("memory file unreadable (%s)", e)
                self._backup_corrupt()
                return
            if not raw.strip():
                return
            try:
                data = json.loads(raw)
                if not isinstance(data, dict):
                    raise ValueError("not an object")
            except ValueError:
                log.warning("memory file is corrupt; starting empty")
                self._backup_corrupt()
                return
            profile = data.get("profile")
            if isinstance(profile, dict):
                for key in PROFILE_KEYS:
                    value = profile.get(key)
                    if isinstance(value, str) and (clean := sanitize(value, MAX_PROFILE_CHARS)):
                        self._profile[key] = clean
            notes = data.get("notes")
            if isinstance(notes, list):
                for item in notes:
                    if isinstance(item, str) and (clean := sanitize(item, MAX_NOTE_CHARS)):
                        self._add_note(clean)

    def _backup_corrupt(self) -> None:
        try:
            os.replace(self.path, self.path.with_name(self.path.name + ".bak"))
        except OSError:
            pass

    def _save(self) -> None:
        payload = json.dumps({"profile": self._profile, "notes": self._notes}, ensure_ascii=False, indent=2)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=self.path.name + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def _add_note(self, note: str) -> None:
        key = note.casefold()
        self._notes = [n for n in self._notes if n.casefold() != key]
        self._notes.append(note)
        del self._notes[:-MAX_NOTES]

    # --- public API ----------------------------------------------------------------------------

    def remember(self, text: str, topic: Topic = "note") -> str:
        """Save a fact and return a short confirmation. Raises ValueError (speakable) if refused."""
        if topic not in ("name", "home_city", "note"):
            raise ValueError("I can only remember a name, a home city or a note.")
        raw = str(text or "")
        reason = reject_reason(raw)
        if reason:
            raise ValueError(reason)
        limit = MAX_NOTE_CHARS if topic == "note" else MAX_PROFILE_CHARS
        clean = sanitize(raw, limit)
        if not clean or not re.search(r"\w", clean):
            raise ValueError("I didn't catch what to remember.")
        if reject_reason(clean):  # sanitising can join pieces that were harmless apart
            raise ValueError(reject_reason(clean) or "I won't store that.")
        with self._lock:
            old_profile, old_notes = dict(self._profile), list(self._notes)
            try:
                if topic == "note":
                    self._add_note(clean)
                else:
                    self._profile[topic] = clean
                self._save()
            except BaseException:
                self._profile, self._notes = old_profile, old_notes
                raise
        if topic == "name":
            return f"Okay, I'll call you {clean}."
        if topic == "home_city":
            return f"Got it, your home city is {clean}."
        return "Saved."

    def forget(self, text: str) -> int:
        """Remove the profile value or notes containing `text` (case-insensitive). "everything" or "all"
        clears all. Returns how many things were removed."""
        query = sanitize(str(text or "")).casefold()
        if not query:
            raise ValueError("Tell me what to forget.")
        with self._lock:
            old_profile, old_notes = dict(self._profile), list(self._notes)
            if query in _CLEAR_ALL:
                removed = len(self._profile) + len(self._notes)
                self._profile, self._notes = {}, []
            else:
                removed = 0
                alias = _PROFILE_ALIASES.get(query)
                for key in list(self._profile):
                    if key == alias or query in self._profile[key].casefold():
                        del self._profile[key]
                        removed += 1
                kept = [n for n in self._notes if query not in n.casefold()]
                removed += len(self._notes) - len(kept)
                self._notes = kept
            if not removed:
                return 0
            try:
                self._save()
            except BaseException:
                self._profile, self._notes = old_profile, old_notes
                raise
            return removed

    def profile(self) -> dict[str, str]:
        with self._lock:
            return dict(self._profile)

    def notes(self) -> list[str]:
        with self._lock:
            return list(self._notes)

    def home_city(self) -> str:
        with self._lock:
            return self._profile.get("home_city", "")

    def listing(self) -> str:
        """What is remembered, as a sentence Jarvis can read out."""
        with self._lock:
            profile, notes = dict(self._profile), list(self._notes)
        if not profile and not notes:
            return "I don't have anything saved about you yet."
        parts = [f"your {_LABELS[k]} is {profile[k]}" for k in PROFILE_KEYS if k in profile]
        parts += notes[-LISTED_NOTES:]
        more = len(notes) - LISTED_NOTES
        tail = f"; and {more} older note{'s' if more != 1 else ''} (ask me about a topic to hear them)" if more > 0 else ""
        return "I remember: " + "; ".join(parts) + tail + "."

    def render(self, query: str = "") -> str:
        """The block for the system prompt (at most MAX_RENDER_CHARS characters), or "" when empty.
        With the user's request as `query`, notes that share words with it come first, then the newest."""
        with self._lock:
            profile, notes = dict(self._profile), list(self._notes)
        facts = [f"{_LABELS[k]} {v}" for k in PROFILE_KEYS if (v := sanitize(profile.get(k, ""), MAX_PROFILE_CHARS))]
        clean_notes = [n for n in (sanitize(n, MAX_NOTE_CHARS) for n in notes) if n]
        if not facts and not clean_notes:
            return ""
        base = "What you know about the user:" + (" " + "; ".join(facts) + "." if facts else "")
        out = base[:MAX_RENDER_CHARS]
        if clean_notes:
            suffix = " Notes:"
            if len(out) + len(suffix) < MAX_RENDER_CHARS:
                out += suffix
                # the notes about this request first, then the newest; shown in the order they were saved
                chosen: list[tuple[int, str]] = []
                used = len(out)
                for index in self._priority(clean_notes, query):
                    note = clean_notes[index]
                    line = f" - {note}" + ("" if note.endswith((".", "!", "?")) else ".")
                    if used + len(line) > MAX_RENDER_CHARS:
                        continue  # a shorter note further down may still fit
                    chosen.append((index, line))
                    used += len(line)
                if chosen:
                    out += "".join(line for _, line in sorted(chosen))
                else:
                    out = out[: -len(suffix)]
        return out[:MAX_RENDER_CHARS]

    @staticmethod
    def _priority(notes: list[str], query: str) -> list[int]:
        """Indexes into `notes`, best first: those sharing words with `query` (most shared first, newer
        on a tie), then every other note, newest first."""
        newest_first = list(range(len(notes) - 1, -1, -1))
        wanted = _stems(query or "")
        if not wanted:
            return newest_first
        scored = [(len(wanted & _stems(notes[i])), i) for i in newest_first]
        related = sorted((item for item in scored if item[0] > 0), key=lambda item: (-item[0], -item[1]))
        seen = {i for _, i in related}
        return [i for _, i in related] + [i for i in newest_first if i not in seen]

    def search(self, query: str, limit: int = 8) -> list[str]:
        """Notes that share words with `query` (or contain it), best match first. Empty when none do."""
        text = sanitize(str(query or "")).casefold()
        if not text:
            return []
        with self._lock:
            notes = list(self._notes)
        wanted = _stems(text)
        scored = []
        for index, note in enumerate(notes):
            score = len(wanted & _stems(note)) + (2 if text in note.casefold() else 0)
            if score:
                scored.append((score, index, note))
        scored.sort(key=lambda item: (-item[0], -item[1]))
        return [note for _, _, note in scored[:limit]]
