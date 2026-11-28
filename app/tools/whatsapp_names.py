"""The names Jarvis has seen in your WhatsApp, kept in `data/whatsapp_names.json`.

WhatsApp doesn't let a program read its contact list, but every search shows some of the people in it, and
those names are worth remembering for three reasons:

* Speech recognition spells them right (they are added to Whisper's vocabulary when Jarvis starts), so
  "Nagesh" stops arriving as "Nogzai".
* "Send hi to Chandu Clg" can be split into the message and the person without guessing where the name ends.
* When a name still isn't found, Jarvis can say which known name sounds closest, instead of just "nobody".

It also keeps SHORTCUTS: when you answer "Which one: Nagesh Office or Nagesh (10th)?" with "the first one", that
choice is remembered for what you said ("Nagesh"), so you are not asked again. A shortcut is only ever made
from an answer you gave yourself. Delete the file (or one line in it) to forget what was learned.
"""

from __future__ import annotations

import difflib
import json
import logging
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Iterable

from app.tools.whatsapp_ui import key

log = logging.getLogger("jarvis.tools.whatsapp_names")

MAX_NAMES = 400
MAX_ALIASES = 200
_WORD = re.compile(r"[^\W_]+", re.UNICODE)


def phonetic(text: str) -> str:
    """A rough sound-alike key, tuned for how Indian names come out of speech recognition:
    'Nogzai' and 'Nagesh' -> 'ngs', 'Bharath' and 'Barath' -> 'brt', 'Oma' and 'Uma' -> 'am'."""
    out: list[str] = []
    for word in _WORD.findall(text.casefold()):
        w = re.sub(r"[^a-z0-9]", "", word)
        for old, new in (("ph", "f"), ("sh", "s"), ("th", "t"), ("kh", "k"), ("bh", "b"), ("dh", "d"), ("gh", "g"),
                         ("ch", "c"), ("ck", "k"), ("q", "k"), ("x", "ks"), ("z", "s"), ("w", "v"), ("y", "i")):
            w = w.replace(old, new)
        w = re.sub(r"[aeiou]+", "a", w)
        w = w[:1] + w[1:].replace("a", "")          # keep only a leading vowel
        w = re.sub(r"(.)\1+", r"\1", w)
        out.append(w)
    return "".join(out)


class NameBook:
    """Persistent, thread-safe. `path=None` keeps everything in memory (tests)."""

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path else None
        self._lock = threading.RLock()
        self._names: list[str] = []            # most recently seen first
        self._aliases: dict[str, str] = {}     # key(what was said) -> the full name in WhatsApp
        self._load()

    # -- persistence ------------------------------------------------------------------------------

    def _load(self) -> None:
        if self.path is None:
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, ValueError):
            log.warning("Could not read %s; starting with no learned names", self.path)
            return
        self._names = [str(n) for n in data.get("names", []) if isinstance(n, str) and key(n)][:MAX_NAMES]
        aliases = data.get("aliases", {})
        if isinstance(aliases, dict):
            self._aliases = {str(k): str(v) for k, v in aliases.items() if key(str(k)) and key(str(v))}

    def _save(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".names-", suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"names": self._names, "aliases": self._aliases}, f, ensure_ascii=False, indent=1)
            os.replace(tmp, self.path)
        except OSError:
            log.warning("Could not save the learned WhatsApp names", exc_info=True)

    # -- names -------------------------------------------------------------------------------------

    def learn(self, names: Iterable[str]) -> None:
        """Remember names seen in WhatsApp (search results, the person just messaged)."""
        fresh = [" ".join(n.split()) for n in names]
        fresh = [n for n in fresh if key(n) and len(n) <= 60 and not re.search(r"\d{1,2}:\d{2}", n)
                 and sum(ch.isdigit() for ch in n) < 7]          # a phone number shown as a name isn't worth learning
        if not fresh:
            return
        with self._lock:
            known = {key(n): n for n in self._names}
            changed = False
            for name in reversed(fresh):                       # the first listed ends up first
                k = key(name)
                if k in known and self._names and self._names[0] == known[k]:
                    continue
                if k in known:
                    self._names.remove(known[k])
                self._names.insert(0, name)
                known[k] = name
                changed = True
            if len(self._names) > MAX_NAMES:
                del self._names[MAX_NAMES:]
                changed = True
            if changed:
                self._save()

    def names(self) -> list[str]:
        with self._lock:
            return list(self._names)

    def vocabulary(self, limit: int = 80) -> list[str]:
        """Words for Whisper's vocabulary: the parts of the names, most recent people first."""
        words: list[str] = []
        for name in self.names():
            for w in _WORD.findall(name):
                if len(w) >= 3 and w.casefold() not in {x.casefold() for x in words}:
                    words.append(w)
            if len(words) >= limit:
                break
        return words[:limit]

    def best_prefix(self, words: list[str]) -> int:
        """How many of the leading `words` form a known name ('chandu clg hi there' -> 2). 1 if none do."""
        names = self.names()
        for n in (min(3, len(words)), 2):
            if n < 2 or len(words) < n:
                continue
            spoken = [w.casefold() for w in words[:n]]
            for name in names:
                parts = [p.casefold() for p in _WORD.findall(name)]
                if all(any(p.startswith(s) for p in parts) for s in spoken):
                    return n
        return 1

    def closest(self, spoken: str, limit: int = 3) -> list[str]:
        """Known names that sound like `spoken`, best first. Only a suggestion: nothing is sent to them."""
        want_sound, want_key = phonetic(spoken), key(spoken)
        if not want_key:
            return []
        scored: list[tuple[float, str]] = []
        for name in self.names():
            sound, k = phonetic(name), key(name)
            parts = _WORD.findall(name)
            first = phonetic(parts[0]) if parts else sound
            best = max(difflib.SequenceMatcher(None, want_sound, sound).ratio(),
                       difflib.SequenceMatcher(None, want_sound, first).ratio(),
                       difflib.SequenceMatcher(None, want_key, k).ratio() * 0.9)
            if best >= 0.72:
                scored.append((best, name))
        scored.sort(key=lambda s: (-s[0], len(s[1])))
        out: list[str] = []
        for _, name in scored:
            if key(name) not in {key(o) for o in out}:
                out.append(name)
        return out[:limit]

    # -- shortcuts ---------------------------------------------------------------------------------

    def alias(self, spoken: str) -> str | None:
        with self._lock:
            return self._aliases.get(key(spoken))

    def set_alias(self, spoken: str, name: str) -> None:
        k = key(spoken)
        if not k or k == key(name):
            return
        with self._lock:
            if self._aliases.get(k) == name:
                return
            self._aliases[k] = name
            while len(self._aliases) > MAX_ALIASES:
                self._aliases.pop(next(iter(self._aliases)))
            self._save()
