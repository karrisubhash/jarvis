"""Who is "Chandu"? Names -> emails and phone numbers, for the email and WhatsApp tools.

Two sources, merged:
- a small YAML file of people you've told Jarvis about ("remember that Chandu's number is ..."),
  which also holds aliases for names the recogniser mishears;
- your Google Contacts, once Google is connected (read-only).

Matching tolerates spoken names: a first name, a nickname, or a near-miss spelling finds the
person. Nothing here sends anything; it only looks people up.
"""

from __future__ import annotations

import difflib
import logging
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

log = logging.getLogger("jarvis.contacts")

_PEOPLE = "https://people.googleapis.com/v1/people/me/connections"
_MIN_SCORE = 0.78
_PAGES = 3  # up to ~3,000 contacts


@dataclass
class Contact:
    name: str
    emails: list[str] = field(default_factory=list)
    phones: list[str] = field(default_factory=list)
    aliases: list[str] = field(default_factory=list)


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", text.lower().replace("’", "'")).split())


def normalize_phone(raw: str, default_country_code: str = "") -> str | None:
    """'+91 98765-43210' / '098765 43210' / '9876543210' -> '919876543210' (digits, with country
    code, as WhatsApp links need it). None if it can't be a phone number."""
    text = (raw or "").strip()
    if not text or re.search(r"[A-Za-z@]", text):
        return None
    international = text.startswith("+") or text.startswith("00")
    digits = re.sub(r"\D", "", text)
    if text.startswith("00"):
        digits = digits[2:]
    if not international:
        digits = digits.lstrip("0")  # national trunk prefix
        cc = re.sub(r"\D", "", default_country_code)
        if cc and not (len(digits) > 10 and digits.startswith(cc)):
            digits = cc + digits
    return digits if 8 <= len(digits) <= 15 else None


def looks_like_phone(raw: str) -> bool:
    text = (raw or "").strip()
    return bool(re.fullmatch(r"\+?[\d\s().\-]{7,}", text)) and sum(c.isdigit() for c in text) >= 7


def _score(query: str, contact: Contact) -> float:
    q = _norm(query)
    if not q:
        return 0.0
    names = [_norm(contact.name), *(_norm(a) for a in contact.aliases)]
    names = [n for n in names if n]
    best = 0.0
    q_tokens = q.split()
    for name in names:
        tokens = name.split()
        if q == name:
            best = max(best, 1.0)
        elif q in tokens:
            best = max(best, 0.95)                                 # a first or last name
        elif all(any(t.startswith(qt) for t in tokens) for qt in q_tokens) and len(q) >= 3:
            best = max(best, 0.9)                                  # "chak" / "chandu s"
        else:
            candidates = [name, *tokens] if len(q_tokens) == 1 else [name]
            for candidate in candidates:
                ratio = difflib.SequenceMatcher(None, q, candidate).ratio()
                best = max(best, ratio * 0.9 if ratio >= _MIN_SCORE else 0.0)
    return best


class ContactBook:
    def __init__(self, local_file: Path | str | None = None, google: Any = None,
                 ttl_s: float = 3600.0, clock: Callable[[], float] = time.monotonic):
        self._file = Path(local_file) if local_file else None
        self._google = google
        self._ttl = ttl_s
        self._clock = clock
        self._lock = threading.Lock()
        self._remote: list[Contact] | None = None
        self._remote_at = 0.0

    # -- defaults from settings, so `ContactBook()` works anywhere ----------------------

    def _path(self) -> Path:
        if self._file is None:
            from app.config.settings import load_settings

            settings = load_settings()
            self._file = settings.resolve_path(settings.integrations.contacts_file)
        return self._file

    def _client(self) -> Any:
        if self._google is None:
            from app.config.settings import load_settings
            from app.integrations.google import GoogleClient

            self._google = GoogleClient.from_settings(load_settings())
        return self._google

    # -- local file ------------------------------------------------------------------------

    def local(self) -> list[Contact]:
        try:
            data = yaml.safe_load(self._path().read_text(encoding="utf-8")) or {}
        except FileNotFoundError:
            return []
        except (OSError, yaml.YAMLError) as exc:
            log.warning("Couldn't read the contacts file: %s", exc)
            return []
        people: list[Contact] = []
        for name, entry in (data.items() if isinstance(data, dict) else []):
            entry = entry if isinstance(entry, dict) else {}
            people.append(Contact(
                name=str(name), emails=[str(e) for e in entry.get("emails", []) or []],
                phones=[str(p) for p in entry.get("phones", []) or []],
                aliases=[str(a) for a in entry.get("aliases", []) or []]))
        return people

    def add(self, name: str, *, phone: str | None = None, email: str | None = None) -> Contact:
        """Remember (or extend) a person. Saved to the local file, atomically."""
        name = " ".join(name.split())
        if not name:
            raise ValueError("a name is required")
        with self._lock:
            people = {c.name: c for c in self.local()}
            key = next((n for n in people if _norm(n) == _norm(name)), name)
            person = people.get(key) or Contact(name=key)
            if phone and phone not in person.phones:
                person.phones.append(phone)
            if email and email.lower() not in (e.lower() for e in person.emails):
                person.emails.append(email)
            people[key] = person
            path = self._path()
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {c.name: {k: v for k, v in (("phones", c.phones), ("emails", c.emails),
                                                   ("aliases", c.aliases)) if v} for c in people.values()}
            fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".contacts-", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    yaml.safe_dump(payload, handle, allow_unicode=True, sort_keys=True)
                os.replace(tmp, path)
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
        return person

    # -- Google Contacts ----------------------------------------------------------------

    def remote(self) -> list[Contact]:
        """Google Contacts (cached for an hour). Empty if Google isn't connected or lacks permission."""
        now = self._clock()
        if self._remote is not None and now - self._remote_at < self._ttl:
            return self._remote
        people: list[Contact] = []
        try:
            from app.integrations.google import CONTACTS_READONLY, GoogleError

            client = self._client()
            if client.connected() and client.has_scope(CONTACTS_READONLY):
                token = None
                for _ in range(_PAGES):
                    params = {"personFields": "names,emailAddresses,phoneNumbers", "pageSize": 1000,
                              "pageToken": token}
                    data = client.request("GET", _PEOPLE, params=params, timeout=15.0)
                    for person in data.get("connections", []) or []:
                        names = person.get("names") or [{}]
                        name = str(names[0].get("displayName", "")).strip()
                        if not name:
                            continue
                        people.append(Contact(
                            name=name,
                            emails=[str(e["value"]) for e in person.get("emailAddresses", []) or [] if e.get("value")],
                            phones=[str(p["value"]) for p in person.get("phoneNumbers", []) or [] if p.get("value")]))
                    token = data.get("nextPageToken")
                    if not token:
                        break
        except Exception as exc:  # contacts are a convenience: never let them break a request
            log.info("Google Contacts unavailable: %s", getattr(exc, "kind", type(exc).__name__))
            people = []
        self._remote, self._remote_at = people, now
        return people

    # -- lookup -----------------------------------------------------------------------------

    def find(self, query: str) -> list[Contact]:
        """People matching a spoken name, best first. Never raises."""
        try:
            merged: dict[str, Contact] = {}
            for contact in [*self.local(), *self.remote()]:
                key = _norm(contact.name)
                if not key:
                    continue
                have = merged.get(key)
                if have is None:
                    merged[key] = Contact(contact.name, list(contact.emails), list(contact.phones), list(contact.aliases))
                    continue
                have.emails += [e for e in contact.emails if e.lower() not in (x.lower() for x in have.emails)]
                have.phones += [p for p in contact.phones if p not in have.phones]
                have.aliases += [a for a in contact.aliases if a not in have.aliases]
            scored = sorted(((c, _score(query, c)) for c in merged.values()), key=lambda cs: -cs[1])
            scored = [(c, s) for c, s in scored if s >= _MIN_SCORE]
            if not scored:
                return []
            top = scored[0][1]
            return [c for c, s in scored if s >= top - 0.05][:5]  # only the real contenders
        except Exception:
            log.exception("Contact lookup failed")
            return []
