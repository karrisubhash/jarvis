"""The user's own AI key: asked for once, kept on this PC.

Copies of Jarvis given to other people come without a key. After signing in, Jarvis asks for one
(a free Groq key by default), checks it with the AI service and keeps it in
data/jarvis_secrets/api_keys.json, encrypted with Windows DPAPI like the license token, so it only
works for this Windows user on this PC. A key already in the environment or .env wins. The key is
only ever sent to the AI service it belongs to, never to the license server.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from app.config.settings import Settings
from app.licensing import ProtectionError, ask_secret, clean_secret, protect, unprotect

log = logging.getLogger("jarvis.apikeys")

# Services a pasted key is recognised for, by how their keys start. All have free tiers.
PREFIXES = {"gsk_": "groq", "AIza": "gemini", "csk-": "cerebras", "sk-or-": "openrouter"}
LABELS = {"groq": "Groq", "gemini": "Google Gemini", "cerebras": "Cerebras", "openrouter": "OpenRouter"}
SIGN_UP = "https://console.groq.com/keys"


def _file(settings: Settings) -> Path:
    return settings.data_dir / "jarvis_secrets" / "api_keys.json"


def _read(settings: Settings) -> dict[str, Any]:
    try:
        data = json.loads(_file(settings).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _env_name(settings: Settings, name: str) -> str:
    return getattr(settings.llm, name).api_key_env


def service_for(key: str) -> str | None:
    return next((name for prefix, name in PREFIXES.items() if key.startswith(prefix)), None)


def saved_provider(settings: Settings) -> str | None:
    name = _read(settings).get("provider")
    return name if name in LABELS else None


def has_key(settings: Settings) -> bool:
    """Whether the configured service has a key. Claude and Ollama are set up by hand, not here."""
    name = settings.llm.provider
    return name not in LABELS or bool(os.environ.get(_env_name(settings, name)))


def load_saved(settings: Settings) -> None:
    """Put the saved keys into the environment (unless set already), and use the main key's service
    when the configured one has no key. Extra keys (`--add-key`) become the fallback services."""
    data = _read(settings)
    for extra, protected in _extra(data).items():
        env = _env_name(settings, extra)
        if not os.environ.get(env):
            value = unprotect(protected)
            if value:
                os.environ[env] = value
            else:
                log.warning("The saved %s key can't be read by this Windows account; skipping it", LABELS[extra])
    name = data.get("provider")
    if name not in LABELS:
        return
    env = _env_name(settings, name)
    if not os.environ.get(env):
        key = unprotect(data.get("key", ""))
        if not key:
            log.warning("The saved API key can't be read by this Windows account; asking for it again")
            return
        os.environ[env] = key
    if not has_key(settings):
        settings.llm.provider = name


def _extra(data: dict[str, Any]) -> dict[str, str]:
    """The extra keys in a saved file, by service (still encrypted). Files from before there could be
    several keys have none."""
    more = data.get("more")
    if not isinstance(more, dict):
        return {}
    return {name: value for name, value in more.items()
            if name in LABELS and name != data.get("provider") and isinstance(value, str) and value}


def saved_services(settings: Settings) -> list[str]:
    """The services with a saved key, the main one first."""
    data = _read(settings)
    main = [data["provider"]] if data.get("provider") in LABELS else []
    return main + sorted(_extra(data))


def _write(settings: Settings, data: dict[str, Any]) -> None:
    path = _file(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def save(settings: Settings, name: str, key: str) -> None:
    """Save `key` as the main key; extra keys already saved are kept.
    Raises ProtectionError (and writes nothing) when Windows can't encrypt the key."""
    protected = protect(key)
    more = {k: v for k, v in _extra(_read(settings)).items() if k != name}
    data: dict[str, Any] = {"provider": name, "key": protected}
    if more:
        data["more"] = more
    _write(settings, data)


def save_extra(settings: Settings, name: str, key: str) -> None:
    """Save `key` for an extra service. With no main key yet, or for the main key's own service, it
    becomes (or replaces) the main key. Raises ProtectionError (writing nothing) like `save`."""
    data = _read(settings)
    if data.get("provider") not in LABELS or data.get("provider") == name:
        save(settings, name, key)
        return
    protected = protect(key)
    data["more"] = {**_extra(data), name: protected}
    _write(settings, data)


def verify(settings: Settings, name: str, key: str, timeout_s: float = 15) -> bool | None:
    """True = the service accepted the key, False = it refused it, None = couldn't tell (offline).
    Listing the models costs nothing."""
    base = getattr(settings.llm, name).base_url.rstrip("/")
    request = urllib.request.Request(base + "/models", headers={
        "Authorization": f"Bearer {key}", "User-Agent": "jarvis-agent", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout_s):
            return True
    except urllib.error.HTTPError as exc:
        return False if exc.code in (400, 401, 403) else None    # Gemini answers 400 for a bad key
    except (urllib.error.URLError, OSError, ValueError):
        return None


ADD_STEPS = """
Each free AI service allows only so many words a minute. With a second (and third) service, Jarvis
moves to the next one when the first is busy, instead of waiting or using a weaker model.
Free keys that work here:
  - Cerebras (same model as Groq):  https://cloud.cerebras.ai  -> API Keys   (starts with csk-)
  - Google Gemini:                  https://aistudio.google.com/apikey       (starts with AIza)
  - OpenRouter (free models):       https://openrouter.ai/keys               (starts with sk-or-)
Paste one key here with right-click or Ctrl+V and press Enter. It stays hidden while you paste.
Keys are kept encrypted on this PC and each is only ever sent to its own AI service."""


def ask_for_key(settings: Settings, ask: Callable[[str], str] = ask_secret,
                check: Callable[[Settings, str, str], bool | None] = verify, add: bool = False) -> bool:
    """Ask for a key until one is accepted (three tries). True once one is saved and in use.
    With `add`, the key is kept as an extra service next to the main one (`--add-key`)."""
    if add:
        print(ADD_STEPS)
    else:
        print("\nJarvis works with your own AI key. Getting a free one takes a minute:\n"
              f"  1. Open {SIGN_UP} and sign in.\n"
              "  2. Choose 'Create API Key', give it any name, and copy the key (it starts with gsk_).\n"
              "  3. Paste it here with right-click or Ctrl+V and press Enter. It stays hidden while you paste.\n"
              "The key is kept on this PC and is only ever sent to the AI service.")
    for _ in range(3):
        try:
            key = clean_secret(ask("API key: "))
        except (EOFError, KeyboardInterrupt):
            print()
            return False
        if not key:
            continue
        name = service_for(key)
        if name is None:
            print("That doesn't look like an API key (a Groq key starts with gsk_). Copy the whole key and try again.")
            continue
        label = LABELS[name]
        print(f"Checking the key with {label}...")
        ok = check(settings, name, key)
        if ok is False:
            print(f"{label} didn't accept that key. Copy the whole key again and paste it.")
            continue
        try:
            (save_extra if add else save)(settings, name, key)
            kept = "Saved"
        except ProtectionError:
            kept = "Using (NOT saved: Windows can't encrypt it on this PC, so you'll be asked again next time)"
        os.environ[_env_name(settings, name)] = key
        if not add or saved_services(settings)[:1] == [name]:
            settings.llm.provider = name
        note = "" if ok else f" (couldn't reach {label} to check it - no internet?)"
        print(f"{kept} your {label} key ending in ...{key[-4:]}{note}.")
        if add:
            names = [LABELS[n] for n in saved_services(settings)] or [label]
            print(f"Jarvis now uses: {' -> '.join(names)} (the next one when one is busy). Restart Jarvis to use it.")
        return True
    return False


def run_set_key(settings: Settings) -> int:
    if ask_for_key(settings):
        return 0
    print("No key saved; the previous one (if any) is unchanged.")
    return 1


def run_add_key(settings: Settings) -> int:
    if ask_for_key(settings, add=True):
        return 0
    print("No key added; the keys you had are unchanged.")
    return 1
