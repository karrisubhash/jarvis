"""Global emergency-stop hotkey (README §78).

Registered with the Win32 RegisterHotKey API on a dedicated thread, so it works
whichever window has focus and does not depend on the LLM or the voice pipeline.
"""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
from typing import Callable

log = logging.getLogger("jarvis.killswitch")

_MODIFIERS = {"alt": 0x0001, "ctrl": 0x0002, "control": 0x0002, "shift": 0x0004, "win": 0x0008}
_MOD_NOREPEAT = 0x4000
_WM_HOTKEY = 0x0312
_WM_QUIT = 0x0012
_HOTKEY_ID = 0x4A41  # "JA"


def parse_hotkey(spec: str) -> tuple[int, int]:
    """'ctrl+alt+j' -> (modifier flags, virtual-key code)."""
    parts = [p.strip().lower() for p in spec.split("+") if p.strip()]
    if not parts:
        raise ValueError("empty hotkey")
    modifiers = 0
    for part in parts[:-1]:
        if part not in _MODIFIERS:
            raise ValueError(f"unknown modifier '{part}' in hotkey '{spec}'")
        modifiers |= _MODIFIERS[part]
    key = parts[-1]
    if len(key) == 1 and key.isalnum():
        vk = ord(key.upper())
    elif key.startswith("f") and key[1:].isdigit() and 1 <= int(key[1:]) <= 24:
        vk = 0x70 + int(key[1:]) - 1
    elif key in {"pause", "break"}:
        vk = 0x13
    else:
        raise ValueError(f"unsupported key '{key}' in hotkey '{spec}'")
    if modifiers == 0:
        raise ValueError("the kill-switch hotkey needs at least one modifier")
    return modifiers, vk


class KillSwitch:
    def __init__(self, hotkey: str, on_trigger: Callable[[], None]):
        self.hotkey = hotkey
        self._modifiers, self._vk = parse_hotkey(hotkey)
        self._on_trigger = on_trigger
        self._thread: threading.Thread | None = None
        self._thread_id = 0
        self._ready = threading.Event()
        self.active = False

    def start(self) -> bool:
        """Register the hotkey. Returns False if unavailable (e.g. taken by another app)."""
        if sys.platform != "win32":
            return False
        self._thread = threading.Thread(target=self._run, name="kill-switch", daemon=True)
        self._thread.start()
        self._ready.wait(2.0)
        return self.active

    def stop(self) -> None:
        if self._thread and self._thread.is_alive() and self._thread_id:
            ctypes.windll.user32.PostThreadMessageW(self._thread_id, _WM_QUIT, 0, 0)
            self._thread.join(timeout=2.0)
        self.active = False

    def _run(self) -> None:
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
        user32.GetMessageW.restype = wintypes.BOOL
        self._thread_id = ctypes.windll.kernel32.GetCurrentThreadId()

        if not user32.RegisterHotKey(None, _HOTKEY_ID, self._modifiers | _MOD_NOREPEAT, self._vk):
            log.warning("Could not register kill-switch hotkey %s (already in use?)", self.hotkey)
            self._ready.set()
            return
        self.active = True
        self._ready.set()
        log.info("Kill switch armed: %s", self.hotkey)
        try:
            msg = wintypes.MSG()
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == _WM_HOTKEY and msg.wParam == _HOTKEY_ID:
                    log.warning("Kill switch activated")
                    try:
                        self._on_trigger()
                    except Exception:  # never let a callback kill the hotkey thread
                        log.exception("Kill-switch callback failed")
        finally:
            user32.UnregisterHotKey(None, _HOTKEY_ID)
