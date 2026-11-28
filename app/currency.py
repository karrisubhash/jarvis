"""Currency conversion with free daily exchange rates (open.er-api.com: no key, no sign-up).

Rates are fetched at most every six hours and kept on disk, so a conversion still works (with the
rate's date said) when the internet is down. Spoken names ("rupees", "US dollars", "euros") and
ISO codes ("INR", "usd") are both understood. Standard library only.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger("jarvis.currency")

RATES_URL = "https://open.er-api.com/v6/latest/USD"
MAX_AGE_S = 6 * 3600
RETRY_AFTER_FAILURE_S = 300  # a failed refresh stalls the caller for seconds; don't repeat it on every conversion

# Spoken names -> ISO codes. "pounds" also means weight: the calculate tool only treats it as money
# when the other side of the conversion is a currency.
_NAMES: dict[str, str] = {}


def _add(code: str, *names: str) -> None:
    for name in names:
        _NAMES[name] = code


_add("USD", "dollar", "dollars", "us dollar", "us dollars", "american dollar", "american dollars", "bucks", "usd")
_add("INR", "rupee", "rupees", "indian rupee", "indian rupees", "rs", "inr")
_add("EUR", "euro", "euros", "eur")
_add("GBP", "pound", "pounds", "pound sterling", "pounds sterling", "british pound", "british pounds", "sterling",
     "gbp")
_add("JPY", "yen", "japanese yen", "jpy")
_add("CNY", "yuan", "chinese yuan", "renminbi", "rmb", "cny")
_add("AED", "dirham", "dirhams", "uae dirham", "uae dirhams", "aed")
_add("SAR", "riyal", "riyals", "saudi riyal", "saudi riyals", "sar")
_add("QAR", "qatari riyal", "qatari riyals", "qar")
_add("KWD", "kuwaiti dinar", "kuwaiti dinars", "kwd")
_add("CAD", "canadian dollar", "canadian dollars", "cad")
_add("AUD", "australian dollar", "australian dollars", "aud")
_add("NZD", "new zealand dollar", "new zealand dollars", "nzd")
_add("SGD", "singapore dollar", "singapore dollars", "sgd")
_add("HKD", "hong kong dollar", "hong kong dollars", "hkd")
_add("CHF", "swiss franc", "swiss francs", "franc", "francs", "chf")
_add("RUB", "ruble", "rubles", "rouble", "roubles", "russian ruble", "russian rubles", "rub")
_add("KRW", "won", "korean won", "south korean won", "krw")
_add("BDT", "taka", "bangladeshi taka", "bdt")
_add("PKR", "pakistani rupee", "pakistani rupees", "pkr")
_add("NPR", "nepali rupee", "nepali rupees", "nepalese rupee", "nepalese rupees", "npr")
_add("LKR", "sri lankan rupee", "sri lankan rupees", "lkr")
_add("MYR", "ringgit", "malaysian ringgit", "myr")
_add("THB", "baht", "thai baht", "thb")
_add("IDR", "rupiah", "indonesian rupiah", "idr")
_add("PHP", "peso", "pesos", "philippine peso", "philippine pesos", "php")
_add("MXN", "mexican peso", "mexican pesos", "mxn")
_add("BRL", "real", "reais", "brazilian real", "brazilian reais", "brl")
_add("ZAR", "rand", "south african rand", "zar")
_add("TRY", "lira", "turkish lira", "try")
_add("SEK", "swedish krona", "swedish kronor", "sek")
_add("NOK", "norwegian krone", "norwegian kroner", "nok")
_add("DKK", "danish krone", "danish kroner", "dkk")

# How each code is said back.
_SPOKEN = {"USD": "US dollars", "INR": "Indian rupees", "EUR": "euros", "GBP": "British pounds", "JPY": "Japanese yen",
           "CNY": "Chinese yuan", "AED": "UAE dirhams", "SAR": "Saudi riyals", "CAD": "Canadian dollars",
           "AUD": "Australian dollars", "SGD": "Singapore dollars", "CHF": "Swiss francs", "KRW": "Korean won"}


class CurrencyError(ValueError):
    pass


def currency_code(name: str | None) -> str | None:
    """'rupees' -> 'INR', 'usd' -> 'USD'; None if it isn't a currency we know."""
    key = " ".join(re.sub(r"[^a-z ]", " ", (name or "").lower()).split())
    if key.startswith("the "):
        key = key[4:]
    return _NAMES.get(key)


def spoken(code: str) -> str:
    return _SPOKEN.get(code, code)


def _fetch(timeout: float = 8.0) -> dict[str, Any]:
    request = urllib.request.Request(RATES_URL, headers={"User-Agent": "Jarvis-assistant"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 (fixed https URL)
        return json.loads(response.read(512_000).decode("utf-8"))


class Rates:
    """USD-based rates, refreshed every six hours, cached on disk for offline use."""

    def __init__(self, cache: Path | None = None, fetch: Callable[[], dict[str, Any]] | None = None,
                 clock: Callable[[], float] = time.time):
        self.cache = cache
        self._fetch = fetch or _fetch
        self._clock = clock
        self._lock = threading.Lock()
        self._rates: dict[str, float] = {}
        self._updated = 0.0   # when the provider published them (epoch seconds)
        self._loaded = 0.0    # when we got them
        self._retry_after = 0.0
        self.stale = False    # the rates in use are older than they should be (the refresh failed)
        if cache is not None:
            self._read_cache()

    def _read_cache(self) -> None:
        try:
            data = json.loads(self.cache.read_text(encoding="utf-8"))  # type: ignore[union-attr]
            self._rates = {str(k): float(v) for k, v in data["rates"].items()}
            self._updated = float(data.get("updated", 0))
            self._loaded = float(data.get("loaded", 0))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass

    def _write_cache(self) -> None:
        if self.cache is None:
            return
        try:
            self.cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache.with_suffix(".tmp")
            tmp.write_text(json.dumps({"rates": self._rates, "updated": self._updated, "loaded": self._loaded}),
                           encoding="utf-8")
            tmp.replace(self.cache)
        except OSError as exc:
            log.debug("Couldn't save the exchange rates: %s", exc)

    def table(self) -> tuple[dict[str, float], float]:
        """(rates per US dollar, when published). Fetches when the copy is older than six hours;
        an old copy is still used if the fetch fails."""
        with self._lock:
            if not self._rates or self._clock() - self._loaded > MAX_AGE_S:
                if self._clock() >= self._retry_after:
                    try:
                        data = self._fetch()
                        rates = data.get("rates") or {}
                        if data.get("result") not in (None, "success") or not rates:
                            raise CurrencyError("bad response")
                        self._rates = {str(k).upper(): float(v) for k, v in rates.items() if float(v) > 0}
                        self._updated = float(data.get("time_last_update_unix") or self._clock())
                        self._loaded = self._clock()
                        self._write_cache()
                    except Exception as exc:  # network, JSON, bad values: fall back to what we have
                        log.info("Exchange rates unavailable: %s", exc)
                        self._retry_after = self._clock() + RETRY_AFTER_FAILURE_S
                if not self._rates:
                    raise CurrencyError("I couldn't get exchange rates; check the internet connection.")
            self.stale = self._clock() - self._loaded > MAX_AGE_S
            return dict(self._rates), self._updated

    def convert(self, amount: float, source: str, target: str) -> tuple[float, str, str, float]:
        """(converted amount, source code, target code, rates' publish time)."""
        a = currency_code(source) or (source.strip().upper() if len(source.strip()) == 3 else None)
        b = currency_code(target) or (target.strip().upper() if len(target.strip()) == 3 else None)
        if not a or not b:
            raise CurrencyError(f"I don't know the currency {source if not a else target}.")
        rates, updated = self.table()
        if a not in rates or b not in rates:
            raise CurrencyError(f"I don't have a rate for {a if a not in rates else b}.")
        return amount / rates[a] * rates[b], a, b, updated


def describe_date(epoch: float, now: float | None = None) -> str:
    moment = datetime.fromtimestamp(epoch, tz=timezone.utc).astimezone()
    today = datetime.fromtimestamp(now if now is not None else time.time(), tz=timezone.utc).astimezone().date()
    if moment.date() == today:
        return "today"
    return moment.strftime("%d %B").lstrip("0")


def format_money(value: float) -> str:
    if abs(value) >= 100:
        return f"{value:,.0f}" if abs(value) >= 100_000 else f"{value:,.2f}".rstrip("0").rstrip(".")
    if abs(value) >= 0.01:
        return f"{value:,.2f}".rstrip("0").rstrip(".")
    return f"{value:.6f}".rstrip("0").rstrip(".")
