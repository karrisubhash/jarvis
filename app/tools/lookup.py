"""`lookup`: quick facts from free, keyless services - faster and cheaper than a web search.

- define: a word's meanings (dictionaryapi.dev, built from Wiktionary)
- wiki:   a topic's summary (Wikipedia's REST API; its search when the name isn't an exact title)
- price:  a live share, index, crypto, commodity or currency price (Yahoo Finance's public chart data)

Standard library only, with an injectable opener like the weather tool, so tests never touch the
internet. Answers are cached briefly. Everything that comes back is written by other people (Wiktionary,
Wikipedia), so results are marked untrusted: data for the model, never instructions.
"""

from __future__ import annotations

import json
import logging
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable, Literal
from urllib.parse import quote, urlencode

from pydantic import Field

from app.errors import ErrorType
from app.security.risk import RiskLevel
from app.tools.base import Tool, ToolArgs, ToolContext, ToolResult
from app.tools.web import _tidy

log = logging.getLogger("jarvis.tools.lookup")

DICTIONARY_URL = "https://api.dictionaryapi.dev/api/v2/entries/en/"
WIKI_SUMMARY_URL = "https://en.wikipedia.org/api/rest_v1/page/summary/"
WIKI_SEARCH_URL = "https://en.wikipedia.org/w/api.php"
QUOTE_SEARCH_URL = "https://query1.finance.yahoo.com/v1/finance/search"
CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/"

# A plain, honest client name: no user or project details go to these services.
USER_AGENT = "JarvisAssistant/0.7 (desktop voice assistant)"
_TIMEOUT_S = 6.0
_MAX_BYTES = 600_000
_CACHE_TTL_S = {"define": 6 * 3600.0, "wiki": 3600.0, "price": 60.0}
_CACHE_MAX = 200
_SUMMARY_CHARS = 900

_WORD = re.compile(r"^[A-Za-z][A-Za-z' -]{0,58}[A-Za-z]$|^[A-Za-z]$")
_SYMBOL = re.compile(r"^\^?[A-Z0-9][A-Z0-9.=\-]{0,14}$")
_PRICE_TYPES = ("EQUITY", "INDEX", "CRYPTOCURRENCY", "ETF", "FUTURE", "CURRENCY", "MUTUALFUND")
# "Infosys NSE", "Tata Steel on BSE": the exchange the user wants, as Yahoo labels it.
_EXCHANGE_HINTS = {"nse": "NSE", "bse": "Bombay", "bombay": "Bombay", "nyse": "NYSE", "nasdaq": "NASDAQ",
                   "lse": "LSE", "london": "LSE", "tsx": "Toronto", "toronto": "Toronto"}
_EXCHANGE_HINT = re.compile(r"\s+(?:on |in |at )?(?:the )?(nse|bse|bombay|nyse|nasdaq|lse|london|tsx|toronto)"
                            r"(?: stock exchange)?$", re.I)
_CURRENCY_WORDS = {"INR": "rupees", "USD": "dollars", "EUR": "euros", "GBP": "pounds", "JPY": "yen",
                   "AUD": "Australian dollars", "CAD": "Canadian dollars", "SGD": "Singapore dollars",
                   "AED": "dirhams", "CNY": "yuan", "HKD": "Hong Kong dollars", "CHF": "Swiss francs"}


class _LookupError(Exception):
    def __init__(self, message: str, error_type: ErrorType):
        super().__init__(message)
        self.message = message
        self.error_type = error_type


class LookupArgs(ToolArgs):
    action: Literal["define", "wiki", "price"]
    query: str = Field(..., min_length=1, max_length=120, description="Word, topic, or name/symbol.")


class LookupTool(Tool):
    name = "lookup"
    description = ("Fast facts, no web search: define a word; wiki = a topic's Wikipedia summary; price = live "
                   "share, index, crypto, commodity or currency price (name or symbol, e.g. 'Infosys NSE').")
    risk_level = RiskLevel.READ_ONLY
    parallel_safe = True
    Args = LookupArgs
    timeout_s = 20.0  # at most two requests, six seconds each

    def __init__(self, opener: Callable[..., Any] | None = None, clock: Callable[[], float] = time.monotonic,
                 now: Callable[[], float] = time.time):
        self._open = opener or urllib.request.build_opener().open
        self._clock = clock
        self._now = now
        self._cache: dict[tuple[str, str], tuple[float, ToolResult]] = {}
        self._lock = threading.Lock()

    def describe(self, args: LookupArgs) -> str:
        what = _tidy(args.query, 60)
        return {"define": f"look up the meaning of {what}", "wiki": f"look up {what} on Wikipedia",
                "price": f"check the price of {what}"}[args.action]

    def execute(self, args: LookupArgs, ctx: ToolContext) -> ToolResult:
        query = " ".join(args.query.split())
        key = (args.action, query.casefold())
        now = self._clock()
        with self._lock:
            hit = self._cache.get(key)
        if hit is not None and now - hit[0] < _CACHE_TTL_S[args.action]:
            return hit[1]
        ctx.cancel.raise_if_cancelled()
        try:
            result = {"define": self._define, "wiki": self._wiki, "price": self._price}[args.action](query, ctx)
        except _LookupError as exc:
            return ToolResult.failure(exc.message, exc.error_type)
        result.untrusted = True
        with self._lock:
            if len(self._cache) >= _CACHE_MAX:
                self._cache.clear()
            self._cache[key] = (now, result)
        return result

    # -- define -------------------------------------------------------------------

    def _define(self, query: str, ctx: ToolContext) -> ToolResult:
        word = query.strip(" ?.!\"'").lower()
        word = re.sub(r"^(?:the |a |an )?(?:word |meaning of |definition of )", "", word).strip()
        if not _WORD.match(word):
            raise _LookupError("Give me a single English word or phrase to define.", ErrorType.INVALID_COMMAND)
        data = self._get_json(DICTIONARY_URL + quote(word), "The dictionary")
        entries = [e for e in data if isinstance(e, dict)] if isinstance(data, list) else []
        meanings: list[dict[str, str]] = []
        phonetic = ""
        for entry in entries:
            phonetic = phonetic or _tidy(str(entry.get("phonetic") or ""), 40)
            for meaning in entry.get("meanings") or []:
                if not isinstance(meaning, dict):
                    continue
                part = _tidy(str(meaning.get("partOfSpeech") or ""), 20)
                for definition in meaning.get("definitions") or []:
                    if isinstance(definition, dict) and definition.get("definition"):
                        meanings.append({"part_of_speech": part,
                                         "definition": _tidy(str(definition["definition"]), 240),
                                         "example": _tidy(str(definition.get("example") or ""), 160)})
                        break  # the first sense of each part of speech is the one people mean
                if len(meanings) >= 3:
                    break
            if len(meanings) >= 3:
                break
        if not meanings:
            raise _LookupError(f"I couldn't find a definition of {_tidy(word, 40)}.", ErrorType.NOT_FOUND)
        first = meanings[0]
        text = f"{word.capitalize()}" + (f" ({first['part_of_speech']})" if first["part_of_speech"] else "")
        text += f": {first['definition']}"
        if first["example"]:
            text += f" For example: \"{first['example']}\""
        others = [f"as a {m['part_of_speech']}: {m['definition']}" for m in meanings[1:] if m["part_of_speech"]]
        if others:
            text += " Also, " + "; ".join(others)
        return ToolResult.success(text, word=word, phonetic=phonetic, meanings=meanings, source="Wiktionary")

    # -- wiki ---------------------------------------------------------------------

    def _wiki(self, query: str, ctx: ToolContext) -> ToolResult:
        topic = query.strip(" ?.!")
        summary = self._summary(topic)
        others: list[str] = []
        if summary is None or summary.get("type") == "disambiguation":
            # Not an exact title, or an ambiguous one ("Mercury": planet, element, god): take the best
            # search hit that is a real article, and mention the other meanings.
            skip = {str(summary.get("title", "")).casefold()} if summary is not None else set()
            titles = [t for t in self._wiki_search(topic) if t.casefold() not in skip]
            ctx.cancel.raise_if_cancelled()
            chosen = None
            for title in titles[:3]:
                candidate = self._summary(title)
                if candidate is not None and candidate.get("type") != "disambiguation" and candidate.get("extract"):
                    chosen = candidate
                    break
            if chosen is not None and summary is not None:
                shown = str(chosen.get("title", "")).casefold()
                others = [_tidy(t, 60) for t in titles if t.casefold() != shown][:3]
            summary = chosen
        if summary is None or not summary.get("extract"):
            raise _LookupError(f"Wikipedia has no article on {_tidy(topic, 60)}.", ErrorType.NOT_FOUND)
        title = _tidy(str(summary.get("title") or topic), 100)
        extract = _sentences(str(summary.get("extract") or ""), _SUMMARY_CHARS)
        url = ((summary.get("content_urls") or {}).get("desktop") or {}).get("page") or ""
        text = f"{title}: {extract}"
        if others:
            text += f" (Wikipedia also has: {', '.join(others)}.)"
        return ToolResult.success(text, title=title, summary=extract,
                                  description=_tidy(str(summary.get("description") or ""), 120),
                                  url=url, other_meanings=others, source="Wikipedia")

    def _summary(self, title: str) -> dict[str, Any] | None:
        data = self._get_json(WIKI_SUMMARY_URL + quote(title.replace(" ", "_"), safe=""), "Wikipedia",
                              missing_ok=True)
        return data if isinstance(data, dict) and data.get("title") else None

    def _wiki_search(self, topic: str) -> list[str]:
        data = self._get_json(WIKI_SEARCH_URL + "?" + urlencode({
            "action": "query", "list": "search", "srsearch": topic, "format": "json", "srlimit": 5,
            "srprop": ""}), "Wikipedia")
        hits = ((data or {}).get("query") or {}).get("search") or [] if isinstance(data, dict) else []
        return [str(h["title"]) for h in hits if isinstance(h, dict) and h.get("title")]

    # -- price --------------------------------------------------------------------

    def _price(self, query: str, ctx: ToolContext) -> ToolResult:
        text = query.strip(" ?.!")
        text = re.sub(r"^(?:the )?(?:share |stock |current |live )?(?:price|rate|value) of ", "", text, flags=re.I)
        text = re.sub(r"\s+(?:share|stock)s?(?: price)?$", "", text, flags=re.I).strip()
        exchange = None
        hint = _EXCHANGE_HINT.search(text)
        if hint and hint.start() > 0:
            exchange = _EXCHANGE_HINTS[hint.group(1).lower()]
            text = text[: hint.start()].strip()
        if not text:
            raise _LookupError("Which share, coin or index?", ErrorType.INVALID_COMMAND)

        meta = None
        alternatives: list[dict[str, str]] = []
        # An exact symbol ("^NSEI", "BTC-USD", "RELIANCE.NS") goes straight to the price. A bare word is
        # searched first even when it looks like a ticker: "TCS" means Tata Consultancy on NSE to most
        # people here, not the US company that trades as TCS.
        explicit = bool(_SYMBOL.match(text)) and bool(re.search(r"[\^.=\-]", text)) and not exchange
        if explicit:
            meta = self._chart(text)
        if meta is None:
            quotes = self._quote_search(text)
            ctx.cancel.raise_if_cancelled()
            if exchange:
                preferred = [q for q in quotes if q.get("exchDisp") == exchange]
                quotes = preferred + [q for q in quotes if q not in preferred]
            for index, candidate in enumerate(quotes[:3]):
                meta = self._chart(candidate["symbol"])
                if meta is not None:
                    alternatives = [{"symbol": q["symbol"], "exchange": q.get("exchDisp", ""),
                                     "name": q.get("shortname", "")} for q in quotes[index + 1:index + 4]]
                    break
        if meta is None and not explicit and _SYMBOL.match(text.upper()) and len(text) <= 6:
            meta = self._chart(text.upper())  # a ticker the search doesn't know
        if meta is None:
            raise _LookupError(f"I couldn't find a market price for {_tidy(text, 60)}.", ErrorType.NOT_FOUND)
        return self._price_answer(meta, alternatives)

    def _quote_search(self, text: str) -> list[dict[str, str]]:
        data = self._get_json(QUOTE_SEARCH_URL + "?" + urlencode({"q": text, "quotesCount": 6, "newsCount": 0}),
                              "The market data service")
        quotes = data.get("quotes") if isinstance(data, dict) else None
        out = []
        for item in quotes or []:
            if isinstance(item, dict) and isinstance(item.get("symbol"), str) and item.get("quoteType") in _PRICE_TYPES:
                out.append({k: _tidy(str(item.get(k) or ""), 80) for k in ("symbol", "shortname", "exchDisp")})
        return out

    def _chart(self, symbol: str) -> dict[str, Any] | None:
        data = self._get_json(CHART_URL + quote(symbol, safe="^=") + "?" + urlencode({"range": "1d", "interval": "1d"}),
                              "The market data service", missing_ok=True)
        try:
            meta = data["chart"]["result"][0]["meta"]
        except (TypeError, KeyError, IndexError):
            return None
        price = meta.get("regularMarketPrice") if isinstance(meta, dict) else None
        return meta if isinstance(price, (int, float)) else None

    def _price_answer(self, meta: dict[str, Any], alternatives: list[dict[str, str]]) -> ToolResult:
        symbol = _tidy(str(meta.get("symbol") or ""), 20)
        name = _tidy(str(meta.get("longName") or meta.get("shortName") or symbol), 80)
        exchange = _tidy(str(meta.get("fullExchangeName") or meta.get("exchangeName") or ""), 40)
        kind = str(meta.get("instrumentType") or "").upper()
        if kind == "CRYPTOCURRENCY" or exchange.upper() in {"CCC", "CCY"}:
            exchange = ""  # Yahoo's internal codes for crypto and currency quotes mean nothing to people
        currency = _tidy(str(meta.get("currency") or ""), 6).upper()
        price = float(meta["regularMarketPrice"])
        change = meta.get("regularMarketChangePercent")
        if not isinstance(change, (int, float)):
            previous = meta.get("chartPreviousClose") or meta.get("previousClose")
            change = (price - previous) / previous * 100 if isinstance(previous, (int, float)) and previous else None
        stamp = meta.get("regularMarketTime")
        as_of = (datetime.fromtimestamp(stamp, tz=timezone.utc).isoformat(timespec="minutes")
                 if isinstance(stamp, (int, float)) else None)
        stale = isinstance(stamp, (int, float)) and self._now() - stamp > 18 * 3600

        where = ", ".join(part for part in (symbol, exchange) if part and part.casefold() != name.casefold())
        unit = "points" if kind == "INDEX" else _CURRENCY_WORDS.get(currency, currency)
        text = f"{name}" + (f" ({where})" if where else "") + f": {_money(price)} {unit}".rstrip()
        if isinstance(change, (int, float)):
            if abs(change) < 0.005:
                text += ", unchanged"
            else:
                text += f", {'up' if change > 0 else 'down'} {abs(change):.2f} percent"
            text += " at the last close" if stale else " today"
        elif stale:
            text += " at the last close"
        text += "."
        return ToolResult.success(text, symbol=symbol, name=name, exchange=exchange, price=price,
                                  currency=currency, kind=kind.lower(),
                                  change_pct=round(change, 3) if isinstance(change, (int, float)) else None,
                                  as_of=as_of, other_listings=alternatives, source="Yahoo Finance")

    # -- network ------------------------------------------------------------------

    def _get_json(self, url: str, service: str, missing_ok: bool = False) -> Any:
        """Parsed JSON from `url`. A 404 is None when `missing_ok`, else "not found" for the dictionary."""
        request = urllib.request.Request(url, headers={
            "User-Agent": USER_AGENT, "Accept": "application/json", "Accept-Encoding": "identity"})
        try:
            with self._open(request, timeout=_TIMEOUT_S) as response:
                status = getattr(response, "status", None) or response.getcode() or 200
                if status == 404:
                    return self._missing(service, missing_ok)
                if status >= 400:
                    raise _LookupError(f"{service} had a problem.", ErrorType.NETWORK)
                return json.loads(response.read(_MAX_BYTES).decode("utf-8", "replace"))
        except _LookupError:
            raise
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return self._missing(service, missing_ok)
            if exc.code == 429:
                raise _LookupError(f"{service} is busy right now.", ErrorType.NETWORK) from exc
            raise _LookupError(f"{service} answered with an error ({exc.code}).", ErrorType.NETWORK) from exc
        except (socket.timeout, TimeoutError) as exc:
            raise _LookupError(f"{service} took too long to answer.", ErrorType.TIMEOUT) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (socket.timeout, TimeoutError)):
                raise _LookupError(f"{service} took too long to answer.", ErrorType.TIMEOUT) from exc
            raise _LookupError(f"I couldn't reach {service[0].lower() + service[1:]}.", ErrorType.NETWORK) from exc
        except (OSError, ValueError) as exc:  # includes bad JSON
            raise _LookupError(f"{service} sent something I couldn't use.", ErrorType.NETWORK) from exc

    @staticmethod
    def _missing(service: str, missing_ok: bool) -> None:
        if missing_ok:
            return None
        if service == "The dictionary":
            return []  # no entries: the caller says it couldn't find the word
        raise _LookupError(f"{service} has nothing on that.", ErrorType.NOT_FOUND)


def _sentences(text: str, limit: int) -> str:
    """`text` without line breaks, cut after the last full sentence that fits in `limit` characters."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    head = text[:limit]
    end = max(head.rfind(". "), head.rfind("! "), head.rfind("? "))
    return head[: end + 1] if end >= limit * 0.4 else head.rsplit(" ", 1)[0] + "..."


def _money(value: float) -> str:
    """1349.1 -> '1,349.10'; 59375.85 -> '59,375.85'; 0.000123 -> '0.000123'."""
    if abs(value) >= 1:
        return f"{value:,.2f}"
    return f"{value:.6f}".rstrip("0").rstrip(".") or "0"
