"""Web lookup and media playback.

- web: search the web (DuckDuckGo, falling back to Bing) or read a page's text, so the model can
  answer questions about news, weather, facts and documentation. Read-only. Everything it returns
  comes from the internet, so results are marked untrusted.
- play_media: find a song or video on YouTube and open it in the default browser (it autoplays),
  or open a Spotify search.

Standard library only. Network access goes through an injectable opener (same convention as the
LLM provider), and the browser/Spotify launch through an injectable launcher, so tests never touch
the network or open a window.
"""

from __future__ import annotations

import base64
import http.client
import ipaddress
import json
import logging
import os
import re
import socket
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass
from html.parser import HTMLParser
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Any, Callable, Iterator, Literal
from urllib.parse import parse_qs, quote, quote_plus, urljoin, urlsplit

from pydantic import Field, model_validator

from app.errors import ErrorType, TaskCancelled, ToolError
from app.net import _PinnedConnection
from app.security.risk import RiskLevel
from app.tools.base import Tool, ToolArgs, ToolContext, ToolResult
from app.tools.controls import normalize_url

log = logging.getLogger("jarvis.tools.web")

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)
_NET_TIMEOUT_S = 10.0          # per request
_MAX_REDIRECTS = 5
_MAX_PAGE_BYTES = 2_000_000    # pages read by web(action="read")
_MAX_SEARCH_BYTES = 1_500_000
_MAX_YOUTUBE_BYTES = 3_000_000  # a YouTube results page is about 1.5 MB
_REDIRECT_CODES = (301, 302, 303, 307, 308)
_MAX_PARALLEL_SEARCHES = 4
_MULTI_CHARS = 1200            # title+url+snippet text across all sections of a multi-search
_MULTI_TITLE_MAX, _MULTI_SNIPPET_MAX = 90, 160
_TEXT_TYPES = ("text/html", "application/xhtml+xml", "text/plain", "text/xml", "application/xml")

_SPACES = re.compile(r"\s+")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


def _tidy(text: str, limit: int) -> str:
    """Whitespace collapsed, control characters dropped, cut at `limit` characters."""
    text = _SPACES.sub(" ", _CONTROL.sub(" ", text)).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


# ---------------------------------------------------------------------------
# Fetching, with SSRF checks
# ---------------------------------------------------------------------------

class FetchError(Exception):
    """A network step failed. `message` is spoken to the user, so it is short and plain."""

    def __init__(self, message: str, error_type: ErrorType = ErrorType.NETWORK):
        super().__init__(message)
        self.message = message
        self.error_type = error_type


_LOCAL_NAMES = ("localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback")
_LOCAL_SUFFIXES = (".localhost", ".local", ".localdomain", ".internal", ".intranet", ".lan", ".home", ".corp")
_CGNAT = ipaddress.ip_network("100.64.0.0/10")


def is_public_address(text: str) -> bool:
    """True only for globally routable unicast addresses. Refuses loopback, private (10/8,
    172.16/12, 192.168/16), link-local (169.254/16, fe80::/10), CGNAT (100.64/10), unique-local
    (fc00::/7), unspecified, multicast and reserved ranges, including IPv4-mapped IPv6 forms."""
    try:
        ip = ipaddress.ip_address(text.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        mapped = ip.ipv4_mapped or getattr(ip, "sixtofour", None)
        if mapped is not None:
            return is_public_address(str(mapped))
        if ip.teredo is not None:
            return False
    if ip in _CGNAT:
        return False
    return ip.is_global and not (ip.is_multicast or ip.is_loopback or ip.is_link_local or ip.is_private)


def check_public_host(host: str, resolver: Callable[..., Any] = socket.getaddrinfo) -> None:
    """Raises FetchError unless `host` is a public internet name or address."""
    public_addresses(host, resolver)


def public_addresses(host: str, resolver: Callable[..., Any] = socket.getaddrinfo) -> list[str]:
    """Looks `host` up once and returns its addresses, in order. Raises FetchError unless every one is public."""
    name = (host or "").strip("[]").rstrip(".").lower()
    if not name:
        raise FetchError("That isn't a web address I can read.", ErrorType.INVALID_COMMAND)
    refused = FetchError("I won't open local or private network addresses.", ErrorType.PERMISSION_DENIED)
    if name in _LOCAL_NAMES or name.endswith(_LOCAL_SUFFIXES):
        raise refused
    try:
        infos = resolver(name, None, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError, OSError) as exc:
        raise FetchError(f"I couldn't find the site {name}.", ErrorType.NOT_FOUND) from exc
    addresses = list(dict.fromkeys(info[4][0] for info in infos))
    if not addresses:
        raise FetchError(f"I couldn't find the site {name}.", ErrorType.NOT_FOUND)
    if not all(is_public_address(a) for a in addresses):
        raise refused
    return addresses


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Hands 3xx responses back as HTTPError so each hop can be checked before it is followed."""

    def redirect_request(self, *args, **kwargs):  # type: ignore[override]
        return None


def _open_pinned(request: urllib.request.Request, addresses: list[str], timeout: float | None) -> Any:
    """GET over a connection to an address that was already checked, so the name is never looked up a second
    time (a DNS answer that changes between the check and the connection could point at the local network).
    The certificate is still checked against the real host name. Any status comes back as a response."""
    parts = urlsplit(request.full_url)
    secure = parts.scheme == "https"
    path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    headers = dict(request.header_items())
    headers["Host"] = parts.netloc
    headers["Connection"] = "close"
    failure: Exception | None = None
    for ip in addresses:
        conn = (_PinnedConnection(parts.netloc, ip, timeout) if secure
                else http.client.HTTPConnection(ip, parts.port or 80, timeout=timeout))
        try:
            conn.request(request.get_method(), path, headers=headers)
            return conn.getresponse()
        except (OSError, http.client.HTTPException) as exc:
            conn.close()
            failure = exc
    if isinstance(failure, http.client.HTTPException):
        raise urllib.error.URLError(failure) from failure
    raise failure  # type: ignore[misc]


def _default_opener() -> Callable[..., Any]:
    plain = urllib.request.build_opener(_NoRedirect()).open

    def open_(request: urllib.request.Request, timeout: float | None = None) -> Any:
        addresses = getattr(request, "pinned_addresses", None)
        if not addresses or urllib.request.getproxies().get(urlsplit(request.full_url).scheme):
            return plain(request, timeout=timeout)   # a proxy does its own lookup; nothing to pin
        return _open_pinned(request, addresses, timeout)

    return open_


@dataclass
class Page:
    url: str
    content_type: str
    body: bytes

    def text(self) -> str:
        header = re.search(r"charset=([\w\-]+)", self.content_type, re.IGNORECASE)
        meta = re.search(rb"<meta[^>]+charset=[\"']?([\w\-]+)", self.body[:4096], re.IGNORECASE)
        charset = header.group(1) if header else meta.group(1).decode("ascii", "replace") if meta else "utf-8"
        try:
            return self.body.decode(charset, "replace")
        except LookupError:
            return self.body.decode("utf-8", "replace")


class Budget:
    """Wall-clock allowance for one tool call: each request gets at most 10 s and the whole call
    never outlasts the executor's timeout. Also the cancellation checkpoint between steps."""

    def __init__(self, ctx: ToolContext, reserve_s: float = 2.0):
        self.ctx = ctx
        self.deadline = time.monotonic() + max(3.0, ctx.timeout_s - reserve_s)

    def next_timeout(self) -> float:
        self.ctx.cancel.raise_if_cancelled()
        left = self.deadline - time.monotonic()
        if left < 1.0:
            raise FetchError("That took too long, so I stopped.", ErrorType.TIMEOUT)
        return min(_NET_TIMEOUT_S, left)


def fetch(url: str, budget: Budget, opener: Callable[..., Any], *, guard: bool, max_bytes: int,
          headers: dict[str, str] | None = None, resolver: Callable[..., Any] = socket.getaddrinfo,
          accept_any_type: bool = True) -> Page:
    """GET `url`, following redirects by hand (at most 5). With `guard`, every hop must be http(s)
    to a public host. Reads at most `max_bytes`; a larger body is cut, not rejected."""
    request_headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "identity",
        **(headers or {}),
    }
    current = url
    for _ in range(_MAX_REDIRECTS + 1):
        parts = urlsplit(current)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise FetchError("Only web pages (http or https) can be read.", ErrorType.INVALID_COMMAND)
        pinned: list[str] | None = None
        if guard:
            if "@" in parts.netloc:
                raise FetchError("Addresses with a user name or password aren't allowed.",
                                 ErrorType.INVALID_COMMAND)
            pinned = public_addresses(parts.hostname, resolver)
        timeout = budget.next_timeout()
        request = urllib.request.Request(current, headers=request_headers)
        request.pinned_addresses = pinned  # type: ignore[attr-defined]
        try:
            response = opener(request, timeout=timeout)
        except urllib.error.HTTPError as exc:
            response = exc  # an HTTPError is also a response: 3xx hands back its Location
        except (socket.timeout, TimeoutError) as exc:
            raise FetchError("The site took too long to answer.", ErrorType.TIMEOUT) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (socket.timeout, TimeoutError)):
                raise FetchError("The site took too long to answer.", ErrorType.TIMEOUT) from exc
            raise FetchError("I couldn't reach the site.", ErrorType.NETWORK) from exc
        except (OSError, ValueError) as exc:
            raise FetchError("I couldn't reach the site.", ErrorType.NETWORK) from exc

        with response:
            status = getattr(response, "status", None) or response.getcode() or 200
            if status in _REDIRECT_CODES:
                location = response.headers.get("Location")
                if not location:
                    raise FetchError("The site sent me somewhere I can't follow.")
                current = urljoin(current, location)
                continue
            if status >= 400:
                if status == 404 or status == 410:
                    raise FetchError("That page wasn't found.", ErrorType.NOT_FOUND)
                if status in (401, 403, 429):
                    raise FetchError("The site wouldn't let me in.", ErrorType.PERMISSION_DENIED)
                raise FetchError(f"The site answered with an error ({status}).")
            content_type = (response.headers.get("Content-Type") or "").strip()
            kind = content_type.split(";", 1)[0].strip().lower()
            if not accept_any_type and kind and kind not in _TEXT_TYPES:
                raise FetchError("That isn't a text web page, so I can't read it.", ErrorType.INVALID_COMMAND)
            try:
                body = response.read(max_bytes + 1)[:max_bytes]
            except (OSError, ValueError) as exc:
                raise FetchError("The connection dropped while loading.", ErrorType.NETWORK) from exc
            if (response.headers.get("Content-Encoding") or "").lower() == "gzip":
                try:
                    body = _gunzip(body, max_bytes)
                except zlib.error:
                    pass
            return Page(current, content_type, body)
    raise FetchError("The site kept redirecting me.")


def _gunzip(body: bytes, limit: int) -> bytes:
    """Inflates gzip data but never produces more than `limit` bytes, however small the download was."""
    out = bytearray()
    while body and len(out) < limit:
        inflater = zlib.decompressobj(31)
        try:
            out += inflater.decompress(body, limit - len(out))
        except zlib.error:
            if not out:
                raise
            break
        if not inflater.eof:
            break
        body = inflater.unused_data
    return bytes(out)


# ---------------------------------------------------------------------------
# Search result parsing
# ---------------------------------------------------------------------------

_TITLE_MAX, _SNIPPET_MAX = 120, 220


def _result(title: str, url: str, snippet: str) -> dict[str, str] | None:
    title, snippet = _tidy(title, _TITLE_MAX), _tidy(snippet, _SNIPPET_MAX)
    parts = urlsplit(url)
    if not title or parts.scheme not in ("http", "https") or not parts.hostname or len(url) > 500:
        return None
    return {"title": title, "url": url, "snippet": snippet}


def _ddg_target(href: str) -> str | None:
    """The real address behind DuckDuckGo's '//duckduckgo.com/l/?uddg=<encoded>' redirect link."""
    absolute = urljoin("https://html.duckduckgo.com/html/", href)
    parts = urlsplit(absolute)
    host = (parts.hostname or "").lower()
    if host == "duckduckgo.com" or host.endswith(".duckduckgo.com"):
        if parts.path.startswith("/l/"):
            target = parse_qs(parts.query).get("uddg", [""])[0]
            return target if target.startswith(("http://", "https://")) else None
        return None  # ads (/y.js) and DuckDuckGo's own pages
    return absolute


class _DdgParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.items: list[dict[str, Any]] = []
        self._capture: str | None = None   # "title" | "snippet"
        self._buf: list[str] = []
        self._in_ad = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: v or "" for k, v in attrs}
        classes = a.get("class", "").split()
        if tag == "div" and "result" in classes:
            self._in_ad = "result--ad" in classes
        elif tag == "a" and "result__a" in classes:
            self.items.append({"href": a.get("href", ""), "title": "", "snippet": "", "ad": self._in_ad})
            self._capture, self._buf = "title", []
        elif tag == "a" and "result__snippet" in classes and self.items:
            self._capture, self._buf = "snippet", []

    def handle_data(self, data: str) -> None:
        if self._capture:
            self._buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._capture:
            self.items[-1][self._capture] = "".join(self._buf)
            self._capture = None


def parse_duckduckgo(html: str, limit: int = 5) -> list[dict[str, str]]:
    parser = _DdgParser()
    parser.feed(html)
    out: list[dict[str, str]] = []
    for item in parser.items:
        if item["ad"]:
            continue
        url = _ddg_target(item["href"])
        entry = _result(item["title"], url, item["snippet"]) if url else None
        if entry and all(entry["url"] != seen["url"] for seen in out):
            out.append(entry)
        if len(out) >= limit:
            break
    return out


def parse_bing_rss(xml: str, limit: int = 5) -> list[dict[str, str]]:
    if "<!DOCTYPE" in xml or "<!ENTITY" in xml:  # no entity tricks from the network
        return []
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return []
    out: list[dict[str, str]] = []
    for item in root.iter("item"):
        entry = _result(item.findtext("title") or "", (item.findtext("link") or "").strip(),
                        item.findtext("description") or "")
        if entry:
            out.append(entry)
        if len(out) >= limit:
            break
    return out


def _bing_target(href: str) -> str:
    """Bing wraps result links as bing.com/ck/a?...&u=a1<base64url of the address>."""
    parts = urlsplit(href)
    if (parts.hostname or "").endswith("bing.com") and parts.path.startswith("/ck/"):
        encoded = parse_qs(parts.query).get("u", [""])[0]
        if encoded.startswith("a1"):
            raw = encoded[2:]
            try:
                return base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)).decode("utf-8")
            except (ValueError, UnicodeError):
                return ""
        return ""
    return href


class _BingParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.items: list[dict[str, str]] = []
        self._in_algo = False
        self._h2 = False
        self._capture: str | None = None
        self._buf: list[str] = []
        self._caption_p = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: v or "" for k, v in attrs}
        classes = a.get("class", "").split()
        if tag == "li" and "b_algo" in classes:
            self._in_algo = True
            self.items.append({"href": "", "title": "", "snippet": ""})
        elif not self._in_algo:
            return
        elif tag == "h2":
            self._h2 = True
        elif tag == "a" and self._h2 and not self.items[-1]["href"]:
            self.items[-1]["href"] = a.get("href", "")
            self._capture, self._buf = "title", []
        elif tag == "p" and not self.items[-1]["snippet"]:
            self._capture, self._buf = "snippet", []

    def handle_data(self, data: str) -> None:
        if self._capture:
            self._buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "h2":
            self._h2 = False
        if self._capture == "title" and tag == "a" or self._capture == "snippet" and tag == "p":
            self.items[-1][self._capture] = "".join(self._buf)
            self._capture = None
        if tag == "li":
            self._in_algo = False


def parse_bing_html(html: str, limit: int = 5) -> list[dict[str, str]]:
    parser = _BingParser()
    parser.feed(html)
    out: list[dict[str, str]] = []
    for item in parser.items:
        url = _bing_target(item["href"])
        entry = _result(item["title"], url, item["snippet"]) if url else None
        if entry:
            out.append(entry)
        if len(out) >= limit:
            break
    return out


# ---------------------------------------------------------------------------
# Readable text extraction
# ---------------------------------------------------------------------------

_SKIP = {"script", "style", "noscript", "svg", "nav", "header", "footer", "form", "template", "iframe"}
_BLOCK = {
    "p", "div", "section", "article", "main", "aside", "br", "hr", "ul", "ol", "li", "dl", "dt", "dd",
    "h1", "h2", "h3", "h4", "h5", "h6", "table", "tr", "blockquote", "pre", "figure", "figcaption",
    "details", "summary", "address",
}


_INVISIBLE = re.compile("[​-‏‪-‮⁠﻿]")
_MIN_MAIN_CHARS = 200  # below this a <main> element is probably not the whole article


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.lines: list[str] = []
        self.main_lines: list[str] = []  # the same lines, but only those inside <main>
        self._main = 0
        self._line: list[str] = []
        self._skip: list[str] = []
        self._in_title = False
        self._title_buf: list[str] = []

    def _flush(self) -> None:
        line = _SPACES.sub(" ", _INVISIBLE.sub("", "".join(self._line))).strip()
        self._line = []
        if not line:
            return
        for lines in (self.lines, self.main_lines) if self._main else (self.lines,):
            if not lines or lines[-1] != line:
                lines.append(line)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _SKIP:
            self._skip.append(tag)
            return
        if self._skip:
            return
        if tag == "title":
            self._in_title = True
        if tag in _BLOCK:
            self._flush()
            if tag == "main":
                self._main += 1
            if tag == "li":
                self._line.append("- ")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _BLOCK and not self._skip:
            self._flush()

    def handle_endtag(self, tag: str) -> None:
        if self._skip:
            if tag in self._skip:
                while self._skip and self._skip.pop() != tag:
                    pass
            return
        if tag == "title":
            self._in_title = False
            self.title = _tidy("".join(self._title_buf), 150)
        if tag in _BLOCK:
            self._flush()
            if tag == "main" and self._main:
                self._main -= 1

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        if self._in_title:
            self._title_buf.append(data)
        else:
            self._line.append(data)

    def close(self) -> None:
        super().close()
        self._flush()


def extract_text(html: str) -> tuple[str, str]:
    """(title, readable text). Scripts, styles, navigation, headers, footers and forms are dropped;
    headings, paragraphs and list items stay, one per line, with whitespace collapsed. When the page
    has a <main> element holding a real amount of text, only that is returned (no skip links)."""
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    main = "\n".join(parser.main_lines)
    return parser.title, main if len(main) >= _MIN_MAIN_CHARS else "\n".join(parser.lines)


def _cut(text: str, limit: int) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    cut = text[:limit]
    space = cut.rfind(" ")
    return (cut[:space] if space > limit * 0.8 else cut).rstrip(), True


# ---------------------------------------------------------------------------
# web tool
# ---------------------------------------------------------------------------

class WebArgs(ToolArgs):
    action: Literal["search", "read"] = Field(..., description="'search' the web, or 'read' a page.")
    query: str | None = Field(None, max_length=300, description="Search words, for search.")
    queries: list[Annotated[str, Field(min_length=1, max_length=300)]] | None = Field(
        None, min_length=1, max_length=4, description="Up to 4 searches at once, instead of query.")
    url: str | None = Field(None, max_length=500, description="Page address, for read.")
    start: int = Field(0, ge=0, le=_MAX_PAGE_BYTES, description="read: from next_start.")

    @model_validator(mode="after")
    def _one_kind_of_search(self) -> "WebArgs":
        if self.query is not None and self.queries is not None:
            raise ValueError("give either query or queries, not both")
        if self.queries is not None and self.action != "search":
            raise ValueError("queries is only for action 'search'")
        return self


class WebTool(Tool):
    name = "web"
    description = ("Look things up online to answer questions (news, weather, facts, docs). "
                   "search returns the top results (queries: several at once); read gets a page's text from its url.")
    risk_level = RiskLevel.READ_ONLY
    parallel_safe = True  # lookups only: several in one response may run together
    Args = WebArgs
    timeout_s = 30.0

    def __init__(self, opener: Callable[..., Any] | None = None,
                 resolver: Callable[..., Any] | None = None,
                 max_results: int = 5, max_chars: int = 3000):
        self._open = opener or _default_opener()
        self._resolve = resolver or socket.getaddrinfo
        self.max_results = max_results
        self.max_chars = max_chars

    def describe(self, args: WebArgs) -> str:
        if args.action == "search":
            if args.queries:
                return f"search the web for {_tidy('; '.join(args.queries), 80)}"
            return f"search the web for {_tidy(args.query or '', 60)}"
        return f"read {_tidy(args.url or '', 80)}"

    def execute(self, args: WebArgs, ctx: ToolContext) -> ToolResult:
        budget = Budget(ctx)
        try:
            if args.action == "search":
                if args.queries:
                    return self._search_many(args.queries, budget)
                return self._search(args.query or "", budget)
            return self._read(args.url or "", budget, args.start)
        except FetchError as exc:
            return ToolResult.failure(exc.message, exc.error_type)

    # -- search ---------------------------------------------------------------

    def _get(self, url: str, budget: Budget, max_bytes: int) -> str:
        return fetch(url, budget, self._open, guard=False, max_bytes=max_bytes).text()

    def _search(self, query: str, budget: Budget) -> ToolResult:
        query = _tidy(query, 300)
        if not query:
            return ToolResult.failure("Search needs some words to look for.", ErrorType.INVALID_COMMAND)
        q = quote_plus(query)
        limit = self.max_results
        attempts: list[tuple[str, Callable[[], list[dict[str, str]]]]] = [
            ("DuckDuckGo", lambda: parse_duckduckgo(
                self._get(f"https://html.duckduckgo.com/html/?q={q}", budget, _MAX_SEARCH_BYTES), limit)),
            ("Bing", lambda: parse_bing_rss(
                self._get(f"https://www.bing.com/search?format=rss&q={q}", budget, _MAX_SEARCH_BYTES), limit)),
            ("Bing", lambda: parse_bing_html(
                self._get(f"https://www.bing.com/search?q={q}", budget, _MAX_SEARCH_BYTES), limit)),
        ]
        last_error: FetchError | None = None
        for engine, attempt in attempts:
            budget.ctx.cancel.raise_if_cancelled()
            try:
                results = attempt()
            except FetchError as exc:
                log.info("%s search failed: %s", engine, exc.message)
                last_error = exc
                continue
            if results:
                noun = "result" if len(results) == 1 else "results"
                return self._untrusted(ToolResult.success(
                    f"Found {len(results)} {noun} for {query} ({engine}).",
                    query=query, source=engine, results=results))
            log.info("%s returned no results for %r", engine, query)
        if last_error is None:
            return ToolResult.failure(f"The search found nothing for {query}.", ErrorType.NOT_FOUND)
        return ToolResult.failure("Web search isn't working right now, so I can't look that up.", ErrorType.NETWORK)

    # -- several searches at once -----------------------------------------------------

    def _search_many(self, queries: list[str], budget: Budget) -> ToolResult:
        """Runs the searches side by side and returns one result with a labelled section per query.
        The sections share about the space of a single search result: the best hit of every query
        comes first, then the second best of each, until the character allowance is used."""
        unique: list[str] = []
        for raw in queries:
            text = _tidy(raw, 300)
            if text and text.casefold() not in {u.casefold() for u in unique}:
                unique.append(text)
        if not unique:
            return ToolResult.failure("Search needs some words to look for.", ErrorType.INVALID_COMMAND)

        def one(query: str) -> ToolResult:
            try:
                return self._search(query, budget)
            except FetchError as exc:  # e.g. the time allowance ran out
                return ToolResult.failure(exc.message, exc.error_type)
            except TaskCancelled:
                raise
            except Exception:
                log.exception("search for %r failed", query)
                return ToolResult.failure("That search failed.", ErrorType.TOOL_FAILURE)

        with ThreadPoolExecutor(max_workers=min(len(unique), _MAX_PARALLEL_SEARCHES),
                                thread_name_prefix="web-search") as pool:
            outcomes = list(pool.map(one, unique))
        budget.ctx.cancel.raise_if_cancelled()

        sections: list[dict[str, Any]] = []
        for query, outcome in zip(unique, outcomes):
            if outcome.ok:
                sections.append({"query": query, "source": outcome.data.get("source", ""), "results": []})
            else:
                sections.append({"query": query, "error": outcome.message})
        failed = [o for o in outcomes if not o.ok]
        if len(failed) == len(outcomes):
            if len(outcomes) == 1:
                return failed[0]
            error_type = next((o.error_type for o in failed if o.error_type is ErrorType.NETWORK), failed[0].error_type)
            return ToolResult.failure(f"None of the {len(outcomes)} searches worked: {failed[0].message}", error_type)

        ranked = [o.data["results"] if o.ok else [] for o in outcomes]
        used = 0
        for rank in range(max((len(r) for r in ranked), default=0)):
            for section, results in zip(sections, ranked):
                if rank >= len(results):
                    continue
                hit = results[rank]
                entry = {"title": _tidy(hit["title"], _MULTI_TITLE_MAX), "url": hit["url"],
                         "snippet": _tidy(hit["snippet"], _MULTI_SNIPPET_MAX)}
                cost = sum(len(v) for v in entry.values())
                if used + cost > _MULTI_CHARS and section["results"]:
                    continue  # over the allowance; every query keeps at least its first hit
                section["results"].append(entry)
                used += cost
        done = len(outcomes) - len(failed)
        message = f"Searched {len(outcomes)} topics ({', '.join(unique)})."
        if failed:
            message = f"{done} of {len(outcomes)} searches worked ({', '.join(unique)}); the rest failed."
        return self._untrusted(ToolResult.success(message, searches=sections))

    # -- read -----------------------------------------------------------------

    def _read(self, raw_url: str, budget: Budget, start: int = 0) -> ToolResult:
        try:
            url = normalize_url(raw_url)
        except ToolError as exc:
            return ToolResult.failure(str(exc), exc.error_type)
        page = fetch(url, budget, self._open, guard=True, max_bytes=_MAX_PAGE_BYTES,
                     resolver=self._resolve, accept_any_type=False)
        title, text = extract_text(page.text())
        if not text:
            return ToolResult.failure("That page has no readable text.", ErrorType.NOT_FOUND)
        label = title or urlsplit(page.url).hostname or "the page"
        if start >= len(text):
            return self._untrusted(ToolResult.success(
                f"That's the end of {label}: it has {len(text)} characters.", url=page.url, title=title,
                text="", truncated=False))
        body, truncated = _cut(text[start:], self.max_chars)
        end = start + len(body)
        if start:
            message = f"Read {label}, characters {start} to {end} of {len(text)}."
        else:
            message = f"Read {label}." + (f" Only the first {self.max_chars} characters are included."
                                          if truncated else "")
        data: dict[str, Any] = {"url": page.url, "title": title, "text": body.lstrip(), "truncated": truncated}
        if truncated:
            data["next_start"] = end
            message += f" For more, read again with start={end}."
        return self._untrusted(ToolResult.success(message, **data))

    @staticmethod
    def _untrusted(result: ToolResult) -> ToolResult:
        result.untrusted = True
        return result


# ---------------------------------------------------------------------------
# play_media
# ---------------------------------------------------------------------------

_VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
_YT_DATA = re.compile(r"(?:var\s+ytInitialData|window\[\"ytInitialData\"\])\s*=\s*")
_YT_ADS = {"adSlotRenderer", "promotedVideoRenderer", "searchPyvRenderer", "promotedSparklesWebRenderer",
           "displayAdRenderer", "inFeedAdLayoutRenderer", "reelShelfRenderer"}


def _walk_videos(node: Any) -> Iterator[dict[str, Any]]:
    """videoRenderer objects in page order, skipping ad and shorts containers."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key in _YT_ADS:
                continue
            if key == "videoRenderer" and isinstance(value, dict):
                yield value
            else:
                yield from _walk_videos(value)
    elif isinstance(node, list):
        for item in node:
            yield from _walk_videos(item)


def _runs_text(node: Any) -> str:
    if not isinstance(node, dict):
        return ""
    if "simpleText" in node:
        return str(node["simpleText"])
    return "".join(str(run.get("text", "")) for run in node.get("runs", []) if isinstance(run, dict))


def _is_playable(video: dict[str, Any]) -> bool:
    if not _VIDEO_ID.match(str(video.get("videoId", ""))):
        return False
    if "upcomingEventData" in video:        # a premiere that hasn't started
        return False
    endpoint = json.dumps(video.get("navigationEndpoint", {}))
    return "/shorts/" not in endpoint and "reelWatchEndpoint" not in endpoint


def parse_youtube(html: str) -> tuple[str, str] | None:
    """(video id, title) of the first real video in a YouTube results page, else None."""
    match = _YT_DATA.search(html)
    if match:
        try:
            data, _ = json.JSONDecoder().raw_decode(html, match.end())
        except ValueError:
            data = None
        if data is not None:
            for video in _walk_videos(data):
                if _is_playable(video):
                    return video["videoId"], _tidy(_runs_text(video.get("title")), 100)
            return None
    # The page layout changed: take the first plain video result. Shorts, ads and playlists use
    # other renderer names, so they don't match.
    fallback = re.search(r'"videoRenderer":\{"videoId":"([A-Za-z0-9_-]{11})"', html)
    return (fallback.group(1), "") if fallback else None


def spotify_registered() -> bool:
    """Whether Windows has a handler for spotify: links (the desktop app is installed)."""
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, "spotify"):
            return True
    except (ImportError, OSError):
        return False


class PlayMediaArgs(ToolArgs):
    query: str = Field(..., min_length=1, max_length=200, description="Song, artist or video, e.g. 'lofi songs'.")
    service: Literal["youtube", "spotify"] = Field("youtube", description="Default youtube.")


class PlayMediaTool(Tool):
    name = "play_media"
    description = "Play a song or video. YouTube opens and plays the top match; Spotify only opens its search."
    risk_level = RiskLevel.LOW
    Args = PlayMediaArgs
    timeout_s = 25.0

    def __init__(self, opener: Callable[..., Any] | None = None,
                 launcher: Callable[[str], None] | None = None,
                 spotify_check: Callable[[], bool] | None = None):
        self._open = opener or _default_opener()
        self._launch = launcher or os.startfile
        self._spotify_installed = spotify_check or spotify_registered

    def describe(self, args: PlayMediaArgs) -> str:
        return f"play '{_tidy(args.query, 60)}' on {'Spotify' if args.service == 'spotify' else 'YouTube'}"

    def execute(self, args: PlayMediaArgs, ctx: ToolContext) -> ToolResult:
        query = _tidy(args.query, 200)
        if not query:
            return ToolResult.failure("Tell me what to play.", ErrorType.INVALID_COMMAND)
        if args.service == "spotify":
            return self._spotify(query, ctx)
        return self._youtube(query, ctx)

    def _launch_url(self, url: str, where: str) -> ToolResult | None:
        """Opens `url`; returns a failure result if Windows refuses, else None."""
        log.info("Opening %s", url)
        try:
            self._launch(url)
        except OSError as exc:
            return ToolResult.failure(f"Windows couldn't open {where}: {exc.strerror or exc}.", ErrorType.APPLICATION)
        return None

    def _youtube(self, query: str, ctx: ToolContext) -> ToolResult:
        search_url = f"https://www.youtube.com/results?search_query={quote_plus(query)}"
        found: tuple[str, str] | None = None
        try:
            page = fetch(search_url, Budget(ctx), self._open, guard=False, max_bytes=_MAX_YOUTUBE_BYTES,
                         headers={"Cookie": "CONSENT=YES+1; SOCS=CAI"})
            found = parse_youtube(page.text())
        except FetchError as exc:
            log.info("YouTube lookup failed: %s", exc.message)
        ctx.cancel.raise_if_cancelled()
        if found is None:
            failure = self._launch_url(search_url, "YouTube")
            if failure:
                return failure
            return ToolResult.success(f"I opened YouTube results for {query}.", url=search_url, played=False)
        video_id, title = found
        watch = f"https://www.youtube.com/watch?v={video_id}"
        failure = self._launch_url(watch, "YouTube")
        if failure:
            return failure
        result = ToolResult.success(f"Opened {title or 'the top video'} on YouTube.",
                                    url=watch, title=title, played=True)
        result.untrusted = bool(title)  # a video title is text from the internet
        return result

    def _spotify(self, query: str, ctx: ToolContext) -> ToolResult:
        ctx.cancel.raise_if_cancelled()
        encoded = quote(query, safe="")
        if self._spotify_installed():
            try:
                self._launch(f"spotify:search:{encoded}")
                return ToolResult.success(f"I opened a Spotify search for {query}. It can't start playing by itself.",
                                          played=False)
            except OSError:
                log.info("Spotify app didn't open; using the web player")
        web_url = f"https://open.spotify.com/search/{encoded}"
        failure = self._launch_url(web_url, "Spotify")
        if failure:
            return failure
        return ToolResult.success(f"I opened a Spotify search for {query}. It can't start playing by itself.",
                                  url=web_url, played=False)
