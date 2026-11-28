"""web and play_media tools. No network and no browser: the opener, resolver and launcher are faked."""

from __future__ import annotations

import gzip
import json
import re
import socket
import threading
import urllib.error
from email.message import Message
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.agent.cancellation import CancelToken
from app.errors import ErrorType, TaskCancelled
from app.security.risk import RiskLevel
from app.tools import web
from app.tools.base import ToolContext
from app.tools.web import (
    PlayMediaArgs,
    PlayMediaTool,
    WebArgs,
    WebTool,
    extract_text,
    is_public_address,
    parse_bing_html,
    parse_bing_rss,
    parse_duckduckgo,
    parse_youtube,
)

FIXTURES = Path(__file__).parent / "fixtures" / "web"
PUBLIC_IP = "93.184.216.34"


def fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


class FakeResponse:
    def __init__(self, body: bytes | str = b"", status: int = 200, content_type: str = "text/html; charset=utf-8",
                 **headers: str):
        self._body = body.encode("utf-8") if isinstance(body, str) else body
        self.status = status
        self.headers = {"Content-Type": content_type, **{k.replace("_", "-"): v for k, v in headers.items()}}
        self.read_sizes: list[int] = []

    def read(self, n: int = -1) -> bytes:
        self.read_sizes.append(n)
        return self._body if n < 0 else self._body[:n]

    def getcode(self) -> int:
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeNet:
    """An opener: replies by URL prefix (first match wins) and records every request."""

    def __init__(self, routes: dict[str, object]):
        self.routes = routes
        self.requests: list[tuple[str, dict[str, str], float]] = []

    def __call__(self, request, timeout=None):
        self.requests.append((request.full_url, {k.lower(): v for k, v in request.header_items()}, timeout))
        for prefix, reply in self.routes.items():
            if request.full_url.startswith(prefix):
                if isinstance(reply, BaseException):
                    raise reply
                return reply(request) if callable(reply) else reply
        raise AssertionError(f"unexpected request to {request.full_url}")

    @property
    def urls(self) -> list[str]:
        return [url for url, _, _ in self.requests]


def resolver_for(mapping: dict[str, list[str]] | None = None):
    mapping = mapping or {}

    def resolve(name, port=None, type=0):
        if name in mapping:
            ips = mapping[name]
        else:
            try:
                socket.inet_pton(socket.AF_INET6 if ":" in name else socket.AF_INET, name)
                ips = [name]  # an address literal resolves to itself
            except OSError:
                ips = [PUBLIC_IP]
        return [(socket.AF_INET6 if ":" in ip else socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 0)) for ip in ips]

    return resolve


def redirect(location: str, status: int = 302) -> FakeResponse:
    return FakeResponse(b"", status=status, Location=location)


def http_error(code: int, url: str = "https://x.test/", **headers: str) -> urllib.error.HTTPError:
    msg = Message()
    for key, value in headers.items():
        msg[key.replace("_", "-")] = value
    return urllib.error.HTTPError(url, code, "err", msg, None)


@pytest.fixture
def ctx():
    return ToolContext(cancel=CancelToken(), timeout_s=30)


def web_tool(net, resolver=None, **kwargs) -> WebTool:
    return WebTool(opener=net, resolver=resolver or resolver_for(), **kwargs)


def search(tool: WebTool, ctx, query="python release schedule"):
    return tool.execute(WebArgs(action="search", query=query), ctx)


def read(tool: WebTool, ctx, url):
    return tool.execute(WebArgs(action="read", url=url), ctx)


DDG = "https://html.duckduckgo.com/html/"
BING_RSS = "https://www.bing.com/search?format=rss"
BING_HTML = "https://www.bing.com/search?q="
EMPTY_RSS = '<?xml version="1.0"?><rss version="2.0"><channel><title>none</title></channel></rss>'


# -- search parsers ------------------------------------------------------------------------

def test_parse_duckduckgo_decodes_redirects_and_skips_ads():
    results = parse_duckduckgo(fixture("ddg.html"))
    assert [r["url"] for r in results] == [
        "https://devguide.python.org/versions/",
        "https://peps.python.org/pep-0790/",
        "https://example.org/direct",
    ]  # the ad is gone, and so is the duplicate of the first result
    assert results[0]["title"] == "Status of Python versions"
    assert results[0]["snippet"] == "Status of Python versions \u00b6 The main branch is currently the future Python 3.16."
    assert results[2]["snippet"] == ""


def test_parse_duckduckgo_limit_and_blocked_page():
    assert len(parse_duckduckgo(fixture("ddg.html"), limit=2)) == 2
    assert parse_duckduckgo(fixture("ddg_blocked.html")) == []


def test_parse_bing_rss():
    results = parse_bing_rss(fixture("bing.rss"))
    assert [r["url"] for r in results] == ["https://www.python.org/", "https://www.python.org/downloads/"]
    assert results[1]["title"] == "Download Python & more | Python.org"
    assert parse_bing_rss("not xml at all") == []


def test_parse_bing_rss_refuses_entity_tricks():
    bomb = '<?xml version="1.0"?><!DOCTYPE r [<!ENTITY a "aaaa">]><rss><channel><item><title>&a;</title><link>https://x.test/</link></item></channel></rss>'
    assert parse_bing_rss(bomb) == []


def test_parse_bing_html_decodes_tracking_links_and_skips_ads():
    results = parse_bing_html(fixture("bing.html"))
    assert [r["url"] for r in results] == [
        "https://www.python.org/", "https://www.python.org/downloads/", "https://example.net/plain"]
    assert results[0]["title"] == "Welcome to Python.org"
    assert results[0]["snippet"].startswith("Experienced programmers")


# -- web: search ---------------------------------------------------------------------------

def test_search_uses_duckduckgo_first(ctx):
    net = FakeNet({DDG: FakeResponse(fixture("ddg.html"))})
    result = search(web_tool(net), ctx, "python release schedule")
    assert result.ok and result.untrusted
    assert result.message == "Found 3 results for python release schedule (DuckDuckGo)."
    assert result.data["source"] == "DuckDuckGo" and len(result.data["results"]) == 3
    assert set(result.data["results"][0]) == {"title", "url", "snippet"}
    assert net.urls == [f"{DDG}?q=python+release+schedule"]
    headers = net.requests[0][1]
    assert headers["user-agent"].startswith("Mozilla/5.0") and "Chrome/" in headers["user-agent"]
    assert "<untrusted_content>" in result.to_observation()


def test_search_at_most_five_results(ctx):
    items = "".join(
        f'<div class="result"><a class="result__a" href="https://s{i}.example/">T{i}</a></div>' for i in range(9))
    result = search(web_tool(FakeNet({DDG: FakeResponse(items)})), ctx)
    assert len(result.data["results"]) == 5


@pytest.mark.parametrize("ddg", [
    FakeResponse(fixture("ddg_blocked.html"), status=202),
    FakeResponse(fixture("ddg_blocked.html")),
    http_error(403),
    urllib.error.URLError("no route"),
    socket.timeout("timed out"),
], ids=["202-challenge", "200-challenge", "403", "unreachable", "timeout"])
def test_search_falls_back_to_bing_rss(ctx, ddg):
    net = FakeNet({DDG: ddg, BING_RSS: FakeResponse(fixture("bing.rss"), content_type="text/xml; charset=utf-8")})
    result = search(web_tool(net), ctx)
    assert result.ok and result.data["source"] == "Bing" and result.message.endswith("(Bing).")
    assert [u.split("?")[0] for u in net.urls] == [DDG, "https://www.bing.com/search"]


def test_search_falls_back_to_bing_html_when_rss_is_empty(ctx):
    net = FakeNet({DDG: http_error(429), BING_RSS: FakeResponse(EMPTY_RSS), BING_HTML: FakeResponse(fixture("bing.html"))})
    result = search(web_tool(net), ctx)
    assert result.ok and result.data["source"] == "Bing" and len(result.data["results"]) == 3
    assert len(net.urls) == 3


def test_search_failure_does_not_invite_a_retry(ctx):
    net = FakeNet({DDG: http_error(503), BING_RSS: urllib.error.URLError("down"), BING_HTML: http_error(500)})
    result = search(web_tool(net), ctx)
    assert not result.ok and result.error_type is ErrorType.NETWORK and not result.untrusted
    assert not re.search(r"try again|retry|later|again", result.message, re.IGNORECASE)


def test_search_with_no_results_anywhere(ctx):
    net = FakeNet({DDG: FakeResponse("<html></html>"), BING_RSS: FakeResponse(EMPTY_RSS),
                   BING_HTML: FakeResponse("<html></html>")})
    result = search(web_tool(net), ctx, "zzzzqqqq")
    assert not result.ok and result.error_type is ErrorType.NOT_FOUND and "zzzzqqqq" in result.message


def test_search_query_is_escaped(ctx):
    net = FakeNet({DDG: FakeResponse(fixture("ddg.html"))})
    search(web_tool(net), ctx, "weather in Pune & rain?")
    assert net.urls == [f"{DDG}?q=weather+in+Pune+%26+rain%3F"]


def test_search_requires_a_query(ctx):
    net = FakeNet({})
    result = web_tool(net).execute(WebArgs(action="search"), ctx)
    assert not result.ok and result.error_type is ErrorType.INVALID_COMMAND and net.requests == []


def test_search_checks_for_cancel_between_requests(ctx):
    def blocked_then_cancel(request):
        ctx.cancel.cancel("stop")
        return FakeResponse(fixture("ddg_blocked.html"))

    net = FakeNet({DDG: blocked_then_cancel, BING_RSS: FakeResponse(fixture("bing.rss"))})
    with pytest.raises(TaskCancelled):
        search(web_tool(net), ctx)
    assert len(net.requests) == 1  # never went on to Bing


def test_cancelled_before_the_first_request(ctx):
    ctx.cancel.cancel("stop")
    net = FakeNet({})
    with pytest.raises(TaskCancelled):
        search(web_tool(net), ctx)
    with pytest.raises(TaskCancelled):
        read(web_tool(net), ctx, "https://example.com/")
    assert net.requests == []


def test_network_timeouts_never_exceed_ten_seconds_or_the_tool_budget(ctx):
    net = FakeNet({DDG: FakeResponse(fixture("ddg.html"))})
    search(web_tool(net), ctx)
    assert net.requests[0][2] == 10.0
    short = ToolContext(cancel=CancelToken(), timeout_s=6)
    net = FakeNet({DDG: FakeResponse(fixture("ddg.html"))})
    search(web_tool(net), short)
    assert 1.0 <= net.requests[0][2] <= 4.0


# -- web: several searches at once ------------------------------------------------------------

def _ddg_page(tag: str, count: int = 5) -> str:
    items = "".join(
        f'<div class="result"><a class="result__a" href="https://{tag}{i}.example/">{tag} title {i}</a>'
        f'<a class="result__snippet" href="https://{tag}{i}.example/">{tag} snippet {i} ' + "words " * 40 + "</a></div>"
        for i in range(count))
    return items


def multi(tool: WebTool, ctx, *queries):
    return tool.execute(WebArgs(action="search", queries=list(queries)), ctx)


def test_queries_returns_one_labelled_section_per_query(ctx):
    pages = {"Mumbai+weather": _ddg_page("mum"), "Delhi+weather": _ddg_page("del")}
    net = FakeNet({f"{DDG}?q={q}": FakeResponse(body) for q, body in pages.items()})
    result = multi(web_tool(net), ctx, "Mumbai weather", "Delhi weather")
    assert result.ok and result.untrusted
    assert sorted(net.urls) == sorted(f"{DDG}?q={q}" for q in pages)
    sections = result.data["searches"]
    assert [s["query"] for s in sections] == ["Mumbai weather", "Delhi weather"]  # in the order asked
    assert all(s["source"] == "DuckDuckGo" and s["results"] for s in sections)
    assert sections[0]["results"][0]["url"] == "https://mum0.example/"
    assert sections[1]["results"][0]["url"] == "https://del0.example/"
    assert "Mumbai weather" in result.message and "Delhi weather" in result.message


def test_queries_stay_about_the_size_of_one_search(ctx):
    single = search(web_tool(FakeNet({DDG: FakeResponse(_ddg_page("one"))})), ctx)
    net = FakeNet({DDG: lambda request: FakeResponse(_ddg_page("q" + str(abs(hash(request.full_url)) % 1000)))})
    result = multi(web_tool(net), ctx, "a", "b", "c", "d")
    assert result.ok and len(result.data["searches"]) == 4
    assert all(s["results"] for s in result.data["searches"])  # nobody is left empty-handed
    assert len(result.to_observation()) <= len(single.to_observation()) * 1.1
    assert max(len(r["snippet"]) for s in result.data["searches"] for r in s["results"]) <= 160


def test_queries_run_at_the_same_time(ctx):
    barrier = threading.Barrier(3, timeout=5)  # all three requests must be in flight together
    seen = set()

    def reply(request):
        seen.add(threading.get_ident())
        barrier.wait()
        return FakeResponse(_ddg_page("p"))

    result = multi(web_tool(FakeNet({DDG: reply})), ctx, "one", "two", "three")
    assert result.ok and len(seen) == 3


def test_queries_one_failing_search_does_not_spoil_the_others(ctx):
    net = FakeNet({
        f"{DDG}?q=good": FakeResponse(_ddg_page("ok")),
        f"{DDG}?q=bad": http_error(503),
        BING_RSS + "&q=bad": urllib.error.URLError("down"),
        BING_HTML + "bad": http_error(500),
    })
    result = multi(web_tool(net), ctx, "good", "bad")
    assert result.ok and result.untrusted
    good, bad = result.data["searches"]
    assert good["results"] and "error" not in good
    assert bad["query"] == "bad" and "results" not in bad and "isn't working" in bad["error"]
    assert "1 of 2" in result.message


def test_queries_all_failing_is_a_failure(ctx):
    net = FakeNet({DDG: http_error(503), BING_RSS: urllib.error.URLError("down"), BING_HTML: http_error(500)})
    result = multi(web_tool(net), ctx, "a", "b")
    assert not result.ok and result.error_type is ErrorType.NETWORK and not result.untrusted


def test_queries_repeated_and_blank_entries_are_dropped(ctx):
    net = FakeNet({DDG: FakeResponse(_ddg_page("r"))})
    result = multi(web_tool(net), ctx, "Pune rain", "pune  RAIN")
    assert result.ok and len(net.requests) == 1 and len(result.data["searches"]) == 1


def test_a_single_entry_in_queries_fails_like_a_plain_search(ctx):
    net = FakeNet({DDG: http_error(503), BING_RSS: urllib.error.URLError("down"), BING_HTML: http_error(500)})
    result = multi(web_tool(net), ctx, "only")
    assert not result.ok and result.error_type is ErrorType.NETWORK


def test_queries_honour_cancellation(ctx):
    ctx.cancel.cancel("stop")
    net = FakeNet({})
    with pytest.raises(TaskCancelled):
        multi(web_tool(net), ctx, "a", "b")
    assert net.requests == []


def test_query_and_queries_are_exclusive():
    assert WebArgs(action="search", queries=["a", " b "]).queries == ["a", "b"]
    assert WebArgs(action="search", query="a").queries is None
    for bad in (
        {"action": "search", "query": "a", "queries": ["b"]},
        {"action": "search", "queries": []},
        {"action": "search", "queries": ["a", "b", "c", "d", "e"]},
        {"action": "search", "queries": ["a" * 301]},
        {"action": "search", "queries": [""]},
        {"action": "read", "url": "https://a.example/", "queries": ["a"]},
    ):
        with pytest.raises(ValidationError):
            WebArgs(**bad)


def test_neither_query_nor_queries_is_a_clean_failure(ctx):
    net = FakeNet({})
    result = web_tool(net).execute(WebArgs(action="search"), ctx)
    assert not result.ok and result.error_type is ErrorType.INVALID_COMMAND and net.requests == []


def test_queries_describe():
    tool = WebTool(opener=FakeNet({}))
    assert tool.describe(WebArgs(action="search", queries=["rain in Pune", "rain in Delhi"])) ==         "search the web for rain in Pune; rain in Delhi"


def test_page_read_default_is_three_thousand_characters():
    assert WebTool(opener=FakeNet({})).max_chars == 3000


# -- web: read -----------------------------------------------------------------------------

def test_extract_text_keeps_content_and_drops_chrome():
    title, text = extract_text(fixture("article.html"))
    assert title == "Pune \u2013 Wikipedia"
    assert text.splitlines() == [
        "Pune",
        "Pune is a city in the state of Maharashtra, India.",
        "Climate",
        "- Summer: hot",
        "- Monsoon: wet",
        "Population & area: about 7 million.",
    ]
    for dropped in ("SCRIPT-TEXT", "HEADER", "Main page", "Enable JavaScript", "SVG", "Search", "FOOTER", "color:red"):
        assert dropped not in text


def test_extract_text_prefers_main_and_strips_invisible_characters():
    body = "<p>" + "Real article sentence. " * 20 + "</p>"
    html = f'<title>T</title><a href="#c">Jump to content</a><div>Sidebar ﻿junk</div><main>{body}</main><div>After</div>'
    _, text = extract_text(html)
    assert text.startswith("Real article sentence.")
    assert not any(word in text for word in ("Jump to content", "Sidebar", "After", "﻿"))
    # a tiny <main> is no reason to throw the rest of the page away
    _, text = extract_text("<div>Lots of text <b>​here</b></div><main>Hi</main>")
    assert text.splitlines() == ["Lots of text here", "Hi"]


def test_extract_text_survives_broken_html():
    title, text = extract_text("<p>One<p>Two<nav>unclosed nav <b>bold</i><div>Three")
    assert title == "" and text.startswith("One\nTwo")


def test_read_page(ctx):
    net = FakeNet({"https://en.wikipedia.org/": FakeResponse(fixture("article.html"))})
    result = read(web_tool(net), ctx, "en.wikipedia.org/wiki/Pune")
    assert result.ok and result.untrusted
    assert result.message == "Read Pune \u2013 Wikipedia."
    assert result.data["title"] == "Pune \u2013 Wikipedia" and result.data["truncated"] is False
    assert result.data["url"] == "https://en.wikipedia.org/wiki/Pune"
    assert "Maharashtra" in result.data["text"]


def test_read_truncates_and_says_so(ctx):
    long_page = "<title>Long</title><body>" + "".join(f"<p>Paragraph number {i} with words.</p>" for i in range(2000))
    result = read(web_tool(FakeNet({"https://long.example/": FakeResponse(long_page)})), ctx, "https://long.example/")
    assert result.ok and result.data["truncated"] is True
    assert len(result.data["text"]) <= 3000 and "3000 characters" in result.message


def test_read_stops_at_two_megabytes(ctx):
    response = FakeResponse(b"<p>" + b"x " * 2_000_000)
    result = read(web_tool(FakeNet({"https://big.example/": response})), ctx, "https://big.example/")
    assert result.ok and response.read_sizes == [2_000_001]


def test_read_handles_charset_and_gzip(ctx):
    latin = "<title>Caf\u00e9</title><p>cr\u00e8me br\u00fbl\u00e9e</p>".encode("latin-1")
    page = FakeResponse(latin, content_type="text/html; charset=ISO-8859-1")
    assert "crème brûlée" in read(web_tool(FakeNet({"https://a.example/": page})), ctx, "https://a.example/").data["text"]
    zipped = FakeResponse(gzip.compress(b"<title>Z</title><p>compressed hello</p>"), Content_Encoding="gzip")
    assert "compressed hello" in read(web_tool(FakeNet({"https://b.example/": zipped})), ctx, "https://b.example/").data["text"]


def test_read_follows_redirects_and_reports_the_final_address(ctx):
    net = FakeNet({
        "https://short.example/a": redirect("/b"),
        "https://short.example/b": http_error(301, Location="https://final.example/page"),  # as urllib reports it
        "https://final.example/page": FakeResponse("<title>Done</title><p>Arrived.</p>"),
    })
    result = read(web_tool(net), ctx, "https://short.example/a")
    assert result.ok and result.data["url"] == "https://final.example/page" and len(net.requests) == 3


def test_read_gives_up_on_redirect_loops(ctx):
    net = FakeNet({"https://loop.example/": redirect("https://loop.example/")})
    result = read(web_tool(net), ctx, "https://loop.example/")
    assert not result.ok and len(net.requests) == 6


@pytest.mark.parametrize("target", [
    "http://192.168.1.1/admin", "http://127.0.0.1:8080/", "http://localhost/x", "http://169.254.169.254/latest/meta-data/",
    "file:///C:/Windows/system.ini", "http://[::1]/", "http://printer.local/",
])
def test_every_redirect_target_is_rechecked(ctx, target):
    net = FakeNet({"https://public.example/": redirect(target), "http://": FakeResponse("<p>SECRET</p>"),
                   "file:": FakeResponse("<p>SECRET</p>")})
    result = read(web_tool(net), ctx, "https://public.example/")
    assert not result.ok and "SECRET" not in result.message and net.urls == ["https://public.example/"]


@pytest.mark.parametrize("url", [
    "http://localhost/", "http://localhost:8000/docs", "http://LOCALHOST./", "http://foo.localhost/", "http://router.lan/",
    "http://nas.local/", "http://127.0.0.1/", "http://127.1.2.3/", "http://0.0.0.0/",
    "http://10.0.0.5/", "http://10.255.255.255/", "http://172.16.0.1/", "http://172.31.255.255/",
    "http://192.168.1.1/", "http://192.168.1.1:80/login", "http://169.254.169.254/", "http://100.64.0.1/", "http://100.127.255.254/",
    "http://[::1]/", "http://[fc00::1]/", "http://[fd12:3456::1]/", "http://[fe80::1]/",
    "http://[::ffff:127.0.0.1]/", "http://[::ffff:192.168.1.1]/", "http://[::]/",
])
def test_private_and_local_addresses_are_refused(ctx, url):
    net = FakeNet({})
    result = read(web_tool(net), ctx, url)
    assert not result.ok and result.error_type in (ErrorType.PERMISSION_DENIED, ErrorType.INVALID_COMMAND)
    assert net.requests == []


@pytest.mark.parametrize("ips", [["192.168.1.1"], ["10.0.0.9"], ["127.0.0.1"], ["93.184.216.34", "192.168.1.50"], ["fe80::1"]])
def test_hostnames_that_resolve_to_private_addresses_are_refused(ctx, ips):
    net = FakeNet({})
    tool = web_tool(net, resolver=resolver_for({"sneaky.example.com": ips}))
    result = read(tool, ctx, "https://sneaky.example.com/")
    assert not result.ok and result.error_type is ErrorType.PERMISSION_DENIED and net.requests == []


def test_unresolvable_host(ctx):
    def nxdomain(*args, **kwargs):
        raise socket.gaierror(11001, "getaddrinfo failed")

    result = read(web_tool(FakeNet({}), resolver=nxdomain), ctx, "https://no-such-site.example/")
    assert not result.ok and result.error_type is ErrorType.NOT_FOUND


@pytest.mark.parametrize("url", ["file:///C:/Windows/system.ini", "javascript:alert(1)", "ftp://example.com/x",
                                 "https://user:pw@example.com/", "", "not a url"])
def test_only_plain_http_and_https_pages_can_be_read(ctx, url):
    net = FakeNet({})
    result = read(web_tool(net), ctx, url)
    assert not result.ok and net.requests == []


def test_read_needs_a_url(ctx):
    assert not web_tool(FakeNet({})).execute(WebArgs(action="read"), ctx).ok


def test_read_refuses_non_text_content(ctx):
    pdf = FakeResponse(b"%PDF-1.7", content_type="application/pdf")
    result = read(web_tool(FakeNet({"https://docs.example/": pdf})), ctx, "https://docs.example/a.pdf")
    assert not result.ok and "isn't a text web page" in result.message


@pytest.mark.parametrize("reply, error_type", [
    (http_error(404), ErrorType.NOT_FOUND), (FakeResponse("gone", status=410), ErrorType.NOT_FOUND),
    (http_error(403), ErrorType.PERMISSION_DENIED), (FakeResponse("slow down", status=429), ErrorType.PERMISSION_DENIED),
    (http_error(500), ErrorType.NETWORK), (urllib.error.URLError("refused"), ErrorType.NETWORK),
    (socket.timeout("t"), ErrorType.TIMEOUT), (urllib.error.URLError(socket.timeout("t")), ErrorType.TIMEOUT),
])
def test_read_failures_are_short_and_never_invite_a_retry(ctx, reply, error_type):
    result = read(web_tool(FakeNet({"https://flaky.example/": reply})), ctx, "https://flaky.example/")
    assert not result.ok and result.error_type is error_type and len(result.message) < 80
    assert not re.search(r"try again|retry|later|again", result.message, re.IGNORECASE)


def test_page_without_text(ctx):
    result = read(web_tool(FakeNet({"https://e.example/": FakeResponse("<script>x()</script>")})), ctx, "https://e.example/")
    assert not result.ok and result.error_type is ErrorType.NOT_FOUND


@pytest.mark.parametrize("ip, public", [
    ("93.184.216.34", True), ("8.8.8.8", True), ("2606:2800:220:1:248:1893:25c8:1946", True),
    ("127.0.0.1", False), ("10.1.2.3", False), ("172.16.0.1", False), ("172.32.0.1", True), ("192.168.0.1", False),
    ("169.254.1.1", False), ("100.64.0.1", False), ("100.128.0.1", True), ("0.0.0.0", False), ("224.0.0.1", False),
    ("::1", False), ("fc00::1", False), ("fe80::1", False), ("fe80::1%eth0", False), ("::ffff:10.0.0.1", False),
    ("not an ip", False),
])
def test_is_public_address(ip, public):
    assert is_public_address(ip) is public


def test_default_opener_hands_redirects_back_instead_of_following_them():
    assert web._NoRedirect().redirect_request(None, None, 302, "Found", {}, "http://x/") is None


# -- play_media ----------------------------------------------------------------------------

YOUTUBE = "https://www.youtube.com/results?search_query="


class Launcher:
    def __init__(self, fail_on: str | None = None):
        self.opened: list[str] = []
        self.fail_on = fail_on

    def __call__(self, target: str) -> None:
        if self.fail_on and target.startswith(self.fail_on):
            raise OSError(1155, "No application is associated with the specified file")
        self.opened.append(target)


def media_tool(net=None, launcher=None, spotify=True) -> tuple[PlayMediaTool, Launcher]:
    launcher = launcher or Launcher()
    return PlayMediaTool(opener=net or FakeNet({}), launcher=launcher, spotify_check=lambda: spotify), launcher


def play(tool, ctx, query="lofi songs", service="youtube"):
    return tool.execute(PlayMediaArgs(query=query, service=service), ctx)


def test_parse_youtube_takes_the_first_real_video():
    assert parse_youtube(fixture("youtube.html")) == ("jfKfPfyJRdk", "lofi hip hop radio - beats to relax/study to")


def test_parse_youtube_when_the_page_layout_changes():
    assert parse_youtube(fixture("youtube_no_data.html")) == ("dQw4w9WgXcQ", "")
    assert parse_youtube(fixture("youtube_empty.html")) is None
    assert parse_youtube("<html>consent page</html>") is None


def test_youtube_opens_the_first_video(ctx):
    net = FakeNet({YOUTUBE: FakeResponse(fixture("youtube.html"))})
    tool, launcher = media_tool(net)
    result = play(tool, ctx)
    assert result.ok and launcher.opened == ["https://www.youtube.com/watch?v=jfKfPfyJRdk"]
    assert result.message == "Opened lofi hip hop radio - beats to relax/study to on YouTube."
    assert result.data["played"] is True and result.untrusted  # the title came from the internet
    _, headers, timeout = net.requests[0]
    assert net.urls == [f"{YOUTUBE}lofi+songs"] and timeout <= 10
    assert "CONSENT=" in headers["cookie"] and headers["accept-language"].startswith("en")
    assert headers["user-agent"].startswith("Mozilla/5.0")


def test_youtube_without_a_title_still_plays(ctx):
    tool, launcher = media_tool(FakeNet({YOUTUBE: FakeResponse(fixture("youtube_no_data.html"))}))
    result = play(tool, ctx)
    assert launcher.opened == ["https://www.youtube.com/watch?v=dQw4w9WgXcQ"] and result.message == "Opened the top video on YouTube."


@pytest.mark.parametrize("reply", [
    FakeResponse(fixture("youtube_empty.html")), FakeResponse("<html>Before you continue</html>"),
    http_error(429), urllib.error.URLError("offline"), socket.timeout("t"),
], ids=["no-video", "consent-wall", "429", "offline", "timeout"])
def test_youtube_falls_back_to_the_results_page_and_says_so(ctx, reply):
    tool, launcher = media_tool(FakeNet({YOUTUBE: reply}))
    result = play(tool, ctx, "Believer")
    assert result.ok and launcher.opened == [f"{YOUTUBE}Believer"]
    assert result.message == "I opened YouTube results for Believer." and result.data["played"] is False


def test_youtube_query_is_escaped(ctx):
    net = FakeNet({YOUTUBE: FakeResponse(fixture("youtube_empty.html"))})
    tool, launcher = media_tool(net)
    play(tool, ctx, "AC/DC & friends #1")
    assert launcher.opened == [f"{YOUTUBE}AC%2FDC+%26+friends+%231"]


def test_youtube_browser_failure_is_reported(ctx):
    tool, _ = media_tool(FakeNet({YOUTUBE: FakeResponse(fixture("youtube.html"))}), Launcher(fail_on="https:"))
    result = play(tool, ctx)
    assert not result.ok and result.error_type is ErrorType.APPLICATION and "couldn't open YouTube" in result.message


def test_spotify_uses_the_app_when_installed(ctx):
    tool, launcher = media_tool(FakeNet({}), spotify=True)  # any web request would fail the test
    result = play(tool, ctx, "lofi songs", "spotify")
    assert result.ok and launcher.opened == ["spotify:search:lofi%20songs"]
    assert result.message == "I opened a Spotify search for lofi songs. It can't start playing by itself."
    assert result.data["played"] is False


def test_spotify_falls_back_to_the_web_player(ctx):
    tool, launcher = media_tool(spotify=False)
    play(tool, ctx, "AC/DC & Co", "spotify")
    assert launcher.opened == ["https://open.spotify.com/search/AC%2FDC%20%26%20Co"]
    tool, launcher = media_tool(launcher=Launcher(fail_on="spotify:"), spotify=True)  # registered but won't launch
    assert play(tool, ctx, "Believer", "spotify").ok
    assert launcher.opened == ["https://open.spotify.com/search/Believer"]


def test_spotify_nothing_opens(ctx):
    tool, _ = media_tool(launcher=Launcher(fail_on="https:"), spotify=False)
    result = play(tool, ctx, "x", "spotify")
    assert not result.ok and result.error_type is ErrorType.APPLICATION


def test_play_media_honours_cancellation(ctx):
    ctx.cancel.cancel("stop")
    net = FakeNet({})
    for service in ("youtube", "spotify"):
        tool, launcher = media_tool(net)
        with pytest.raises(TaskCancelled):
            play(tool, ctx, service=service)
        assert launcher.opened == []
    assert net.requests == []


def test_play_media_args():
    assert PlayMediaArgs(query="  Believer  ").query == "Believer" and PlayMediaArgs(query="x").service == "youtube"
    assert PlayMediaArgs(query="a" * 200)
    for bad in ({"query": "a" * 201}, {"query": ""}, {"query": "x", "service": "apple"}, {"query": "x", "extra": 1}, {}):
        with pytest.raises(ValidationError):
            PlayMediaArgs(**bad)


def test_describe():
    tool, _ = media_tool()
    assert tool.describe(PlayMediaArgs(query="lofi songs")) == "play 'lofi songs' on YouTube"
    assert tool.describe(PlayMediaArgs(query="Believer", service="spotify")) == "play 'Believer' on Spotify"
    web_tool_ = WebTool(opener=FakeNet({}))
    assert web_tool_.describe(WebArgs(action="search", query="rain in Pune")) == "search the web for rain in Pune"
    assert web_tool_.describe(WebArgs(action="read", url="https://a.example/x")) == "read https://a.example/x"


def test_web_args():
    assert WebArgs(action="search", query="x").url is None
    for bad in ({"action": "browse"}, {"query": "x"}, {"action": "read", "extra": 1}, {"action": "search", "query": "a" * 301}):
        with pytest.raises(ValidationError):
            WebArgs(**bad)


# -- contract: risk and the per-call token budget --------------------------------------------

def test_risk_levels():
    reader, player = WebTool(opener=FakeNet({})), PlayMediaTool(opener=FakeNet({}), launcher=Launcher())
    assert reader.risk_level is RiskLevel.READ_ONLY and reader.assess_risk(WebArgs(action="read", url="https://a.b")) is RiskLevel.READ_ONLY
    assert player.risk_level is RiskLevel.LOW and player.assess_risk(PlayMediaArgs(query="x")) is RiskLevel.LOW


@pytest.mark.parametrize("tool_class", [WebTool, PlayMediaTool])
def test_tool_description_and_schema_fit_the_token_budget(tool_class):
    spec = tool_class.spec()
    schema = spec.input_schema
    assert len(spec.description) < 200
    assert len(json.dumps(schema)) + len(spec.description) < 800
    for name, prop in schema["properties"].items():
        assert len(prop.get("description", "")) < 80, name
    assert re.match(r"^[a-zA-Z0-9_-]{1,64}$", spec.name)
    assert schema["properties"][("action" if tool_class is WebTool else "service")]["enum"]
