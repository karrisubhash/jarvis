"""lookup tool. No network: the opener is faked and replies are trimmed real responses (2026-12-02)."""

from __future__ import annotations

import json
import socket
import urllib.error
from email.message import Message
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import pytest
from pydantic import ValidationError

from app.agent.cancellation import CancelToken
from app.errors import ErrorType
from app.security.risk import RiskLevel
from app.tools.base import ToolContext
from app.tools.lookup import USER_AGENT, LookupArgs, LookupTool

RESPONSES = json.loads((Path(__file__).parent / "fixtures" / "lookup" / "responses.json").read_text(encoding="utf-8"))
NOW = 1796221200.0  # a few minutes after the fixtures' market times


class Reply:
    def __init__(self, body, status: int = 200):
        self._body = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        self.status = status

    def read(self, n: int = -1) -> bytes:
        return self._body if n < 0 else self._body[:n]

    def getcode(self) -> int:
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def not_found(url: str = "https://x.test/") -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url, 404, "Not Found", Message(), None)


class FakeNet:
    """Replies by a function of the decoded URL; records every request."""

    def __init__(self, route):
        self.route = route
        self.requests: list[tuple[str, dict[str, str]]] = []

    def __call__(self, request, timeout=None):
        assert timeout is not None and timeout <= 10
        url = unquote(request.full_url)
        self.requests.append((url, {k.lower(): v for k, v in request.header_items()}))
        reply = self.route(url)
        if isinstance(reply, BaseException):
            raise reply
        return reply if isinstance(reply, Reply) else Reply(reply)

    @property
    def urls(self) -> list[str]:
        return [u for u, _ in self.requests]


def market(url: str):
    if "/finance/search" in url:
        query = parse_qs(urlsplit(url).query)["q"][0].lower()
        return RESPONSES["quote_search_tcs"] if query == "tcs" else {"quotes": []}
    symbol = urlsplit(url).path.rsplit("/", 1)[-1]
    return {"TCS.NS": RESPONSES["chart_tcs"], "^NSEI": RESPONSES["chart_nifty"],
            "BTC-USD": RESPONSES["chart_btc"]}.get(symbol, not_found(url))


def wiki(url: str):
    if "/w/api.php" in url:
        return RESPONSES["wiki_search_mercury"] if "srsearch=Mercury" in url else {"query": {"search": []}}
    title = urlsplit(url).path.rsplit("/", 1)[-1]
    return {"Photosynthesis": RESPONSES["wiki_photosynthesis"], "Mercury": RESPONSES["wiki_mercury"],
            "Mercury_(planet)": RESPONSES["wiki_mercury_planet"]}.get(title, not_found(url))


def dictionary(url: str):
    return RESPONSES["dictionary_serendipity"] if url.endswith("/serendipity") else not_found(url)


@pytest.fixture
def ctx():
    return ToolContext(cancel=CancelToken(), timeout_s=20)


def run(tool, ctx, action, query):
    return tool.execute(LookupArgs(action=action, query=query), ctx)


def tool_for(route, **kwargs):
    net = FakeNet(route)
    return LookupTool(opener=net, now=lambda: NOW, **kwargs), net


# --- define -----------------------------------------------------------------------------------

def test_define_gives_the_first_sense_and_marks_it_untrusted(ctx):
    tool, net = tool_for(dictionary)
    result = run(tool, ctx, "define", "the meaning of Serendipity?")
    assert result.ok and result.untrusted
    assert result.message.startswith("Serendipity (noun): A combination of events")
    assert result.data["word"] == "serendipity" and result.data["source"] == "Wiktionary"
    assert net.urls == ["https://api.dictionaryapi.dev/api/v2/entries/en/serendipity"]
    assert net.requests[0][1]["user-agent"] == USER_AGENT


def test_define_unknown_word(ctx):
    tool, _ = tool_for(dictionary)
    result = run(tool, ctx, "define", "qwzxv")
    assert not result.ok and result.error_type is ErrorType.NOT_FOUND and "qwzxv" in result.message


@pytest.mark.parametrize("query", ["2+2", "rm -rf /", "a" * 70, "<script>"])
def test_define_refuses_things_that_are_not_words(ctx, query):
    tool, net = tool_for(dictionary)
    result = run(tool, ctx, "define", query)
    assert not result.ok and result.error_type is ErrorType.INVALID_COMMAND and net.urls == []


# --- wiki -------------------------------------------------------------------------------------

def test_wiki_summary(ctx):
    tool, net = tool_for(wiki)
    result = run(tool, ctx, "wiki", "Photosynthesis")
    assert result.ok and result.untrusted and result.message.startswith("Photosynthesis: ")
    assert result.data["url"].startswith("https://en.wikipedia.org/wiki/")
    assert len(result.data["summary"]) <= 900 and "\n" not in result.data["summary"]
    assert len(net.urls) == 1


def test_wiki_ambiguous_name_picks_the_main_article_and_lists_the_others(ctx):
    tool, net = tool_for(wiki)
    result = run(tool, ctx, "wiki", "Mercury")
    assert result.ok and result.data["title"] == "Mercury (planet)"
    assert "first planet from the Sun" in result.message
    assert result.data["other_meanings"] == ["Mercury (programming language)", "Mercury (element)", "Mercury Records"]
    assert "Wikipedia also has: Mercury (programming language)" in result.message


def test_wiki_nothing_found(ctx):
    tool, _ = tool_for(wiki)
    result = run(tool, ctx, "wiki", "Zzyzx quarkle")
    assert not result.ok and result.error_type is ErrorType.NOT_FOUND and "no article" in result.message


# --- price ------------------------------------------------------------------------------------

def test_a_bare_ticker_like_word_is_searched_first(ctx):
    tool, net = tool_for(market)
    result = run(tool, ctx, "price", "TCS")
    assert result.ok and result.untrusted
    assert result.data["symbol"] == "TCS.NS" and result.data["currency"] == "INR"
    assert result.message.startswith("Tata Consultancy Services Limited (TCS.NS, NSE): 2,522.30 rupees, down")
    assert "percent today" in result.message
    assert "finance/search" in net.urls[0]  # not straight to the US "TCS" symbol
    assert {"symbol": "TCS.TO", "exchange": "Toronto"}.items() <= result.data["other_listings"][0].items()


def test_an_exchange_hint_picks_that_listing(ctx):
    tool, net = tool_for(market)
    seen = []
    tool._chart = lambda symbol: seen.append(symbol) or None  # report what it tries first
    run(tool, ctx, "price", "TCS on the Toronto stock exchange")
    assert seen[0] == "TCS.TO"


def test_an_index_is_in_points_not_money(ctx):
    tool, net = tool_for(market)
    result = run(tool, ctx, "price", "^NSEI")
    assert result.ok and "NIFTY 50" in result.message and "points" in result.message
    assert "rupees" not in result.message and result.data["kind"] == "index"
    assert len(net.urls) == 1  # an explicit symbol needs no search


def test_crypto_hides_yahoos_internal_exchange_code(ctx):
    tool, _ = tool_for(market)
    result = run(tool, ctx, "price", "BTC-USD")
    assert result.ok and "CCC" not in result.message and result.message.startswith("Bitcoin USD (BTC-USD): ")
    assert "dollars" in result.message


def test_an_old_price_says_last_close(ctx):
    net = FakeNet(market)
    tool = LookupTool(opener=net, now=lambda: NOW + 3 * 86400)
    result = run(tool, ctx, "price", "^NSEI")
    assert result.ok and "at the last close" in result.message and "today" not in result.message


def test_unknown_name(ctx):
    tool, _ = tool_for(market)
    result = run(tool, ctx, "price", "zzzqqq nothing")
    assert not result.ok and result.error_type is ErrorType.NOT_FOUND


def test_prices_are_cached_for_a_minute(ctx):
    clock = [100.0]
    net = FakeNet(market)
    tool = LookupTool(opener=net, clock=lambda: clock[0], now=lambda: NOW)
    run(tool, ctx, "price", "^NSEI")
    run(tool, ctx, "price", "^nsei ")
    assert len(net.urls) == 1
    clock[0] += 61
    run(tool, ctx, "price", "^NSEI")
    assert len(net.urls) == 2


# --- failures ---------------------------------------------------------------------------------

@pytest.mark.parametrize("error, kind, words", [
    (urllib.error.URLError("no route"), ErrorType.NETWORK, "couldn't reach"),
    (socket.timeout(), ErrorType.TIMEOUT, "too long"),
    (urllib.error.URLError(socket.timeout()), ErrorType.TIMEOUT, "too long"),
    (urllib.error.HTTPError("https://x", 429, "busy", Message(), None), ErrorType.NETWORK, "busy"),
    (urllib.error.HTTPError("https://x", 500, "oops", Message(), None), ErrorType.NETWORK, "error (500)"),
])
def test_network_failures_are_spoken_plainly(ctx, error, kind, words):
    tool, _ = tool_for(lambda url: error)
    result = run(tool, ctx, "wiki", "Photosynthesis")
    assert not result.ok and result.error_type is kind and words in result.message
    assert "try again" not in result.message.lower()


def test_bad_json(ctx):
    tool, _ = tool_for(lambda url: Reply(b"<html>not json</html>"))
    result = run(tool, ctx, "price", "^NSEI")
    assert not result.ok and result.error_type is ErrorType.NETWORK


def test_failures_are_not_cached(ctx):
    calls = []

    def flaky(url):
        calls.append(url)
        return urllib.error.URLError("down") if len(calls) == 1 else RESPONSES["wiki_photosynthesis"]

    tool, _ = tool_for(flaky)
    assert not run(tool, ctx, "wiki", "Photosynthesis").ok
    assert run(tool, ctx, "wiki", "Photosynthesis").ok


# --- contract ---------------------------------------------------------------------------------

def test_contract():
    spec = LookupTool.spec()
    assert LookupTool.risk_level is RiskLevel.READ_ONLY and LookupTool.parallel_safe
    assert len(spec.description) < 200 and len(json.dumps(spec.input_schema)) + len(spec.description) < 600
    with pytest.raises(ValidationError):
        LookupArgs(action="weather", query="x")
    with pytest.raises(ValidationError):
        LookupArgs(action="define", query="x" * 121)
    assert LookupTool().describe(LookupArgs(action="price", query="Infosys")) == "check the price of Infosys"
