"""Google sign-in, the Google client, contacts, WhatsApp, social pages, and the rule that sending always asks."""

from __future__ import annotations

import hashlib
import base64
import io
import json
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.agent.cancellation import CancelToken
from app.agent.executor import ToolExecutor
from app.agent.state import Task
from app.config.settings import ProfileSettings, WhatsAppSettings
from app.integrations import oauth
from app.integrations.contacts import ContactBook, looks_like_phone, normalize_phone
from app.integrations.google import GoogleClient, GoogleError
from app.integrations.oauth import ClientConfig, OAuthError, OAuthSession, Token, TokenStore
from app.llm.base import ToolCall
from app.observability.audit import AuditLog
from app.security.permissions import PermissionPolicy
from app.security.risk import RiskLevel
from app.tools.base import ToolContext
from app.tools.registry import ToolRegistry
from tests.conftest import EchoTool, RecordingConfirmer

CONFIG = ClientConfig(client_id="cid.apps.googleusercontent.com", client_secret="shh")


class Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def reply(payload) -> Resp:
    return Resp(json.dumps(payload).encode())


def http_error(code, body=None) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://x", code, "err", {}, io.BytesIO(json.dumps(body or {}).encode()))


class Script:
    """An opener that answers from a list and records every request."""

    def __init__(self, *outcomes):
        self.outcomes, self.requests = list(outcomes), []

    def __call__(self, request, timeout=None):
        self.requests.append(request)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def form(self, index=0) -> dict:
        return {k: v[0] for k, v in urllib.parse.parse_qs(self.requests[index].data.decode()).items()}


# -- sign-in -----------------------------------------------------------------------------------

def test_pkce_challenge_is_the_sha256_of_the_verifier():
    verifier, challenge = oauth.pkce_pair()
    expected = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    assert challenge == expected and len(verifier) >= 43
    assert oauth.pkce_pair()[0] != verifier


def test_client_file_parsing(tmp_path):
    good = tmp_path / "c.json"
    good.write_text(json.dumps({"installed": {"client_id": "abc", "client_secret": "s"}}))
    cfg = ClientConfig.load(good)
    assert (cfg.client_id, cfg.client_secret) == ("abc", "s") and cfg.token_uri.startswith("https://oauth2.google")
    with pytest.raises(OAuthError) as e:
        ClientConfig.load(tmp_path / "missing.json")
    assert e.value.kind == "config"
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    with pytest.raises(OAuthError):
        ClientConfig.load(bad)


def test_token_store_round_trip_is_atomic_and_tolerates_garbage(tmp_path):
    store = TokenStore(tmp_path / "sub" / "tok.json")
    assert store.load() is None
    store.save(Token("a", "r", 123.0, ["s1", "s2"]))
    loaded = store.load()
    assert (loaded.access_token, loaded.refresh_token, loaded.scopes) == ("a", "r", ["s1", "s2"])
    assert [p.name for p in (tmp_path / "sub").iterdir()] == ["tok.json"]       # no temp files left behind
    (tmp_path / "sub" / "tok.json").write_text("not json")
    assert store.load() is None
    store.delete()
    store.delete()  # idempotent


def make_session(tmp_path, opener, token: Token | None, now=1000.0):
    store = TokenStore(tmp_path / "tok.json")
    if token:
        store.save(token)
    return OAuthSession(CONFIG, store, opener, clock=lambda: now), store


def test_a_valid_token_is_used_without_any_request(tmp_path):
    opener = Script()
    session, _ = make_session(tmp_path, opener, Token("live", "refresh", 5000.0, ["s"]))
    assert session.access_token() == "live" and not opener.requests


def test_an_expiring_token_is_refreshed_and_keeps_the_refresh_token(tmp_path):
    opener = Script(reply({"access_token": "fresh", "expires_in": 3600, "scope": "s1 s2"}))
    session, store = make_session(tmp_path, opener, Token("old", "refresh", 1000.0 + 30, ["s1"]))   # inside the skew
    assert session.access_token() == "fresh"
    assert opener.form()["grant_type"] == "refresh_token" and opener.form()["refresh_token"] == "refresh"
    saved = store.load()
    assert saved.access_token == "fresh" and saved.refresh_token == "refresh" and saved.scopes == ["s1", "s2"]


def test_a_revoked_sign_in_is_reported_as_an_auth_error(tmp_path):
    session, _ = make_session(tmp_path, Script(http_error(400, {"error": "invalid_grant"})),
                              Token("old", "refresh", 0.0))
    with pytest.raises(OAuthError) as e:
        session.access_token()
    assert e.value.kind == "auth"


def test_no_sign_in_means_not_connected(tmp_path):
    session, _ = make_session(tmp_path, Script(), None)
    assert not session.connected()
    with pytest.raises(OAuthError) as e:
        session.access_token()
    assert e.value.kind == "not_connected"


def test_simultaneous_requests_refresh_only_once(tmp_path):
    opener = Script(reply({"access_token": "fresh", "expires_in": 3600}))
    session, _ = make_session(tmp_path, opener, Token("old", "refresh", 0.0))
    out = []
    threads = [threading.Thread(target=lambda: out.append(session.access_token())) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert out == ["fresh"] * 6 and len(opener.requests) == 1


def run_sign_in(tmp_path, answer, *, token_reply=None, timeout_s=5.0, scopes=("s1", "s2")):
    """Drives the real loopback server. `answer(auth_url, params)` plays the browser and returns the
    query string the browser would be redirected back with (or None to do nothing)."""
    token_opener = Script(token_reply if token_reply is not None else
                          reply({"access_token": "A", "refresh_token": "R", "expires_in": 3600, "scope": "s1 s2"}))
    seen = {}

    def browser(url):
        parts = urllib.parse.urlsplit(url)
        params = {k: v[0] for k, v in urllib.parse.parse_qs(parts.query).items()}
        seen.update(params, auth_url=url)
        back = answer(url, params)
        if back is not None:
            urllib.request.urlopen(params["redirect_uri"] + "?" + back, timeout=5).read()

    store = TokenStore(tmp_path / "tok.json")
    printed = []
    return (lambda: oauth.sign_in(CONFIG, list(scopes), store, opener=token_opener, browser=browser,
                                  timeout_s=timeout_s, announce=printed.append)), token_opener, store, seen


def test_the_browser_sign_in_end_to_end(tmp_path):
    run, token_opener, store, seen = run_sign_in(
        tmp_path, lambda url, p: urllib.parse.urlencode({"code": "the-code", "state": p["state"]}))
    token = run()
    assert (token.access_token, token.refresh_token, token.scopes) == ("A", "R", ["s1", "s2"])
    assert store.load().refresh_token == "R"
    # what was asked of Google
    assert seen["redirect_uri"].startswith("http://127.0.0.1:") and seen["response_type"] == "code"
    assert seen["scope"] == "s1 s2" and seen["access_type"] == "offline" and seen["code_challenge_method"] == "S256"
    form = token_opener.form()
    assert form["code"] == "the-code" and form["grant_type"] == "authorization_code"
    assert form["redirect_uri"] == seen["redirect_uri"]
    challenge = base64.urlsafe_b64encode(hashlib.sha256(form["code_verifier"].encode()).digest()).rstrip(b"=").decode()
    assert challenge == seen["code_challenge"]            # the verifier proves this app started the sign-in


def test_a_response_with_the_wrong_state_is_rejected_without_exchanging_the_code(tmp_path):
    run, token_opener, store, _ = run_sign_in(tmp_path, lambda url, p: "code=stolen&state=not-the-state")
    with pytest.raises(OAuthError) as e:
        run()
    assert e.value.kind == "auth" and not token_opener.requests and store.load() is None


def test_denying_access_is_reported(tmp_path):
    run, token_opener, store, _ = run_sign_in(tmp_path, lambda url, p: "error=access_denied&state=" + p["state"])
    with pytest.raises(OAuthError) as e:
        run()
    assert e.value.kind == "denied" and store.load() is None


def test_no_refresh_token_is_an_error_with_a_fix(tmp_path):
    run, _, store, _ = run_sign_in(tmp_path, lambda url, p: f"code=c&state={p['state']}",
                                   token_reply=reply({"access_token": "A", "expires_in": 3600}))
    with pytest.raises(OAuthError) as e:
        run()
    assert "permissions" in str(e.value) and store.load() is None


def test_an_abandoned_sign_in_times_out_and_frees_the_port(tmp_path):
    run, _, store, seen = run_sign_in(tmp_path, lambda url, p: None, timeout_s=0.3)
    with pytest.raises(OAuthError) as e:
        run()
    assert e.value.kind == "timeout" and store.load() is None
    port = int(urllib.parse.urlsplit(seen["redirect_uri"]).port)
    with pytest.raises(OSError):                           # the loopback server is gone
        urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=1)


# -- Google client ---------------------------------------------------------------------------------------

def client_with(tmp_path, *api_outcomes, token=None, refresh_outcomes=()):
    """GoogleClient whose API calls and token refreshes both go through scripted openers."""
    token = token or Token("tok", "refresh", 9e9, ["https://www.googleapis.com/auth/gmail.readonly"])
    store = TokenStore(tmp_path / "t.json")
    store.save(token)
    refresher = Script(*refresh_outcomes)
    session = OAuthSession(CONFIG, store, refresher, clock=lambda: 1000.0)
    api = Script(*api_outcomes)
    return GoogleClient(session=session, opener=api), api, refresher


def test_requests_carry_the_token_and_encode_parameters(tmp_path):
    client, api, _ = client_with(tmp_path, reply({"ok": True}))
    out = client.request("GET", "https://x.test/v1/items", params={"q": "from:a b", "ids": ["1", "2"], "skip": None})
    request = api.requests[0]
    assert out == {"ok": True} and request.get_header("Authorization") == "Bearer tok"
    assert "q=from%3Aa+b" in request.full_url and "ids=1&ids=2" in request.full_url and "skip" not in request.full_url


def test_a_json_body_is_sent_as_json(tmp_path):
    client, api, _ = client_with(tmp_path, reply({}))
    client.request("POST", "https://x.test/send", body={"raw": "abc"})
    request = api.requests[0]
    assert request.get_method() == "POST" and json.loads(request.data) == {"raw": "abc"}
    assert request.get_header("Content-type").startswith("application/json")


def test_an_empty_answer_is_an_empty_dict(tmp_path):
    client, _, _ = client_with(tmp_path, Resp(b""))
    assert client.request("DELETE", "https://x.test/y") == {}


def test_not_connected_makes_no_request(tmp_path):
    api = Script()
    client = GoogleClient(session=OAuthSession(CONFIG, TokenStore(tmp_path / "none.json")), opener=api)
    with pytest.raises(GoogleError) as e:
        client.request("GET", "https://x.test/")
    assert e.value.kind == "not_connected" and not api.requests and not client.connected()


def test_one_unauthorised_answer_triggers_one_refresh_and_a_retry(tmp_path):
    client, api, refresher = client_with(
        tmp_path, http_error(401), reply({"ok": 1}),
        refresh_outcomes=[reply({"access_token": "new", "expires_in": 3600})])
    assert client.request("GET", "https://x.test/") == {"ok": 1}
    assert api.requests[1].get_header("Authorization") == "Bearer new" and len(refresher.requests) == 1


def test_a_second_unauthorised_answer_gives_up(tmp_path):
    client, _, _ = client_with(tmp_path, http_error(401), http_error(401),
                               refresh_outcomes=[reply({"access_token": "new", "expires_in": 3600})])
    with pytest.raises(GoogleError) as e:
        client.request("GET", "https://x.test/")
    assert e.value.kind == "auth"


@pytest.mark.parametrize("failure, kind", [
    (http_error(403, {"error": {"errors": [{"reason": "rateLimitExceeded"}]}}), "rate_limit"),
    (http_error(403, {"error": {"errors": [{"reason": "dailyLimitExceeded"}]}}), "quota"),
    (http_error(403, {"error": {"errors": [{"reason": "quotaExceeded"}]}}), "quota"),
    (http_error(403, {"error": {"errors": [{"reason": "insufficientPermissions"}]}}), "scope"),
    (http_error(403, {"error": {"errors": [{"reason": "accessNotConfigured"}], "message": "API not enabled"}}), "scope"),
    (http_error(429), "rate_limit"),
    (http_error(404), "not_found"),
    (http_error(400, {"error": {"message": "bad"}}), "bad_request"),
    (http_error(503), "server"),
    (TimeoutError(), "timeout"),
    (urllib.error.URLError("dns"), "network"),
])
def test_google_errors_are_sorted_into_kinds(tmp_path, failure, kind):
    client, _, _ = client_with(tmp_path, failure)
    with pytest.raises(GoogleError) as e:
        client.request("GET", "https://x.test/")
    assert e.value.kind == kind


def test_not_enabled_api_says_how_to_fix_it(tmp_path):
    client, _, _ = client_with(tmp_path, http_error(403, {"error": {"errors": [{"reason": "accessNotConfigured"}]}}))
    with pytest.raises(GoogleError) as e:
        client.request("GET", "https://x.test/")
    assert "API Library" in str(e.value)


def test_granted_scopes_are_what_google_returned(tmp_path):
    client, _, _ = client_with(tmp_path, token=Token("t", "r", 9e9, ["a", "b"]))
    assert client.has_scope("a") and not client.has_scope("c") and client.connected()


# -- contacts --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("raw, cc, expected", [
    ("+91 98765-43210", "91", "919876543210"),
    ("098765 43210", "91", "919876543210"),         # national trunk zero
    ("9876543210", "91", "919876543210"),
    ("919876543210", "91", "919876543210"),         # already has it
    ("00919876543210", "91", "919876543210"),
    ("+1 (415) 555-0132", "91", "14155550132"),     # another country: left alone
    ("9876543210", "", "9876543210"),
    ("12345", "91", None),
    ("call me", "91", None),
    ("a@b.com", "91", None),
    ("", "91", None),
])
def test_phone_normalisation(raw, cc, expected):
    assert normalize_phone(raw, cc) == expected


@pytest.mark.parametrize("text, yes", [("98765 43210", True), ("+91 98765 43210", True), ("(415) 555-0132", True),
                                       ("Chandu", False), ("room 12", False), ("12345", False)])
def test_looks_like_phone(text, yes):
    assert looks_like_phone(text) is yes


@pytest.fixture
def book(tmp_path):
    path = tmp_path / "contacts.yaml"
    path.write_text(
        "Chandu Verma:\n  phones: ['+91 98765 43210']\n  emails: [chandu@example.com]\n  aliases: [chindu]\n"
        "Chandrakant Rao:\n  phones: ['+91 91234 56789']\n"
        "Priya Sharma:\n  emails: [priya@example.com, priya.s@work.example]\n", encoding="utf-8")
    return ContactBook(path, google=SimpleNamespace(connected=lambda: False, has_scope=lambda s: False))


@pytest.mark.parametrize("query, expected", [
    ("Priya", ["Priya Sharma"]),                    # first name
    ("priya sharma", ["Priya Sharma"]),
    ("Sharma", ["Priya Sharma"]),                   # last name
    ("chindu", ["Chandu Verma"]),                   # a stored alias for a mishearing
    ("Chandu", ["Chandu Verma"]),
    ("Prya", ["Priya Sharma"]),                     # near-miss spelling
    ("Nobody Here", []),
    ("", []),
])
def test_contact_lookup_by_spoken_name(book, query, expected):
    assert [c.name for c in book.find(query)] == expected


def test_a_short_prefix_can_be_ambiguous_and_both_are_returned(book):
    assert {c.name for c in book.find("chand")} == {"Chandu Verma", "Chandrakant Rao"}


def test_remembering_a_number_persists_and_merges(tmp_path):
    book = ContactBook(tmp_path / "c.yaml", google=SimpleNamespace(connected=lambda: False, has_scope=lambda s: False))
    book.add("Anita Rao", phone="+919000000001")
    book.add("anita rao", email="anita@example.com")        # same person, different spelling of the key
    book.add("Anita Rao", phone="+919000000001")            # no duplicate
    fresh = ContactBook(tmp_path / "c.yaml", google=SimpleNamespace(connected=lambda: False, has_scope=lambda s: False))
    (anita,) = fresh.find("Anita")
    assert anita.phones == ["+919000000001"] and anita.emails == ["anita@example.com"]
    assert [p.name for p in tmp_path.iterdir()] == ["c.yaml"]


class FakeGoogle:
    def __init__(self, pages, scope=True, connected=True):
        self.pages, self.calls, self._scope, self._connected = list(pages), [], scope, connected

    def connected(self):
        return self._connected

    def has_scope(self, scope):
        return self._scope

    def request(self, method, url, **kw):
        self.calls.append((url, kw.get("params")))
        page = self.pages.pop(0)
        if isinstance(page, Exception):
            raise page
        return page


def person(name, emails=(), phones=()):
    return {"names": [{"displayName": name}], "emailAddresses": [{"value": e} for e in emails],
            "phoneNumbers": [{"value": p} for p in phones]}


def test_google_contacts_are_merged_with_local_ones(tmp_path, book):
    google = FakeGoogle([{"connections": [person("Chandu Verma", ["chandu.work@example.com"]),
                                          person("Arjun Mehta", ["arjun@example.com"], ["98765 00000"])]}])
    merged = ContactBook(book._file, google)
    (chandu,) = merged.find("Chandu")
    assert chandu.emails == ["chandu@example.com", "chandu.work@example.com"] and chandu.phones == ["+91 98765 43210"]
    assert merged.find("Arjun")[0].emails == ["arjun@example.com"]


def test_google_contacts_are_fetched_once_per_hour(book):
    clock = SimpleNamespace(now=0.0)
    google = FakeGoogle([{"connections": [person("Arjun Mehta", ["a@example.com"])]}, {"connections": []}])
    cached = ContactBook(book._file, google, clock=lambda: clock.now)
    cached.find("Arjun"), cached.find("Priya"), cached.find("Chandu")
    assert len(google.calls) == 1
    clock.now += 3601
    cached.find("Arjun")
    assert len(google.calls) == 2


def test_a_failing_google_never_breaks_a_lookup(book):
    from app.integrations.google import GoogleError

    broken = ContactBook(book._file, FakeGoogle([GoogleError("down", "network")]))
    assert [c.name for c in broken.find("Priya")] == ["Priya Sharma"]
    no_scope = ContactBook(book._file, FakeGoogle([], scope=False))
    assert [c.name for c in no_scope.find("Priya")] == ["Priya Sharma"] and not no_scope._google.calls


# -- contacts tool ------------------------------------------------------------------------------------------------

def ctx() -> ToolContext:
    return ToolContext(cancel=CancelToken(), timeout_s=10)


def test_contacts_tool_find_and_save(tmp_path):
    from app.tools.contacts import ContactsTool

    tool = ContactsTool(ContactBook(tmp_path / "c.yaml", google=SimpleNamespace(connected=lambda: False,
                                                                                 has_scope=lambda s: False)))
    missing = tool.execute(tool.Args(action="find", name="Chandu"), ctx())
    assert not missing.ok
    saved = tool.execute(tool.Args(action="save", name="Chandu", phone="98765 43210"), ctx())
    assert saved.ok and "number" in saved.message
    found = tool.execute(tool.Args(action="find", name="chandu"), ctx())
    assert found.ok and found.untrusted and found.data["contacts"][0]["phones"] == ["+919876543210"]
    assert "98765" not in found.message                      # numbers stay in the data, not in what is spoken
    assert not tool.execute(tool.Args(action="save", name="X", phone="abc"), ctx()).ok
    assert not tool.execute(tool.Args(action="save", name="X", email="nope"), ctx()).ok
    assert not tool.execute(tool.Args(action="save", name="X"), ctx()).ok
    assert tool.assess_risk(tool.Args(action="save", name="X", phone="1")) is RiskLevel.LOW


# -- the rule that sending always asks -------------------------------------------------------------------------------------

def executor_for(tool, *, overrides=None, auto=1, answer=False):
    registry = ToolRegistry()
    registry.register(tool)
    confirmer = RecordingConfirmer(answer)
    policy = PermissionPolicy(auto, overrides or {})
    return ToolExecutor(registry, policy, confirmer, CancelToken(), AuditLog(None), default_timeout_s=5), confirmer


def test_email_send_and_reply_always_ask_whatever_the_settings(tmp_path):
    from app.tools.email import EmailTool

    for action, extra in (("send", {"to": "a@example.com", "body": "hi"}), ("reply", {"message_id": "abc123", "body": "hi"})):
        client = SimpleNamespace(connected=lambda: False, has_scope=lambda s: False)
        executor, confirmer = executor_for(EmailTool(client), overrides={"email": "allow"}, auto=2, answer=False)
        result = executor.execute(ToolCall("c1", "email", {"action": action, **extra}), Task(goal="t"))
        assert len(confirmer.requests) == 1, action
        assert not result.ok and "declined" in result.message


def test_email_drafts_and_reading_do_not_ask(tmp_path):
    from app.tools.email import EmailTool

    tool = EmailTool(SimpleNamespace(connected=lambda: False, has_scope=lambda s: False))
    assert not tool.always_confirm(tool.Args(action="draft", body="x"))
    assert not tool.always_confirm(tool.Args(action="inbox"))


def test_the_hook_is_generic_and_fails_closed():
    class Messenger(EchoTool):
        name = "messenger"

        def always_confirm(self, args):
            return True

    class Broken(EchoTool):
        name = "broken_hook"

        def always_confirm(self, args):
            raise RuntimeError("bug")

    for tool in (Messenger(), Broken()):
        executor, confirmer = executor_for(tool, overrides={tool.name: "allow"}, auto=2, answer=False)
        result = executor.execute(ToolCall("c1", tool.name, {"text": "x"}), Task(goal="t"))
        assert len(confirmer.requests) == 1 and not result.ok and tool.calls == []


# -- Jarvis's own secrets are off-limits to the file and terminal tools -------------------------------------------------------

@pytest.mark.parametrize("action", ["read", "list", "info", "copy", "delete", "write", "open"])
def test_the_files_tool_treats_the_secrets_folder_as_restricted(action):
    from app.tools.files import FilesTool

    tool = FilesTool()
    kwargs = {"action": action, "path": r"C:\Users\Admin\Documents\Projects\Jarvis\data\jarvis_secrets\google_token.json"}
    if action in ("copy",):
        kwargs["destination"] = r"C:\Users\Admin\Desktop\t.json"
    if action == "write":
        kwargs["content"] = "x"
    assert RiskLevel(max(tool.risk_level, tool.assess_risk(tool.Args(**kwargs)))) is RiskLevel.RESTRICTED


@pytest.mark.parametrize("command", [
    r"type data\jarvis_secrets\google_token.json",
    r"Get-Content .\data\jarvis_secrets\contacts.yaml",
    r"cat ~/projects/jarvis/data/jarvis_secrets/google_client.json",
    r"copy data\jarvis_secrets\google_token.json C:\temp",
])
def test_the_terminal_cannot_read_the_secrets_folder(command):
    from app.tools.terminal import classify_command

    assert classify_command(command) is RiskLevel.RESTRICTED


# -- social pages --------------------------------------------------------------------------------------------------------------

from app.tools.social import SocialTool, page_url  # noqa: E402

PROFILES = ProfileSettings(linkedin="https://www.linkedin.com/in/someone", instagram="someone_ig", youtube="@somechannel")


@pytest.mark.parametrize("service, page, query, expected", [
    ("linkedin", "home", None, "https://www.linkedin.com/feed/"),
    ("linkedin", "profile", None, "https://www.linkedin.com/in/someone"),
    ("linkedin", "messages", None, "https://www.linkedin.com/messaging/"),
    ("linkedin", "search", "data engineer", "https://www.linkedin.com/search/results/all/?keywords=data%20engineer"),
    ("instagram", "home", None, "https://www.instagram.com/"),
    ("instagram", "profile", None, "https://www.instagram.com/someone_ig/"),
    ("instagram", "profile", "@chandu.r", "https://www.instagram.com/chandu.r/"),
    ("instagram", "messages", None, "https://www.instagram.com/direct/inbox/"),
    ("youtube", "profile", None, "https://www.youtube.com/@somechannel"),
    ("youtube", "search", "lofi mix", "https://www.youtube.com/results?search_query=lofi%20mix"),
    ("gmail", "home", None, "https://mail.google.com/mail/u/0/#inbox"),
    ("gmail", "search", "from:bank", "https://mail.google.com/mail/u/0/#search/from%3Abank"),
])
def test_page_addresses(service, page, query, expected):
    assert page_url(service, page, query, PROFILES) == (expected, "")


@pytest.mark.parametrize("service, page, query", [
    ("linkedin", "search", None), ("instagram", "search", "x"), ("youtube", "messages", None),
    ("instagram", "profile", "not a user!"), ("youtube", "search", None),
])
def test_pages_that_cannot_be_opened_explain_why(service, page, query):
    url, why = page_url(service, page, query, ProfileSettings())
    assert url is None and why


def test_instagram_profile_without_a_name_asks_for_one():
    url, why = page_url("instagram", "profile", None, ProfileSettings())
    assert url is None and "username" in why


def test_the_default_linkedin_profile_is_the_signed_in_users():
    assert page_url("linkedin", "profile", None, ProfileSettings())[0] == "https://www.linkedin.com/in/me/"


def social(**kw):
    opened, copied = [], []
    tool = SocialTool(kw.pop("profiles", PROFILES), opener=opened.append, copy_text=kw.pop("copy", copied.append))
    return tool, opened, copied


def test_a_linkedin_draft_opens_the_post_box_copies_the_text_and_never_posts():
    tool, opened, copied = social()
    text = "Excited to share: I built a voice assistant!\nMore soon & more."
    result = tool.execute(tool.Args(action="draft_post", service="linkedin", text=text), ctx())
    assert result.ok and result.data["posted"] is False and copied == [text]
    parsed = urllib.parse.urlsplit(opened[0])
    assert parsed.netloc == "www.linkedin.com" and urllib.parse.parse_qs(parsed.query)["text"] == [text]
    assert "press Post yourself" in result.message and "haven't posted" in result.message


def test_a_draft_still_opens_if_the_clipboard_is_busy():
    def busy(_):
        raise OSError("clipboard locked")

    tool, opened, _ = social(copy=busy)
    result = tool.execute(tool.Args(action="draft_post", text="hello"), ctx())
    assert result.ok and opened and result.data["copied"] is False and "clipboard" not in result.message


def test_an_empty_draft_is_refused():
    tool, opened, _ = social()
    assert not tool.execute(tool.Args(action="draft_post", text="  "), ctx()).ok and not opened


def test_open_goes_to_the_computed_address_and_reports_failures():
    tool, opened, _ = social()
    assert tool.execute(tool.Args(action="open", service="youtube", page="search", query="lofi"), ctx()).ok
    assert opened == ["https://www.youtube.com/results?search_query=lofi"]

    def fail(_):
        raise OSError("no browser")

    broken = SocialTool(PROFILES, opener=fail)
    assert not broken.execute(broken.Args(action="open", service="linkedin"), ctx()).ok


def test_social_never_opens_anything_but_the_four_sites():
    tool, opened, _ = social()
    for service in ("linkedin", "instagram", "youtube", "gmail"):
        for page in ("home", "profile", "messages", "notifications", "search"):
            tool.execute(tool.Args(action="open", service=service, page=page, query="x"), ctx())
    hosts = {urllib.parse.urlsplit(u).netloc for u in opened}
    assert hosts <= {"www.linkedin.com", "www.instagram.com", "www.youtube.com", "mail.google.com"}


# -- wiring ----------------------------------------------------------------------------------------------------------------------------

def test_the_account_tools_are_registered_and_routed():
    from app.agent.routing import ToolRouter
    from app.config.settings import Settings
    from app.tools.registry import build_default_registry

    registry = build_default_registry(Settings())
    assert {"email", "youtube", "whatsapp", "social", "contacts"} <= {t.name for t in registry}
    router = ToolRouter(registry)
    for text in ("check my email", "send hi to Chandu on WhatsApp", "open my LinkedIn profile",
                 "how many subscribers does my channel have", "remember Chandu's number"):
        assert "accounts" in router.initial_groups(text), text
    assert router.initial_groups("open chrome") == set()


def test_connect_prints_the_setup_steps_when_there_is_no_client_file(tmp_path, capsys):
    from app.config.settings import Settings
    from app.integrations.connect import run_connect

    settings = Settings()
    settings.integrations.google.client_file = str(tmp_path / "missing.json")
    assert run_connect(settings, "google") == 1
    out = capsys.readouterr().out
    assert "OAuth client" in out and "Publish app" in out and "Desktop app" in out and "missing.json" in out
