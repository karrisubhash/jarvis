"""Using Jarvis from the phone through a Telegram bot. Telegram is faked throughout; tokens are made up."""

from __future__ import annotations

import io
import json
import socket
import threading
import time
import urllib.error
from email.message import Message
from types import SimpleNamespace

import pytest

from app.agent.cancellation import CancelToken
from app.agent.state import Task
from app.config.settings import Settings
from app.errors import ErrorType
from app.integrations import telegram as tg
from app.integrations.telegram import TelegramClient, TelegramError, TelegramLink, TelegramStore
from app.llm.base import ToolCall
from app.observability.redaction import redact_text
from app.remote import ORIGIN, RoutingConfirmer, TelegramBridge, start_telegram
from app.security.confirmation import Answer, ConfirmationRequest
from app.security.risk import RiskLevel
from app.tools.base import ToolContext

TOKEN = "123456789:AA" + "x" * 33
OWNER, STRANGER = 1111, 2222
LINK = TelegramLink(TOKEN, OWNER, OWNER, "Nogzai", "jarvis_test_bot")


# --- the Bot API client ---------------------------------------------------------------------------

class Reply:
    def __init__(self, body):
        self._body = json.dumps(body).encode()

    def read(self, n=-1):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class Opener:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []

    def __call__(self, request, timeout=None):
        self.requests.append((request, timeout))
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return Reply(reply)


def http_error(code, body):
    return urllib.error.HTTPError("https://api.telegram.org/bot<token>/x", code, "err", Message(),
                                  io.BytesIO(json.dumps(body).encode()))


def test_send_message_shape_and_buttons():
    opener = Opener({"ok": True, "result": {"message_id": 7}})
    sent = TelegramClient(TOKEN, opener).send_message(OWNER, "Close Chrome?", buttons=[("Yes", "y:1"), ("No", "n:1")])
    request, timeout = opener.requests[0]
    assert sent == {"message_id": 7} and request.full_url == f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    body = json.loads(request.data)
    assert body["chat_id"] == OWNER and body["text"] == "Close Chrome?"
    assert body["reply_markup"] == {"inline_keyboard": [[{"text": "Yes", "callback_data": "y:1"},
                                                         {"text": "No", "callback_data": "n:1"}]]}


def test_long_text_is_cut_to_telegrams_limit():
    opener = Opener({"ok": True, "result": {}})
    TelegramClient(TOKEN, opener).send_message(OWNER, "x" * 9000)
    assert len(json.loads(opener.requests[0][0].data)["text"]) == tg.MAX_TEXT


@pytest.mark.parametrize("error, kind", [
    (http_error(401, {"ok": False, "description": "Unauthorized"}), "auth"),
    (http_error(404, {"ok": False, "description": "Not Found"}), "auth"),
    (http_error(409, {"ok": False, "description": "Conflict: terminated by other getUpdates request"}), "conflict"),
    (http_error(502, {}), "server"),
    (urllib.error.URLError("no route"), "network"),
    (socket.timeout(), "timeout"),
])
def test_errors_never_show_the_token(error, kind):
    with pytest.raises(TelegramError) as raised:
        TelegramClient(TOKEN, Opener(error)).get_me()
    assert raised.value.kind == kind and TOKEN not in str(raised.value) and "AAxxx" not in str(raised.value)


def test_rate_limit_carries_the_wait():
    body = {"ok": False, "description": "Too Many Requests", "parameters": {"retry_after": 7}}
    with pytest.raises(TelegramError) as raised:
        TelegramClient(TOKEN, Opener(http_error(429, body))).get_me()
    assert raised.value.kind == "rate_limit" and raised.value.retry_after == 7


def test_small_pictures_go_as_photos_and_the_rest_as_documents(tmp_path):
    picture, report = tmp_path / "screen.png", tmp_path / "report.pdf"
    picture.write_bytes(b"\x89PNG fake")
    report.write_bytes(b"%PDF fake")
    opener = Opener({"ok": True, "result": {}}, {"ok": True, "result": {}})
    client = TelegramClient(TOKEN, opener)
    client.send_file(OWNER, picture, caption="screen.png")
    client.send_file(OWNER, report)
    (photo, _), (document, _) = opener.requests
    assert photo.full_url.endswith("/sendPhoto") and b'name="photo"; filename="screen.png"' in photo.data
    assert document.full_url.endswith("/sendDocument") and b'name="document"; filename="report.pdf"' in document.data
    assert b"\x89PNG fake" in photo.data and photo.headers["Content-type"].startswith("multipart/form-data")


def test_too_big_is_refused_before_uploading(tmp_path, monkeypatch):
    monkeypatch.setattr(tg, "MAX_UPLOAD_BYTES", 10)
    big = tmp_path / "video.mp4"
    big.write_bytes(b"x" * 11)
    opener = Opener()
    with pytest.raises(TelegramError) as raised:
        TelegramClient(TOKEN, opener).send_file(OWNER, big)
    assert raised.value.kind == "too_big" and opener.requests == []


def test_the_token_is_redacted_from_logs():
    assert TOKEN not in redact_text(f"posting to https://api.telegram.org/bot{TOKEN}/getMe")


# --- the saved link ---------------------------------------------------------------------------------

def test_link_round_trip_is_encrypted(tmp_path):
    store = TelegramStore(tmp_path / "telegram.json")
    store.save(LINK)
    assert TOKEN not in (tmp_path / "telegram.json").read_text()
    assert store.load() == LINK
    assert store.delete() and store.load() is None and not store.delete()


def test_a_damaged_link_file_is_ignored(tmp_path):
    (tmp_path / "telegram.json").write_text("{not json")
    assert TelegramStore(tmp_path / "telegram.json").load() is None


# --- pairing ----------------------------------------------------------------------------------------

class FakeBot:
    """A client whose getUpdates is scripted by a function of what was printed (to read the code)."""

    def __init__(self, updates, me=None, me_error=None):
        self._token = TOKEN
        self.updates = updates
        self.me, self.me_error = me or {"username": "jarvis_test_bot"}, me_error
        self.sent = []
        self.offsets = []

    def get_me(self):
        if self.me_error:
            raise self.me_error
        return self.me

    def get_updates(self, offset, wait_s=25):
        self.offsets.append(offset)
        return self.updates(offset)

    def send_message(self, chat_id, text, buttons=None):
        self.sent.append((chat_id, text))
        return {"message_id": len(self.sent)}


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setattr(Settings, "data_dir", property(lambda self: tmp_path))
    return Settings()


def private(update_id, sender, text, chat_type="private", date=None):
    return {"update_id": update_id, "message": {"message_id": update_id, "from": {"id": sender, "first_name": "Nogzai"},
                                                "chat": {"id": sender, "type": chat_type}, "text": text,
                                                "date": int(date if date is not None else time.time())}}


def pair(settings, script, answers=(TOKEN,), me_error=None, wait_s=5.0):
    printed: list[str] = []
    code = lambda: next(line.split()[-1] for line in printed if "send this code" in line)  # noqa: E731
    bot = FakeBot(lambda offset: script(offset, code), me_error=me_error)
    answers = list(answers)
    status = tg.run_connect_telegram(settings, ask=lambda prompt: answers.pop(0), client_factory=lambda t: bot,
                                     wait_s=wait_s, out=printed.append, sleep=lambda s: None)
    return status, bot, printed


def test_pairing_saves_only_the_account_that_sent_the_code(settings):
    def script(offset, code):
        if offset == -1:
            return [private(50, STRANGER, "old message")]          # sent before pairing: skipped
        if offset == 51:
            return [private(51, STRANGER, "123"), private(52, OWNER, f"here: {code()}")]
        return []

    status, bot, printed = pair(settings, script)
    assert status == 0
    link = tg.store_for(settings).load()
    assert (link.owner_id, link.chat_id, link.bot_username) == (OWNER, OWNER, "jarvis_test_bot")
    assert (STRANGER, "That isn't the code shown on the PC. Send the 6-digit code.") in bot.sent
    assert bot.sent[-1][0] == OWNER and "Only you can use this chat" in bot.sent[-1][1]
    assert bot.offsets[-1] == 53          # the code message is marked as read, so Jarvis never gets it as a request


def test_pairing_ignores_group_chats(settings):
    def script(offset, code):
        return [] if offset == -1 else [private(1, OWNER, code(), chat_type="group")]

    status, _, printed = pair(settings, script, wait_s=0.05)
    assert status == 1 and tg.store_for(settings).load() is None and "No code arrived" in printed[-1]


def test_pairing_rejects_a_bad_token(settings):
    status, _, printed = pair(settings, lambda o, c: [], answers=("not a token", "", "nope"))
    assert status == 1 and "Nothing was saved." in printed


def test_pairing_with_a_token_telegram_refuses(settings):
    status, _, printed = pair(settings, lambda o, c: [], answers=(TOKEN, TOKEN, TOKEN),
                              me_error=TelegramError("no", "auth"))
    assert status == 1 and any("didn't accept that token" in line for line in printed)


def test_disconnect(settings):
    tg.store_for(settings).save(LINK)
    lines = []
    assert tg.run_disconnect_telegram(settings, out=lines.append) == 0 and tg.store_for(settings).load() is None
    assert "Removed" in lines[0]


# --- the bridge: who is listened to, and what happens --------------------------------------------

class FakeClient(FakeBot):
    def __init__(self):
        super().__init__(lambda offset: [])
        self.edits, self.buttons_answered, self.files = [], [], []
        self.fail_send = False

    def send_message(self, chat_id, text, buttons=None):
        if self.fail_send:
            raise TelegramError("down", "network")
        self.sent.append((chat_id, text, buttons))
        return {"message_id": len(self.sent)}

    def edit_message(self, chat_id, message_id, text):
        self.edits.append((message_id, text))

    def answer_button(self, callback_id, text=""):
        self.buttons_answered.append((callback_id, text))

    def typing(self, chat_id):
        pass


class FakeAgent:
    def __init__(self, reply="Asked Windows to open Documents\\Projects."):
        self.reply = reply
        self.requests = []
        self.cancel = SimpleNamespace(reasons=[], cancel=lambda reason="": self.cancel.reasons.append(reason))

    def handle(self, text, origin=""):
        self.requests.append((text, origin))
        return SimpleNamespace(text=self.reply)


class Now:
    """Runs submitted work at once, so tests don't wait on threads."""

    def submit(self, fn, *args):
        fn(*args)


@pytest.fixture
def bridge():
    client, agent = FakeClient(), FakeAgent()
    bridge = TelegramBridge(LINK, agent, client=client, max_age_s=120, confirm_timeout_s=2)
    bridge._workers = Now()
    return bridge


def texts(bridge):
    return [text for _, text, *_ in bridge.client.sent]


def test_the_owner_is_answered_and_the_request_is_marked_as_from_the_phone(bridge):
    bridge.process([private(10, OWNER, "open my Projects folder")])
    assert bridge.agent.requests == [("open my Projects folder", ORIGIN)]
    assert texts(bridge) == ["Asked Windows to open Documents\\Projects."]
    assert bridge._offset == 11


@pytest.mark.parametrize("update", [
    private(10, STRANGER, "shut down the PC"),
    private(10, OWNER, "shut down the PC", chat_type="group"),
])
def test_anyone_else_is_ignored_silently(bridge, update):
    bridge.process([update])
    assert bridge.agent.requests == [] and bridge.client.sent == []


def test_messages_from_while_the_pc_was_off_are_not_acted_on(bridge):
    old = time.time() - 3600
    bridge.process([private(10, OWNER, "shut down the PC", date=old), private(11, OWNER, "lock it", date=old)])
    assert bridge.agent.requests == []
    assert texts(bridge) == ["I was offline when you sent 2 messages, so I didn't act on them. "
                             "Send again whatever you still need."]


def test_help_stop_and_non_text(bridge):
    bridge.process([private(1, OWNER, "/start")])
    bridge.process([private(2, OWNER, "/stop")])
    photo = private(3, OWNER, "")
    photo["message"].pop("text")
    bridge.process([photo])
    sent = texts(bridge)
    assert "Send me a request" in sent[0] and sent[1] == "Stopped everything." and "only read text" in sent[2]
    assert bridge.agent.cancel.reasons == ["stopped from Telegram"] and bridge.agent.requests == []


def test_go_to_sleep_from_the_phone_stops_the_listening_not_the_computer(bridge):
    """Sent on to the model, "Go to sleep" became "put the computer to sleep?" (seen in real use)."""
    asked = []
    bridge.on_sleep = lambda: asked.append(1) or "Going to sleep: I've stopped listening at the PC."
    bridge.process([private(1, OWNER, "Go to sleep"), private(2, OWNER, "Jarvis, stop listening")])
    assert asked == [1, 1] and bridge.agent.requests == []
    assert texts(bridge) == ["Going to sleep: I've stopped listening at the PC."] * 2
    bridge.process([private(3, OWNER, "Put the computer to sleep")])
    assert bridge.agent.requests == [("Put the computer to sleep", ORIGIN)]


def test_go_to_sleep_without_a_voice_loop_says_so(bridge):
    bridge.process([private(1, OWNER, "go to sleep")])
    assert bridge.agent.requests == [] and "nothing to put to sleep" in texts(bridge)[0]


def test_the_pairing_code_sent_again_is_not_a_request(bridge):
    """In real use the code reached the running Jarvis after pairing, which took it for a file to send."""
    bridge.process([private(1, OWNER, "481516")])
    assert bridge.agent.requests == [] and "pairing code" in texts(bridge)[0]
    bridge.process([private(2, OWNER, "remind me in 481516 seconds")])     # numbers in a request are fine
    assert len(bridge.agent.requests) == 1


def test_a_failing_request_still_gets_an_answer(bridge):
    def boom(text, origin=""):
        raise RuntimeError("x")

    bridge.agent.handle = boom
    bridge.process([private(1, OWNER, "do something")])
    assert "Something went wrong" in texts(bridge)[0]


# --- Yes/No questions on the phone --------------------------------------------------------------------

REQUEST = ConfirmationRequest(tool="close_application", summary="close Chrome", risk=RiskLevel.SENSITIVE,
                              reason="", ask="Close Chrome?", origin=ORIGIN)


def ask_in_background(bridge):
    out = {}
    thread = threading.Thread(target=lambda: out.setdefault("answer", bridge.confirm(REQUEST)))
    thread.start()
    for _ in range(200):
        if bridge.client.sent:
            break
        time.sleep(0.01)
    qid = bridge.client.sent[-1][2][0][1].split(":")[1]
    return thread, out, qid


def button(update_id, sender, data):
    return {"update_id": update_id, "callback_query": {"id": f"cb{update_id}", "from": {"id": sender}, "data": data}}


def test_a_question_comes_with_buttons_and_yes_approves(bridge):
    thread, out, qid = ask_in_background(bridge)
    chat, text, buttons = bridge.client.sent[-1]
    assert text == "❓ Close Chrome?" and [label for label, _ in buttons] == ["Yes", "No"]
    bridge.process([button(5, OWNER, f"y:{qid}")])
    thread.join(2)
    assert out["answer"].verdict == "yes"
    assert bridge.client.edits[-1][1].endswith("→ Yes") and bridge.client.buttons_answered == [("cb5", "")]


def test_a_strangers_button_press_does_nothing_and_silence_is_a_no(bridge):
    bridge.confirm_timeout_s = 0.3
    thread, out, qid = ask_in_background(bridge)
    bridge.process([button(5, STRANGER, f"y:{qid}")])
    thread.join(2)
    assert out["answer"].verdict == "no" and "no answer in time" in bridge.client.edits[-1][1]


def test_typing_an_answer_works_too_and_a_new_request_is_a_correction(bridge):
    thread, out, _ = ask_in_background(bridge)
    bridge.process([private(6, OWNER, "no, close Edge")])
    thread.join(2)
    assert out["answer"].verdict == "no" and out["answer"].extra == "no, close Edge"
    assert bridge.agent.requests == []  # it answered the question; the model reads the correction


def test_an_old_button_says_it_expired(bridge):
    bridge.process([button(7, OWNER, "y:doesnotexist")])
    assert bridge.client.buttons_answered == [("cb7", "That question has expired.")]


def test_if_the_question_cant_be_sent_it_is_a_no(bridge):
    bridge.client.fail_send = True
    assert bridge.confirm(REQUEST).verdict == "no"


def test_stop_answers_open_questions_no(bridge):
    thread, out, _ = ask_in_background(bridge)
    bridge.process([private(8, OWNER, "/stop")])
    thread.join(2)
    assert out["answer"].verdict == "no"


def test_questions_go_where_the_request_came_from():
    local, remote = SimpleNamespace(asked=[]), SimpleNamespace(asked=[])
    local.confirm = lambda r: local.asked.append(r) or Answer("yes")
    remote.confirm = lambda r: remote.asked.append(r) or Answer("no")
    routing = RoutingConfirmer(local)
    from dataclasses import replace

    at_pc = replace(REQUEST, origin="")
    assert routing.confirm(REQUEST).verdict == "yes" and local.asked == [REQUEST]  # no phone paired yet
    routing.remote = remote
    routing.confirm(REQUEST)
    routing.confirm(at_pc)
    assert remote.asked == [REQUEST] and local.asked == [REQUEST, at_pc]


def test_the_executor_passes_the_origin_on(registry):
    from tests.conftest import make_executor

    executor, confirmer = make_executor(registry, CancelToken(), confirm=False)
    task = Task(goal="delete it", origin=ORIGIN)
    executor.execute(ToolCall("c1", "delete_things", {"text": "x"}), task)
    assert confirmer.requests and confirmer.requests[0].origin == ORIGIN


# --- reminders reach the phone --------------------------------------------------------------------------

def test_due_reminders_are_sent_to_the_phone(tmp_path, bridge):
    from app.organizer import Organizer

    now = [1_000_000.0]
    organizer = Organizer(tmp_path / "organizer.json", clock=lambda: now[0])
    organizer.listeners.append(lambda item, late: 1 / 0)  # a broken listener doesn't stop the others
    organizer.listeners.append(bridge.on_due)
    organizer.add(kind="reminder", due=1_000_010.0, text="call home")
    now[0] = 1_000_011.0
    due = organizer.pop_due()
    assert len(due) == 1 and texts(bridge) == ["⏰ " + due[0][0].spoken(False)]


# --- starting with Jarvis ---------------------------------------------------------------------------------

def test_start_only_when_paired_and_enabled(settings, monkeypatch, tmp_path):
    from app.organizer import Organizer

    monkeypatch.setattr(TelegramBridge, "start", lambda self: None)
    routing = RoutingConfirmer(local=None)
    organizer = Organizer(tmp_path / "o.json")
    assert start_telegram(settings, FakeAgent(), routing, organizer, out=lambda s: None) is None   # not paired
    tg.store_for(settings).save(LINK)
    settings.integrations.telegram.enabled = False
    assert start_telegram(settings, FakeAgent(), routing, organizer, out=lambda s: None) is None   # switched off
    settings.integrations.telegram.enabled = True
    bridge = start_telegram(settings, FakeAgent(), routing, organizer, out=lambda s: None)
    assert bridge is not None and routing.remote is bridge and bridge.on_due in organizer.listeners


def test_polling_stops_when_the_token_is_revoked(bridge):
    def revoked(offset, wait_s=25):
        raise TelegramError("no", "auth")

    bridge.client.get_updates = revoked
    bridge._loop()  # returns instead of retrying forever


# --- the phone tool ------------------------------------------------------------------------------------

@pytest.fixture
def phone(settings, tmp_path):
    from app.tools.files import FilesTool
    from app.tools.phone import PhoneTool

    home = tmp_path / "home"
    for name in ("Desktop", "Documents", "Downloads"):
        (home / name).mkdir(parents=True)
    files = FilesTool(home=home, folders={"desktop": home / "Desktop", "documents": home / "Documents",
                                          "downloads": home / "Downloads"})
    client = FakeClient()
    client.send_file = lambda chat, path, caption="": client.files.append((chat, path.name))
    linked = {"link": LINK}
    tool = PhoneTool(lambda: linked["link"], files=files, client_factory=lambda token: client)
    return SimpleNamespace(tool=tool, client=client, home=home, linked=linked)


def send(phone, **kwargs):
    from app.tools.phone import PhoneArgs

    return phone.tool.execute(PhoneArgs(**kwargs), ToolContext(cancel=CancelToken(), timeout_s=10))


def test_send_a_file_found_by_name(phone):
    (phone.home / "Desktop" / "Nogzai Resume.pdf").write_bytes(b"%PDF")
    result = send(phone, action="send_file", path="resume")
    assert result.ok and result.message == "Sent Nogzai Resume.pdf to your phone."
    assert phone.client.files == [(OWNER, "Nogzai Resume.pdf")]


def test_send_text(phone):
    assert send(phone, action="send_text", text="Your download finished.").ok
    assert phone.client.sent[-1][1] == "Your download finished."


def ssh_key(home):
    (home / ".ssh").mkdir()
    (home / ".ssh" / "id_rsa").write_text("k")
    return str(home / ".ssh" / "id_rsa")


@pytest.mark.parametrize("make, words", [
    (ssh_key, "passwords or keys"),
    (lambda home: str(home / "Documents"), "is a folder"),
    (lambda home: "nothing called this", "couldn't find"),
])
def test_what_is_never_sent(phone, make, words):
    result = send(phone, action="send_file", path=make(phone.home))
    assert not result.ok and words in result.message and phone.client.files == []


def test_not_paired_yet(phone):
    phone.linked["link"] = None
    result = send(phone, action="send_text", text="hi")
    assert not result.ok and result.error_type is ErrorType.PERMISSION_DENIED and "--connect telegram" in result.message


def test_phone_requests_offer_the_phone_tool(settings):
    from app.agent.routing import ToolRouter
    from app.tools.registry import build_default_registry

    router = ToolRouter(build_default_registry(settings))
    assert "phone" in router.groups
    assert "phone" in router.initial_groups("send me my resume")
    assert "phone" not in router.initial_groups("open chrome")
