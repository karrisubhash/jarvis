"""Requests from your phone: a Telegram chat with your own bot is another way to talk to Jarvis.

`TelegramBridge` fetches the bot's messages in the background. Only the paired account, in its private chat,
is listened to; anyone else is ignored. A message that waited too long (the PC was off or asleep) is not
acted on, so "shut down" sent at noon can't happen at six. Each request runs through the agent like a
spoken one, marked origin="telegram": its confirmation questions come to the phone as Yes/No buttons
(see `RoutingConfirmer`), and timers, alarms and reminders are sent to the phone as well.
"""

from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

from app.integrations.telegram import TelegramClient, TelegramError, TelegramLink
from app.security.confirmation import Answer, ConfirmationRequest, interpret_answer

log = logging.getLogger("jarvis.remote")

ORIGIN = "telegram"
# The 6-digit code `--connect telegram` asks for. Sent again after pairing, it is not a request.
_PAIRING_CODE = re.compile(r"\d{6}")
HELP = ("Send me a request as you would say it, for example:\n"
        "- open my Projects folder\n"
        "- send me my resume\n"
        "- send me a screenshot of my screen\n"
        "- is my download finished?\n"
        "- remind me at 6 pm to call home\n"
        "- what's on my calendar today?\n"
        "Questions I need you to answer come with Yes / No buttons. /stop stops everything I'm doing.")


@dataclass
class _Question:
    request: ConfirmationRequest
    message_id: int | None = None
    answer: Answer | None = None
    done: threading.Event = field(default_factory=threading.Event)


class RoutingConfirmer:
    """Questions from phone requests go to the phone; everything else to the PC (voice or console)."""

    def __init__(self, local: Any):
        self.local = local
        self.remote: Any = None

    def confirm(self, request: ConfirmationRequest) -> Any:
        if request.origin == ORIGIN and self.remote is not None:
            return self.remote.confirm(request)
        return self.local.confirm(request)


class TelegramBridge:
    def __init__(self, link: TelegramLink, agent: Any, client: TelegramClient | None = None,
                 max_age_s: float = 120.0, confirm_timeout_s: float = 120.0,
                 now: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep):
        self.link = link
        self.agent = agent
        self.client = client or TelegramClient(link.token)
        self.max_age_s = max_age_s
        self.confirm_timeout_s = confirm_timeout_s
        self._now = now
        self._sleep = sleep
        self._offset: int | None = None
        self._questions: dict[str, _Question] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="telegram")
        self._ignored: set[int] = set()
        self._thread: threading.Thread | None = None
        # "Go to sleep" from the phone means stop listening at the PC (the voice loop's request_sleep, set by
        # voice mode); the model took it as "put the computer to sleep" when it was sent on.
        self.on_sleep: Callable[[], str] | None = None

    # -- running ------------------------------------------------------------------------------

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="telegram", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.cancel_questions()

    def _loop(self) -> None:
        backoff = 2.0
        while not self._stop.is_set():
            try:
                updates = self.client.get_updates(self._offset, wait_s=25)
                backoff = 2.0
            except TelegramError as exc:
                if exc.kind == "auth":
                    log.warning("Telegram no longer accepts the bot token; phone requests are off until "
                                "`--connect telegram` is run again")
                    return
                wait = exc.retry_after or (30.0 if exc.kind == "conflict" else backoff)
                log.info("Telegram unavailable (%s); trying again in %.0f s", exc.kind, wait)
                self._sleep(wait)
                backoff = min(backoff * 2, 60.0)
                continue
            except Exception:
                log.exception("Telegram polling failed")
                self._sleep(backoff)
                continue
            self.process(updates)

    def process(self, updates: list[dict[str, Any]]) -> None:
        """Handle one batch from getUpdates (also called directly by tests)."""
        stale = 0
        for update in updates:
            try:
                self._offset = max(self._offset or 0, int(update.get("update_id", 0)) + 1)
            except (TypeError, ValueError):
                continue
            if "callback_query" in update:
                self._on_button(update["callback_query"])
                continue
            message = update.get("message")
            if not isinstance(message, dict) or not self._from_owner(message):
                continue
            if self._now() - float(message.get("date") or 0) > self.max_age_s:
                stale += 1
                continue
            self._on_message(message)
        if stale:
            self.notify(f"I was offline when you sent {stale} message{'s' if stale != 1 else ''}, so I didn't act "
                        f"on {'them' if stale != 1 else 'it'}. Send again whatever you still need.")

    def _from_owner(self, message: dict[str, Any]) -> bool:
        sender, chat = message.get("from") or {}, message.get("chat") or {}
        if sender.get("id") == self.link.owner_id and chat.get("id") == self.link.chat_id \
                and chat.get("type") == "private":
            return True
        stranger = sender.get("id")
        if isinstance(stranger, int) and stranger not in self._ignored:
            self._ignored.add(stranger)
            log.warning("Ignored a Telegram message from an account that isn't paired (id %s)", stranger)
        return False

    def _on_message(self, message: dict[str, Any]) -> None:
        text = str(message.get("text") or "").strip()
        if not text:
            self.notify("I can only read text messages for now.")
            return
        command = text.split()[0].lower().split("@")[0]
        if command in ("/start", "/help", "help"):
            self.notify(HELP)
            return
        if command in ("/stop", "stop", "/cancel", "cancel") and len(text.split()) <= 2:
            self.agent.cancel.cancel("stopped from Telegram")
            self.cancel_questions()
            self.notify("Stopped everything.")
            return
        if self._answers_question(text):
            return
        if _PAIRING_CODE.fullmatch(text):
            self.notify("That looks like the pairing code. This chat is already connected to Jarvis, so there's "
                        "nothing to do with it. Send a request as you would say it.")
            return
        if _means_sleep(text):
            self.notify(self.on_sleep() if self.on_sleep is not None else
                        "I'm not listening for your voice at the PC, so there's nothing to put to sleep. "
                        "To put the computer itself to sleep, send \"put the computer to sleep\".")
            return
        self._workers.submit(self._run_request, text)

    def _run_request(self, text: str) -> None:
        try:
            self.client.typing(self.link.chat_id)
        except TelegramError:
            pass
        try:
            reply = self.agent.handle(text, origin=ORIGIN)
            answer = (reply.text or "").strip() or "Done."
        except Exception:
            log.exception("A request from Telegram failed")
            answer = "Something went wrong with that. The details are in the log on the PC."
        self.notify(answer)

    # -- telling the phone ------------------------------------------------------------------------

    def notify(self, text: str) -> int | None:
        try:
            sent = self.client.send_message(self.link.chat_id, text)
            return int(sent.get("message_id")) if isinstance(sent, dict) and sent.get("message_id") else None
        except TelegramError as exc:
            log.info("Couldn't send to Telegram: %s", exc)
            return None

    def on_due(self, item: Any, late: bool) -> None:
        """Timers, alarms and reminders, also on the phone (organizer listener)."""
        self.notify(f"⏰ {item.spoken(late)}")

    # -- questions with buttons ---------------------------------------------------------------------

    def confirm(self, request: ConfirmationRequest) -> Answer:
        qid = uuid.uuid4().hex[:12]
        question = _Question(request)
        with self._lock:
            self._questions[qid] = question
        try:
            sent = self.client.send_message(self.link.chat_id, f"❓ {request.question}",
                                            buttons=[("Yes", f"y:{qid}"), ("No", f"n:{qid}")])
            question.message_id = sent.get("message_id") if isinstance(sent, dict) else None
        except TelegramError as exc:
            log.info("Couldn't ask on Telegram (%s); taking it as a no", exc)
            with self._lock:
                self._questions.pop(qid, None)
            return Answer("no")
        answered = question.done.wait(self.confirm_timeout_s)
        with self._lock:
            self._questions.pop(qid, None)
        if not answered or question.answer is None:
            self._mark(question, "(no answer in time, so I didn't do it)")
            return Answer("no")
        return question.answer

    def _on_button(self, query: dict[str, Any]) -> None:
        sender = (query.get("from") or {}).get("id")
        data = str(query.get("data") or "")
        verdict, _, qid = data.partition(":")
        callback_id = str(query.get("id") or "")
        if sender != self.link.owner_id:
            return
        with self._lock:
            question = self._questions.get(qid)
        if question is None or question.done.is_set() or verdict not in ("y", "n"):
            self._answer_button(callback_id, "That question has expired.")
            return
        self._resolve(question, Answer("yes" if verdict == "y" else "no"))
        self._answer_button(callback_id, "")

    def _answers_question(self, text: str) -> bool:
        """A typed "yes" / "no, call Nagesh" answers the oldest open question."""
        with self._lock:
            open_questions = [q for q in self._questions.values() if not q.done.is_set()]
        if not open_questions:
            return False
        answer = interpret_answer(text)
        if answer.verdict == "unclear":
            return False
        self._resolve(open_questions[0], answer)
        return True

    def _resolve(self, question: _Question, answer: Answer) -> None:
        question.answer = answer
        question.done.set()
        self._mark(question, "→ Yes" if answer else "→ No")

    def _mark(self, question: _Question, note: str) -> None:
        if question.message_id is None:
            return
        try:
            self.client.edit_message(self.link.chat_id, question.message_id, f"❓ {question.request.question}\n{note}")
        except TelegramError:
            pass

    def _answer_button(self, callback_id: str, text: str) -> None:
        if not callback_id:
            return
        try:
            self.client.answer_button(callback_id, text)
        except TelegramError:
            pass

    def cancel_questions(self) -> None:
        with self._lock:
            questions = list(self._questions.values())
        for question in questions:
            if not question.done.is_set():
                question.answer = Answer("no")
                question.done.set()


def _means_sleep(text: str) -> bool:
    """'Go to sleep', 'Jarvis, stop listening', 'sleep': the phrases that put the voice loop to sleep. 'Put the
    computer to sleep' is not one of them; it goes to the model as usual."""
    from app.voice.assistant import control_command

    return control_command(text) == "sleep"


def start_telegram(settings: Any, agent: Any, routing: RoutingConfirmer | None, organizer: Any = None,
                   out: Callable[[str], None] = print) -> TelegramBridge | None:
    """Start answering the paired Telegram chat, if one is set up and enabled. None otherwise."""
    config = settings.integrations.telegram
    if not config.enabled:
        return None
    from app.integrations.telegram import store_for

    link = store_for(settings).load()
    if link is None:
        return None
    bridge = TelegramBridge(link, agent, max_age_s=config.max_message_age_s,
                            confirm_timeout_s=config.confirm_timeout_s)
    if routing is not None:
        routing.remote = bridge
    if organizer is not None and config.notify_reminders and hasattr(organizer, "listeners"):
        organizer.listeners.append(bridge.on_due)
    bridge.start()
    out(f"Telegram: answering @{link.bot_username or 'your bot'} from your phone.")
    return bridge
