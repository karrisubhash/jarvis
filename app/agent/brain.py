"""The agent loop (README §14-17).

    goal -> [LLM decides] -> tool call -> permission -> execute -> observation -> [LLM decides] ...

The model sees each observation and decides whether to continue, try an alternative
(replanning) or finish with a spoken reply.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from app.agent.cancellation import CancelToken
from app.agent.conversation import Conversation
from app.agent.executor import ToolExecutor
from app.agent.prompts import CLASSIFY_SYSTEM, build_classify_turn, build_system_prompt, build_user_turn
from app.agent.routing import ToolRouter
from app.agent.state import Task, TaskStatus
from app.config.settings import Settings
from app.errors import TaskCancelled
from app.llm.base import (
    AssistantMessage,
    LLMError,
    LLMProvider,
    StopReason,
    ToolCall,
    ToolResultBlock,
    ToolResultsMessage,
    UserMessage,
)
from app.observability.audit import AuditLog
from app.tools.registry import ToolRegistry

log = logging.getLogger("jarvis.agent")

EventListener = Callable[[str, dict[str, Any]], None]

# How many times in one request an answer to "Should I...?" may itself be a new command ("Call Nagesh.")
_MAX_REDIRECTS = 2
# "No, call Nagesh.": the no only declines what was asked; the rest is the new command.
_LEADING_ANSWER = re.compile(r"^\s*(?:no|nope|nah|not that(?: one)?|sorry|actually|wait)\b[\s,.!-]*", re.I)

_LLM_ERROR_REPLIES = {
    "auth": "My language model isn't set up - its API credentials are missing or invalid.",
    "billing": "My language model account is out of credits. Add credits under Billing in the Claude Console.",
    "network": "I can't reach my language model right now. Check the internet connection.",
    "timeout": "My language model took too long to respond. Please try again.",
    "rate_limit": "My AI service has hit its free limit for the moment. Try again in a minute; "
                  "simple commands like opening apps or changing the volume still work.",
    "server": "My language model service is having problems. Try again shortly.",
    "unavailable": "My language model isn't available right now.",
    "bad_request": "Something went wrong talking to my language model. The details are in the log.",
}


@dataclass
class AgentReply:
    text: str
    task: Task
    shared: bool = True   # False: it ran in a conversation of its own (another task held the main one)


class Agent:
    def __init__(
        self,
        llm: LLMProvider,
        registry: ToolRegistry,
        executor: ToolExecutor,
        settings: Settings,
        cancel: CancelToken,
        audit: AuditLog | None = None,
        listener: EventListener | None = None,
        quick: Any = None,
    ):
        self.llm = llm
        self.classifier: LLMProvider | None = None  # a small model for yes/no checks (see classify_overheard)
        self.quick = quick  # QuickCommands: simple requests handled without the model
        self.registry = registry
        self.executor = executor
        self.settings = settings
        self.cancel = cancel
        self.audit = audit or AuditLog(None)
        self.listener = listener
        self.max_steps = settings.agent.max_steps
        # Frozen for the whole session: changing either would invalidate the prompt cache.
        self.system_prompt = build_system_prompt(settings)
        self.tool_specs = registry.specs()
        # Per-request tool selection (see app.agent.routing). Not for Claude: its tool list
        # stays fixed so the prompt cache holds and thinking blocks replay cleanly.
        llm_settings = settings.llm
        uses_claude = "anthropic" in (llm_settings.provider, *llm_settings.fallback_providers)
        self.router = (ToolRouter(registry) if settings.agent.tool_routing and "more_tools" in registry
                       and not uses_claude else None)
        self.conversation = Conversation(
            max_messages=settings.agent.max_history_messages,
            idle_reset_s=settings.agent.idle_reset_minutes * 60,
        )
        # The shared conversation belongs to one task at a time (its history is append-only, so
        # two tasks writing to it would interleave tool calls and results). A task that starts
        # while another holds it gets a conversation of its own.
        self._main_busy = threading.Lock()
        self._state_lock = threading.Lock()
        self._active = 0
        self._notes: list[str] = []

    # -- notes for the next request (what finished in the background) ---------------

    def add_note(self, note: str) -> None:
        with self._state_lock:
            self._notes.append(note)
            del self._notes[:-3]  # only the latest few matter

    def _take_notes(self) -> list[str]:
        with self._state_lock:
            notes, self._notes = self._notes, []
        return notes

    def classify_overheard(self, heard: str, last_reply: str = "") -> bool | None:
        """Was this overheard speech a request for Jarvis? True / False, or None if it can't be
        decided (no classifier, or it failed). A small, tool-less model call that never touches
        the conversation history."""
        if self.classifier is None:
            return None
        try:
            response = self.classifier.generate(CLASSIFY_SYSTEM, [UserMessage(build_classify_turn(heard, last_reply))], [])
        except LLMError as exc:
            log.info("Overheard-speech check unavailable (%s)", exc.kind)
            return None
        verdict = response.text.upper()
        log.info("Overheard %r -> %s", heard, verdict.strip()[:20])
        if "REQUEST" in verdict and "IGNORE" not in verdict:
            return True
        if "IGNORE" in verdict and "REQUEST" not in verdict:
            return False
        return None

    def _known_about_user(self, request: str = "") -> str:
        """What the memory tool saved (name, home city, preferences), read fresh for every request
        so something saved a moment ago is already known. Notes related to `request` come first."""
        store = getattr(self.registry.get("memory"), "store", None)
        try:
            return store.render(request) if store is not None else ""
        except Exception:
            log.exception("Could not read the saved memory")
            return ""

    def _new_conversation(self) -> Conversation:
        return Conversation(max_messages=self.settings.agent.max_history_messages,
                            idle_reset_s=self.settings.agent.idle_reset_minutes * 60)

    def _emit(self, event: str, **data: Any) -> None:
        if self.listener is not None:
            try:
                self.listener(event, data)
            except Exception:
                log.exception("Event listener failed on %s", event)

    def reset_conversation(self) -> None:
        self.conversation.reset()

    def run_routine(self, routine: Any, ctx: Any) -> Any:
        """The routine tool's runner: each step is handled as its own request, exactly as if the user had
        said it (a quick command or the model, with its own permission checks and a conversation of its
        own, since the routine's call is still open in the main one). Steps run in order; the run stops at
        the first step that fails, or when it is cancelled. Returns an app.routines.RunReport."""
        from app.routines import RunReport

        total = len(routine.steps)
        replies: list[str] = []
        for index, step in enumerate(routine.steps, 1):
            if ctx.cancel.cancelled:
                return RunReport(total, index - 1, None, replies, stopped=True)
            log.info("Routine %r step %d/%d: %s", routine.name, index, total, step)
            reply = self._handle(step, ctx.cancel, self._new_conversation(), shared=False)
            replies.append(reply.text)
            if reply.task.status is TaskStatus.CANCELLED or ctx.cancel.cancelled:
                return RunReport(total, index - 1, None, replies, stopped=True)
            if reply.task.status is not TaskStatus.COMPLETED:
                return RunReport(total, index, index, replies)
        return RunReport(total, total, None, replies)

    def handle(self, user_text: str, cancel: CancelToken | None = None, ambient: bool = False,
               origin: str = "") -> AgentReply:
        """Process one user request to completion. Never raises for expected failures.

        Safe to call from several threads at once: each call is its own task with its own
        cancel token (`cancel`, or a fresh child of the global one), so one can be stopped
        without the others. Cancelling the global token stops them all. `ambient` marks speech
        that was only overheard, which the model may answer with IGNORE."""
        cancel = cancel or self.cancel.child()
        with self._state_lock:
            self._active += 1
            alone = self._active == 1
        if alone:
            self.cancel.reset()  # a previous stop must not cancel this request
        owns_main = self._main_busy.acquire(blocking=False)
        conversation = self.conversation if owns_main else self._new_conversation()
        try:
            return self._handle(user_text, cancel, conversation, shared=owns_main, ambient=ambient, origin=origin)
        finally:
            if owns_main:
                self._main_busy.release()
            with self._state_lock:
                self._active -= 1

    def _handle(self, user_text: str, cancel: CancelToken, conversation: Conversation, shared: bool,
                ambient: bool = False, origin: str = "") -> AgentReply:
        if conversation.should_reset():
            log.info("Starting a fresh conversation (history limit or idle timeout)")
            conversation.reset()

        task = Task(goal=user_text, origin=origin)
        task.set_status(TaskStatus.UNDERSTANDING)
        started = time.perf_counter()
        log.info("User request received (%s%s%s): %s", task.id, "" if shared else ", own conversation",
                 ", from Telegram" if origin else "", user_text)
        self.audit.record("request", task_id=task.id, text=user_text)
        self._emit("task_started", task=task, cancel=cancel)

        notes = self._take_notes() if shared else []
        if origin == "telegram":
            notes = [*notes, "this request was sent from the user's phone (Telegram): they are away from the PC. "
                             "To show them a file or a screenshot, send it with the phone tool"]
        conversation.append(UserMessage(build_user_turn(user_text, notes=notes, ambient=ambient,
                                                        known=self._known_about_user(user_text))))
        try:
            quick_call = (self.quick.match(user_text, ambient=ambient, origin=origin)
                          if self.quick is not None else None)
            reply = (self._run_quick(task, quick_call, cancel, conversation) if quick_call
                     else self._run(task, cancel, conversation))
        except KeyboardInterrupt:
            self.cancel.cancel("interrupted by the user")  # Ctrl+C stops everything
            if not task.done:
                task.cancel("interrupted by the user")
            conversation.close_turn("(Stopped: the user cancelled this request.)")
            reply = "Stopped."
        except TaskCancelled:
            if not cancel.cancelled:
                cancel.cancel("cancelled by the user")  # reach this task's tool threads too
            if not task.done:
                task.cancel(cancel.reason or "cancelled by the user")
            conversation.close_turn("(Stopped: the user cancelled this request.)")
            reply = "Stopped."
        except LLMError as exc:
            log.error("Model failure (%s): %s", exc.kind, exc)
            if not task.done:
                task.fail(f"model failure: {exc}")
            conversation.close_turn("(This request failed because the language model was unavailable.)")
            reply = _LLM_ERROR_REPLIES.get(exc.kind, _LLM_ERROR_REPLIES["bad_request"])
        except Exception:
            log.exception("Request %s crashed", task.id)
            if not task.done:
                task.fail("internal error")
            conversation.close_turn("(This request failed because of an internal error.)")
            reply = "Something went wrong with that."

        duration_ms = int((time.perf_counter() - started) * 1000)
        log.info("Task %s %s in %d ms (%d tool steps)", task.id, task.status.value, duration_ms, len(task.steps))
        self.audit.record("task_finished", task_id=task.id, status=task.status.value, reply=reply,
                          steps=len(task.steps), duration_ms=duration_ms)
        self._emit("task_finished", task=task, reply=reply)
        return AgentReply(text=reply, task=task, shared=shared)

    def _run_quick(self, task: Task, call: ToolCall, cancel: CancelToken, conversation: Conversation,
                   redirects: int = 0) -> str:
        """A recognised simple command: one tool call, no model. It goes through the same
        executor (validation, permissions, confirmation, audit) and is recorded in the
        conversation like any other step, so later requests can refer to it."""
        task.set_status(TaskStatus.PLANNING)
        log.info("Quick command (no language model): %s %s", call.name, call.arguments)
        conversation.append(AssistantMessage("", [call]))
        self._emit("tool_started", task=task, tool=call.name, arguments=call.arguments)
        result = self.executor.execute(call, task, cancel)
        self._emit("tool_finished", task=task, tool=call.name, result=result)
        conversation.append(ToolResultsMessage([ToolResultBlock(
            tool_call_id=call.id, tool_name=call.name, content=result.to_observation(), is_error=not result.ok)]))
        corrected = self._corrected_command(call, result, task) if redirects < _MAX_REDIRECTS else None
        if corrected is not None and not cancel.cancelled:
            # "Call Nogzai on WhatsApp?" - "Call Nagesh.": the answer is a whole command, so it is run as one, and
            # confirmed with its own question. On 2026-12-08 the model was asked instead: it asked "Should I call
            # <the corrected name> instead?" and then, on "Yes", called the misheard name again.
            log.info("Quick command declined with a correction that is a command of its own: %s %s",
                     corrected.name, corrected.arguments)
            return self._run_quick(task, corrected, cancel, conversation, redirects + 1)
        if result.data.get("correction") and self.llm is not None and not cancel.cancelled:
            # "Call Nogzai?" - "It's Nagesh.": the quick path can't read a correction, the model can. The history
            # already holds the call and the declined result with what they said, so the model takes it from
            # there: it confirms the corrected request with a fresh question before doing anything.
            log.info("Quick command declined with a correction (%r); handing it to the model",
                     result.data["correction"])
            return self._run(task, cancel, conversation)
        reply = self.quick.reply(call, result)
        conversation.append(AssistantMessage(reply))
        if result.ok:
            task.complete(reply)
        elif not task.done:
            task.fail(result.message)
        return reply

    def _corrected_command(self, call: ToolCall, result: Any, task: Task) -> ToolCall | None:
        """The command in the user's answer when they declined `call` with one ("No, call Nagesh."), else None.
        It must be a different action from the one declined: the same words misheard the same way again would
        only be refused as a repeat."""
        correction = str(result.data.get("correction") or "")
        if not correction or self.quick is None:
            return None
        command = _LEADING_ANSWER.sub("", correction).strip()
        if not command:
            return None
        corrected = self.quick.match(command, origin=task.origin)
        if corrected is None:
            return None
        if corrected.name + json.dumps(corrected.arguments, sort_keys=True, default=str) in task.failed_calls:
            return None   # already declined in this request (the executor would refuse it): the model works it out
        return corrected

    def _run(self, task: Task, cancel: CancelToken, conversation: Conversation) -> str:
        groups: set[str] = set()
        specs = self.tool_specs
        if self.router is not None:
            groups = self.router.initial_groups(task.goal, conversation.messages)
            if task.origin and "phone" in self.router.groups:
                groups.add("phone")  # asked from the phone: showing them something means sending it there
            specs = self.router.specs(groups)
            log.info("Tools offered: %d (%s; ~%d tokens)", len(specs), ", ".join(sorted(groups)) or "core only",
                     self.router.tokens(groups))
        for round_index in range(self.max_steps):
            cancel.raise_if_cancelled()
            task.set_status(TaskStatus.PLANNING if round_index == 0 else TaskStatus.REPLANNING)
            response = self.llm.generate(self.system_prompt, conversation.messages, specs)
            conversation.append(response.to_message())
            log.info("Agent decision: %s (%d tool calls, %d ms)", response.stop_reason.value,
                     len(response.tool_calls), response.latency_ms)

            if response.stop_reason is StopReason.REFUSAL:
                task.fail("refused by the model's safety system")
                return "I can't help with that request."

            if response.tool_calls:
                results = self.executor.execute_batch(
                    response.tool_calls, task, cancel, parallel=self.settings.agent.parallel_tools,
                    on_start=lambda c: self._emit("tool_started", task=task, tool=c.name, arguments=c.arguments),
                    on_finish=lambda c, r: self._emit("tool_finished", task=task, tool=c.name, result=r),
                )
                if self.router is not None:  # the model asked for more tools: offer them from the next round
                    loaded = {g for c, r in zip(response.tool_calls, results)
                              if c.name == "more_tools" and r.ok for g in r.data.get("groups", [])}
                    if loaded - groups:
                        groups |= loaded
                        specs = self.router.specs(groups)
                # Every tool call gets a result - even when cancelled - so history stays well-formed.
                conversation.append(ToolResultsMessage([
                    ToolResultBlock(tool_call_id=call.id, tool_name=call.name,
                                    content=result.to_observation(), is_error=not result.ok)
                    for call, result in zip(response.tool_calls, results)
                ]))
                continue

            if response.stop_reason is StopReason.MAX_TOKENS:
                task.fail("response truncated (max_tokens)")
                return "My response was cut off. Please try a simpler request."

            text = response.text.strip()
            if not text:
                # An empty reply is not "Done": it's only true if tools ran and all succeeded.
                text = ("Done." if task.steps and all(s.ok for s in task.steps)
                        else "Sorry, I couldn't come up with an answer. Could you ask again?")
            task.complete(text)
            return text

        task.fail(f"step limit of {self.max_steps} reached")
        conversation.close_turn("(Stopped: step limit reached before the task was finished.)")
        return "I couldn't finish that within my step limit. Could you break it into smaller steps?"
