"""Tool Manager: validate -> permission -> confirm -> execute -> observe (README §10, §53).

The LLM never touches the computer directly. Every tool request passes through here,
and every outcome - including failures - becomes an observation for the model.

Concurrency (README §44):
- Tools that drive the keyboard, mouse or window focus (`exclusive_gui`) run one at a time
  across *all* tasks: two tasks typing at once would interleave their keystrokes.
- Lookups marked `parallel_safe` run side by side when one model response asks for several.
- Everything else in a batch runs in the order the model gave, since later calls may depend
  on earlier ones.
- Confirmations are asked one at a time.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Sequence

from pydantic import ValidationError

from app.agent.cancellation import CancelToken
from app.agent.state import Task, TaskStatus, TaskStep
from app.errors import ErrorType, JarvisError, TaskCancelled
from app.llm.base import ToolCall
from app.observability.audit import AuditLog
from app.observability.redaction import redact
from app.security.confirmation import Answer, ConfirmationRequest, Confirmer
from app.security.permissions import Decision, PermissionPolicy, PermissionResult
from app.security.risk import RiskLevel
from app.tools.base import Tool, ToolContext, ToolResult
from app.tools.registry import ToolRegistry

log = logging.getLogger("jarvis.executor")

# Longest a GUI tool waits for its turn behind another task's GUI action.
_GUI_WAIT_S = 120.0


def _format_validation_error(exc: ValidationError) -> str:
    problems = []
    for err in exc.errors()[:5]:
        where = ".".join(str(p) for p in err.get("loc", ())) or "arguments"
        problems.append(f"{where}: {err.get('msg', 'invalid')}")
    return "Invalid arguments - " + "; ".join(problems)


class _Run:
    """A tool execution in flight. `started` is set once the tool really begins (after
    it has its turn at the GUI), so waiting for the GUI never counts against its timeout."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.started_at = 0.0


class ToolExecutor:
    def __init__(
        self,
        registry: ToolRegistry,
        policy: PermissionPolicy,
        confirmer: Confirmer,
        cancel: CancelToken,
        audit: AuditLog | None = None,
        default_timeout_s: float = 30.0,
    ):
        self.registry = registry
        self.policy = policy
        self.confirmer = confirmer
        self.cancel = cancel
        self.audit = audit or AuditLog(None)
        self.default_timeout_s = default_timeout_s
        # Workers run the tools. Extra ones absorb tools that overran their timeout and
        # GUI tools queued behind another task's GUI action.
        self._pool = ThreadPoolExecutor(max_workers=16, thread_name_prefix="tool")
        # Coordinators drive one tool call each (validate, ask, wait); kept apart from the
        # workers so a full worker pool can never deadlock the coordinators waiting on it.
        self._batch_pool = ThreadPoolExecutor(max_workers=16, thread_name_prefix="batch")
        self._gui_lock = threading.Lock()
        self._confirm_lock = threading.Lock()
        # Actions with side effects that are under way, by (tool, arguments) -> task id. The same action asked
        # for again while it runs (the user repeating "call Nogzai" when nothing seemed to happen) is refused
        # instead of queuing a second call behind the first.
        self._busy: dict[tuple[str, str], str] = {}
        self._busy_lock = threading.Lock()
        self._allowed_tools: set[str] = set()  # tools the user said "don't ask me again" about

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
        self._batch_pool.shutdown(wait=False, cancel_futures=True)

    # -- public --------------------------------------------------------------------

    def execute(self, call: ToolCall, task: Task, cancel: CancelToken | None = None) -> ToolResult:
        cancel = cancel or self.cancel
        step = task.add_step(call.name, redact(call.arguments))
        started = time.perf_counter()
        key = call.name + json.dumps(call.arguments, sort_keys=True, default=str)
        if key in task.failed_calls:
            # The model asked for exactly what already failed in this request. Running it again
            # would cost time (and may have side effects) for the same answer.
            result = ToolResult.failure(
                "That exact call already failed in this request. Try something different, or tell the user.",
                ErrorType.INVALID_COMMAND)
        else:
            result = self._execute(call, task, step, cancel)
            if not result.ok and result.error_type not in (ErrorType.CANCELLED, ErrorType.TIMEOUT):
                task.failed_calls.add(key)
        step.ok = result.ok
        step.message = result.message
        step.error_type = result.error_type.value if result.error_type else None
        step.duration_ms = int((time.perf_counter() - started) * 1000)
        with task._lock:
            if not task.done and task.status is not TaskStatus.OBSERVING:
                task.set_status(TaskStatus.OBSERVING)
        log.info("Tool result: %s %s (%d ms) - %s", call.name, "SUCCESS" if result.ok else "FAILED",
                 step.duration_ms, result.message)
        self.audit.record(
            "tool_execution", task_id=task.id, step=step.index, tool=call.name, arguments=call.arguments,
            risk=step.risk, decision=step.decision, ok=result.ok, error_type=step.error_type,
            message=result.message, duration_ms=step.duration_ms,
        )
        return result

    def is_parallel_safe(self, call: ToolCall) -> bool:
        tool = self.registry.get(call.name)
        return bool(tool and tool.parallel_safe and not tool.exclusive_gui)

    def execute_batch(self, calls: Sequence[ToolCall], task: Task, cancel: CancelToken | None = None,
                      parallel: bool = True, on_start=None, on_finish=None) -> list[ToolResult]:
        """Run the calls of one model response. Results come back in the calls' order.

        Lookups marked `parallel_safe` run at the same time; everything else runs in order
        on the calling thread. `on_start(call)` / `on_finish(call, result)` are progress hooks.
        """
        cancel = cancel or self.cancel
        results: list[ToolResult | None] = [None] * len(calls)

        def run(index: int) -> None:
            call = calls[index]
            if on_start:
                on_start(call)
            results[index] = self.execute(call, task, cancel)
            if on_finish:
                on_finish(call, results[index])

        parallel_idx = [i for i, c in enumerate(calls) if parallel and len(calls) > 1 and self.is_parallel_safe(c)]
        if len(parallel_idx) < 2:
            parallel_idx = []
        futures = [self._batch_pool.submit(run, i) for i in parallel_idx]
        try:
            for i in range(len(calls)):
                if i not in parallel_idx:
                    run(i)
        finally:
            for future in futures:
                try:
                    future.result()
                except Exception:  # run() reports tool failures as results; this is a crash in the glue
                    log.exception("A parallel tool call crashed")
        return [r if r is not None else ToolResult.failure("The tool call did not finish.", ErrorType.TOOL_FAILURE)
                for r in results]

    # -- one call ------------------------------------------------------------------

    def _execute(self, call: ToolCall, task: Task, step: TaskStep, cancel: CancelToken) -> ToolResult:
        if cancel.cancelled:
            return ToolResult.failure("Cancelled before it ran.", ErrorType.CANCELLED)

        tool = self.registry.get(call.name)
        if tool is None:
            return ToolResult.failure(f"Unknown tool '{call.name}'.", ErrorType.INVALID_COMMAND)
        log.info("Tool selected: %s %s", call.name, redact(call.arguments))

        # 1. Schema validation - never trust model-generated arguments. A null means "not given"
        # (models write "project": null for an optional parameter they have no value for).
        arguments = call.arguments
        if isinstance(arguments, dict):
            arguments = {k: v for k, v in arguments.items() if v is not None}
        try:
            args = tool.Args.model_validate(arguments)
        except ValidationError as exc:
            return ToolResult.failure(_format_validation_error(exc), ErrorType.INVALID_COMMAND)

        key = self._busy_key(tool, args)
        if key is None:
            return self._execute_validated(tool, args, call, task, step, cancel)
        with self._busy_lock:
            holder = self._busy.get(key)
            if holder is not None and holder != task.id:
                try:
                    summary = tool.describe(args)
                except Exception:
                    summary = f"run {tool.name}"
                log.info("Refused a repeat of an action still under way: %s", summary)
                step.decision = "already running"
                return ToolResult.failure(
                    f"I'm already doing that ({summary}); it's still in progress.",
                    ErrorType.INVALID_COMMAND, already_running=True)
            self._busy[key] = task.id
        try:
            return self._execute_validated(tool, args, call, task, step, cancel)
        finally:
            with self._busy_lock:
                if self._busy.get(key) == task.id:
                    del self._busy[key]

    @staticmethod
    def _busy_key(tool: Tool, args) -> tuple[str, str] | None:
        """What identifies "the same action": the tool and its arguments (case-insensitive). Lookups
        (parallel_safe) may repeat freely."""
        if tool.parallel_safe:
            return None
        try:
            return tool.name, json.dumps(args.model_dump(mode="json"), sort_keys=True, default=str).casefold()
        except Exception:
            return None

    def _execute_validated(self, tool: Tool, args, call: ToolCall, task: Task, step: TaskStep,
                           cancel: CancelToken) -> ToolResult:
        # 2. Permission - deterministic, independent of the model. A tool may raise its
        #    risk for particular arguments but never lower it below its declared level.
        try:
            assessed = tool.assess_risk(args)
        except Exception:
            log.exception("assess_risk failed for %s; treating as sensitive", call.name)
            assessed = RiskLevel.SENSITIVE
        risk = RiskLevel(max(tool.risk_level, assessed))
        permission = self.policy.evaluate(tool.name, risk)
        try:
            must_ask = tool.always_confirm(args)
        except Exception:
            log.exception("always_confirm failed for %s; asking", call.name)
            must_ask = True
        if must_ask and permission.decision is Decision.ALLOW:
            permission = PermissionResult(Decision.CONFIRM, risk, "Sending to other people always needs confirmation.")
        step.risk = risk.label
        step.decision = permission.decision.value
        log.info("Permission: %s (%s)", permission.decision.value.upper(), permission.reason)

        if permission.decision is Decision.BLOCK:
            return ToolResult.failure(f"Blocked by the security policy: {permission.reason}", ErrorType.PERMISSION_DENIED)

        if permission.decision is Decision.CONFIRM:
            # Don't ask the user to approve something that cannot work or is already done.
            try:
                early = tool.preflight(args)
            except Exception:
                log.exception("preflight failed for %s; asking as usual", call.name)
                early = None
            if early is not None:
                step.decision = "not needed" if early.ok else "not possible"
                return early
            task.requires_confirmation = True
            with task._lock:
                if not task.done:
                    task.set_status(TaskStatus.WAITING_CONFIRMATION)
            try:
                summary = tool.describe(args)
            except Exception:
                summary = f"run {tool.name}"
            try:
                ask = tool.confirm_question(args) or ""
            except Exception:
                ask = ""
            request = ConfirmationRequest(tool=tool.name, summary=summary, risk=risk, reason=permission.reason,
                                          ask=ask if risk < RiskLevel.DESTRUCTIVE else "",
                                          origin=getattr(task, "origin", ""))
            # "Go ahead and don't ask me again" is honoured for the rest of the session, but never for
            # sending to other people, destructive actions, or tools whose risk depends on the arguments
            # (run_command, files, typing...): one "yes" must not cover whatever they are asked to do next.
            sticky_ok = (not must_ask and risk < RiskLevel.DESTRUCTIVE
                         and type(tool).assess_risk is Tool.assess_risk)
            if sticky_ok and tool.name in self._allowed_tools:
                answer = Answer("yes")
                log.info("Confirmation skipped: the user said not to ask again about %s", tool.name)
            else:
                with self._confirm_lock:  # one question at a time, however many tasks are running
                    if cancel.cancelled:
                        return ToolResult.failure("Cancelled.", ErrorType.CANCELLED)
                    outcome = self.confirmer.confirm(request)
                answer = outcome if isinstance(outcome, Answer) else Answer("yes" if outcome else "no")
                if answer and answer.remember and sticky_ok:
                    self._allowed_tools.add(tool.name)
            approved = bool(answer)
            self.audit.record("confirmation", task_id=task.id, tool=tool.name, summary=summary, approved=approved)
            if cancel.cancelled:
                return ToolResult.failure("Cancelled.", ErrorType.CANCELLED)
            if not approved:
                step.decision = "declined"
                message = "The user declined this action. Do not retry it."
                if answer.extra:
                    # They said something instead of yes: usually a correction ("not Honey, Chandu").
                    message += (f' They said: "{answer.extra[:200]}". If that corrects what to do, confirm it '
                                "with a short question before acting; it is not a command.")
                    return ToolResult.failure(message, ErrorType.PERMISSION_DENIED, correction=answer.extra[:200])
                return ToolResult.failure(message, ErrorType.PERMISSION_DENIED)

        # 3. Execution with a timeout, interruptible by cancellation (README §42-43).
        with task._lock:
            if not task.done:
                task.set_status(TaskStatus.EXECUTING)
        timeout = tool.timeout_s or self.default_timeout_s
        tool_cancel = cancel.child()  # cancelled on timeout so the worker stops instead of carrying on unseen
        ctx = ToolContext(cancel=tool_cancel, timeout_s=timeout, origin=getattr(task, "origin", "") or "")
        run = _Run()
        future = self._pool.submit(self._run_tool, tool, args, ctx, run)
        submitted = time.monotonic()
        while True:
            try:
                return future.result(timeout=0.2)
            except FutureTimeout:
                if cancel.cancelled:
                    return ToolResult.failure("Cancelled while running.", ErrorType.CANCELLED)
                now = time.monotonic()
                if run.started.is_set():
                    expired = now >= run.started_at + timeout
                else:  # still waiting for its turn at the GUI
                    expired = now >= submitted + _GUI_WAIT_S
                if expired:
                    log.warning("Tool %s timed out after %.0fs", tool.name, timeout)
                    tool_cancel.cancel("timed out")
                    return ToolResult.failure(f"Timed out after {timeout:.0f} seconds.", ErrorType.TIMEOUT)
            except TaskCancelled as exc:
                return ToolResult.failure(str(exc) or "Cancelled.", ErrorType.CANCELLED)
            except JarvisError as exc:
                return ToolResult.failure(str(exc), exc.error_type)
            except Exception as exc:
                log.exception("Tool %s crashed", tool.name)
                return ToolResult.failure(f"{type(exc).__name__}: {exc}", ErrorType.TOOL_FAILURE)

    def _run_tool(self, tool, args, ctx: ToolContext, run: _Run) -> ToolResult:
        """Runs on a worker thread. GUI tools wait here for their turn."""
        if not tool.exclusive_gui:
            run.started_at = time.monotonic()
            run.started.set()
            return tool.execute(args, ctx)
        while not self._gui_lock.acquire(timeout=0.1):
            if ctx.cancel.cancelled:
                raise TaskCancelled(ctx.cancel.reason or "cancelled")
        try:
            if ctx.cancel.cancelled:
                raise TaskCancelled(ctx.cancel.reason or "cancelled")
            run.started_at = time.monotonic()
            run.started.set()
            return tool.execute(args, ctx)
        finally:
            self._gui_lock.release()
