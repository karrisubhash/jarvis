"""JARVIS entry point.

    python -m app.main                 voice mode ("Hey Jarvis, open VS Code")
    python -m app.main --push-to-talk  voice mode without the wake word (press Enter, then speak)
    python -m app.main --text          type commands instead of speaking
    python -m app.main --once "open notepad"
    python -m app.main --check         diagnose configuration, credentials, microphone and models
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import sys
import threading
import time
from typing import Any, Callable

from app.agent.brain import Agent
from app.agent.cancellation import CancelToken
from app.agent.executor import ToolExecutor
from app.agent.state import TaskStatus
from app.config.settings import Settings, how_to_run, load_settings
from app.llm.factory import create_provider
from app.observability.audit import AuditLog
from app.observability.log import setup_logging
from app.security.confirmation import ConsoleConfirmer, Confirmer
from app.security.killswitch import KillSwitch
from app.security.permissions import PermissionPolicy
from app.tools.registry import build_default_registry

log = logging.getLogger("jarvis.main")

Listener = Callable[[str, dict[str, Any]], None]


def build_agent(settings: Settings, confirmer: Confirmer, cancel: CancelToken,
                listener: Listener | None = None, stop_hooks: StopHooks | None = None) -> Agent:
    audit = AuditLog(settings.log_dir / settings.logging.audit_file)
    registry = build_default_registry(settings)
    cancel_power = getattr(registry.get("pc"), "cancel_pending", None)
    if stop_hooks is not None and cancel_power is not None:
        stop_hooks.hooks.append(cancel_power)  # the kill switch also cancels a scheduled shutdown
    policy = PermissionPolicy(settings.security.auto_approve_max_risk, settings.security.tool_overrides)
    executor = ToolExecutor(registry, policy, confirmer, cancel, audit, settings.tools.default_timeout_s)
    quick = None
    if settings.agent.quick_commands:
        from app.agent.quick import QuickCommands
        from app.tools.applications import AppResolver

        resolver = getattr(registry.get("open_application"), "resolver", None) or AppResolver(
            settings.tools.applications.catalog)
        whatsapp = registry.get("whatsapp")
        routines = getattr(registry.get("routine"), "store", None)
        quick = QuickCommands(resolver, {tool.name for tool in registry},
                              names=getattr(whatsapp, "names", None),
                              contextual=getattr(whatsapp, "answer_pending", None),
                              routines=routines.trigger if routines is not None else None)
    agent = Agent(create_provider(settings.llm), registry, executor, settings, cancel, audit, listener, quick)
    routine_tool = registry.get("routine")
    if routine_tool is not None:
        routine_tool.runner = agent.run_routine  # each step runs as its own request
    if settings.voice.overheard_check:
        from app.llm.factory import create_classifier

        agent.classifier = create_classifier(settings.llm)
    return agent


def extra_vocabulary(settings: Settings) -> list[str]:
    """Names Whisper should spell right, gathered from what Jarvis already knows: the people in
    its contacts, the apps it can open, and what the user told it about themselves."""
    names: list[str] = []
    try:
        from app.integrations.contacts import ContactBook

        for person in ContactBook(settings.resolve_path(settings.integrations.contacts_file)).local():
            names.append(person.name.split()[0])
            names.extend(person.aliases)
    except Exception:
        log.debug("Couldn't read contacts for the speech vocabulary", exc_info=True)
    try:
        from app.tools.whatsapp_names import NameBook

        names.extend(NameBook(settings.data_dir / "whatsapp_names.json").vocabulary())
    except Exception:
        log.debug("Couldn't read the learned WhatsApp names for the speech vocabulary", exc_info=True)
    for key, entry in settings.tools.applications.catalog.items():
        names.append(entry.display_name or key.title())
    try:
        from app.memory import MemoryStore

        names.extend(v for v in MemoryStore(settings.data_dir / "memory.json").profile().values() if v)
    except Exception:
        log.debug("Couldn't read memory for the speech vocabulary", exc_info=True)
    return [n for n in dict.fromkeys(n.strip() for n in names) if n]


def build_speaker(settings: Settings, cancel: CancelToken):
    """The online neural voice (Jarvis-like by default) when available, else the offline Piper voice, else the
    Windows voice. Each step is the backup for the one before."""
    from app.voice.audio import VoiceUnavailable
    from app.voice.tts import SapiSpeaker

    voice = settings.voice
    if voice.tts_engine == "edge":
        try:
            from app.voice.edge_voice import build_edge_speaker

            return build_edge_speaker(settings, cancel, piper_model_path(settings))
        except VoiceUnavailable as exc:
            print(f"The neural voice isn't available ({exc}) - trying the offline voice.")
    if voice.tts_engine in ("edge", "piper"):
        from app.voice.piper_tts import PiperSpeaker

        model = piper_model_path(settings)
        if not model.exists():
            print(f"Natural voice not installed yet - using the Windows voice. Run `{how_to_run('--setup-voice')}` "
                  f"once to get '{voice.piper_voice}'.")
        else:
            try:
                return PiperSpeaker(model, cancel=cancel)
            except VoiceUnavailable as exc:
                print(f"Natural voice unavailable ({exc}) - using the Windows voice.")
    return SapiSpeaker(voice.tts_voice, voice.tts_rate, cancel)


def piper_model_path(settings: Settings):
    return settings.models_dir / "piper" / f"{settings.voice.piper_voice}.onnx"


def run_setup_voice(settings: Settings) -> int:
    """Download the Piper voice (about 60 MB) into data/models/piper."""
    from app.voice.audio import VoiceUnavailable
    from app.voice.piper_tts import ensure_voice

    name = settings.voice.piper_voice
    print(f"Downloading the voice '{name}' (about 60 MB)...")
    try:
        path = ensure_voice(name, settings.models_dir / "piper")
    except (VoiceUnavailable, ValueError) as exc:
        print(f"Could not get the voice: {exc}")
        return 1
    print(f"Ready: {path}\nVoice mode uses it automatically (voice.tts_engine: piper).")
    return 0


class ConsoleReporter:
    """Shows each tool step as it happens (the text version of the §46 task view)."""

    def __init__(self, out: Callable[[str], None] = print):
        self.out = out

    def __call__(self, event: str, data: dict[str, Any]) -> None:
        if event == "tool_started":
            args = ", ".join(f"{k}={json.dumps(v)}" for k, v in data.get("arguments", {}).items())
            self.out(f"  -> {data['tool']}({args})")
        elif event == "tool_finished":
            result = data["result"]
            self.out(f"     {'ok ' if result.ok else 'ERR'} {result.message}")


def organizer_of(agent: Agent):
    """The organizer behind the reminder tool (timers, alarms, reminders), or None."""
    return getattr(agent.registry.get("reminder"), "store", None)


def watch_reminders(organizer, name: str, out: Callable[[str], None] = print, routines=None,
                    run: Callable[[str], str] | None = None) -> threading.Thread | None:
    """Text mode has no voice loop: a thread prints what falls due, and starts scheduled routines
    (`routines`: app.routines.RoutineStore; `run(request) -> reply`)."""
    if organizer is None and routines is None:
        return None

    def loop() -> None:
        last_routine_check = 0.0
        while True:
            time.sleep(1.0)
            try:
                for item, late in (organizer.pop_due() if organizer is not None else []):
                    out("\n" + f"{name}: {item.spoken(late)}" + "\n\nYou: ")
                if routines is not None and run is not None and time.monotonic() - last_routine_check >= 20:
                    last_routine_check = time.monotonic()
                    from datetime import datetime

                    for routine in routines.due(datetime.now()):
                        out("\n" + f"{name}: Running your {routine.name} routine." + "\n")
                        reply = run(f"run {routine.name}")
                        out(f"{name}: {reply}" + "\n\nYou: ")
            except Exception:
                log.exception("Reminder check failed")

    thread = threading.Thread(target=loop, name="reminders", daemon=True)
    thread.start()
    return thread


def run_text(settings: Settings, cancel: CancelToken, once: str | None, stop_hooks: StopHooks | None = None) -> int:
    from app.remote import RoutingConfirmer, start_telegram

    routing = RoutingConfirmer(ConsoleConfirmer())
    agent = build_agent(settings, routing, cancel, ConsoleReporter(), stop_hooks)
    name = settings.agent.name
    if once:
        reply = agent.handle(once)
        print(f"{name}: {reply.text}")
        return 0 if reply.task.status is TaskStatus.COMPLETED else 1
    bridge = start_telegram(settings, agent, routing, organizer_of(agent))
    if bridge is not None and stop_hooks is not None:
        stop_hooks.hooks.append(bridge.cancel_questions)

    from app.voice.assistant import control_command

    watch_reminders(organizer_of(agent), name, routines=getattr(agent.registry.get("routine"), "store", None),
                    run=lambda request: agent.handle(request).text)
    print(f"{name} text mode - model: {agent.llm.describe()}")
    print("Type a request. 'exit' quits, '/reset' starts a fresh conversation, Ctrl+C stops a running task.")
    while True:
        try:
            text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        command = control_command(text)
        if command == "exit":
            break
        if command == "stop":
            print(f"{name}: Nothing is running.")
            continue
        if command == "sleep":
            print(f"{name}: Sleep is for voice mode. Type 'exit' to quit.")
            continue
        if command in ("thanks", "ack"):
            print(f"{name}: " + ("You're welcome." if command == "thanks" else "Okay."))
            continue
        if text.lower() == "/reset":
            agent.reset_conversation()
            print(f"{name}: Starting fresh.")
            continue
        try:
            reply = agent.handle(text)
        except Exception:
            log.exception("Request failed")
            print(f"{name}: Something went wrong with that. The details are in the log.")
            continue
        print(f"{name}: {reply.text}")
    return 0


class StopHooks:
    """What the kill switch does besides cancelling tasks: silence the speaker, drop pending
    questions. Voice mode registers its hooks once those objects exist."""

    def __init__(self, cancel: CancelToken):
        self.cancel = cancel
        self.hooks: list[Callable[[], None]] = []

    def __call__(self) -> None:
        self.cancel.cancel("kill switch")
        for hook in self.hooks:
            try:
                hook()
            except Exception:
                log.exception("Stop hook failed")


def run_voice(settings: Settings, cancel: CancelToken, push_to_talk: bool, stop_hooks: StopHooks | None = None) -> int:
    from app.agent.tasks import ConfirmationBroker, TaskRunner
    from app.voice.assistant import VoiceAssistant, VoiceConfirmer, VoiceIO
    from app.voice.audio import Microphone, VoiceUnavailable

    voice = settings.voice
    last_status = {"value": ""}

    def status(text: str) -> None:
        if text != last_status["value"]:
            last_status["value"] = text
            print(f"  [{text}]")

    try:
        mic = Microphone(voice.sample_rate, voice.input_device)
        mic.resolve_device()  # fail early with a clear message if there is no microphone
        from app.voice.stt import build_stt
        from app.voice.vad import load_vad
        from app.voice.wakeword import WakeWordDetector

        print("Loading speech models (a few seconds - I'm not listening yet)...")
        stt = build_stt(voice, download_root=settings.models_dir / "whisper",
                        extra_vocabulary=extra_vocabulary(settings))
        vad = load_vad(voice.vad)
        speaker = build_speaker(settings, cancel)
        wake = None if push_to_talk else WakeWordDetector(voice.wake_word_model, voice.wake_word_threshold)
    except VoiceUnavailable as exc:
        print(f"Voice mode is unavailable: {exc}.\nRun `{how_to_run('--text')}` to type commands instead.")
        return 1

    io = VoiceIO(mic, speaker, stt, voice, status=status, vad=vad)
    if voice.barge_in:
        from app.voice.bargein import BargeInConfig, BargeInMonitor, EchoReference

        # The neural voices report what they play, so "stop" can be told from Jarvis's own echo; with the
        # Windows SAPI voice only "Hey Jarvis" interrupts.
        reference = EchoReference() if hasattr(speaker, "tap") else None
        if reference is not None:
            speaker.tap = reference.push
        io.barge_in = BargeInMonitor(mic, reference, transcribe=stt.transcribe, wake=wake,
                                     wake_threshold=voice.wake_word_threshold,
                                     config=BargeInConfig(ratio=voice.barge_in_ratio), sample_rate=mic.sample_rate)
    reporter = ConsoleReporter()
    multitask = settings.agent.background_tasks
    broker = ConfirmationBroker() if multitask else None
    from app.remote import RoutingConfirmer, start_telegram

    routing = RoutingConfirmer(broker if multitask else VoiceConfirmer(io))
    agent = build_agent(settings, routing, cancel, stop_hooks=stop_hooks)
    bridge = start_telegram(settings, agent, routing, organizer_of(agent))
    if bridge is not None and stop_hooks is not None:
        stop_hooks.hooks.append(bridge.cancel_questions)
    runner = TaskRunner(agent, settings.agent.max_background_tasks) if multitask else None
    assistant = VoiceAssistant(agent, io, wake, settings.agent.name, voice.wake_chime,
                               conversation=voice.conversation_mode, idle_sleep_s=voice.idle_sleep_s,
                               runner=runner, broker=broker,
                               background_after_s=settings.agent.background_after_s,
                               classifier=agent.classify_overheard if agent.classifier is not None else None,
                               organizer=organizer_of(agent), listening=voice.listening,
                               verify_wake=voice.verify_wake)
    if bridge is not None:
        bridge.on_sleep = assistant.request_sleep  # "go to sleep" from the phone stops the listening here
    if stop_hooks is not None:
        stop_hooks.hooks.append(speaker.stop)
        if broker is not None:
            stop_hooks.hooks.append(broker.cancel_all)

    def listener(event: str, data: dict[str, Any]) -> None:
        reporter(event, data)
        assistant.on_agent_event(event, data)

    agent.listener = listener
    print(f"{settings.agent.name} voice mode - model: {agent.llm.describe()}; "
          f"speech: {stt.describe()}; detection: {'silero' if vad is not None else 'loudness'}. Ctrl+C to quit.")
    if wake is not None:
        print(f'Say "{settings.agent.wake_word.title()}" clearly, wait for the beep, then say your request.')
        if voice.conversation_mode:
            print('It stays awake for more requests until you say "OK Jarvis, go to sleep". "Jarvis, goodbye" quits.')
    if multitask:
        print('Slow requests continue in the background. Ask "what are you doing?", or say "cancel the second one" '
              'or "stop everything".')
    try:
        assistant.run()
    except KeyboardInterrupt:
        print()
    finally:
        speaker.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jarvis", description="JARVIS - voice-controlled computer agent")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--text", action="store_true", help="type commands instead of speaking")
    mode.add_argument("--once", metavar="REQUEST", help="run a single text request and exit")
    mode.add_argument("--push-to-talk", action="store_true", help="voice mode without the wake word")
    mode.add_argument("--check", action="store_true", help="check configuration, credentials and devices")
    mode.add_argument("--connect", choices=["google", "google-readonly", "google-disconnect", "telegram",
                                            "telegram-disconnect"],
                      help="sign in to Google once for Gmail, YouTube, Contacts and Calendar; or pair your phone's "
                           "Telegram (see docs/GETTING_STARTED.md)")
    mode.add_argument("--mic-test", action="store_true",
                      help="speak a few phrases and see exactly what Jarvis hears (levels, speech detection, transcript)")
    mode.add_argument("--setup-voice", action="store_true",
                      help="download the natural Piper voice (about 60 MB, once)")
    mode.add_argument("--login", action="store_true",
                      help="sign in to the license server with the username and password from your administrator")
    mode.add_argument("--logout", action="store_true", help="sign this device out of the license server")
    mode.add_argument("--set-key", action="store_true",
                      help="paste your own AI key (a free Groq key); it is kept encrypted on this PC")
    mode.add_argument("--add-key", action="store_true",
                      help="add another free AI key (Cerebras, Gemini, OpenRouter): used when the first is busy")
    mode.add_argument("--eval", choices=["offline", "live"],
                      help="accuracy scorecard: offline = phrase checks (no API); live = the real model with stub tools")
    parser.add_argument("--cases", metavar="IDS",
                        help="with --eval live: comma-separated case ids, or 'all' (default: the standard set)")
    parser.add_argument("--config", help="path to a settings YAML file")
    parser.add_argument("--verbose", "-v", action="store_true", help="show the log on the console")
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    settings = load_settings(args.config)
    from app import apikeys

    apikeys.load_saved(settings)
    if settings.llm.provider == "anthropic" and not args.check:
        # The SDK import takes several seconds; overlap it with model loading / the user typing.
        threading.Thread(target=importlib.import_module, args=("anthropic",), daemon=True).start()
    setup_logging(settings.logging.level, settings.log_dir, console_level="INFO" if args.verbose else None)

    if args.check:
        from app.diagnostics import run_diagnostics

        return run_diagnostics(settings)

    from app import licensing

    if args.login:
        return licensing.run_login(settings)
    if args.logout:
        return licensing.run_logout(settings)
    if args.set_key:
        return apikeys.run_set_key(settings)
    if args.add_key:
        return apikeys.run_add_key(settings)
    if args.setup_voice:
        return run_setup_voice(settings)

    # Everything below uses Jarvis itself, so it needs a valid sign-in when licensing is on.
    try:
        guard = licensing.start_license(settings)
    except licensing.AccessDenied as exc:
        print(exc)
        return 2
    # First start of a copy given to someone else: no AI key yet, so ask for theirs.
    if not apikeys.has_key(settings) and sys.stdin is not None and sys.stdin.isatty():
        if not apikeys.ask_for_key(settings):
            print(f"Jarvis needs an AI key to work. Start it again to paste one (or run {how_to_run('--set-key')}).")
            return 2

    if args.connect:
        from app.integrations.connect import run_connect

        return run_connect(settings, args.connect)

    if args.mic_test:
        from app.diagnostics import run_mic_test

        return run_mic_test(settings)

    if args.eval == "offline":
        from app.eval.offline import run_offline

        return 1 if run_offline(settings) else 0
    if args.eval == "live":
        from app.eval.live import run_live

        return run_live(settings, args.cases)

    cancel = CancelToken()
    stop_hooks = StopHooks(cancel)
    kill_switch = KillSwitch(settings.security.kill_switch_hotkey, on_trigger=stop_hooks)
    if kill_switch.start():
        print(f"Kill switch armed: {settings.security.kill_switch_hotkey.upper()} stops any running task.")
    if guard is not None and not args.once:
        guard.start(lambda message: access_withdrawn(message, stop_hooks))
    try:
        if args.text or args.once:
            code = run_text(settings, cancel, args.once, stop_hooks)
        else:
            code = run_voice(settings, cancel, args.push_to_talk, stop_hooks)
        return 3 if _access_lost.is_set() else code
    finally:
        kill_switch.stop()
        if guard is not None:
            guard.stop()
        for timer in _forced_exit:      # shut down cleanly after all: the message can stay on screen
            timer.cancel()


_access_lost = threading.Event()
_forced_exit: list[threading.Timer] = []


def access_withdrawn(message: str, stop_hooks: StopHooks) -> None:
    """The license server withdrew access while Jarvis was running: stop everything and quit."""
    import _thread
    import os

    _access_lost.set()
    print(f"\n{message}\nJarvis is closing.", flush=True)    # os._exit below skips flushing
    stop_hooks()
    _thread.interrupt_main()          # ends voice mode cleanly (KeyboardInterrupt in the main loop)
    # A blocked input() in text mode may not notice; make sure the process ends anyway.
    timer = threading.Timer(5.0, lambda: os._exit(3))
    _forced_exit.append(timer)
    timer.start()


if __name__ == "__main__":
    sys.exit(main())
