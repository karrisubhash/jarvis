"""Configuration: behaviour lives in settings.yaml, secrets live in .env / the OS (README §32, §72)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = Path(__file__).with_name("settings.yaml")
# The packaged app (Jarvis.exe, built by packaging/build.py) keeps data, logs and .env in
# %LOCALAPPDATA%\Jarvis: its own folder is replaced by updates and may not be writable.
FROZEN = bool(getattr(sys, "frozen", False))
USER_ROOT = (Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "Jarvis"
             if FROZEN else PROJECT_ROOT)


def how_to_run(arguments: str) -> str:
    """The command a user types to run Jarvis with these arguments."""
    return f"Jarvis.exe {arguments}" if FROZEN else f"python -m app.main {arguments}"


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AgentSettings(_Section):
    name: str = "Jarvis"
    wake_word: str = "hey jarvis"
    personality: str = "Professional, concise and calm, with a light futuristic-assistant tone."
    # Hard cap on LLM round-trips per request, so a confused model can't loop forever.
    max_steps: int = Field(8, ge=1, le=50)
    # The conversation is append-only; it is started fresh when it grows past this
    # many messages or after this long without a request (README §28).
    max_history_messages: int = Field(40, ge=4)
    idle_reset_minutes: float = Field(10, gt=0)
    # Handle simple requests ("open WhatsApp", "volume 30", "what time is it") with fixed
    # patterns instead of the language model: instant, offline and free of API limits.
    quick_commands: bool = True
    # Several requests at once: a request that takes a while runs in the background while
    # Jarvis keeps listening, and independent tool calls inside one request run in parallel.
    background_tasks: bool = True
    max_background_tasks: int = Field(3, ge=1, le=8)
    # A request still running after this long is moved to the background and Jarvis says so.
    background_after_s: float = Field(6.0, ge=1)
    parallel_tools: bool = True
    # Send the model only the tools a request is likely to need (the big groups - web, files,
    # terminal, screen - load on keywords or on request). Cuts ~1,000 tokens per model call,
    # which matters on free tiers. Ignored for Claude, whose tool list is kept fixed for caching.
    tool_routing: bool = True


class VoiceSettings(_Section):
    # Whisper language code. Indian-English speech works with "en".
    language: str = "en"
    wake_word_model: str = "hey_jarvis"
    wake_word_threshold: float = Field(0.5, gt=0, lt=1)
    wake_chime: bool = True
    stt_model: str = "base.en"
    stt_device: str = "cpu"
    stt_compute_type: str = "int8"
    # Speech recognition engine. "auto" = Whisper large-v3-turbo on Groq (needs GROQ_API_KEY),
    # falling back to the local model when offline or rate-limited; "cloud" and "local" force one.
    stt_engine: Literal["auto", "cloud", "local"] = "auto"
    stt_cloud_model: str = "whisper-large-v3"
    # Used for a clip when the main model is rate-limited ("" = none). Each Groq model has its own allowance.
    stt_cloud_fallback_model: str = ""
    stt_cloud_timeout_s: float = Field(8.0, gt=0)
    # Names Whisper should spell correctly (apps, people, services). Plain words, not sentences.
    vocabulary: list[str] = Field(default_factory=lambda: [
        "Jarvis", "WhatsApp", "VS Code", "Chrome", "YouTube", "Spotify", "LeetCode", "GitHub",
        "Claude Code", "Notepad", "Excel", "PowerPoint", "Wi-Fi", "Bluetooth"])
    # Misheard word -> what was meant. Whole-word, case-insensitive. Add your own as you notice them.
    corrections: dict[str, str] = Field(default_factory=dict)
    # Voice activity detection: "silero" (neural, ignores fans and keyboard noise) or "energy".
    vad: Literal["silero", "energy"] = "silero"
    vad_start: float = Field(0.5, gt=0, lt=1)
    vad_end: float = Field(0.3, gt=0, lt=1)
    # Substring of an installed SAPI voice name ("Zira", "David"); empty = system default.
    tts_voice: str = ""
    tts_rate: int = Field(1, ge=-10, le=10)
    sample_rate: int = 16000
    input_device: int | str | None = None
    listen_timeout_s: float = 6.0
    silence_ms: int = 700
    # When what was heard ends mid-sentence ("send a message to", "and"), wait this long for the
    # rest instead of acting on half a request (0 = never wait).
    continue_wait_s: float = Field(1.6, ge=0)
    max_utterance_s: float = 15.0
    # Conversation mode treats speech as meant for Jarvis only for this long after Jarvis finished
    # speaking (longer after a question Jarvis asked), or when it says "Jarvis". Anything else is
    # overheard: filtered locally, then checked by a tiny model call, and ignored unless it is a request.
    followup_window_s: float = Field(20.0, ge=0)
    followup_question_window_s: float = Field(40.0, ge=0)
    overheard_check: bool = True
    # How much of what is heard while awake counts as a request:
    #   strict   - only right after the wake word or a reply, or when it says "Jarvis"; the rest is checked
    #   balanced - as strict, but an unmistakable command ("open ...", "send ...") during a conversation is
    #              taken at its word (default)
    #   open     - everything heard while awake is a request (put Jarvis to sleep when the TV is on)
    listening: Literal["strict", "balanced", "open"] = "balanced"
    # A "Hey Jarvis" that the wake-word model scores too low is confirmed by transcribing the last moment of audio.
    verify_wake: bool = True
    # Barge-in: while Jarvis talks, "stop" / "wait" / "enough" silences it and "Hey Jarvis" or "Jarvis, ..."
    # makes it stop and listen. `barge_in_ratio`: how much louder than Jarvis's own echo a voice must be to be
    # checked (raise it if Jarvis cuts itself off, lower it if "stop" isn't noticed).
    barge_in: bool = True
    barge_in_ratio: float = Field(3.0, ge=1.2, le=10.0)
    # Speech engine: "edge" = Microsoft's neural voices (free, needs the internet; the Marvel-Jarvis-like
    # British voice), "piper" = natural neural voice (offline; needs `python -m app.main --setup-voice` once),
    # "sapi" = the Windows voice. Each falls back to the next (edge -> piper -> sapi) by itself.
    tts_engine: Literal["edge", "piper", "sapi"] = "edge"
    # The voice for "edge": jarvis, friday, siri, siri_uk, indian, indian_female... or a voice id such as
    # en-GB-RyanNeural. Say "change your voice to Siri" to switch; the choice is remembered.
    persona: str = "jarvis"
    speech_rate: int = Field(0, ge=-50, le=50)    # percent faster (+) or slower (-) than the voice's usual pace
    piper_voice: str = "en_GB-alan-medium"
    # After "Hey Jarvis", keep listening for more requests until told "go to sleep".
    conversation_mode: bool = True
    # In conversation mode, go back to sleep after this many seconds without speech (0 = never).
    idle_sleep_s: float = Field(600, ge=0)


class AnthropicSettings(_Section):
    model: str = "claude-opus-5-5"
    # Voice commands are latency-sensitive; raise to "medium" for harder multi-step work.
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"
    max_tokens: int = 16000
    timeout_s: float = 60
    # Server-side refusal fallback: a request declined by a safety classifier is
    # retried on Anthropic's recommended fallback model instead of failing.
    refusal_fallback: bool = True


class OllamaSettings(_Section):
    base_url: str = "http://localhost:11434"
    model: str = "qwen3:8b"
    timeout_s: float = 120


class OpenAICompatSettings(_Section):
    """A service that speaks the OpenAI Chat Completions API. The key is read from the
    environment variable named by `api_key_env` - put it in .env, never in the YAML."""

    base_url: str = ""
    model: str = ""
    api_key_env: str = ""
    max_tokens: int = 4096
    temperature: float = Field(0.3, ge=0, le=2)
    timeout_s: float = 60
    # Extra request fields this service understands, e.g. {"reasoning_effort": "low"}.
    extra_body: dict[str, Any] = Field(default_factory=dict)
    # Models to switch to when `model` is rate-limited. Free tiers limit each model separately.
    fallback_models: list[str] = Field(default_factory=list)
    # Only the last N requests (with their tool calls) are sent; 0 = the whole conversation.
    # Every token sent counts against per-minute limits.
    max_history_turns: int = Field(0, ge=0)
    # Send the model's own reasoning back with its earlier turns. gpt-oss on Groq needs it
    # (without it, answers degrade from the second turn); other services may reject the field.
    replay_reasoning: bool = False
    # Earlier requests are sent as just what was asked and answered (no tool calls, tool results
    # or reasoning): follow-ups still make sense, and every call is far cheaper. Only the request
    # in progress keeps its full tool exchange.
    compact_history: bool = True
    # Turn tool calls this service didn't make itself (another model's, or a quick command's) into
    # plain text. Gemini refuses foreign tool calls that lack its own "thought signature".
    flatten_foreign_calls: bool = False
    # Let optional tool parameters be null in the schema sent to the service. Groq checks every
    # tool call against the schema and fails the whole request when gpt-oss writes "project": null
    # for a parameter typed as a plain string. Off elsewhere: Gemini refuses `anyOf` with null, and
    # type lists such as ["string", "null"] have only been tried against Groq.
    nullable_optionals: bool = False


class GroqSettings(OpenAICompatSettings):
    # Free tier, no credit card: https://console.groq.com/keys. The free tier allows
    # 8000 tokens per minute per model, and one call is about 1,500-3,000 tokens.
    base_url: str = "https://api.groq.com/openai/v1"
    model: str = "openai/gpt-oss-120b"
    api_key_env: str = "GROQ_API_KEY"
    extra_body: dict[str, Any] = Field(default_factory=lambda: {"reasoning_effort": "low"})
    fallback_models: list[str] = Field(default_factory=lambda: ["openai/gpt-oss-20b"])
    max_history_turns: int = Field(4, ge=0)
    replay_reasoning: bool = True
    timeout_s: float = 20  # a call takes ~1 s; waiting longer than this only delays the fallback
    nullable_optionals: bool = True


class GeminiSettings(OpenAICompatSettings):
    # Free tier: https://aistudio.google.com/apikey
    base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    # Rolling aliases: Google retires numbered versions (2.5 Flash was closed to new users
    # by November 2026), the "-latest" names follow the current models. Flash-Lite first:
    # on 2026-11-08 it answered in ~2 s while free-tier Flash timed out under "high demand".
    model: str = "gemini-flash-lite-latest"
    api_key_env: str = "GEMINI_API_KEY"
    extra_body: dict[str, Any] = Field(default_factory=lambda: {"reasoning_effort": "low"})
    fallback_models: list[str] = Field(default_factory=lambda: ["gemini-flash-latest"])
    max_history_turns: int = Field(4, ge=0)
    timeout_s: float = 12  # answers take ~2 s; an overloaded free tier can hang - fail over instead
    flatten_foreign_calls: bool = True


class CerebrasSettings(OpenAICompatSettings):
    # Free tier: https://cloud.cerebras.ai (runs the same gpt-oss-120b model as Groq).
    base_url: str = "https://api.cerebras.ai/v1"
    model: str = "gpt-oss-120b"
    api_key_env: str = "CEREBRAS_API_KEY"
    extra_body: dict[str, Any] = Field(default_factory=lambda: {"reasoning_effort": "low"})
    max_history_turns: int = Field(4, ge=0)


class OpenRouterSettings(OpenAICompatSettings):
    # One key for many models: https://openrouter.ai/keys. Models ending in ":free" cost nothing
    # (limits apply and the free list changes, so check https://openrouter.ai/models?max_price=0).
    base_url: str = "https://openrouter.ai/api/v1"
    model: str = "nvidia/nemotron-3-ultra-550b-a55b:free"   # tested live 2026-11-18; free slugs change
    api_key_env: str = "OPENROUTER_API_KEY"
    max_history_turns: int = Field(4, ge=0)


ProviderName = Literal["anthropic", "groq", "gemini", "cerebras", "openrouter", "ollama"]


class LLMSettings(_Section):
    provider: ProviderName = "anthropic"
    # Tried in order when the main provider is rate-limited or unreachable. Only services
    # with a key in .env are used, so listing one you haven't set up costs nothing.
    fallback_providers: list[ProviderName] = Field(default_factory=lambda: ["cerebras", "gemini", "openrouter"])
    anthropic: AnthropicSettings = Field(default_factory=AnthropicSettings)
    groq: GroqSettings = Field(default_factory=GroqSettings)
    gemini: GeminiSettings = Field(default_factory=GeminiSettings)
    cerebras: CerebrasSettings = Field(default_factory=CerebrasSettings)
    openrouter: OpenRouterSettings = Field(default_factory=OpenRouterSettings)
    ollama: OllamaSettings = Field(default_factory=OllamaSettings)


class SecuritySettings(_Section):
    # Highest risk level that runs without asking: 0 = read-only, 1 = low-risk, 2 = sensitive.
    # Level 3 (destructive) always asks and level 4 (restricted) is always blocked,
    # whatever this says (README §30).
    auto_approve_max_risk: int = Field(1, ge=0, le=2)
    # Per-tool policy: allow | confirm | block. "allow" cannot bypass levels 3-4.
    tool_overrides: dict[str, Literal["allow", "confirm", "block"]] = Field(default_factory=dict)
    kill_switch_hotkey: str = "ctrl+alt+j"


class AppEntry(_Section):
    # How Jarvis names the app in replies; defaults to the catalog key in Title Case.
    display_name: str | None = None
    aliases: list[str] = Field(default_factory=list)
    # Launch candidates, tried in order: absolute paths (env vars expanded),
    # executables on PATH, or URIs such as "ms-settings:".
    launch: list[str] = Field(default_factory=list)
    # Process names used to verify the app started and to find it when closing.
    processes: list[str] = Field(default_factory=list)
    # "sensitive" apps (system tools) need confirmation before opening.
    risk: Literal["low", "sensitive"] = "low"


class ApplicationToolSettings(_Section):
    verify_timeout_s: float = 10
    close_timeout_s: float = 6
    protected_processes: list[str] = Field(default_factory=list)
    catalog: dict[str, AppEntry] = Field(default_factory=dict)


class KeyboardToolSettings(_Section):
    # Never typed into (process names): typing there would run commands or handle
    # credentials. Console and terminal windows are also refused by window type.
    blocked_apps: list[str] = Field(default_factory=lambda: [
        "cmd.exe", "powershell.exe", "pwsh.exe", "windowsterminal.exe", "wt.exe", "conhost.exe",
        "openconsole.exe", "bash.exe", "wsl.exe", "mintty.exe", "putty.exe", "regedit.exe", "mmc.exe",
        "taskmgr.exe", "credentialuibroker.exe", "consent.exe", "logonui.exe", "lockapp.exe",
        "keepass.exe", "keepassxc.exe", "1password.exe", "bitwarden.exe",
    ])
    # Apps with a built-in terminal, where typed text could end up as a command:
    # any typing there needs confirmation.
    confirm_apps: list[str] = Field(default_factory=lambda: [
        "code.exe", "cursor.exe", "windsurf.exe", "devenv.exe", "idea64.exe", "pycharm64.exe",
        "webstorm64.exe", "rider64.exe", "clion64.exe", "goland64.exe", "studio64.exe",
    ])
    # Typing runs at about 30 characters a second, so 3000 characters take about 100 s.
    max_text_length: int = Field(3000, ge=1, le=5000)


class WebToolSettings(_Section):
    search_url: str = "https://www.google.com/search?q={query}"


class VisionSettings(_Section):
    # `screen look`: a screenshot goes to a free online vision model when reading a window's controls
    # isn't enough. Entries are "<service>:<model>" for services set up under `llm` (gemini, openrouter);
    # ones whose API key isn't set are skipped. Free model names change: edit this list if one disappears.
    enabled: bool = True
    models: list[str] = Field(default_factory=lambda: [
        "gemini:gemini-flash-lite-latest", "gemini:gemini-flash-latest",
        "openrouter:nvidia/nemotron-3.5-super-vl:free", "openrouter:google/gemma-4-31b-it:free"])
    timeout_s: float = 30


class ToolSettings(_Section):
    default_timeout_s: float = 30
    applications: ApplicationToolSettings = Field(default_factory=ApplicationToolSettings)
    keyboard: KeyboardToolSettings = Field(default_factory=KeyboardToolSettings)
    web: WebToolSettings = Field(default_factory=WebToolSettings)
    vision: VisionSettings = Field(default_factory=VisionSettings)


class GoogleSettings(_Section):
    # Gmail, YouTube and Google Contacts share one sign-in: `python -m app.main --connect google`.
    # Both files live in data/jarvis_secrets, which the file and terminal tools refuse to read.
    client_file: str = "data/jarvis_secrets/google_client.json"
    token_file: str = "data/jarvis_secrets/google_token.json"


class WhatsAppSettings(_Section):
    # Added in front of numbers given without one ("98765 43210"). India = "91".
    default_country_code: str = Field("91", pattern=r"^\d{0,4}$")
    # Seconds to wait for the WhatsApp window before pressing Enter to send.
    open_wait_s: float = Field(6.0, ge=1, le=30)


class ProfileSettings(_Section):
    linkedin: str = ""     # your profile address, e.g. https://www.linkedin.com/in/yourname (blank = "me")
    instagram: str = ""    # your username
    youtube: str = ""      # your channel handle, e.g. @yourname


class TelegramSettings(_Section):
    # Use Jarvis from your phone: `python -m app.main --connect telegram` pairs your own bot (free).
    enabled: bool = True                 # answer the paired chat while Jarvis runs (when one is paired)
    notify_reminders: bool = True        # send timers, alarms and reminders to the phone too
    max_message_age_s: float = Field(120.0, ge=10, le=3600)  # older messages (PC was off) are not acted on
    confirm_timeout_s: float = Field(120.0, ge=10, le=600)   # an unanswered Yes/No question counts as no


class IntegrationSettings(_Section):
    google: GoogleSettings = Field(default_factory=GoogleSettings)
    telegram: TelegramSettings = Field(default_factory=TelegramSettings)
    whatsapp: WhatsAppSettings = Field(default_factory=WhatsAppSettings)
    profiles: ProfileSettings = Field(default_factory=ProfileSettings)
    # Names -> numbers and addresses you tell Jarvis ("remember that Chandu's number is ...").
    contacts_file: str = "data/jarvis_secrets/contacts.yaml"


class LicenseSettings(_Section):
    # Copies given to other people sign in to a license server, where the administrator decides
    # who may use them (license_server/README.md). Off = no sign-in.
    enabled: bool = False
    server_url: str = ""
    # How often to check in while running; the server's own value wins when it sends one.
    check_interval_s: float = Field(300, ge=60, le=3600)
    # Keep working this long after the last successful check-in when the server can't be reached.
    offline_grace_hours: float = Field(12, ge=0)
    # The free server sleeps when idle and takes a while to wake up.
    timeout_s: float = Field(30, gt=0)


class LoggingSettings(_Section):
    level: str = "INFO"
    directory: str = "logs"
    audit_file: str = "audit.jsonl"


class Settings(_Section):
    agent: AgentSettings = Field(default_factory=AgentSettings)
    voice: VoiceSettings = Field(default_factory=VoiceSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    security: SecuritySettings = Field(default_factory=SecuritySettings)
    tools: ToolSettings = Field(default_factory=ToolSettings)
    integrations: IntegrationSettings = Field(default_factory=IntegrationSettings)
    license: LicenseSettings = Field(default_factory=LicenseSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)

    def resolve_path(self, relative: str) -> Path:
        path = Path(relative)
        return path if path.is_absolute() else USER_ROOT / path

    @property
    def log_dir(self) -> Path:
        return self.resolve_path(self.logging.directory)

    @property
    def data_dir(self) -> Path:
        return USER_ROOT / "data"

    @property
    def models_dir(self) -> Path:
        """Speech models: shipped inside the packaged app, else downloaded into data/models."""
        bundled = Path(getattr(sys, "_MEIPASS", "")) / "models"
        return bundled if FROZEN and bundled.is_dir() else self.data_dir / "models"


# Personal values (contact names in voice.vocabulary / voice.corrections, your profile links) live
# here, outside git, so the shared settings.yaml stays generic. Nested keys merge; lists replace.
LOCAL_SETTINGS_PATH = USER_ROOT / "data" / "settings.local.yaml"


def _merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for k, v in override.items():
        merged[k] = _merge(merged[k], v) if isinstance(v, dict) and isinstance(merged.get(k), dict) else v
    return merged


def load_settings(path: str | Path | None = None) -> Settings:
    """Load settings.yaml (or $JARVIS_CONFIG, or an explicit path) and the .env file.

    Without an explicit path, data/settings.local.yaml (if present) is layered on top."""
    load_dotenv(USER_ROOT / ".env")
    config_path = Path(path or os.environ.get("JARVIS_CONFIG") or DEFAULT_CONFIG_PATH)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if path is None and LOCAL_SETTINGS_PATH.is_file():
        raw = _merge(raw, yaml.safe_load(LOCAL_SETTINGS_PATH.read_text(encoding="utf-8")) or {})
    return Settings.model_validate(raw)
