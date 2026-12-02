# JARVIS: Voice-Controlled AI Desktop Agent for Windows

Say **"Hey Jarvis"**, ask for something in plain English, and Jarvis does it on your PC. It opens and drives apps, types and clicks through Windows UI Automation, reads the screen with a vision model, edits Word, Excel and PowerPoint files, runs your routines, and answers out loud.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Windows](https://img.shields.io/badge/Windows-10%20%7C%2011-0078D6?logo=windows&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-3%2C900%2B_tests-0A9EDC?logo=pytest&logoColor=white)

> **About this repository.** This is the public source release of JARVIS **v0.6.1** (November 2026). Jarvis was built locally and published here as a release, so this repository doesn't include the earlier development history. The license server that signs in shared copies is a separate component: [jarvis-license-server](https://github.com/karrisubhash/jarvis-license-server).

## What it can do

| Area | Examples |
|---|---|
| **Desktop** | Launch any installed app, focus windows, type into fields, select, toggle and click controls (UI Automation), keyboard, mouse, clipboard |
| **Screen vision** | Take a screenshot and ask a vision model what is on screen or where to click |
| **Browser** | Tabs and windows, navigation, web search, YouTube |
| **Files and terminal** | Find, open, move and read files; run terminal commands |
| **Office documents** | Read and write `.docx`, `.xlsx` and `.pptx` without Office installed (OOXML); read PDFs; long files are read in pages |
| **System** | Volume, brightness, Wi-Fi, Bluetooth, sleep, restart and shutdown |
| **Messaging and calendar** | WhatsApp through UI automation; Gmail and Google Calendar through OAuth |
| **Everyday** | Weather, world clock, currency, calculator, news briefing, notes, lists, reminders, routines (your own voice macros), and long-term memory (up to 300 notes, the relevant ones recalled per request) |
| **From your phone** | Send requests through your own Telegram bot; Yes/No questions and reminders arrive there; "send me my resume" |
| **Quick facts** | Word definitions, Wikipedia summaries and live share, index, crypto and commodity prices from free, keyless services |

## Architecture

```mermaid
flowchart LR
    MIC["Microphone<br/>16 kHz stream"] --> WW["Wake word<br/>openWakeWord: hey jarvis"]
    WW --> VAD["Voice activity detection<br/>Silero"]
    VAD --> STT["Speech-to-text<br/>Whisper on Groq<br/>local faster-whisper fallback"]
    STT --> R{"Router"}
    R -->|"common requests"| Q["Quick commands<br/>no LLM call"]
    R -->|"everything else"| A["LLM agent loop<br/>up to 20 steps"]
    A <--> LLM[("Provider chain<br/>Groq, Gemini, Cerebras<br/>Claude or Ollama optional")]
    A --> TM["Tool manager<br/>validate, permission, confirm,<br/>execute, observe"]
    Q --> TM
    TM --> T["36 tools<br/>desktop, browser, files, terminal,<br/>Office, system, WhatsApp, email, vision"]
    T -->|"observation"| A
    A --> TTS["Text-to-speech<br/>Piper, edge-tts, Windows SAPI"]
    TTS -.->|"barge-in: stop / hey jarvis"| VAD
```

**Wake word → VAD → Whisper → LLM agent → tool validation → tool execution → TTS.** Every tool call passes through the same tool manager. The model proposes a call, a Pydantic schema validates its arguments, a deterministic permission policy decides the risk level, risky actions wait for your spoken confirmation, and the result goes back to the model as an observation.

## Key engineering decisions

- **The safety layer is code, not prompt.** Validation, permission levels and confirmation run outside the model, so a confused or injected model output can't skip them. A global emergency-stop hotkey cancels whatever is running.
- **Not everything needs an LLM.** Common single-step requests (time, volume, media, calculator, and so on) are answered by quick commands. For the rest, tool routing sends the model only the tools the request is likely to need, which cuts tokens and wrong tool picks.
- **Built on free tiers.** The provider chain falls back from Groq to Gemini to Cerebras when a service is rate-limited. Speech-to-text falls back to a turbo cloud model, then to local faster-whisper.
- **Echo-aware voice loop.** Wake-word thresholds were measured against speaker-to-microphone echo so Jarvis doesn't wake itself up, and you can interrupt it mid-sentence.
- **Reliable typing.** Text longer than 150 characters is pasted through the clipboard instead of typed key by key, and the clipboard is checked first so files or images on it aren't overwritten.
- **Secrets never reach the logs.** Log lines and audit records pass through a redaction layer for API keys, tokens and private keys.
- **Measured accuracy.** An offline evaluation (no model, no network, nothing touches the desktop) and a live evaluation (the real model with harmless stub tools) track routing and tool-choice accuracy.

## Getting started

Requirements: Windows 10 or 11, Python 3.10+, a microphone, and a free [Groq API key](https://console.groq.com/keys).

```powershell
git clone https://github.com/karrisubhash/jarvis
cd jarvis
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env               # then put your GROQ_API_KEY in .env
python -m app.main --setup-voice     # downloads the speech models once
python -m app.main --check           # checks configuration, credentials and devices
python -m app.main --text            # type requests instead of speaking
python -m app.main                   # voice mode: say "Hey Jarvis"
```

Other modes: `--push-to-talk` (voice without the wake word), `--once "REQUEST"` (one request, then exit), `--mic-test`, and `--connect google` (Gmail, YouTube, Contacts and Calendar via OAuth). Settings live in [`app/config/settings.yaml`](app/config/settings.yaml). The full guide is [`docs/GETTING_STARTED.md`](docs/GETTING_STARTED.md).

## Testing

```powershell
pytest -m "not desktop"              # fast suite: no desktop, network or API keys needed
pytest -m desktop                    # live desktop harness (drives real apps such as Notepad and Chrome)
python -m app.main --eval offline    # routing and tool-choice accuracy, no model calls
python -m app.main --eval live       # the same checks against the real model, with stub tools
```

## Distribution and licensing

[`packaging/build.py`](packaging/build.py) builds a download with `Jarvis.exe` and no source files (PyInstaller, speech models included). Copies given to other people sign in to the [license server](https://github.com/karrisubhash/jarvis-license-server), a FastAPI app on Render with Supabase Postgres, so access can be granted or revoked per user. Each person uses their own free AI key, and none is shipped in the build.

## Project structure

```
app/
  agent/          agent loop, quick commands, tool routing, tool manager, task state
  llm/            provider interface, fallback chain, Groq/Gemini/Cerebras (OpenAI-compatible), Claude, Ollama
  voice/          microphone, wake word, VAD, speech-to-text, Piper/edge-tts/SAPI voices, barge-in
  tools/          the 36 tools (desktop, browser, files, terminal, Office, system, WhatsApp, email, ...)
  security/       permission policy, risk levels, emergency-stop hotkey
  observability/  logging and secret redaction
  integrations/   Google OAuth (PKCE), contacts
  eval/           offline and live accuracy checks
  config/         settings.yaml and its loader
packaging/        build script for the Windows download
tests/            pytest suite and fixtures
docs/             design document and user guides
```

Section references in code comments (for example `README §13`) point to the original design document, now [`docs/DESIGN.md`](docs/DESIGN.md).

## Limitations

- Windows only, because it relies on UI Automation, COM and the Windows audio stack.
- Free API tiers have rate limits. Jarvis falls back across providers, but long multi-app tasks can still slow down.
- Voice recognition is tuned for English.
