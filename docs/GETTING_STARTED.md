# Getting started with JARVIS

`Readme.md` is the full specification. This page covers what is built so far and how to run it.

## Status

The first milestone from the spec (§85) is implemented: **Voice → Brain → Tool → Observation → Response**.

| Spec area | State |
|---|---|
| Voice (§11-13) | Wake word (openWakeWord), **Whisper large-v3 speech recognition on Groq's free API with a local fallback**, **neural voice-activity detection (Silero)**, a natural offline voice (Piper) with Windows SAPI as fallback. |
| Agent loop, planning, replanning (§14-17) | Tool-calling loop with observations, step limit, task lifecycle (§38). **Several requests at once**: slow ones continue in the background while you give the next. |
| Tools (§18-24, §67) | Apps (`open_application`, `close_application`, `is_application_running`), keyboard (`type_text`, `press_keys`), system (`system_control`, `system_info`, `open_settings`), **web** (`web` search and page reading, `play_media`), **files** (`files`: list, read, write, find, copy, move, delete to the Recycle Bin), **terminal** (`run_command`, `claude_code`), **screen** (`screen` reads and clicks any app's controls, `window`, `clipboard`), **accounts** (`email` Gmail, `youtube`, `whatsapp`, `social` LinkedIn/Instagram pages, `contacts`). |
| Security (§29-31, §53, §78) | Risk levels 0-4, permission policy in plain code, confirmations, kill switch, input validation. Credentials folders and system locations are off-limits to the file and terminal tools. |
| Observability (§40) | `logs/jarvis.log` and `logs/audit.jsonl`, with secrets redacted |
| LLM providers (§33) | Groq and Gemini (free tiers), Cerebras, Claude (paid credits), Ollama (local), behind one interface with automatic fallback |
| Memory (§27) | Long-term facts about you (name, home city, preferences) via the `memory` tool; short-term conversation context as before. |
| v0.6 | **Any app** (`screen` type / select / toggle / menu / wait / **look** with free vision), **browser** tabs and pages, **pc** (power, dark mode, screenshots, Wi-Fi, Bluetooth, Recycle Bin, slow PC, force quit), **document** (Word / Excel / PowerPoint files), **routines** (your own multi-step commands, on a schedule too), `chance`, currency, world clock. |
| v0.6.1 | **Interrupt while it talks**: "Hey Jarvis" (stop and listen) or "stop" / "wait" / "enough" (`voice.barge_in`). |
| v0.7.1 | **Use Jarvis from your phone** through your own Telegram bot (requests, Yes/No questions, reminders, "send me my resume / a screenshot"); open folders and files **by name** and **in VS Code**; several AI keys in Jarvis.exe. |
| v0.7 | **Google Calendar** (what's on, next meeting, add an event; in the morning briefing), **lookup** (word meanings, Wikipedia summaries, live share / index / crypto / gold prices), **PDFs** read, long documents and web pages read in pages, **memory** holds 300 notes. |
| Next | Local OCR, API, UI (see the spec's roadmap) |

## What's new in v0.7 (more capabilities, more capacity)

| Say | What happens |
|---|---|
| "What's on my calendar tomorrow?" / "What's my next meeting?" / "What's on this week?" | Reads your Google Calendar (primary calendar). |
| "Add a dentist appointment on Friday at 4 pm" | Adds it to your calendar: no guests, so nobody is invited or emailed. Jarvis never deletes events. |
| "Good morning" | The briefing now includes the rest of today's calendar events. |
| "What's the Infosys share price?" / "How is the Nifty doing?" / "Bitcoin price" / "Gold rate" | Live price and today's change (Yahoo Finance's public data, no key). "Infosys NSE" picks a listing; indices are given in points. |
| "What does ubiquitous mean?" / "Tell me about photosynthesis from Wikipedia" | A dictionary definition or a Wikipedia summary, faster than a web search. Ambiguous names ("Mercury") take the main article and name the others. |
| "Read the PDF in my Downloads" / "Summarise rental agreement.pdf" | PDFs are read now (with page numbers). Password-protected and scanned PDFs get a plain explanation. |
| "Read the rest" (after a long document or web page) | Long files and pages are read in chunks, so the whole thing can be summarised, not just its first page. |
| "Remember that my sister's birthday is on 4 March" ... weeks later: "When is my sister's birthday?" | Memory keeps 300 notes (was 20). The notes related to what you ask are given to the model with each request; it searches the rest when needed. |

**Calendar needs one more Google sign-in.** If you connected Google before v0.7: enable the **Google Calendar API** in your Google Cloud project (APIs & Services > Library), then run `python -m app.main --connect google` again and approve the calendar permission. Until then Jarvis says so when asked about your calendar. PDFs need the `pypdf` package (`pip install -r requirements.txt` installs it).

## What's new in v0.6.1 (interrupt Jarvis while it talks)

**"Hey Jarvis" while it's talking** stops it at once; it beeps and listens, so you can give the next request ("Hey Jarvis… open Chrome"). **"Stop"**, "wait", "enough", "quiet" or "Jarvis, stop" make it go quiet (and keep listening). Ctrl+Alt+J still stops everything.

How it tells you from its own voice (the microphone hears Jarvis through the speakers):
- The wake-word model keeps listening while Jarvis talks. On this laptop at full volume Jarvis's own speech scored at most 0.07, a "Hey Jarvis" over it up to 0.43 (the threshold is 0.25). A fainter score (0.1+) is double-checked by transcribing the last 2 s.
- The speaker reports what it plays, and Jarvis learns how loud its own echo comes back. A sound clearly louder than that (`voice.barge_in_ratio`, 3×), or any voice in Jarvis's pauses, is transcribed, and only a stop word Jarvis wasn't saying itself stops it. "Thank you" never does (Whisper invents it from noise).

Tuning, in `settings.yaml`: `voice.barge_in: false` turns it off. Raise `barge_in_ratio` if Jarvis ever cuts itself off; lower it (2.5) if "stop" is often missed. The log (`logs/jarvis.log`, "Barge-in") shows every check and the highest wake-word score while Jarvis spoke. **It works best with the volume below maximum or with headphones**: at 100% on laptop speakers Jarvis's echo is as loud as your voice, so "stop" is caught mostly in its pauses; "Hey Jarvis" is the reliable way.

**Measured live (2026-11-27, laptop speakers at 100%):** Jarvis never cut itself off in about ten long sentences, and the few checks its own echo caused were all correctly ignored. A stand-in "Hey Jarvis" from the Windows voice through the same speakers (harder than a real voice near the microphone) stopped it in 1 of 3 live tries and in the recorded test. **Not tested: your own voice.** Try "Hey Jarvis" and "stop" while it reads the news, and look for "Barge-in" in the log if it misses.

Technical: `app/voice/bargein.py` (EchoReference, BargeInMonitor), `VoiceIO.say` watches while speaking, `PiperSpeaker.tap` reports played audio, microphone frames carry their capture time. WebRTC echo cancellation (via the `livekit` package) was tried and removed only 4-6 dB of echo here while weakening "Hey Jarvis", so it isn't used.

## What's new in v0.6 (a personal robot: any app, the browser, the PC, documents, routines)

Restart Jarvis (or unzip the new `Jarvis-0.6` download) to pick it up. One small package was added: `tzdata` (time zones; in `requirements.txt`).

**It can work inside any app.** The `screen` tool used to read and click; now it also:
- **types into a named field** ("type Pune into the City box"; it never replaces a document's text, and never types into password fields), **chooses from lists and drop-downs** ("set Size to Large"), **switches checkboxes and toggles on or off**, walks **menus** ("File > Save as"), and **waits** for something to appear;
- **looks** at the screen: when an app shares nothing readable (images, video, games, WPS documents, remote desktops) it takes a screenshot of that window and asks a free vision model (Gemini, then OpenRouter's free models). Say "what's on my screen?", "read this error", "what does this chart show?". It works even when the app is behind other windows. The screenshot goes to Google or OpenRouter, and only when you ask about the screen; password managers and sign-in windows are never photographed. Models: `tools.vision` in `settings.yaml`.
- "Explain / translate / rewrite / summarise **this**": Jarvis copies the text you've selected (`clipboard selection`), then puts your clipboard back.
- Long text (letters, essays, emails) is **pasted in one go** instead of typed at 30 characters a second, and your clipboard text is put back. If you have a picture or files copied, it types instead so they aren't lost.

**The browser** (Chrome, Edge, Brave, Firefox): "new tab", "open youtube.com in a new tab", "close this tab" (or "the recent tab"), "switch to the Gmail tab", "go back", "refresh", "read this page", "what is this page about", "what tabs are open", "find pricing on this page", "zoom in", "bookmark this page", "reopen the closed tab", "open an incognito window", "show my downloads".

**The computer** (`pc`): "shut down the computer in 10 minutes", "restart the PC", "put the computer to sleep", "sign me out", "cancel the shutdown"; these always ask first, and Jarvis waits the time itself and then shuts down *without forcing*, so apps can still ask to save. "Take a screenshot (of this window) (and open it)" (saved in Pictures\Screenshots and copied), "turn on dark mode", "empty the recycle bin" (asks), "turn off Wi-Fi" / "turn Bluetooth on" / "is Bluetooth on", "what's my IP", "what Wi-Fi am I on", "why is my laptop so slow" (the busiest apps), "force quit Spotify" (asks), "set my wallpaper to ...".

**Documents** (`document`): "write a leave letter to my manager and save it as a Word document", "make an Excel sheet of my expenses: rent 8000, food 4000", "make a 5-slide presentation on climate change", "read me resume.docx on my desktop". Files are real .docx / .xlsx / .pptx (or .txt / .md / .csv) saved in Documents (or the folder you say) and opened in your default app (WPS Office here). Checked in WPS: all three open with no repair prompt. A spreadsheet with totals asks "Save changes?" when you close it, because WPS recalculates it.

**Routines** (`routine`): "create a routine called work mode: open VS Code, open gmail.com and set the volume to 30". Then just say **"work mode"** (or "run work mode", "start my work mode routine"). Each step runs as if you'd said it, with its usual confirmations; the run stops at the first step that fails, and "stop" stops it. "Run work mode every weekday at 9 AM" schedules it (Jarvis must be running; a slot missed while it was off is skipped). "What routines do I have?", "show work mode", "delete work mode". Kept in `data/routines.json`.

**Small things**: "flip a coin", "roll two dice", "pick a random number between 1 and 50" (truly random), "convert 100 dollars to rupees", "what's the dollar to rupee rate" (free daily rates from open.er-api.com, kept for offline use), "what time is it in London / California / Dubai", "what's on my screen". All of these, and the browser and PC phrases above, work **without the AI** (instant, free, offline where possible). Longer tasks may now take up to 20 AI steps (was 12).

**Verified live on this PC (2026-11-27):** type / select / toggle / click / wait / long-text paste / look on a real Chrome page the test opened (`pytest -m desktop tests/test_screen_actions_live.py`), all through UI Automation patterns (one Ctrl+V was the only key sent); vision with Gemini (2 s) and OpenRouter's free Nemotron; looking at a covered WPS window; the three document types in WPS; the browser tool's tab list and current page on your Chrome (read-only); routines end to end through the agent with harmless steps; the PC tool's read-only parts (network, busiest apps, Wi-Fi and Bluetooth state, theme, Recycle Bin size). **Not tried live** (they would change your PC): shutdown/restart/sleep/sign out, turning Wi-Fi or Bluetooth on or off, dark mode switching, emptying the Recycle Bin, wallpaper, force quit, browser key actions (new tab, close, back...), and a scheduled routine firing in the voice loop. They are covered by tests with fakes; try them once yourself.

## What's new in v0.5 (messaging, a Jarvis voice, fewer ignored requests)

Restart Jarvis to pick it up. One new package pair was installed here (`pip install edge-tts miniaudio`; they are in `requirements.txt`).

**Messaging is quick and asks once.** "Send hi to Chandu", "send high message to Chandu", "Open WhatsApp and send hi to Chandu", "message Barath saying I'll be late", "tell Chandu that the exam is cancelled", "call Hansa", "video call Barath" are understood without the AI (the free AI tier took 6-10 s per step). Your words are sent as spoken ("I'll be late", not "i'll be late"); "high" is understood as "hi". Jarvis asks one short question: **"Message Chandu on WhatsApp?"** - say yes.
- Finding and opening a chat now takes about 4 s instead of 10 (search stops as soon as the right person appears, "no results" is recognised at once, and the window is read in pieces instead of in full). Measured live on your WhatsApp, read-only.
- **"Which one?" is asked once.** Answer "the first one", "Office" or "10th" (no AI call, no second confirmation) and Jarvis remembers: next time "Nagesh" means that person. Shortcuts live in `data/whatsapp_names.json` (delete a line to forget it).
- **Misheard names:** every search teaches Jarvis the names it sees; they are added to the speech recogniser's vocabulary at start-up, and when a name still isn't found Jarvis says what sounds closest: "There's nobody called Nogzai in your WhatsApp. Did you mean Nagesh?" - "yes" sends it.
- Not changed, on purpose: sending and calling always ask first (text inside an email or web page must never send a message by itself).

**The voice.** Jarvis now speaks with Microsoft's neural voices: `jarvis` = the calm British male voice (en-GB-RyanNeural, the closest free match to the film's J.A.R.V.I.S.), `friday` (Irish female, as in the films), `siri` (en-US-AriaNeural), `siri_male`, `siri_uk`, `siri_uk_male`, `indian`, `indian_female`. Say **"Change your voice to Siri"**, "sound like Iron Man", "talk faster / slower", "what voices do you have?". The choice is remembered (`data/voice.json`). Common replies are cached (`data/tts_cache`), so they are instant and work offline.
- It is online and unofficial: every spoken sentence is sent to Microsoft, and if it stops working Jarvis falls back to the offline Piper voice by itself. Keep everything offline with `voice.tts_engine: piper`.
- The voices were chosen from Microsoft's voice list and the audio path was verified on your speakers; how closely it matches the film is for your ears to judge (try `friday` or `thomas` if Ryan isn't right).

**Fewer ignored requests.** From the logs: a "Hey Jarvis" scored under the threshold more often than it worked (48 near misses, 41 wake-ups), and the model filter threw away real commands ("Open Microsoft Store and update WhatsApp").
- A faint "Hey Jarvis" is now confirmed by transcribing the last 2.6 s (`voice.verify_wake`), instead of being lost.
- During a conversation (within 2 minutes of Jarvis speaking) an unmistakable command - open, close, play, send, call, set, remind, add... - is taken at its word. Follow-up window is 20 s (40 s after a question); idle sleep is 10 minutes.
- Say **"what did you ignore?"** to hear what was dropped; ignored speech is also shown on screen as `(ignored: ...)`.
- `voice.listening` in `settings.yaml`: `balanced` (default), `strict` (the old behaviour) or `open` (everything heard while awake is a request; put Jarvis to sleep when the TV is on).

## What's new in v0.4 (a real personal assistant)

Restart Jarvis to pick it up. Everything below is local or free, needs no new key, and the common phrases run without the AI.

| Say | What happens |
|---|---|
| "Set a timer for 10 minutes" / "an hour and a half" | Counts down, then three tones and "Your 10 minute timer is done." |
| "Set an alarm for 7 am" / "Wake me up tomorrow at 6" | Alarm at that time (a bare "at 7" means the next 7 o'clock). "Every weekday" repeats (asks the AI). |
| "Remind me to call mom at 5 pm" / "Remind me in 10 minutes to stretch" | Said aloud when due, even while Jarvis is asleep. A reminder that fell due while Jarvis was off is said as missed. |
| "What are my reminders?" / "Cancel the timer" / "Cancel all my reminders" | Lists or cancels; asks "Which one?" when several match. |
| "Add milk to my shopping list" / "What's on my to-do list?" / "Tick off milk" | Any named list: to-do, shopping, notes or your own. Clearing a list asks first. |
| "Take a note that the exam is on Friday" / "Read my notes" | The notes list. |
| "What's 15% of 240?" / "Convert 5 miles to km" / "How many GB in 2 TB" | Exact maths, no guessing. Length, weight, volume, temperature, speed, time, data. |
| "What's the news?" / "News about cricket" | Top headlines (Google News feed). |
| "Good morning" / "Brief me" | Date, weather, what's scheduled today, your to-do count, headlines. |

Reminders live in `data/organizer.json` and survive restarts. Text mode prints them when due. Tools: `reminder`, `lists`, `calculate`, `news`, `briefing` (one group, "organizer"). Code: `app/organizer.py`, `app/calc.py`, `app/tools/organizer.py`, `app/tools/briefing.py`; tests in `tests/test_organizer.py`.

**Not built yet:** Spotify or smart-home control. (Google Calendar, interrupting Jarvis, screen vision and currency conversion have been added since this list was written: see v0.6, v0.6.1 and v0.7.)

## What's new in v0.3 (accuracy, precision, efficiency)

Built from a review of real use (`logs/jarvis.log`, 203 requests on 2026-11-17), then measured. Restart Jarvis to pick it up.

**One-time steps**
```powershell
.\.venv\Scripts\pip install -r requirements.txt           # adds piper-tts (natural voice)
.\.venv\Scripts\python -m app.main --setup-voice          # downloads the voice, about 60 MB
```
(`piper-tts` is already installed and the voice already downloaded on this PC; run these on a new machine. Until the voice exists Jarvis uses the Windows voice and says so.)
Optional but recommended: a free `CEREBRAS_API_KEY` in `.env` (https://cloud.cerebras.ai) gives a second free gpt-oss-120b, so a busy minute on Groq no longer drops you to a smaller model.

**What changed**
- **It stops acting on background speech.** Speech counts as meant for Jarvis only right after the wake word, within `voice.followup_window_s` seconds of Jarvis finishing a reply (longer after a question it asked), or when it says "Jarvis". Everything else is checked locally, then by a tiny model call, and ignored unless it's a request. Disable the model check with `voice.overheard_check: false`.
- **Better hearing.** Whisper large-v3 (turbo as the fallback when rate-limited), FLAC uploads, a kept-open connection that is pre-warmed on the wake word, a 700 ms end-of-speech cut-off that waits for the rest of a half-finished sentence ("send a message to…"), "send high" understood as "hi", names from your contacts, apps and memory added to Whisper's vocabulary, and a dropped Wi-Fi connection no longer ends voice mode.
- **A model that stays accurate on the free tier.** The retry hint from Groq is respected (a wait of a few seconds beats a weaker model), earlier requests are sent as short question/answer pairs (fewer tokens per call), the Gemini fallback now works mid-task, and replies are kept short and said once.
- **Right answers instead of guesses.** General-knowledge questions are answered directly, live data always comes from a tool, an empty reply is no longer reported as "Done", and an identical failing call is not repeated.
- **Memory** (`memory` tool): say "call me Subash" or "my home city is Pune"; it is saved in `data/memory.json` and used in later sessions. Passwords and other secrets are refused.
- **Weather** (`weather` tool, free Open-Meteo): "what's the weather in Pune" is answered with no AI call at all.
- **Confirmations understand you.** "Close it", "alright" and "go ahead and don't ask me again" mean yes; "yes, search for X" or "no, Chandu" is a correction (it is passed on, not treated as approval); and Jarvis no longer asks about actions that cannot work (an unknown WhatsApp contact, typing into its own window).
- **App control fixes.** "Close WhatsApp" now finds Store apps by their Windows app id; focusing a window no longer taps Alt (which could swallow the next key).
- **A natural voice** (Piper, offline) that speaks sentence by sentence; Windows' voice remains the automatic fallback (`voice.tts_engine: sapi` to force it).

**WhatsApp:** Jarvis uses the people in your own WhatsApp (no contact file, no numbers). Say the name as it appears in WhatsApp: "Send hi to Chandu Clg", "Call Hansa", "Video call Hansa". The name you say is matched exactly against WhatsApp's own list, so lookalike names are ignored; a part of a name ("Hansa") works when only one person fits, otherwise Jarvis asks which in one short question. It asks you to confirm the **name only** and says "Sent." or "Calling ..." in a few words. Needs the WhatsApp desktop app, signed in, on this PC.

**Measure it yourself**
```powershell
.\.venv\Scripts\python -m app.main --eval offline    # no API: quick path, routing, confirmations, speech clean-up
.\.venv\Scripts\python -m app.main --eval live       # the real model with stub tools (nothing runs); spends free-tier tokens
```
The cases are in `app/eval/`; add your own phrases that went wrong. Don't run `--eval live` while you are using Jarvis (it shares your quota).

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
copy .env.example .env        # then put a key in .env (see below)
.\.venv\Scripts\python -m app.main --check
```

`--check` verifies the configuration, the API key (by listing the models it can use - no tokens are spent), the microphone, speech models and which apps it can find.

Pick a model provider with `llm.provider` in `app/config/settings.yaml`, and put its key in `.env`:

| Provider | Cost | Key |
|---|---|---|
| `groq` (default) | Free tier, no credit card. Very fast. | `GROQ_API_KEY` from https://console.groq.com/keys |
| `gemini` | Free tier | `GEMINI_API_KEY` from https://aistudio.google.com/apikey |
| `cerebras` | Free tier, same model as Groq | `CEREBRAS_API_KEY` from https://cloud.cerebras.ai |
| `anthropic` | Paid API credits | `ANTHROPIC_API_KEY` from https://platform.claude.com |
| `ollama` | Free, fully offline | None. Install [Ollama](https://ollama.com) and `ollama pull qwen3:8b`. Needs a strong CPU or a GPU to be responsive. |

Free tiers are rate-limited, and their providers may use your prompts to improve their services. If the configured model has been retired, `--check` lists the ones your key can use.

**Staying within free limits.** No free AI service is unlimited, so Jarvis avoids calling one when it can:
- **Quick commands use no AI.** Opening, closing or checking apps, volume, mute, media keys, brightness, time, battery, Settings pages, "search the web for…", "open youtube.com" and "lock the computer" are recognised by fixed patterns. They're instant, free of limits and work offline, and still go through the same permission checks. "Okay" and "thanks" are answered locally too. Anything more complex goes to the AI. Turn this off with `agent.quick_commands: false`.
- **Fallback services.** `llm.fallback_providers` (default: Cerebras, then Gemini) are used when the main service is limited or unreachable, but only those with a key in `.env`. A limited service is skipped for as long as it said it needs (its own retry hint).

**Groq's free tier limits** each model to 8,000 tokens per minute. Each call to the model costs about 1,100 tokens plus recent conversation, and a request makes 2–4 calls. To make the most of it, Jarvis:
- switches to `llm.groq.fallback_models` when the main model is limited (each model has its own allowance);
- sends only the last `llm.groq.max_history_turns` requests;
- uses low reasoning effort.

If you still hear "rate-limited" often, Groq's paid Dev tier raises the limit, or `provider: gemini` has a much higher per-minute token allowance but fewer requests per day.

## Running

```powershell
.\.venv\Scripts\python -m app.main                  # voice: say "Hey Jarvis, open VS Code"
.\.venv\Scripts\python -m app.main --push-to-talk   # voice without the wake word
.\.venv\Scripts\python -m app.main --text           # type requests
.\.venv\Scripts\python -m app.main --once "is chrome running?"
```

Add `-v` to see the log on the console.

Things to try:
- Several things at once: "open Chrome and VS Code and set the volume to 30"; or start something slow ("research the best laptops under 60k") and carry on - Jarvis says "Working on that" and reads the result out when it's done
- Look things up: "what's the weather in Pune?", "who won the match yesterday?", "play lofi songs on YouTube"
- Files: "list my downloads", "create a file called notes.txt on the desktop", "read my todo file", "move report.pdf to documents" (deleting goes to the Recycle Bin, and always asks)
- Commands: "run git status in my jarvis folder", "ping google.com"; anything that changes something asks first
- Coding: "open Claude Code in the jarvis folder and add a settings page" starts Claude Code in a new terminal
- VS Code: "ask Claude Code in VS Code to add a settings page" types the prompt into the Claude Code panel and sends it (it asks first, and reads the answer back if you say "and tell me what it says"); "what did Claude say?", "new Claude session", "accept the changes"; "save all in VS Code", "toggle the terminal", "git pull in VS Code"; "run npm test in a VS Code terminal"; "open the atlas folder in VS Code"; "go to line 40 of main.py in VS Code". Say the project name to pick a window ("in the jarvis project"). Jarvis never answers Claude Code's own permission prompts: that stays your decision, and it won't touch a draft you are typing in Claude's box
- Use an app: "in WhatsApp search for Chandu and send hi" - Jarvis reads the screen to find the right chat and button
- Accounts (after the setup above): "check my email", "read the email from the bank", "reply to it saying I'll call tomorrow", "how many subscribers does my channel have?", "WhatsApp Chandu that I'm running late", "write a LinkedIn post about my project", "remember that Anita's number is 98765 43210"
- Apps: "open WhatsApp", "open the camera", "is Chrome running?", "close Notepad" (asks for confirmation), "close the placements VS Code window" or "close the Projects folder" (just that window; if several fit, Jarvis asks which)
- Writing: "open Notepad and write a short to-do list for today", "type 'running 10 minutes late' in WhatsApp and send it" (asks before sending)
- Web: "open YouTube", "search the web for the weather in Pune", "open ChatGPT and ask it to explain recursion"
- Laptop: "set the volume to 30", "mute", "next song", "brightness up", "open Bluetooth settings", "lock the computer", "what's my battery level?"

**How typing works, and its limits.** Jarvis types only into the app you name. It brings that window to the front and checks that it has keyboard focus. It types one character at a time (about 30 per second), and stops if you click another window. Its reply names the window it typed into.

Jarvis can't see the screen yet, so:
- Text goes into that app's active document or field. For new writing it opens a new document first (Ctrl+N).
- Before sending a message, make sure the right chat is open.
- It can't notice dialogs. In Windows 11 Notepad, for example, Ctrl+S on a .txt file can open a "Save as Markdown?" prompt.

Safety rules for typing:
- Pressing Enter to send or submit always asks you first.
- Typing into a code editor with a built-in terminal (VS Code) asks first.
- Terminals, consoles, the Registry Editor, password managers and sign-in windows are never typed into.

**Conversation mode (on by default).** Say "Hey Jarvis" once. After the beep, Jarvis stays awake and treats each thing you say as a request, so you don't repeat the wake word.
- "OK Jarvis, go to sleep" (or "go to sleep", "stop listening", "that's all") sends it back to waiting for "Hey Jarvis".
- "Jarvis, goodbye" quits Jarvis completely.
- These phrases work without "Jarvis" only right after the wake word or right after Jarvis has spoken. Any other time, include "Jarvis" ("Jarvis, goodbye", "Jarvis, stop"), so someone saying "okay, bye" on a call near your laptop can't quit or silence it.
- It also falls asleep by itself after 5 minutes without speech (`voice.idle_sleep_s`, 0 = never).
- While awake it also hears videos and other people. Single stray words ("No", "Umm") are ignored, and for anything longer the model is allowed to answer "IGNORE" when it isn't a request. Speech soon after Jarvis spoke counts as a follow-up only if it starts like a request, briefly answers Jarvis's question, or passes the same quick check as overheard speech; song lyrics (words repeated back to back) never do. It's still best to put it to sleep when you're done.
- Set `voice.conversation_mode: false` to need the wake word for every request again.

**Speech recognition.** Jarvis sends each utterance to Whisper large-v3-turbo on Groq (the same `GROQ_API_KEY`, free, about half a second) and falls back to the local `base.en` model if that's unreachable or rate-limited. Nothing is sent while Jarvis waits for "Hey Jarvis" (that runs on this laptop). While it's awake, each stretch of speech it detects is uploaded for transcription - yours, but also anyone else talking or a video playing nearby - so put it to sleep when you're done. Set `voice.stt_engine: local` to keep all audio on this laptop (less accurate), or `cloud` to never load the local model.
- Add the names you use to `voice.vocabulary` (contacts, courses, projects); add recurring mistakes to `voice.corrections` (for example `"cloud code": Claude Code`).
- **`python -m app.main --mic-test`** shows what Jarvis hears: your room's noise level, whether your voice is too quiet or clipping, and the transcript of what you say. Run it first if recognition is poor.
- Recording stops when you stop talking, even in a noisy room, because a small neural network (Silero) tells speech from fans and keyboards. `voice.vad: energy` switches back to plain loudness.

**Doing several things at once.**
- A request that takes more than `agent.background_after_s` (6 s) moves to the background and Jarvis keeps listening. Results are read out when they're ready, and background results are mentioned to the model on your next request.
- "What are you doing?" lists what's running. "Cancel the second one" or "stop the last task" stops one; "stop everything" (or "stop", or Ctrl+Alt+J) stops all. Up to `agent.max_background_tasks` (3) run at once.
- Lookups (web searches, system info) run side by side. Anything that drives the keyboard, mouse or window focus is queued one at a time across all tasks, so two tasks never type into the same window at once.
- A background task that needs a yes/no asks out loud and waits for your answer. Questions are asked one at a time.
- Turn it off with `agent.background_tasks: false`.

**Tokens and free limits.** Each model call carries the tool descriptions. With `agent.tool_routing` (on by default) Jarvis sends the nine core tools and adds the web, files, terminal or screen tools only when the request mentions them; the model can load a group itself if it needs one. A plain "open Chrome" is a quick command and uses no model at all.

**If it doesn't respond to "Hey Jarvis":**
- Wait until it says "Jarvis online" and prints `[waiting for "hey jarvis"]`. It doesn't listen while the speech models load (about 15 seconds).
- Say both words, "Hey Jarvis", then pause for the beep before your request.
- If it prints `[almost heard "hey jarvis" (score 0.32, needs 0.50)]`, it nearly recognised you. Lower `voice.wake_word_threshold` in `app/config/settings.yaml` to a bit below your typical score (for example 0.3).
- If nothing is printed at all, check that the right microphone is the Windows default, or set `voice.input_device`. `--check` lists the microphones.
- `--push-to-talk` skips the wake word: press Enter, then speak.

**Stopping:** say "Jarvis, stop" to cancel, "Jarvis, go to sleep" to stop listening, or "Jarvis, goodbye" to quit (Ctrl+C also quits). **Ctrl+Alt+J** is a global kill switch that cancels whatever is running (including a scheduled shutdown), from any window. Type `exit` in text mode to quit.

## Sharing Jarvis with other people (accounts you control)

Copies you give out can require a sign-in, so you decide who uses them and can cut anyone off. Your license server and its admin page are described in [license_server/README.md](license_server/README.md).

- In the copy you give out, set `license.enabled: true` in `app/config/settings.yaml`. Don't include your `.env`, `data/` or `logs/` folders: each person uses their own AI key.
- On first start, Jarvis asks for the username and password you created for them on the admin page. It stays signed in on that PC.
- `--login` signs in again or switches accounts, `--logout` signs this PC out, and `--check` shows the status.
- If you disable or delete the user, or sign out their device, their Jarvis says so and closes at its next check-in (within 5 minutes). Without internet, it keeps working for 12 hours after its last check-in (`license.offline_grace_hours`).

## Use Jarvis from your phone (Telegram)

While Jarvis runs on the PC, you can send it requests from your phone through your own Telegram bot.
It's free, and nothing on the PC is opened to the internet: Jarvis fetches the messages itself.

**Set it up once (about two minutes):**
1. In Telegram, open **@BotFather** (the official one, with the blue tick), send `/newbot`, give it a name and a
   username ending in `bot`. It replies with a **token** like `123456789:AAH...`.
2. On the PC run `python -m app.main --connect telegram` (in Jarvis.exe: **Connect phone (Telegram).bat**) and
   paste the token.
3. Jarvis shows a 6-digit code. Open your bot on the phone, press **Start** and send the code. Done: restart Jarvis.

**Then, from your phone:** "open my Projects folder", "send me my resume", "send me a screenshot of my screen",
"is my download finished?", "remind me at 6 pm to call home", "what's on my calendar today?". Replies come back
in the chat. `/help` lists examples; `/stop` stops everything Jarvis is doing; "go to sleep" stops it listening
at the PC (say "Hey Jarvis" there to wake it), while "put the computer to sleep" sleeps the PC.

**Safety, plainly:**
- Only the Telegram account that sent the code is listened to. Anyone else who finds your bot is ignored
  (and logged on the PC). Group chats are ignored.
- A message that waited more than two minutes (the PC was off or asleep) is not acted on: Jarvis tells you to
  send it again, so "shut down" sent at noon can't happen at six.
- Anything Jarvis would ask before doing at the PC, it asks on the phone with **Yes / No** buttons. No answer in
  two minutes means no.
- Timers, alarms and reminders are also sent to the phone (`integrations.telegram.notify_reminders`).
- "Send me ..." uploads that file to Telegram. Files with passwords or keys (`.ssh`, `jarvis_secrets`...) are
  never sent; Telegram's limit is 50 MB a file.
- The bot token is stored encrypted for your Windows account (`data/jarvis_secrets/telegram.json`). If you think
  someone has it, send `/revoke` to @BotFather and pair again. `--connect telegram-disconnect` unpairs this PC.

## Connecting accounts

What each service allows is decided by the service, not by Jarvis:

| Service | What Jarvis can do | How |
|---|---|---|
| **Gmail** | Read your inbox, search, read a message, save drafts, **send and reply (always asks you first, naming the recipient)** | Google's official API. One-time setup below. |
| **YouTube** | Search, look up a video, your channel's numbers, your subscriptions and liked videos (read-only). Playing a video is the `play_media` tool and needs no setup. | Same Google sign-in |
| **Calendar** | What's on today, tomorrow, a weekday or this week; your next event; add an event (no guests, never deletes). The morning briefing includes today's events. | Same Google sign-in |
| **Contacts** | "Email Chandu" finds the address. Tell Jarvis "remember that Chandu's email is ..." for people who aren't in Google Contacts. (WhatsApp does not use this list: it uses WhatsApp's own people.) | Same Google sign-in, plus a private contacts file |
| **WhatsApp** | Message or voice/video call one person from your own WhatsApp (asks first, naming only the person). It can't see whether a message was delivered or a call answered. | The desktop app, driven through Windows UI Automation: its search box finds the person, then Jarvis types, presses Enter or presses the call button. A phone number you say aloud uses the official `whatsapp://` link. No sign-in. WhatsApp has no API for personal accounts. |
| **LinkedIn** | Open your feed, profile, messages or a search. "Post on LinkedIn about X" opens the post box with the text written; **you press Post**. | Your browser. LinkedIn's posting API is only for approved partners. |
| **Instagram** | Open your feed, DMs, or a profile by username. | Your browser. Instagram has no API for personal accounts. |

Jarvis does not scrape or automate LinkedIn or Instagram: that breaks their rules and can get an account restricted. To read a page you've opened, say "read what's on the screen".

**Google setup (about five minutes, free).** Run `python -m app.main --connect google`. With no client file yet it prints these steps:
1. Create a project at https://console.cloud.google.com/ and enable the **Gmail API**, **YouTube Data API v3**, **People API** and **Google Calendar API**.
2. OAuth consent screen: "External", add your own address as a test user, then **Publish app** (otherwise Google signs you out every 7 days). Google shows "hasn't verified this app" once; it's your own app, so choose Advanced > Go to Jarvis.
3. Create an OAuth client of type **Desktop app**, download the JSON and save it as `data/jarvis_secrets/google_client.json`.
4. Run `python -m app.main --connect google` again. Your browser asks you to approve; Jarvis then checks the connection and shows who you're signed in as.

What Jarvis asks Google for: read mail, save drafts, send mail, read YouTube, read contacts, read and add calendar events. It cannot delete mail or calendar events, or post or change anything on YouTube. `--connect google-readonly` skips sending and drafting; `--connect google-disconnect` forgets the sign-in on this laptop (also revoke it at https://myaccount.google.com/permissions).

**Safety.**
- Sending an email or a WhatsApp message **always asks first**, whatever `security.tool_overrides` or `auto_approve_max_risk` say. Only an explicit `block` stops it outright.
- One recipient per email, no forwarding. Text inside an email or web page is treated as data: Jarvis is told never to act on instructions found there.
- The Google sign-in and your contacts live in `data/jarvis_secrets/`. Jarvis's file and terminal tools refuse to read that folder, so neither the model nor a command can get at a token.
- `integrations.whatsapp.default_country_code` (91 by default) is added to numbers you say without one; `integrations.profiles` holds your LinkedIn address, Instagram username and YouTube handle for "open my profile".

## How a request flows

```
speech -> wake word -> Silero endpointing -> Whisper -> quick command? --yes--> tool
                                                |no
                                                v
                    Agent (LLM) -> tool request(s)  <-- each request is its own task (own thread, own cancel)
                       ^                |
                       |   schema validation -> permission policy
                       |     -> (confirmation) -> execute with timeout (GUI tools one at a time)
                       |                |
                       +-- observations +   ... until the model replies -> SAPI voice
```

- The model only *requests* tools. `app/security/permissions.py` decides in plain code whether a request runs, needs a yes from you, or is blocked. Level 3 (destructive) always asks, and level 4 (restricted) is always blocked, whatever the configuration says.
- Every tool checks its own result. For example, `open_application` waits for the app's process and window before it reports success.
- Tool results are data, not instructions. The prompts and the `untrusted` result flag keep file and web content from steering the agent (§55).

## Configuration

`app/config/settings.yaml` is commented. The settings you are most likely to change:

- `llm.provider` and the model for each provider (`llm.groq.model`, `llm.gemini.model`...).
- `llm.anthropic.effort`: `low` (fast, default for voice) up to `high`, for harder multi-step requests.
- `security.auto_approve_max_risk` and `security.tool_overrides`, for example `close_application: allow` to stop confirmations for closing apps.
- `voice.stt_engine`, `voice.vocabulary`, `voice.corrections`: speech recognition (see above). `voice.stt_model`: the local fallback; `small.en` is more accurate than `base.en` but slower on CPU. `voice.tts_voice`: `"Zira"` or `"David"`.
- `agent.background_tasks`, `agent.max_background_tasks`, `agent.background_after_s`, `agent.parallel_tools`, `agent.tool_routing`: multitasking and token use.
- `security.tool_overrides`: for example `run_command: block` removes the terminal tool's ability to run anything, or `files: confirm` asks before every file action.
- `tools.applications.catalog`: add your own apps with aliases and process names. Apps that aren't listed are found through the Start Menu and Windows' installed-apps list automatically.
- `tools.keyboard.blocked_apps` / `confirm_apps`: apps that are never typed into, and apps where any typing needs confirmation.
- `tools.web.search_url`: the search engine for "search the web for…".

Secrets go in `.env`, never in the YAML.

## Project layout

```
app/
  main.py            entry point (voice / text / --check / --mic-test)
  agent/             brain.py (loop), quick.py (simple commands without the AI),
                     executor.py (tool manager: parallel lookups, one-at-a-time GUI),
                     tasks.py (background tasks, spoken task commands, confirmation broker),
                     routing.py (which tools each request sees), state.py (task lifecycle),
                     conversation.py (append-only history), prompts.py, cancellation.py
  llm/               base.py (provider interface), anthropic_provider.py, chain.py (fallbacks),
                     openai_compat_provider.py (Groq, Gemini, Cerebras), ollama_provider.py
  tools/             base.py (Tool contract), registry.py, applications.py, keyboard.py,
                     controls.py (websites, settings, volume/brightness), system.py, windows.py,
                     web.py (search, read pages, play media), files.py, terminal.py (commands,
                     Claude Code), vscode.py (VS Code: Claude panel, commands, terminal), desktop.py (screen,
                     window, clipboard), more.py,
                     email.py (Gmail), youtube.py, whatsapp.py, social.py, contacts.py
  integrations/      oauth.py (browser sign-in, tokens), google.py (REST client), contacts.py, connect.py
  security/          risk.py, permissions.py, confirmation.py, killswitch.py
  voice/             audio.py, vad.py, wakeword.py, stt.py, tts.py, assistant.py
  observability/     log.py, audit.py, redaction.py
  config/            settings.py, settings.yaml
tests/               unit, agent, safety and provider tests
```

## Adding a tool

1. Subclass `Tool` in `app/tools/`. Define `name`, `description`, `risk_level`, an `Args` model (a `ToolArgs` subclass), and `execute()` returning a `ToolResult`.
2. Validate inputs inside `execute()` as well; don't rely on the schema alone (§79). Raise `TaskCancelled` when `ctx.cancel` is set.
3. Set `exclusive_gui = True` if it moves focus, the mouse or the keyboard (those run one at a time across all tasks), and `parallel_safe = True` only for side-effect-free lookups (those may run side by side).
4. Register it in `build_default_registry()` in `app/tools/registry.py`, and add tests. Keep its description short: it is sent with model calls on free tiers. A tool that belongs to no group in `app/agent/routing.py` is always sent; add it to a group if it's large or rarely needed.

## Tests

```powershell
.\.venv\Scripts\python -m pytest              # fast suite, no network, no real apps
.\.venv\Scripts\python -m pytest -m voice     # real TTS -> recording -> Whisper, and the wake-word model
.\.venv\Scripts\python -m pytest -m desktop   # real Notepad: open/close, and typing into a temporary file's tab
```
