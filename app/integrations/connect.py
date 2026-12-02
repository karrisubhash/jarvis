"""`python -m app.main --connect google`: sign in to Google once, and check it worked."""

from __future__ import annotations

from app.config.settings import Settings
from app.integrations.google import (
    CALENDAR_EVENTS,
    CALENDAR_READONLY,
    CONTACTS_READONLY,
    GMAIL_COMPOSE,
    GMAIL_READONLY,
    GMAIL_SEND,
    SCOPES_FULL,
    SCOPES_READONLY,
    YOUTUBE_READONLY,
    GoogleClient,
    GoogleError,
)
from app.integrations.oauth import ClientConfig, OAuthError, TokenStore, sign_in

SETUP_STEPS = """\
Jarvis needs a Google "OAuth client" that only you hold. Creating one takes about five minutes and is free:

 1. Open https://console.cloud.google.com/ and create a project (any name, e.g. "Jarvis").
 2. APIs & Services > Library: enable "Gmail API", "YouTube Data API v3", "People API" and
    "Google Calendar API".
 3. APIs & Services > OAuth consent screen: choose "External", fill in an app name and your email.
    - Under "Audience", add your own Google address as a test user.
    - Then click "Publish app" (status: In production). If you skip this, Google signs you out every
      7 days. You'll see a "Google hasn't verified this app" screen the first time; that's your own app.
      Choose Advanced > "Go to Jarvis (unsafe)".
 4. APIs & Services > Credentials > Create credentials > OAuth client ID > Application type "Desktop app".
    Download the JSON and save it as:
      {path}
 5. Run this command again.

Nothing leaves your computer except requests to Google. The sign-in is stored in {folder}, which
Jarvis's file and terminal tools are not allowed to read.
"""

_FEATURES = [
    (GMAIL_READONLY, "read your Gmail"),
    (GMAIL_COMPOSE, "save Gmail drafts"),
    (GMAIL_SEND, "send email (always asks you first)"),
    (YOUTUBE_READONLY, "see your YouTube channel, subscriptions and likes"),
    (CONTACTS_READONLY, "look people up in your Google Contacts"),
    (CALENDAR_EVENTS, "see your calendar and add events (never deletes, never invites anyone)"),
    (CALENDAR_READONLY, "see your calendar"),
]


def run_connect(settings: Settings, which: str = "google") -> int:
    if which == "telegram":
        from app.integrations.telegram import run_connect_telegram

        return run_connect_telegram(settings)
    if which == "telegram-disconnect":
        from app.integrations.telegram import run_disconnect_telegram

        return run_disconnect_telegram(settings)
    google = settings.integrations.google
    client_path = settings.resolve_path(google.client_file)
    token_path = settings.resolve_path(google.token_file)

    if which == "google-disconnect":
        TokenStore(token_path).delete()
        print("Removed the saved Google sign-in from this laptop.")
        print("To also revoke Jarvis's access, remove it at https://myaccount.google.com/permissions")
        return 0

    try:
        config = ClientConfig.load(client_path)
    except OAuthError as exc:
        print(f"{exc}\n")
        print(SETUP_STEPS.format(path=client_path, folder=client_path.parent))
        return 1

    scopes = SCOPES_READONLY if which == "google-readonly" else SCOPES_FULL
    print("Jarvis will ask Google for permission to:")
    for scope, text in _FEATURES:
        if scope in scopes:
            print(f"  - {text}")
    print("It never asks to delete mail, and it can't post or change anything on YouTube.\n")

    try:
        token = sign_in(config, scopes, TokenStore(token_path))
    except OAuthError as exc:
        print(f"\nSign-in failed: {exc}")
        return 1

    print("\nSigned in. Checking what works...")
    client = GoogleClient(client_path, token_path)
    granted = set(token.scopes)
    for scope, text in _FEATURES:
        print(f"  [{'ok ' if scope in granted else ' - '}] {text}" + ("" if scope in granted else "  (not granted)"))

    problems = 0
    if GMAIL_READONLY in granted:
        try:
            profile = client.request("GET", "https://gmail.googleapis.com/gmail/v1/users/me/profile")
            print(f"\nGmail: connected as {profile.get('emailAddress', '?')} ({profile.get('messagesTotal', '?')} messages).")
        except GoogleError as exc:
            problems += 1
            print(f"\nGmail check failed: {exc}")
    if YOUTUBE_READONLY in granted:
        try:
            data = client.request("GET", "https://www.googleapis.com/youtube/v3/channels",
                                  params={"part": "snippet", "mine": "true"})
            items = data.get("items") or []
            print("YouTube: " + (f"channel '{items[0]['snippet']['title']}'." if items else
                                 "connected (this Google account has no YouTube channel)."))
        except GoogleError as exc:
            problems += 1
            print(f"YouTube check failed: {exc}")
    if CALENDAR_EVENTS in granted or CALENDAR_READONLY in granted:
        try:
            data = client.request("GET", "https://www.googleapis.com/calendar/v3/calendars/primary")
            print(f"Calendar: connected ({data.get('timeZone') or 'time zone unknown'}).")
        except GoogleError as exc:
            problems += 1
            print(f"Calendar check failed: {exc}")
    print("\nDone. Restart Jarvis, then try: \"Check my email\", \"What's on my calendar today?\"")
    return 1 if problems else 0
