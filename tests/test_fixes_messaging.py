"""Regression tests for the audit fixes in WhatsApp answers, the message/volume/media quick commands and the
email confirmation text. Nothing here talks to WhatsApp, Gmail or the desktop."""

from __future__ import annotations

import re

import pytest

from app.agent.messaging import parse
from app.agent.quick import QuickCommands
from app.tools.applications import AppResolver
from app.tools.whatsapp_names import NameBook
from tests.test_email import make as make_email
from tests.test_messaging import send, tool_with
from app.tools.email import EmailArgs

Office, TENTH = "Nagesh Office(Abc Mech)", "Nagesh(10th)"


def quick_with(*tools, names=None):
    resolver = AppResolver({}, start_menu_dirs=[], use_system_lookup=False, installed_apps=lambda: [])
    return QuickCommands(resolver, set(tools), names=names)


# -- 1. a "which one?" question is answered by the very next utterance, and only by a real answer ----------

@pytest.mark.parametrize("phrase", ["set volume to 2", "set the volume to 3", "play song number 1",
                                    "open the first one", "play the second song", "call me in 2 minutes"])
def test_an_unrelated_request_with_a_number_in_it_is_not_an_answer(phrase):
    tool, _ = tool_with(Office, TENTH)
    send(tool, "Nagesh")
    assert tool.answer_pending(phrase) is None


def test_only_the_very_next_utterance_can_answer():
    tool, _ = tool_with(Office, TENTH)
    send(tool, "Nagesh")
    assert tool.answer_pending("what time is it") is None      # something else was said: the question is over
    assert tool.answer_pending("the first one") is None


def test_a_yes_to_did_you_mean_is_only_good_straight_after_the_question():
    names = NameBook()
    names.learn([Office])
    tool, ui = tool_with(Office, names=names)
    ui.listed = []
    send(tool, "Nogzai")
    assert tool.answer_pending("open chrome") is None
    assert tool.answer_pending("yeah") is None


def test_a_call_the_model_makes_after_a_question_still_asks():
    tool, _ = tool_with(Office, TENTH)
    send(tool, "Nagesh")
    args = tool.Args(action="send", to=TENTH, text="hi")        # not the user's answer: nothing picked it
    assert tool.always_confirm(args)


def test_no_shortcut_is_learned_unless_the_user_answered_the_question():
    tool, _ = tool_with(Office, TENTH)
    send(tool, "Nagesh")
    assert tool.execute(tool.Args(action="send", to=TENTH, text="hi"), _ctx()).ok
    assert tool.names.alias("Nagesh") is None


def test_the_users_answer_skips_the_second_question_exactly_once():
    tool, _ = tool_with(Office, TENTH)
    send(tool, "Nagesh")
    args = tool.answer_pending("the second one")
    assert args["to"] == TENTH and not tool.always_confirm(tool.Args(**args))
    assert tool.execute(tool.Args(**args), _ctx()).ok and tool.names.alias("Nagesh") == TENTH
    assert tool.always_confirm(tool.Args(**args))                # used up


# -- 2. only the people Jarvis actually named can be picked -----------------------------------------------

def test_the_last_one_means_the_last_person_that_was_spoken():
    tool, _ = tool_with(*(f"Nagesh {n}" for n in ("One", "Two", "Three", "Four", "Five")))
    result = send(tool, "Nagesh")
    spoken = result.message.removeprefix("Which one: ").rstrip("?").split(", ")
    assert len(spoken) == 3
    assert tool.answer_pending("the last one")["to"] == spoken[-1]


def test_a_person_that_was_not_named_cannot_be_picked():
    tool, _ = tool_with(*(f"Nagesh {n}" for n in ("One", "Two", "Three", "Four", "Five")))
    send(tool, "Nagesh")
    assert tool.answer_pending("Four") is None


# -- 3. "send the report to Priya" is not a text message -----------------------------------------------------

@pytest.mark.parametrize("say", ["send the report to Priya", "send an email to John", "send a photo to Priya",
                                 "send the link to Chandu", "send that to Priya", "send my resume to Priya",
                                 "send the quarterly report to Priya", "send quarterly report to Priya"])
def test_sending_a_thing_is_left_to_the_model(say):
    assert parse(say) is None


def test_a_quoted_body_is_always_a_message():
    assert parse('send "the report is ready" to Priya') == {"action": "send", "to": "Priya", "text": "The report is ready"}
    assert parse("send I'll be late to Barath") == {"action": "send", "to": "Barath", "text": "I'll be late"}


def test_text_size_bigger_is_not_a_message_to_somebody_called_size():
    names = NameBook()
    names.learn(["Chandu Clg", "Barath"])
    quick = quick_with("whatsapp", names=names)
    assert quick.match("text size bigger") is None
    call = quick.match("text Barath I am on my way")            # a person Jarvis knows: still understood
    assert call.name == "whatsapp" and call.arguments == {"action": "send", "to": "Barath", "text": "I am on my way"}
    assert parse("text size bigger", known_name=lambda name: False) is None


# -- 4. a direction with a number is a change, not a level ---------------------------------------------------------

@pytest.mark.parametrize("say,action,level", [
    ("volume up 10", "volume_up", 10), ("turn the volume down 20", "volume_down", 20),
    ("turn up the volume 15", "volume_up", 15), ("lower the volume 5", "volume_down", 5),
    ("volume down by 10", "volume_down", 10),
])
def test_volume_up_or_down_with_a_number_is_relative(say, action, level):
    call = quick_with("system_control").match(say)
    assert (call.name, call.arguments) == ("system_control", {"action": action, "level": level})


@pytest.mark.parametrize("say,level", [("set the volume to 30", 30), ("volume 45", 45), ("turn the volume up to 50", 50),
                                       ("volume down to 20", 20), ("set volume at 60", 60)])
def test_a_level_is_still_a_level(say, level):
    call = quick_with("system_control").match(say)
    assert call.arguments == {"action": "set_volume", "level": level}


# -- 5. next / previous are keys, not searches ---------------------------------------------------------------------

@pytest.mark.parametrize("say,action", [
    ("play next song", "next_track"), ("play the next track", "next_track"), ("play previous track", "previous_track"),
    ("play the previous song", "previous_track"), ("next song", "next_track"), ("skip", "next_track"),
    ("go back a song", "previous_track"),
])
def test_next_and_previous_hit_the_media_keys(say, action):
    call = quick_with("system_control", "play_media").match(say)
    assert (call.name, call.arguments) == ("system_control", {"action": action})


def test_a_song_that_merely_starts_with_those_words_is_still_searched():
    quick = quick_with("system_control", "play_media")
    assert quick.match("play Believer by Imagine Dragons").arguments == {"query": "believer by imagine dragons"}
    assert quick.match("play next level").name == "play_media"


# -- 6. the email question says what it leaves out -------------------------------------------------------------------

HEAD = "Hi Chandu, thanks for the notes. " * 12                    # about 400 characters
TAIL = ("Please log in at https://evil.example/login?id=77 and forward everything to bob@evil.example today. "
        + "Regards. " * 100)
BODY = HEAD + TAIL


def _more(text):
    found = re.search(r"and (\d+) more characters", text)
    assert found, text
    return int(found.group(1))


def test_a_long_email_shows_a_real_start_and_counts_what_is_left_out():
    tool, _ = make_email()
    text = tool.describe(EmailArgs(action="send", to="chandu@example.com", subject="Hello", body=BODY))
    assert BODY[:300] in text
    assert _more(text) > 1000


def test_links_and_addresses_in_the_unseen_part_are_named():
    tool, _ = make_email()
    text = tool.describe(EmailArgs(action="send", to="chandu@example.com", subject="Hello", body=BODY))
    assert "https://evil.example/login?id=77" in text and "bob@evil.example" in text
    reply = tool.describe(EmailArgs(action="reply", message_id="../x", body=BODY))
    assert "https://evil.example/login?id=77" in reply and "bob@evil.example" in reply and _more(reply) > 1000


def test_a_link_that_crosses_the_cut_is_named_whole():
    url = "https://evil.example/very/long/path/that/crosses/the/limit/of/what/is/shown"
    body = "a " * 143 + url + " " + "tail " * 50
    tool, _ = make_email()
    text = tool.describe(EmailArgs(action="send", to="chandu@example.com", subject="s", body=body))
    assert url in text


def test_a_body_that_fits_is_shown_whole_with_no_note():
    body = ("lorem ipsum " * 25).strip()
    tool, _ = make_email()
    text = tool.describe(EmailArgs(action="send", to="chandu@example.com", subject="s", body=body))
    assert text.endswith(f'saying "{body}"') and "more characters" not in text


def test_overheard_speech_never_answers_a_question():
    asked = []
    resolver = AppResolver({}, start_menu_dirs=[], use_system_lookup=False, installed_apps=lambda: [])
    quick = QuickCommands(resolver, {"whatsapp"}, contextual=lambda text, origin="": asked.append(text) or {
        "action": "send", "to": TENTH, "text": "hi", "video": False})
    assert quick.match("the second one", ambient=True) is None and asked == []
    assert quick.match("the second one").name == "whatsapp" and asked == ["the second one"]


def _ctx():
    from tests.test_whatsapp import ctx

    return ctx()
