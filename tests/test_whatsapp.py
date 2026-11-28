"""WhatsApp: pick the right person from WhatsApp's own list, message or call them, and only ever ask
about the person.

The shapes of the UI rows below are the ones the real WhatsApp desktop app exposes (checked live)."""

from __future__ import annotations

import json
import urllib.parse
from types import SimpleNamespace

import pytest

from app.agent.cancellation import CancelToken
from app.agent.state import Task
from app.config.settings import WhatsAppSettings
from app.errors import ErrorType, ToolError
from app.llm.base import ToolCall
from app.security.risk import RiskLevel
from app.tools.base import ToolContext, ToolResult
from app.tools.desktop import UiNode
from app.tools.whatsapp import WhatsAppTool, deep_link, web_link
from app.tools.whatsapp_ui import Entry, UiaWhatsAppUi, choose, first_word, key, parse_entries
from tests.test_integrations import executor_for


def ctx() -> ToolContext:
    return ToolContext(cancel=CancelToken(), timeout_s=30)


def row(name: str, depth: int = 3) -> UiNode:
    return UiNode(control_type=50029, name=name, depth=depth)


def edit(name: str, rect=(179, 153, 503, 181), depth: int = 11) -> UiNode:
    return UiNode(control_type=50004, name=name, depth=depth, rect=rect)


def button(name: str, rect=(0, 0, 10, 10), depth: int = 12) -> UiNode:
    return UiNode(control_type=50000, name=name, depth=depth, rect=rect)


# ---------------------------------------------------------------------------------------------------------
# Reading WhatsApp's search results
# ---------------------------------------------------------------------------------------------------------

# "Hansa" in the real app: the Chats section lists each chat as a long row and a short child row, the
# Contacts section lists names only (including people who are NOT Hansa: WhatsApp's search is fuzzy),
# and Messages / Groups in common are not people.
SEARCH_HANSA = [
    row("Chats"),
    row("Hansa (Abc Mech) 9:38 am Voice call"), row("Hansa (Abc Mech) 9:38 am Voice call"),
    row("Hansa (Abc Mech) 9:38 am"),
    row("Contacts"),
    row("Pradeep Sr(Abc Cse)"), row("Pradeep Sr(Abc Cse)"), row("Pradeep Sr(Abc Cse)"),
    row("Jagan (10th)"), row("Jagan (10th)"),
    row("Groups in common"),
    row("Mech C 2K24-2K28 9:01 am Hansa (Abc Mech) is also in this group"),
    row("Mech C 2K24-2K28 9:01 am"),
    row("Messages"),
    row("Barath(Abc Mech) 30/10/2026 Hansa"), row("Barath(Abc Mech) 30/10/2026"),
]


def test_only_people_are_read_from_the_results_and_each_once():
    entries = parse_entries(SEARCH_HANSA)
    assert [(e.name, e.section) for e in entries] == [
        ("Hansa (Abc Mech)", "chats"), ("Pradeep Sr(Abc Cse)", "contacts"), ("Jagan (10th)", "contacts")]
    assert entries[0].row == "Hansa (Abc Mech) 9:38 am"                   # the short row is the one clicked later


@pytest.mark.parametrize("shown, name", [
    ("Yuvraj (Abc Mech) 10:14 am", "Yuvraj (Abc Mech)"),
    ("State Bank of India Sunday", "State Bank of India"),
    ("+91 99887 76655 (You) Saturday", "+91 99887 76655 (You)"),
    ("ABC MECH C (BOYS) Yesterday", "ABC MECH C (BOYS)"),
    ("Python 3-1 Mech-C 10/11/2026", "Python 3-1 Mech-C"),
])
def test_a_chat_row_ends_where_the_time_begins(shown, name):
    assert [e.name for e in parse_entries([row("Chats"), row(shown)])] == [name]


def test_a_long_row_whose_message_ended_in_a_day_word_is_not_taken_for_a_name():
    assert parse_entries([row("Chats"), row("Ravi 9:38 am see you Yesterday")]) == []


def test_invisible_characters_in_names_are_ignored():
    entries = parse_entries([row("Contacts"), row("‎Chandu(Clg)‏")])
    assert [e.name for e in entries] == ["Chandu(Clg)"]


def test_other_kinds_of_row_are_not_people():
    nodes = [button("Chats"), row("Pinned chat"), row("2 unread messages"), UiNode(50020, "Contacts", 3)]
    assert parse_entries(nodes) == []


# ---------------------------------------------------------------------------------------------------------
# Choosing the person
# ---------------------------------------------------------------------------------------------------------

def people(*names: str, section: str = "chats") -> list[Entry]:
    return [Entry(n, section, n + " 9:00 am") for n in names]


@pytest.mark.parametrize("spoken", [
    "Hansa (Abc Mech)", "hansa abc mech", "Hansa Abc Mech", "HANSA  (ABC MECH)", "hansa(abc mech)",
])
def test_the_exact_name_is_found_however_it_is_spoken_or_written(spoken):
    pick = choose(spoken, parse_entries(SEARCH_HANSA))
    assert pick.entry and pick.entry.name == "Hansa (Abc Mech)" and pick.exact


def test_an_exact_name_is_never_compared_with_other_names():
    """"Nanna" is a person; "Peda Nanna" and "M.G.M Peda Nanna" merely contain the word."""
    pick = choose("Nanna", people("Peda nanna", "Nanna", "M.G.M Peda Nanna"))
    assert pick.entry.name == "Nanna" and pick.exact and pick.candidates == ()
    pick = choose("Krithik (Abc Mech)", people("Krithikeya (Abc Mech)", "Krithik (Abc Cse)", "Krithik (Abc Mech)"))
    assert pick.entry.name == "Krithik (Abc Mech)"


def test_an_existing_chat_is_preferred_to_the_same_name_in_contacts():
    entries = people("Chandu(Clg)", section="contacts") + people("chandu(Clg)")
    assert choose("chandu clg", sorted(entries, key=lambda e: e.section != "chats")).entry.section == "chats"


def test_part_of_a_name_works_when_only_one_person_fits():
    pick = choose("hansa", parse_entries(SEARCH_HANSA))          # the fuzzy "Pradeep", "Jagan" don't count
    assert pick.entry.name == "Hansa (Abc Mech)" and not pick.exact


def test_several_people_fitting_is_a_question_with_their_names_not_a_guess():
    pick = choose("Krithik", people("Krithik(Abc Cse)", "Krithik (Abc Mech)", "Krithik (Clg)", "Puneet"))
    assert pick.entry is None and pick.candidates == ("Krithik(Abc Cse)", "Krithik (Abc Mech)", "Krithik (Clg)")


@pytest.mark.parametrize("spoken", ["Nobody Atall", "", "   ", "!!!"])
def test_nobody_fits(spoken):
    pick = choose(spoken, parse_entries(SEARCH_HANSA))
    assert pick.entry is None and pick.candidates == ()


def test_fancy_unicode_names_are_matched_as_plain_letters():
    def bold(text):                       # mathematical sans-serif bold, as some contacts are saved
        return "".join(chr(0x1D5D4 + ord(c) - 65) if c.isupper() else chr(0x1D5EE + ord(c) - 97) for c in text)

    assert bold("Puneet") != "Puneet"
    assert choose("Puneet", people(bold("Puneet"))).exact
    assert [e.name for e in parse_entries([row("Contacts"), row(bold("Puneet"))])] == [bold("Puneet")]

def test_names_are_compared_by_their_letters_only():
    assert key("chandu(Clg)") == key("Chandu Clg") == key("CHANDU  CLG") == "chanduclg"
    assert key("‎") == ""


def test_only_a_multi_word_name_has_a_first_word_to_retry_with():
    assert first_word("Chandu Clg") == "Chandu" and first_word("Chandu") is None and first_word("Al Bo") is None


# ---------------------------------------------------------------------------------------------------------
# Finding WhatsApp's search box
# ---------------------------------------------------------------------------------------------------------

DIVIDER = button("Resize the chat list panel", rect=(599, 51, 632, 1008))


@pytest.mark.parametrize("name", ["Search or start a new chat", "Search unread chats", ""])
def test_the_search_box_is_found_whatever_it_is_called(name):
    box = edit(name)
    message_box = edit("Type a message to Hansa (Abc Mech)", rect=(739, 941, 1400, 980))
    assert UiaWhatsAppUi._search_box([DIVIDER, message_box, box]) is box


def test_a_text_field_in_the_chat_pane_is_not_the_search_box():
    inside_chat = edit("Search", rect=(900, 100, 1300, 130))               # right of the divider
    assert UiaWhatsAppUi._search_box([DIVIDER, inside_chat]) is None


def test_find_matches_exact_names_only_and_prefers_visible_ones():
    hidden = button("Voice call"); hidden.offscreen = True
    shown = button("Voice call")
    bubble = button("Voice call 3 minutes 9:38 am")                          # a call in the history, not the button
    found = UiaWhatsAppUi._find([bubble, hidden, shown], "voice call", ("button",))
    assert found is shown
    assert UiaWhatsAppUi._find([bubble], "Voice call", ("button",)) is None


# ---------------------------------------------------------------------------------------------------------
# The tool, with a stand-in for the app
# ---------------------------------------------------------------------------------------------------------

class FakeUi:
    """Stands in for WhatsApp. `listed` is what its (fuzzy) search shows for any query."""

    def __init__(self, listed, fail_on=None, fail_with="boom"):
        self.listed, self.fail_on, self.fail_with = listed, fail_on, fail_with
        self.calls: list = []

    def _step(self, name, *detail):
        self.calls.append((name, *detail))
        if self.fail_on == name:
            raise ToolError(self.fail_with, ErrorType.APPLICATION)

    def ready(self, ctx): self._step("ready")
    def search(self, query, ctx, stop_when=None): self._step("search", query); return list(self.listed)
    def clear_search(self, ctx): self.calls.append(("clear",))
    def open_entry(self, entry, ctx): self._step("open", entry.name)
    def write(self, text, ctx): self._step("write", text)
    def send(self, ctx): self._step("send")
    def call(self, video, name, ctx): self._step("call", video, name)
    def verify_draft(self, text, ctx, number=None): self._step("verify", text)

    @property
    def names(self):
        return [c[0] for c in self.calls]


def tool_with(*names, **kw):
    ui = FakeUi(people(*names), **kw)
    return WhatsAppTool(WhatsAppSettings(open_wait_s=1.0), ui=ui), ui


def test_the_question_names_only_the_person():
    tool, _ = tool_with()
    assert tool.describe(tool.Args(action="send", to="Chandu Clg", text="a long private message 123")) == \
        "message Chandu Clg on WhatsApp"
    assert tool.describe(tool.Args(action="call", to="Chandu Clg")) == "call Chandu Clg on WhatsApp"
    assert tool.describe(tool.Args(action="call", to="Chandu Clg", video=True)) == "video call Chandu Clg on WhatsApp"
    assert tool.describe(tool.Args(action="send", to="+91 98765 43210", text="x")) == "message +91 98765 43210 on WhatsApp"


def test_sending_and_calling_always_ask_and_opening_does_not():
    tool, _ = tool_with()
    for action in ("send", "call"):
        args = tool.Args(action=action, to="Chandu", text="hi")
        assert tool.always_confirm(args) and tool.assess_risk(args) is RiskLevel.SENSITIVE
    opening = tool.Args(action="open", to="Chandu")
    assert not tool.always_confirm(opening) and tool.assess_risk(opening) is RiskLevel.LOW


def test_the_exact_name_is_used_without_asking_which_one():
    tool, ui = tool_with("Hansa (Abc Mech)", "Krithikeya (Abc Mech)", "Krithik (Abc Mech)", "Krithik (Clg)")
    result = tool.execute(tool.Args(action="send", to="Krithik (Abc Mech)", text="hi"), ctx())
    assert result.ok and result.message == "Sent to Krithik (Abc Mech)."
    assert ui.calls == [("ready",), ("search", "Krithik (Abc Mech)"), ("open", "Krithik (Abc Mech)"),
                        ("write", "hi"), ("send",)]


def test_send_does_the_steps_in_order_and_says_so_briefly():
    tool, ui = tool_with("Hansa (Abc Mech)")
    result = tool.execute(tool.Args(action="send", to="hansa (abc mech)", text="  Running late  "), ctx())
    assert result.ok and result.data["sent"] is True and len(result.message) < 40
    assert ui.names == ["ready", "search", "open", "write", "send"] and ("write", "Running late") in ui.calls


def test_a_call_opens_the_chat_then_presses_the_right_button():
    tool, ui = tool_with("Hansa (Abc Mech)")
    result = tool.execute(tool.Args(action="call", to="Hansa (Abc Mech)", video=True), ctx())
    assert result.ok and result.message == "Calling Hansa (Abc Mech)." and result.data["sent"] is False
    assert ui.names == ["ready", "search", "open", "call"] and ui.calls[-1] == ("call", True, "Hansa (Abc Mech)")
    assert "write" not in ui.names and "send" not in ui.names


def test_opening_a_chat_types_and_sends_nothing():
    tool, ui = tool_with("Hansa (Abc Mech)")
    result = tool.execute(tool.Args(action="open", to="Hansa (Abc Mech)"), ctx())
    assert result.ok and ui.names == ["ready", "search", "open"]


def test_several_people_fitting_is_one_short_question_and_nothing_is_opened():
    tool, ui = tool_with("Krithik(Abc Cse)", "Krithik (Abc Mech)", "Krithik (Clg)", "Krithik Computer Lab")
    result = tool.execute(tool.Args(action="send", to="Krithik", text="hi"), ctx())
    assert not result.ok and result.message.startswith("Which one:") and result.untrusted
    assert result.message.count(",") == 2 and len(result.message) < 100             # three names at most
    assert "open" not in ui.names and "write" not in ui.names and ("clear",) in ui.calls


def test_nobody_by_that_name_is_said_in_one_line():
    tool, ui = tool_with("Hansa (Abc Mech)", "Pradeep Sr(Abc Cse)")
    result = tool.execute(tool.Args(action="send", to="Nobody Atall", text="hi"), ctx())
    assert not result.ok and result.error_type is ErrorType.NOT_FOUND and "Nobody Atall" in result.message
    assert [c for c in ui.calls if c[0] == "search"] == [("search", "Nobody Atall"), ("search", "Nobody")]
    assert "open" not in ui.names and result.data["sent"] is False


def test_a_one_word_name_is_searched_once():
    tool, ui = tool_with("Hansa (Abc Mech)")
    tool.execute(tool.Args(action="send", to="Zed", text="hi"), ctx())
    assert [c for c in ui.calls if c[0] == "search"] == [("search", "Zed")]


@pytest.mark.parametrize("step", ["ready", "search", "open", "write", "send", "call"])
def test_a_problem_at_any_step_is_reported_and_nothing_after_it_happens(step):
    action = "call" if step == "call" else "send"
    tool, ui = tool_with("Hansa (Abc Mech)", fail_on=step, fail_with="WhatsApp stopped answering.")
    result = tool.execute(tool.Args(action=action, to="Hansa (Abc Mech)", text="hi"), ctx())
    assert not result.ok and result.message == "WhatsApp stopped answering." and result.data["sent"] is False
    order = ["ready", "search", "open", "write", "send", "call"]
    assert ui.names[-1] == step and not any(n in ui.names for n in order[order.index(step) + 1:])


def test_a_group_cannot_be_voice_called_and_that_is_said_plainly():
    tool, _ = tool_with("Mech C", fail_on="call", fail_with="Mech C is a group, and I can only call people.")
    result = tool.execute(tool.Args(action="call", to="Mech C"), ctx())
    assert not result.ok and "group" in result.message


def test_without_a_driver_names_cannot_be_used_but_say_so():
    tool = WhatsAppTool(WhatsAppSettings(), ui=None)
    result = tool.execute(tool.Args(action="send", to="Hansa", text="hi"), ctx())
    assert not result.ok and "can't control WhatsApp" in result.message


@pytest.mark.parametrize("text", ["   ", ""])
def test_an_empty_message_is_refused_before_anyone_is_asked(text):
    tool, ui = tool_with("Hansa (Abc Mech)")
    args = tool.Args(action="send", to="Hansa", text=text)
    assert "What should the message say" in tool.preflight(args).message
    assert not tool.execute(args, ctx()).ok and ui.calls == []


def test_the_message_is_cleaned_of_control_characters():
    tool, ui = tool_with("Hansa (Abc Mech)")
    tool.execute(tool.Args(action="send", to="Hansa (Abc Mech)", text="hi\x00\x07 there"), ctx())
    assert ("write", "hi there") in ui.calls


def test_whatsapp_budget():
    spec = WhatsAppTool.spec()
    assert len(spec.description) < 200 and len(spec.description) + len(json.dumps(spec.input_schema)) < 800


# ---------------------------------------------------------------------------------------------------------
# A phone number that is said aloud: the official link
# ---------------------------------------------------------------------------------------------------------

def number_tool(*, foreground="WhatsApp", process="WhatsApp.Root.exe", opener_error=None, enter_ok=True, ui=None):
    links, enters, browser = [], [], []

    def opener(link):
        if opener_error:
            raise opener_error
        links.append(link)

    def press_enter(c):
        enters.append(1)
        return ToolResult.success("Pressed Enter in WhatsApp.") if enter_ok else ToolResult.failure("no focus")

    window = SimpleNamespace(title=foreground, process_name=process) if foreground else None
    ui = ui if ui is not None else FakeUi([])
    tool = WhatsAppTool(WhatsAppSettings(open_wait_s=1.0), ui=ui, opener=opener, press_enter=press_enter,
                        foreground=lambda: window, browser=browser.append)
    return tool, links, enters, browser


def test_the_deep_link_carries_the_number_and_a_safely_quoted_message():
    text = "Hi! Are you free at 5 & can we talk?\nLine two \U0001f642"
    link = deep_link("919876543210", text)
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(link).query)
    assert link.startswith("whatsapp://send?phone=919876543210&text=") and query["text"] == [text]
    assert "\n" not in link and " " not in link
    assert web_link("919876543210") == "https://wa.me/919876543210"


def test_a_number_opens_its_chat_then_presses_enter_once():
    tool, links, enters, _ = number_tool()
    result = tool.execute(tool.Args(action="send", to="98765 43210", text="Running late"), ctx())
    assert result.ok and result.data["sent"] is True and result.message == "Sent to +919876543210."
    assert links == [deep_link("919876543210", "Running late")] and enters == [1]
    assert tool.ui.calls == [("verify", "Running late")]              # the chat was checked before Enter


def test_a_number_with_a_country_code_is_used_as_given():
    tool, links, *_ = number_tool()
    assert tool.execute(tool.Args(action="send", to="+1 415 555 0132", text="hi"), ctx()).ok
    assert links[0].startswith("whatsapp://send?phone=14155550132")


def test_enter_is_never_pressed_if_whatsapp_isnt_in_front():
    tool, links, enters, _ = number_tool(foreground="Untitled - Notepad", process="notepad.exe")
    result = tool.execute(tool.Args(action="send", to="98765 43210", text="hi"), ctx())
    assert not result.ok and result.data["sent"] is False and enters == []


def test_a_failed_enter_is_not_reported_as_sent():
    tool, _, enters, _ = number_tool(enter_ok=False)
    result = tool.execute(tool.Args(action="send", to="98765 43210", text="hi"), ctx())
    assert not result.ok and result.data["sent"] is False and "couldn't press send" in result.message


def test_without_the_app_the_chat_opens_in_the_browser_and_nothing_is_sent():
    tool, links, enters, browser = number_tool(opener_error=OSError(1155, "No application is associated"))
    result = tool.execute(tool.Args(action="send", to="98765 43210", text="hi"), ctx())
    assert result.ok and result.data["sent"] is False and enters == []
    assert browser == [web_link("919876543210", "hi")] and "press send" in result.message.lower()


def test_opening_a_number_sends_nothing():
    tool, links, enters, _ = number_tool()
    assert tool.execute(tool.Args(action="open", to="98765 43210"), ctx()).ok
    assert links == ["whatsapp://send?phone=919876543210"] and enters == []


def test_calling_a_number_opens_its_chat_then_presses_call():
    ui = FakeUi([])
    tool, links, enters, _ = number_tool(ui=ui)
    result = tool.execute(tool.Args(action="call", to="98765 43210"), ctx())
    assert result.ok and result.message == "Calling +919876543210." and enters == []
    assert links == ["whatsapp://send?phone=919876543210"] and ui.calls == [("call", False, "+919876543210")]


def test_control_characters_never_reach_the_link():
    tool, links, *_ = number_tool()
    tool.execute(tool.Args(action="send", to="98765 43210", text="hi\x00\x07there"), ctx())
    assert "%00" not in links[0] and "%07" not in links[0]


def test_a_number_that_cannot_be_one_is_refused_before_anyone_is_asked():
    tool, links, *_ = number_tool()
    args = tool.Args(action="send", to="+1234567", text="hi")          # looks like a number, too short to be one
    assert "phone number" in tool.preflight(args).message
    result = tool.execute(args, ctx())
    assert not result.ok and "phone number" in result.message and links == []


def test_a_short_run_of_digits_is_a_name_not_a_number():
    tool, ui = tool_with("Priya")
    assert tool.execute(tool.Args(action="send", to="12345", text="hi"), ctx()).ok is False
    assert ("search", "12345") in ui.calls and not any("link" in str(c) for c in ui.calls)


# ---------------------------------------------------------------------------------------------------------
# The rule that messaging and calling always ask (and ask only about the person)
# ---------------------------------------------------------------------------------------------------------

def _call(action, **extra):
    return ToolCall("c1", "whatsapp", {"action": action, "to": "Chandu Clg", **extra})


@pytest.mark.parametrize("overrides, auto", [({"whatsapp": "allow"}, 1), ({}, 2), ({"whatsapp": "allow"}, 2)])
@pytest.mark.parametrize("action, extra", [("send", {"text": "hi"}), ("call", {})])
def test_no_setting_can_make_a_message_or_call_skip_the_question(overrides, auto, action, extra):
    tool, ui = tool_with("chandu(Clg)")
    executor, confirmer = executor_for(tool, overrides=overrides, auto=auto, answer=False)
    result = executor.execute(_call(action, **extra), Task(goal="t"))
    assert len(confirmer.requests) == 1 and not result.ok and ui.calls == []
    summary = confirmer.requests[0].summary
    assert "Chandu Clg" in summary and "hi" not in summary.replace("Chandu", "")      # the person, not the text


def test_the_spoken_question_is_short_and_has_only_the_name():
    tool, _ = tool_with("chandu(Clg)")
    executor, confirmer = executor_for(tool, overrides={"whatsapp": "allow"}, answer=False)
    executor.execute(_call("send", text="meet me at 5, bring the 3 files"), Task(goal="t"))
    question = confirmer.requests[0].summary
    assert question == "message Chandu Clg on WhatsApp"
    assert "5" not in question and "+" not in question                                  # no text, no number


def test_an_explicit_block_still_blocks():
    tool, ui = tool_with("chandu(Clg)")
    executor, confirmer = executor_for(tool, overrides={"whatsapp": "block"})
    result = executor.execute(_call("send", text="hi"), Task(goal="t"))
    assert not result.ok and not confirmer.requests and ui.calls == []


def test_after_a_yes_the_message_is_sent_and_after_a_yes_the_call_is_made():
    for action, extra, last in (("send", {"text": "hi"}, "send"), ("call", {}, "call")):
        tool, ui = tool_with("chandu(Clg)")
        executor, confirmer = executor_for(tool, overrides={"whatsapp": "allow"}, answer=True)
        result = executor.execute(_call(action, **extra), Task(goal="t"))
        assert result.ok and len(confirmer.requests) == 1 and ui.names[-1] == last


def test_opening_a_chat_asks_nothing():
    tool, ui = tool_with("chandu(Clg)")
    executor, confirmer = executor_for(tool, overrides={"whatsapp": "allow"}, answer=False)
    result = executor.execute(_call("open"), Task(goal="t"))
    assert result.ok and not confirmer.requests and ui.names[-1] == "open"


def test_nobody_to_ask_about_means_no_question_only_the_answer():
    tool, ui = tool_with("chandu(Clg)")
    executor, confirmer = executor_for(tool, overrides={"whatsapp": "allow"}, answer=True)
    result = executor.execute(_call("send", text="   "), Task(goal="t"))
    assert not result.ok and "What should the message say" in result.message and not confirmer.requests
