"""Sending messages and calling by voice: the no-model quick path, the names Jarvis learns, the "which one?"
follow-up that is answered once, and the faster search. The WhatsApp app is replaced by fakes (and nothing
here sends anything to anyone)."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from app.agent.cancellation import CancelToken
from app.agent.messaging import parse
from app.agent.quick import QuickCommands
from app.agent.state import Task
from app.config.settings import WhatsAppSettings
from app.llm.base import ToolCall
from app.security.risk import RiskLevel
from app.tools.applications import AppResolver
from app.tools.base import ToolContext
from app.tools.desktop import UiNode
from app.tools.whatsapp import WhatsAppTool
from app.tools.whatsapp_names import NameBook, phonetic
from app.tools.whatsapp_ui import Entry, UiaWhatsAppUi
from tests.test_integrations import executor_for
from tests.test_whatsapp import FakeUi, ctx, people


# -- understanding the request ---------------------------------------------------------------------------

@pytest.mark.parametrize("say,expected", [
    ("Send hi to Chandu.", {"action": "send", "to": "Chandu", "text": "Hi"}),
    ("Send high to Chandu Clg", {"action": "send", "to": "Chandu Clg", "text": "Hi"}),        # "high" = "hi"
    ("Hey Jarvis, please send I'll be late to Barath.", {"action": "send", "to": "Barath", "text": "I'll be late"}),
    ("Send a message to Chandu saying I'll be late", {"action": "send", "to": "Chandu", "text": "I'll be late"}),
    ("message Chandu saying meet me at 5", {"action": "send", "to": "Chandu", "text": "Meet me at 5"}),
    ("text Barath I am on my way", {"action": "send", "to": "Barath", "text": "I am on my way"}),
    ("tell Chandu that the exam is cancelled", {"action": "send", "to": "Chandu", "text": "The exam is cancelled"}),
    ("send I want to talk to you to Chandu", {"action": "send", "to": "Chandu", "text": "I want to talk to you"}),
    ("call Hansa", {"action": "call", "to": "Hansa", "video": False}),
    ("Call Chandu on WhatsApp.", {"action": "call", "to": "Chandu", "video": False}),
    ("video call Barath", {"action": "call", "to": "Barath", "video": True}),
    ("give Barath a video call", {"action": "call", "to": "Barath", "video": True}),
    ("start a video call with Chandu", {"action": "call", "to": "Chandu", "video": True}),
])
def test_messages_and_calls_are_understood_with_their_capitals(say, expected):
    assert parse(say) == expected


@pytest.mark.parametrize("say", [
    "send a message to Chandu",                # nothing to say: ask
    "send a message to Chandu to come home",   # ambiguous: the model decides
    "send hi to everyone", "send the file to me", "message it", "tell me a joke", "tell what time it is",
    "call it a day", "call me back", "text chandu", "open whatsapp", "what is the weather", "ask who is the president",
])
def test_anything_unclear_is_left_to_the_model(say):
    assert parse(say) is None


def test_the_split_between_name_and_message_uses_the_known_names():
    names = NameBook()
    names.learn(["Chandu Clg", "Barath"])
    assert parse("message Chandu Clg hi there", names.best_prefix) == {"action": "send", "to": "Chandu Clg", "text": "Hi there"}
    assert parse("message Barath hi there", names.best_prefix) == {"action": "send", "to": "Barath", "text": "Hi there"}
    # an unknown name is one word, as before
    assert parse("message Zed hi there") == {"action": "send", "to": "Zed", "text": "Hi there"}


def make_quick(names=None, contextual=None):
    resolver = AppResolver({}, start_menu_dirs=[], use_system_lookup=False, installed_apps=lambda: [])
    return QuickCommands(resolver, {"whatsapp", "system_info"}, names=names, contextual=contextual)


def test_the_quick_path_turns_a_message_into_a_tool_call_without_the_model():
    call = make_quick().match("Send hi to Chandu.")
    assert (call.name, call.arguments) == ("whatsapp", {"action": "send", "to": "Chandu", "text": "Hi"})
    call = make_quick().match("video call Barath")
    assert call.arguments == {"action": "call", "to": "Barath", "video": True}


def test_two_different_requests_in_one_go_still_go_to_the_model():
    assert make_quick().match("Send hi to Chandu. Call Barath.") is None
    assert make_quick().match("Send hi to Chandu. Send hi to Chandu.") is not None      # doubled by the recogniser


def test_quick_replies_keep_a_question_mark():
    from app.tools.base import ToolResult

    call = ToolCall("1", "whatsapp", {})
    assert QuickCommands.reply(call, ToolResult.failure("Which one: A, B?")) == "Which one: A, B?"
    assert QuickCommands.reply(call, ToolResult.success("Sent to Chandu.")) == "Sent to Chandu."


# -- the name book ---------------------------------------------------------------------------------------

def test_misheard_names_sound_like_the_real_ones():
    assert phonetic("Nogzai") == phonetic("Nagesh")
    assert phonetic("Bharath") == phonetic("Barath")
    assert phonetic("Oma") == phonetic("Uma")


def test_closest_names_for_what_the_log_showed_being_misheard():
    names = NameBook()
    names.learn(["Nagesh Office(Abc Mech)", "Nagesh(10th)", "Uma Sekhar Rao", "Barath(Abc Mech)", "Chandu(Clg)"])
    assert set(names.closest("Nogzai")) == {"Nagesh Office(Abc Mech)", "Nagesh(10th)"}
    assert names.closest("Ouma Shekar") == ["Uma Sekhar Rao"]
    assert names.closest("Bharath") == ["Barath(Abc Mech)"]
    assert names.closest("Zebra") == [] and names.closest("") == []


def test_names_and_shortcuts_survive_a_restart_and_a_broken_file_is_ignored(tmp_path):
    path = tmp_path / "names.json"
    a = NameBook(path)
    a.learn(["Chandu(Clg)", "Barath"])
    a.set_alias("Nagesh", "Nagesh Office(Abc Mech)")
    b = NameBook(path)
    assert b.names() == ["Chandu(Clg)", "Barath"] and b.alias("nagesh") == "Nagesh Office(Abc Mech)"
    path.write_text("{oops", encoding="utf-8")
    assert NameBook(path).names() == []


def test_learning_keeps_recent_first_and_refuses_junk():
    names = NameBook()
    names.learn(["A One", "B Two"])
    names.learn(["B Two", "Row 10:25 am", "", "x" * 80, "+91 99887 76655 (You)"])
    assert names.names() == ["B Two", "A One"]


def test_the_vocabulary_is_words_for_the_recogniser():
    names = NameBook()
    names.learn(["Nagesh Office(Abc Mech)", "Uma Sekhar Rao", "Al"])
    words = names.vocabulary()
    assert {"Nagesh", "Office", "Uma", "Sekhar"} <= set(words) and "Al" not in words


# -- "which one?" is answered once -----------------------------------------------------------------------

def tool_with(*listed, names=None):
    ui = FakeUi(people(*listed))
    tool = WhatsAppTool(WhatsAppSettings(open_wait_s=1.0), ui=ui, names=names or NameBook())
    return tool, ui


def send(tool, to, text="hi"):
    return tool.execute(tool.Args(action="send", to=to, text=text), ctx())


def test_a_short_answer_picks_the_person_and_it_is_remembered():
    tool, ui = tool_with("Nagesh Office(Abc Mech)", "Nagesh(10th)")
    first = send(tool, "Nagesh")
    assert not first.ok and first.message.startswith("Which one:")
    args = tool.answer_pending("the second one")
    assert args == {"action": "send", "to": "Nagesh(10th)", "text": "hi", "video": False}
    result = tool.execute(tool.Args(**args), ctx())
    assert result.ok and result.message == "Sent to Nagesh(10th)."
    assert tool.names.alias("Nagesh") == "Nagesh(10th)"
    # the next time "Nagesh" means that person without a question
    ui.calls.clear()
    again = send(tool, "Nagesh", "see you")
    assert again.ok and ui.calls[1] == ("search", "Nagesh(10th)") and ("write", "see you") in ui.calls


@pytest.mark.parametrize("answer,expected", [
    ("the first one", "Nagesh Office(Abc Mech)"), ("first", "Nagesh Office(Abc Mech)"), ("number two", "Nagesh(10th)"),
    ("the last one", "Nagesh(10th)"), ("Office", "Nagesh Office(Abc Mech)"), ("the 10th one", "Nagesh(10th)"),
    ("Nagesh 10th", "Nagesh(10th)"),
])
def test_ways_of_answering_which_one(answer, expected):
    tool, _ = tool_with("Nagesh Office(Abc Mech)", "Nagesh(10th)")
    send(tool, "Nagesh")
    assert tool.answer_pending(answer)["to"] == expected


@pytest.mark.parametrize("answer,expected", [
    # Speech recognition spells the answer its own way: the name and its label still pick one person.
    ("Bharath Avanee Mech", "Barath Office(Avani Mech)"),
    ("Barath Avanni Mech", "Barath Office(Avani Mech)"),
    ("Bharath Ofice", "Barath Office(Avani Mech)"),
    ("Bharat Tenth", None),            # "Tenth" isn't how the name is written ("10th"), and "Bharat" fits both
    ("Bharath", None),                 # fits both: still a question
    ("Sharath Office", None),          # a different name, not a spelling of this one
])
def test_an_answer_spelled_differently_still_picks_the_person(answer, expected):
    tool, _ = tool_with("Barath Office(Avani Mech)", "Barath(10th)", "Sanath (Gpm)")
    send(tool, "Barath")
    picked = tool.answer_pending(answer)
    assert (picked or {}).get("to") == expected


def test_a_question_asked_on_the_phone_is_answered_on_the_phone():
    """Speech overheard at the PC must not close a question just asked on the phone (2026-12-08)."""
    from app.agent.cancellation import CancelToken
    from app.tools.base import ToolContext

    tool, _ = tool_with("Barath Office(Avani Mech)", "Barath(10th)")
    phone = ToolContext(cancel=CancelToken(), timeout_s=30, origin="telegram")
    asked = tool.execute(tool.Args(action="call", to="Barath"), phone)
    assert asked.message.startswith("Which one:")
    assert tool.answer_pending("the TV is too loud") is None                  # heard at the PC: not the answer
    assert tool.answer_pending("Barath Avani Mech", "telegram")["to"] == "Barath Office(Avani Mech)"


def test_a_question_asked_out_loud_is_not_answered_from_the_phone():
    tool, _ = tool_with("Barath Office(Avani Mech)", "Barath(10th)")
    send(tool, "Barath")
    assert tool.answer_pending("the first one", "telegram") is None
    assert tool.answer_pending("the first one")["to"] == "Barath Office(Avani Mech)"


def test_the_quick_path_passes_on_where_the_answer_came_from():
    tool, _ = tool_with("Barath Office(Avani Mech)", "Barath(10th)")
    quick = make_quick(names=tool.names, contextual=tool.answer_pending)
    send(tool, "Barath")
    assert quick.match("the first one", origin="telegram") is None
    call = quick.match("the first one")
    assert call.name == "whatsapp" and call.arguments["to"] == "Barath Office(Avani Mech)"


@pytest.mark.parametrize("answer", ["", "what time is it", "Nagesh", "no", "cancel that", "open chrome please now thanks bye"])
def test_other_speech_is_not_an_answer(answer):
    tool, _ = tool_with("Nagesh Office(Abc Mech)", "Nagesh(10th)")
    send(tool, "Nagesh")
    assert tool.answer_pending(answer) is None


def test_no_open_question_means_nothing_to_answer():
    tool, _ = tool_with("Nagesh Office(Abc Mech)", "Nagesh(10th)")
    assert tool.answer_pending("the first one") is None


def test_the_question_expires():
    tool, _ = tool_with("Nagesh Office(Abc Mech)", "Nagesh(10th)")
    send(tool, "Nagesh")
    tool._pending.made -= 500
    assert tool.answer_pending("the first one") is None


def test_a_misheard_name_gets_a_suggestion_and_yes_accepts_it():
    names = NameBook()
    names.learn(["Nagesh Office(Abc Mech)", "Barath(Abc Mech)"])
    tool, ui = tool_with("Nagesh Office(Abc Mech)", names=names)
    ui.listed = []                                           # WhatsApp finds nobody called "Nogzai"
    result = send(tool, "Nogzai")
    assert not result.ok and result.message == \
        "There's nobody called Nogzai in your WhatsApp. Did you mean Nagesh Office(Abc Mech)?"
    ui.listed = people("Nagesh Office(Abc Mech)")
    args = tool.answer_pending("yes")
    assert args["to"] == "Nagesh Office(Abc Mech)"
    assert tool.execute(tool.Args(**args), ctx()).ok
    assert names.alias("Nogzai") == "Nagesh Office(Abc Mech)"            # the same mishearing now works


def test_saying_no_to_a_suggestion_drops_it():
    names = NameBook()
    names.learn(["Nagesh Office(Abc Mech)"])
    tool, ui = tool_with(names=names)
    ui.listed = []
    send(tool, "Nogzai")
    assert tool.answer_pending("no") is None and tool.answer_pending("yes") is None


def test_nobody_known_sounds_like_it_so_it_is_just_nobody():
    tool, ui = tool_with("Hansa (Abc Mech)")
    ui.listed = []
    result = send(tool, "Zebra")
    assert result.message == "There's nobody called Zebra in your WhatsApp." and tool.answer_pending("yes") is None


# -- the confirmation ------------------------------------------------------------------------------------

def call_for(**kw):
    return ToolCall("c1", "whatsapp", {"action": "send", "to": "Chandu Clg", "text": "hi", **kw})


def test_the_question_is_short_and_has_only_the_person():
    tool, ui = tool_with("Chandu(Clg)")
    executor, confirmer = executor_for(tool, overrides={"whatsapp": "allow"}, answer=False)
    executor.execute(call_for(), Task(goal="t"))
    assert confirmer.requests[0].question == "Message Chandu Clg on WhatsApp?"
    executor, confirmer = executor_for(tool, overrides={"whatsapp": "allow"}, answer=False)
    executor.execute(ToolCall("c2", "whatsapp", {"action": "call", "to": "Chandu Clg", "video": True}), Task(goal="t"))
    assert confirmer.requests[0].question == "Video call Chandu Clg on WhatsApp?"


def test_choosing_among_the_offered_people_does_not_ask_a_second_time():
    tool, ui = tool_with("Nagesh Office(Abc Mech)", "Nagesh(10th)")
    executor, confirmer = executor_for(tool, overrides={"whatsapp": "allow"}, answer=True)
    first = executor.execute(ToolCall("c1", "whatsapp", {"action": "send", "to": "Nagesh", "text": "hi"}), Task(goal="t"))
    assert not first.ok and len(confirmer.requests) == 1                    # asked once, for the name said
    args = tool.answer_pending("Office")
    second = executor.execute(ToolCall("c2", "whatsapp", args), Task(goal="t"))
    assert second.ok and len(confirmer.requests) == 1                       # the choice was the answer


@pytest.mark.parametrize("change", [{"text": "something else"}, {"to": "Someone Else"}, {"action": "call"},
                                    {"video": True}])
def test_only_the_very_same_request_skips_the_question(change):
    """What is approved is the request Jarvis asked about: a different text, person or action asks again."""
    tool, ui = tool_with("Nagesh Office(Abc Mech)", "Nagesh(10th)")
    send(tool, "Nagesh")
    args = {**tool.answer_pending("Office"), **change}
    assert tool.always_confirm(tool.Args(**args)) and tool.assess_risk(tool.Args(**args)) is RiskLevel.SENSITIVE


def test_a_fresh_request_always_asks_even_for_a_name_just_offered():
    tool, ui = tool_with("Nagesh Office(Abc Mech)", "Nagesh(10th)")
    send(tool, "Nagesh")
    tool._pending = None                                                    # e.g. it expired or was used
    args = tool.Args(action="send", to="Nagesh(10th)", text="hi")
    assert tool.always_confirm(args) and tool.assess_risk(args) is RiskLevel.SENSITIVE


def test_a_new_request_clears_the_old_question():
    tool, ui = tool_with("Nagesh Office(Abc Mech)", "Nagesh(10th)", "Hansa (Abc Mech)")
    send(tool, "Nagesh")
    assert tool.execute(tool.Args(action="send", to="Hansa (Abc Mech)", text="yo"), ctx()).ok
    assert tool.answer_pending("the first one") is None


def test_the_question_is_not_skipped_for_a_different_tool_call_from_the_quick_path():
    tool, ui = tool_with("Nagesh Office(Abc Mech)", "Nagesh(10th)")
    quick = make_quick(names=tool.names, contextual=tool.answer_pending)
    assert quick.match("the first one") is None                             # no open question yet
    send(tool, "Nagesh")
    call = quick.match("the first one")
    assert call.name == "whatsapp" and call.arguments["to"] == "Nagesh Office(Abc Mech)"


# -- the faster search -----------------------------------------------------------------------------------

def search_node(name, control_type=50029, depth=3):
    return UiNode(control_type=control_type, name=name, depth=depth)


class ScriptedUi(UiaWhatsAppUi):
    """The real search loop over scripted window reads."""

    def __init__(self, reads):
        super().__init__(screen=None, typer=None, presser=None)
        self.reads = list(reads)
        self.snapshots = 0
        self.typed = []

    def _snapshot(self, ctx, region=None):
        self.snapshots += 1
        return object(), list(self.reads.pop(0) if len(self.reads) > 1 else self.reads[0])

    def _focus(self, node, window): return True
    def _keys(self, keys, ctx): pass
    def _type(self, text, ctx): self.typed.append(text)
    def _pause(self, ctx, seconds): pass

    def _search_box(self, nodes):
        return next((n for n in nodes if n.control_type == 50004), None)

    def _box_text(self, node): return node.name

    def _session(self):
        import contextlib
        return contextlib.nullcontext()


def window(query, *rows, results=True, extra=()):
    nodes = [UiNode(control_type=50004, name=query, depth=11, rect=(179, 153, 503, 181))]
    if results:
        nodes.append(UiNode(control_type=50028, name="Search results", depth=10))
    nodes += list(rows) + list(extra)
    return nodes


CHANDU = [search_node("Chats"), search_node("Chandu(Clg) 9:38 am"), search_node("Chandu(Abc Cse) 9:30 am")]


def test_the_search_stops_at_the_first_read_that_has_the_exact_person():
    ui = ScriptedUi([window("Chandu(Clg)", *CHANDU)])
    entries = ui.search("Chandu(Clg)", ctx(), stop_when=lambda es: any(e.name == "Chandu(Clg)" for e in es))
    assert [e.name for e in entries] == ["Chandu(Clg)", "Chandu(Abc Cse)"] and ui.snapshots == 2   # box + one read


def test_without_a_stop_condition_it_waits_for_the_list_to_stop_changing():
    partial = window("Chandu", search_node("Chats"), search_node("Chandu(Clg) 9:38 am"))
    ui = ScriptedUi([partial, partial, window("Chandu", *CHANDU), window("Chandu", *CHANDU)])
    entries = ui.search("Chandu", ctx())
    assert len(entries) == 2 and ui.snapshots == 4        # the box, a partial list, then the full list twice


def test_whatsapp_saying_nothing_was_found_ends_the_wait_at_once():
    none = window("zzq", results=False, extra=[search_node("No chats, contacts or messages found", 50020)])
    ui = ScriptedUi([none])
    assert ui.search("zzq", ctx()) == [] and ui.snapshots == 2


def test_a_list_left_over_from_an_earlier_search_is_never_taken_for_this_one(monkeypatch):
    from app.errors import ToolError

    monkeypatch.setattr("app.tools.whatsapp_ui._RESULTS_WAIT_S", 0.05)
    ui = ScriptedUi([window("Chandu", *CHANDU)])     # the box still says "Chandu" while we asked for "Barath"
    with pytest.raises(ToolError):
        ui.search("Barath", ctx(), stop_when=lambda es: True)


# -- writing and sending without re-reading the window ---------------------------------------------------

class ChatUi(ScriptedUi):
    """The write / send / open steps over scripted reads, recording every key and click."""

    def __init__(self, reads=(), focus_ok=True, box_texts=("",), press_fail=0):
        super().__init__(reads or [[]])
        self.screen = SimpleNamespace(_in_front=lambda window: True)
        self.focus_ok, self.box_texts, self.press_fail = focus_ok, list(box_texts), press_fail
        self.keys, self.pressed, self.focused = [], [], 0

    def _focus(self, node, window):
        self.focused += 1
        return self.focus_ok

    def _keys(self, keys, ctx): self.keys.append(keys)

    def _box_text(self, node):
        return self.box_texts.pop(0) if len(self.box_texts) > 1 else self.box_texts[0]

    def _press(self, node, window):
        self.pressed.append(node.name)
        if self.press_fail:
            self.press_fail -= 1
            raise ToolError("stale", ErrorType.APPLICATION)

    def open_chat_box(self, name="Type a message to Chandu(Clg)", age=0.0):
        box = UiNode(control_type=50004, name=name, depth=11, rect=(821, 934, 1826, 968))
        self._box_name = name
        self._box_ref = (time.monotonic() - age, object(), box)
        return box


from app.errors import ErrorType, ToolError  # noqa: E402


def test_writing_and_sending_reuse_the_box_found_when_the_chat_opened():
    ui = ChatUi(box_texts=["Running late"])
    ui.open_chat_box()
    ui.write("Running late", ctx())
    ui.send(ctx())
    assert ui.snapshots == 0                                   # no new read of the window at all
    assert ui.keys == ["ctrl+a", "enter"] and ui.typed == ["Running late"] and ui.focused == 2


def test_nothing_is_sent_if_the_words_are_not_in_the_box():
    ui = ChatUi(box_texts=["Runing lat"])
    ui.open_chat_box()
    with pytest.raises(ToolError, match="didn't land"):
        ui.write("Running late", ctx())
    assert "enter" not in ui.keys


def test_an_unreadable_box_is_checked_again_in_the_window_before_sending():
    box = UiNode(control_type=50004, name="Type a message to Chandu(Clg)", depth=11, rect=(821, 934, 1826, 968))
    ui = ChatUi(reads=[[box]], box_texts=[None, "Hello"])
    ui.open_chat_box()
    ui.write("Hello", ctx())
    assert ui.snapshots == 1                                   # one fresh look, then the same check as before
    ui2 = ChatUi(reads=[[box]], box_texts=[None, "Something else"])
    ui2.open_chat_box()
    with pytest.raises(ToolError, match="didn't land"):
        ui2.write("Hello", ctx())


def test_an_old_or_unclickable_box_means_the_window_is_read_again():
    box = UiNode(control_type=50004, name="Type a message to Chandu(Clg)", depth=11, rect=(821, 934, 1826, 968))
    old = ChatUi(reads=[[box]])
    old.open_chat_box(age=60)                                  # found a minute ago
    old.send(ctx())
    assert old.snapshots == 1 and old.keys == ["enter"]
    refused = ChatUi(reads=[[box]], focus_ok=False)
    refused.open_chat_box()
    with pytest.raises(ToolError, match="couldn't click into the message box"):
        refused.send(ctx())
    assert "enter" not in refused.keys                         # Enter is never pressed without the focus


def test_a_closed_chat_stops_before_any_typing():
    ui = ChatUi(reads=[[]])
    ui.open_chat_box()
    ui._box_ref = None
    with pytest.raises(ToolError, match="chat closed"):
        ui.write("hi", ctx())
    assert ui.typed == [] and ui.keys == []


def chat_rows(*names):
    return [UiNode(control_type=50029, name=n, depth=3) for n in names]


def test_the_chat_is_opened_from_the_list_the_search_just_read():
    entry = Entry(name="Chandu(Clg)", section="chats", row="Chandu(Clg) 9:38 am")
    composer = UiNode(control_type=50004, name="Type a message to Chandu(Clg)", depth=11, rect=(821, 934, 1826, 968))
    ui = ChatUi(reads=[[composer]])
    ui._last = (time.monotonic(), object(), chat_rows("Chandu(Clg) 9:38 am"))
    ui.open_entry(entry, ctx())
    assert ui.pressed == ["Chandu(Clg) 9:38 am"] and ui.snapshots == 1       # only the wait for the message box
    assert ui._box_name == "Type a message to Chandu(Clg)" and ui._box_ref is not None


def test_a_row_that_is_gone_or_stale_is_looked_up_again_once():
    entry = Entry(name="Chandu(Clg)", section="chats", row="Chandu(Clg) 9:38 am")
    composer = UiNode(control_type=50004, name="Type a message to Chandu(Clg)", depth=11, rect=(821, 934, 1826, 968))
    ui = ChatUi(reads=[chat_rows("Chandu(Clg) 9:38 am"), [composer]], press_fail=1)
    ui._last = (time.monotonic(), object(), chat_rows("Chandu(Clg) 9:38 am"))
    ui.open_entry(entry, ctx())
    assert len(ui.pressed) == 2                                # the stale one failed, the fresh one worked
    gone = ChatUi(reads=[chat_rows("Somebody Else 9:38 am")])
    with pytest.raises(ToolError, match="lost Chandu"):
        gone.open_entry(entry, ctx())
    never = ChatUi(reads=[chat_rows("Chandu(Clg) 9:38 am")], press_fail=5)
    with pytest.raises(ToolError, match="stale"):
        never.open_entry(entry, ctx())


def test_only_the_parts_of_the_window_that_matter_are_read_in_depth():
    ui = ChatUi()
    assert ui._pruner("chat") is None                          # layout not known yet: read everything
    ui._learn_layout([UiNode(control_type=50032, name="WhatsApp", depth=0, rect=(0, 0, 1920, 1000)),
                      UiNode(control_type=50000, name="Resize the chat list panel", depth=5, rect=(666, 56, 702, 1008))])
    assert (ui._frame, ui._split) == ((0, 0, 1920, 1000), 666)
    chat, both, lst = ui._pruner("chat"), ui._pruner("both"), ui._pruner("list")

    def at(rect): return UiNode(control_type=50033, name="", depth=3, rect=rect)

    history, composer, header, chats = at((700, 400, 1900, 600)), at((821, 934, 1826, 968)), at((700, 60, 1900, 130)), at((0, 300, 600, 500))
    assert chat(history) and not chat(composer) and not chat(header) and chat(chats)
    assert both(history) and not both(chats) and not both(composer)
    assert not lst(chats) and lst(history) and lst(composer)
    assert not chat(at((0, 0, 0, 0))) and not lst(at((0, 0, 0, 0)))       # unknown size: never skipped
    assert not chat(at((0, 0, 1920, 1000)))                                 # a container around everything is opened


# -- the phrases that were actually spoken (from logs/jarvis.log, 2026-11-17/18) ---------------------------

@pytest.mark.parametrize("say,expected", [
    ("Send Hi Message to Chandu.", {"action": "send", "to": "Chandu", "text": "Hi"}),
    ("Send a Hi Message to Bharath.", {"action": "send", "to": "Bharath", "text": "Hi"}),
    ("Send high message to Hanish.", {"action": "send", "to": "Hanish", "text": "Hi"}),
    ("Send a high message to CHIP3 again.", {"action": "send", "to": "CHIP3", "text": "Hi"}),
    ("Send Hi to Balu in WhatsApp.", {"action": "send", "to": "Balu", "text": "Hi"}),
    ("Open WhatsApp and send hi to Chindu.", {"action": "send", "to": "Chindu", "text": "Hi"}),
    ("Open WhatsApp, Send Hi to Chandu.", {"action": "send", "to": "Chandu", "text": "Hi"}),
    ("open WhatsApp and send message hi to PDF.", {"action": "send", "to": "PDF", "text": "Hi"}),
    ("open WhatsApp and send hi message to Sriram.", {"action": "send", "to": "Sriram", "text": "Hi"}),
    ("Call Uma Sekhar Rao in WhatsApp.", {"action": "call", "to": "Uma Sekhar Rao", "video": False}),
    ("Call to Ouma Shekar.", {"action": "call", "to": "Ouma Shekar", "video": False}),
    ("Call, Nogzai,", {"action": "call", "to": "Nogzai", "video": False}),
])
def test_the_phrases_actually_spoken_are_understood(say, expected):
    assert parse(say) == expected


@pytest.mark.parametrize("say", [
    "Open WhatsApp.", "Open WhatsApp. Open WhatsApp.", "Close the WhatsApp.", "Is WhatsApp running?",
    "In WhatsApp, search for President and send high message to him.",       # several steps: the model
    "Send a hi message to the president in WhatsApp.",                        # "the president" is not a name
    "Go to WhatsApp and search.", "What was new update in WhatsApp?", "Hi message to Chandu",
])
def test_whatsapp_requests_that_are_not_a_message_are_left_alone(say):
    assert parse(say) is None


def test_a_misheard_sentence_pair_is_not_guessed_at():
    # "Send high tools. Send high to PDF." is two sentences: the quick path leaves it to the model
    assert make_quick().match("Send high tools. Send high to PDF.") is None
