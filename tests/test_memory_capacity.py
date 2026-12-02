"""Memory capacity: hundreds of notes, the related ones shown with each request, and `search`."""

import pytest

from app.agent.brain import Agent
from app.agent.cancellation import CancelToken
from app.errors import ErrorType
from app.memory import LISTED_NOTES, MAX_NOTES, MAX_RENDER_CHARS, MemoryStore
from app.tools.base import ToolContext
from app.tools.memory import MemoryArgs, MemoryTool


@pytest.fixture
def store(tmp_path):
    return MemoryStore(tmp_path / "data" / "memory.json")


def fill(store, count, start=0):
    for i in range(start, start + count):
        store.remember(f"filler fact number {i} about nothing in particular")


def run(tool, **kw):
    return tool.execute(MemoryArgs(**kw), ToolContext(cancel=CancelToken(), timeout_s=5))


def test_holds_hundreds_of_notes_and_survives_a_restart(store, tmp_path):
    assert MAX_NOTES >= 300
    fill(store, MAX_NOTES)
    again = MemoryStore(tmp_path / "data" / "memory.json")
    assert len(again.notes()) == MAX_NOTES
    assert again.notes()[0] == "filler fact number 0 about nothing in particular"


def test_an_old_related_note_beats_newer_unrelated_ones(store):
    store.remember("My sister Nila's birthday is on 4 March")
    fill(store, 60)
    plain = store.render()
    assert "Nila" not in plain  # without a request, only the newest notes fit
    asked = store.render("When is Nila's birthday?")
    assert "Nila's birthday is on 4 March" in asked
    assert len(asked) <= MAX_RENDER_CHARS


def test_word_forms_match(store):
    store.remember("Prefers playing chess in the evening")
    fill(store, 60)
    assert "chess" in store.render("Do I like to play chess?")


def test_related_notes_are_shown_in_saved_order_and_topped_up_with_the_newest(store):
    store.remember("Allergic to peanuts")
    fill(store, 40)
    store.remember("Peanut butter is banned at home")
    out = store.render("anything with peanuts?")
    first, second = out.index("Allergic to peanuts"), out.index("Peanut butter is banned")
    assert first < second
    assert "filler fact number 39" in out  # room left over goes to the newest


def test_stop_words_alone_do_not_count_as_related(store):
    store.remember("The office is on the third floor")
    fill(store, 60)
    assert "third floor" not in store.render("what is the time")


def test_search_ranks_matches_and_ignores_unrelated(store):
    store.remember("Favourite food is biryani")
    store.remember("Cooks biryani every Sunday")
    store.remember("Works as a designer")
    found = store.search("biryani")
    assert found == ["Cooks biryani every Sunday", "Favourite food is biryani"]
    assert store.search("cricket") == []
    assert store.search("   ") == []


def test_listing_reads_the_newest_and_counts_the_rest(store):
    store.remember("Asha", "name")
    fill(store, LISTED_NOTES + 7)
    text = store.listing()
    assert text.startswith("I remember: your name is Asha;")
    assert f"filler fact number {LISTED_NOTES + 6} " in text
    assert "filler fact number 0 " not in text
    assert "and 7 older notes" in text


def test_listing_is_unchanged_for_a_few_notes(store):
    store.remember("likes tea")
    assert store.listing() == "I remember: likes tea."


def test_tool_search_action(store):
    tool = MemoryTool(store)
    store.remember("Gym on Tuesdays and Thursdays")
    hit = run(tool, action="search", fact="gym")
    assert hit.ok and "Gym on Tuesdays" in hit.message and hit.data["notes"]
    miss = run(tool, action="search", fact="swimming")
    assert miss.ok and "nothing saved about swimming" in miss.message
    empty = run(tool, action="search")
    assert not empty.ok and empty.error_type is ErrorType.INVALID_COMMAND


def test_the_agent_passes_the_request_to_memory(store):
    store.remember("Daughter's school is Green Valley")
    fill(store, 60)

    class Registry:
        def get(self, name):
            return MemoryTool(store) if name == "memory" else None

    agent = Agent.__new__(Agent)
    agent.registry = Registry()
    assert "Green Valley" in agent._known_about_user("which school does my daughter go to")
    assert "Green Valley" not in agent._known_about_user()
