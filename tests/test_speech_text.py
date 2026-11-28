"""speakable() / split_sentences(): table-driven."""

import pytest

from app.voice.speech_text import speakable, split_sentences


@pytest.mark.parametrize("text, expected", [
    # plain text is untouched (apart from a closing full stop being added to lines)
    ("Hello there.", "Hello there."),
    ("Open Notepad", "Open Notepad."),
    ("It is 42, not 7.5!", "It is 42, not 7.5!"),
    ("The year 2024 was long.", "The year 2024 was long."),
    ("Is it open?", "Is it open?"),
    ("", ""),
    ("   ", ""),
    # markdown
    ("**Bold** and *italic* and __bold__ and _italic_.", "Bold and italic and bold and italic."),
    ("***both*** now", "both now."),
    ("Run `pip install x` first.", "Run pip install x first."),
    ("# Heading\nBody text.", "Heading. Body text."),
    ("## Sub heading", "Sub heading."),
    ("- one\n- two\n* three", "one. two. three."),
    ("1. first\n2. second\n3) third", "first. second. third."),
    ("> quoted text", "quoted text."),
    ("~~gone~~ stays", "gone stays."),
    ("snake_case_name stays", "snake_case_name stays."),
    ("2 * 3 * 4", "2 * 3 * 4."),
    ("```python\nprint(1)\n```\nDone.", "print(1). Done."),
    ("---\nText", "Text."),
    ("<b>bold</b> html", "bold html."),
    ("| a | b |\n|---|---|\n| 1 | 2 |", "a, b. 1, 2."),
    # links and urls
    ("See [the docs](https://example.com/a) now.", "See the docs now."),
    ("![diagram](http://x.io/y.png) here", "diagram here."),
    ("Go to https://example.com/path?q=1 today", "Go to today."),
    ("Visit www.example.com for more", "Visit for more."),
    ("[wiki](https://en.wikipedia.org/wiki/Foo_(bar)) page", "wiki page."),
    # lines become sentences
    ("Line one\nLine two.\nLine three:", "Line one. Line two. Line three."),
    ("First\n\n\nSecond", "First. Second."),
    ("a\r\nb", "a. b."),
    # emoji
    ("Great job 😀 team 👍!", "Great job team!"),
    ("Sunny ☀️ today", "Sunny today."),
    # degrees
    ("It is 31 °C outside", "It is 31 degrees Celsius outside."),
    ("It is 31°C outside", "It is 31 degrees Celsius outside."),
    ("It is 88°F", "It is 88 degrees Fahrenheit."),
    ("Down to -5°C tonight", "Down to -5 degrees Celsius tonight."),
    ("Around 21.5°C", "Around 21.5 degrees Celsius."),
    ("A 90° turn", "A 90 degrees turn."),
    # percent and ampersand
    ("Battery at 45%", "Battery at 45 percent."),
    ("45 % full", "45 percent full."),
    ("Tom & Jerry", "Tom and Jerry."),
    ("R&D team", "R and D team."),
    # times
    ("At 16:33 today", "At 4:33 PM today."),
    ("At 09:05 today", "At 9:05 AM today."),
    ("Meet at 10:00", "Meet at 10 AM."),
    ("Meet at 12:00", "Meet at 12 PM."),
    ("Meet at 00:15", "Meet at 12:15 AM."),
    ("Meet at 23:59", "Meet at 11:59 PM."),
    ("Meet at 12:30", "Meet at 12:30 PM."),
    ("Meet at 4:33 PM", "Meet at 4:33 PM."),          # already spoken style
    ("Meet at 4:33 p.m.", "Meet at 4:33 p.m."),
    ("From 10:00-11:30", "From 10 AM to 11:30 AM."),
    ("Ratio 3:1", "Ratio 3:1."),                      # not a time
    ("Runtime 1:30:45", "Runtime 1:30:45."),          # a duration, left alone
    # thousands separators
    ("Costs 1,200 dollars", "Costs 1200 dollars."),
    ("About 1,234,567 people", "About 1234567 people."),
    ("Items 1,2,3 here", "Items 1,2,3 here."),         # a list, not a number
    # ranges
    ("Wait 3-5 minutes", "Wait 3 to 5 minutes."),
    ("Between 3.5-4.5 meters", "Between 3.5 to 4.5 meters."),
    ("Pages 10–12", "Pages 10 to 12."),
    ("well-known and x-ray", "well-known and x-ray."),
    ("Date 2024-05-17", "Date 2024-05-17."),
    ("5 - 3 = 2", "5 - 3 = 2."),
    ("-5", "-5."),
    # abbreviations
    ("Use tools, e.g. a hammer", "Use tools, for example, a hammer."),
    ("Fast, i.e. quick", "Fast, that is, quick."),
    ("Cats vs. dogs", "Cats versus dogs."),
    ("Apples, pears, etc. are fruit", "Apples, pears, etcetera are fruit."),
    ("Bring milk, eggs, etc.", "Bring milk, eggs, etcetera."),
    ("approx. 5 km", "approximately 5 km."),
    ("Dr. Smith is in", "Dr. Smith is in."),
    # repeated spaces / punctuation
    ("Hello    there", "Hello there."),
    ("Wait... what", "Wait, what."),
    ("Wait...", "Wait."),
    ("Really?!?!", "Really?"),
    ("Yes,, no ;; maybe", "Yes, no; maybe."),
    ("Hi , there .", "Hi, there."),
    ("Done!!!", "Done!"),
    ("What?! Really", "What?! Really."),
    # quotes
    ("It’s “fine”", "It's \"fine\"."),
    # a realistic reply
    ("**Weather in London:**\n- Now: 18°C & cloudy\n- Humidity: 65%\n- Next rain at 16:30\nSee https://met.office.uk/x",
     "Weather in London. Now: 18 degrees Celsius and cloudy. Humidity: 65 percent. Next rain at 4:30 PM. See."),
])
def test_speakable(text, expected):
    assert speakable(text) == expected


def test_speakable_is_idempotent_on_its_output():
    for text in ["It is 31°C & 45% at 16:33, e.g. 3-5 pm.", "**x** [y](http://z.io) 1,200"]:
        once = speakable(text)
        assert speakable(once) == once


@pytest.mark.parametrize("text, expected", [
    ("", []),
    ("   ", []),
    ("Hello.", ["Hello."]),
    ("One. Two. Three.", ["One.", "Two.", "Three."]),
    ("Really? Yes! Fine.", ["Really?", "Yes!", "Fine."]),
    ("No terminator", ["No terminator"]),
    ("First. Second without end", ["First.", "Second without end"]),
    ("Pi is 3.5 or so. Next.", ["Pi is 3.5 or so.", "Next."]),
    ("Version 2.0 is out. Update now.", ["Version 2.0 is out.", "Update now."]),
    ("Dr. Smith paid. He left.", ["Dr. Smith paid.", "He left."]),
    ("Mr. and Mrs. Jones met J. Smith. Fine.", ["Mr. and Mrs. Jones met J. Smith.", "Fine."]),
    ("Use tools, e.g. a hammer. Then rest.", ["Use tools, e.g. a hammer.", "Then rest."]),
    ("It is 4:33 PM. Go home.", ["It is 4:33 PM.", "Go home."]),
    ("It was 5 p.m. today. Fine.", ["It was 5 p.m. today.", "Fine."]),
    ("No. I mean yes.", ["No.", "I mean yes."]),
    ('He said "stop." Then left.', ['He said "stop."', "Then left."]),
    ("Wait. and then", ["Wait. and then"]),     # lower-case continuation: not a boundary
    ("What?! Really.", ["What?!", "Really."]),
    ("  spaced   out.   Next one.  ", ["spaced   out.", "Next one."]),
])
def test_split_sentences(text, expected):
    assert split_sentences(text) == expected


def test_split_keeps_all_words():
    text = "Dr. Who met Mr. Smith at 3.5 percent. Then e.g. this! Really? Yes."
    assert " ".join(split_sentences(text)) == text
