"""The document tool and the OOXML writers/readers in app.office - all inside tmp_path.

Home and the known folders are injected and the opener is a fake, so nothing touches the user's
real folders or opens anything on the desktop. Package-level checks (parts, content types,
relationships, XML well-formedness) need no extra libraries; the round-trip tests use python-docx,
openpyxl and python-pptx when they are installed (dev only) and are skipped otherwise.
"""

from __future__ import annotations

import io
import json
import posixpath
import re
import zipfile
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import pytest
from pydantic import ValidationError

from app import office
from app.agent.cancellation import CancelToken
from app.errors import ErrorType
from app.security.risk import RiskLevel
from app.tools import document
from app.tools.base import ToolContext
from app.tools.document import DocumentArgs, DocumentTool, clean_file_name

R = RiskLevel
NO_RETRY = re.compile(r"try again|retry|re-?try|please try", re.IGNORECASE)
SYMBOLS = re.compile(r"[*#`_\[\]{}<>]|https?://")

LETTER = """Dear Mr. Sharma,

I would like to request **five days** of leave from 1 December to 5 December.
I will finish my pending work before I go.

## Handover
- Reports sent to *Priya*
- Client calls moved

1. Approve the leave
2. Inform the team

Regards,
Ravi"""

EXPENSES = [["Item", "Amount", "Share"], ["Rent", "8000", "40%"], ["Food", 4000, "20%"],
            ["Travel", "1,500.50", None], ["Total", "=SUM(B2:B4)", ""]]

SLIDES = [{"title": "What is climate change", "bullets": ["Long-term shift in temperatures", "Mostly **human** caused"]},
          {"title": "Causes", "bullets": ["- Burning fossil fuels", "Deforestation", "Farming"]},
          {"title": "Effects", "bullets": ["Heatwaves", "Rising seas", "Floods & droughts <severe>"]},
          {"title": "What we can do", "bullets": ["Renewable energy", "Planting trees"]},
          {"title": "Thank you", "bullets": []}]


@pytest.fixture
def ctx():
    return ToolContext(cancel=CancelToken(), timeout_s=10)


@pytest.fixture
def env(tmp_path):
    home = tmp_path.resolve() / "home"
    folders = {
        "desktop": home / "OneDrive" / "Desktop",
        "documents": home / "Documents",
        "downloads": home / "Downloads",
    }
    for folder in folders.values():
        folder.mkdir(parents=True)
    opened: list[str] = []
    tool = DocumentTool(opener=opened.append, home=home, folders=folders)
    return SimpleNamespace(tool=tool, home=home, folders=folders, opened=opened, tmp=tmp_path.resolve(),
                           docs=folders["documents"], desktop=folders["desktop"])


def run(env, ctx, **kwargs):
    return env.tool.execute(DocumentArgs(**kwargs), ctx)


def risk(env, **kwargs):
    return env.tool.assess_risk(DocumentArgs(**kwargs))


# -- package validation (no third-party libraries) ---------------------------------------------

def check_package(data: bytes) -> dict[str, str]:
    """Every part parses, every non-rels part has a content type, every relationship target exists."""
    zf = zipfile.ZipFile(io.BytesIO(data))
    names = zf.namelist()
    assert names[0] == "[Content_Types].xml"
    for required in ("[Content_Types].xml", "_rels/.rels", "docProps/core.xml", "docProps/app.xml"):
        assert required in names
    parts = {name: zf.read(name).decode("utf-8") for name in names}
    for name, xml in parts.items():
        assert xml.startswith('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'), name
        ET.fromstring(xml.encode("utf-8"))
    types = ET.fromstring(parts["[Content_Types].xml"])
    ns = "{http://schemas.openxmlformats.org/package/2006/content-types}"
    defaults = {d.get("Extension") for d in types.iter(ns + "Default")}
    overrides = {o.get("PartName") for o in types.iter(ns + "Override")}
    assert defaults == {"rels", "xml"}
    for part in overrides:
        assert part.lstrip("/") in names, f"content type for a missing part {part}"
    for name in names:
        if name.endswith(".rels") or name == "[Content_Types].xml":
            continue
        assert "/" + name in overrides, f"{name} has no content type override"
        continue
    for name in names:
        if not name.endswith(".rels"):
            continue
        folder = posixpath.dirname(posixpath.dirname(name))
        rels = ET.fromstring(parts[name])
        ids = [rel.get("Id") for rel in rels]
        assert len(ids) == len(set(ids)), name
        for rel in rels:
            target = posixpath.normpath(posixpath.join(folder, rel.get("Target")))
            assert target in names, f"{name} points at a missing {target}"
    return parts


def test_docx_package_is_complete_and_well_formed():
    parts = check_package(office.build_docx(LETTER, title="Leave letter", rows=[["a", "b"], ["1", "2"]]))
    doc = parts["word/document.xml"]
    assert '<w:pStyle w:val="Heading1"/>' in doc and '<w:pStyle w:val="Heading2"/>' in doc
    assert "<w:numId w:val=\"1\"/>" in doc and "<w:numId w:val=\"2\"/>" in doc  # bullets and a numbered list
    assert "<w:b/>" in doc and "<w:i/>" in doc and "<w:br/>" in doc
    assert doc.index("<w:sectPr>") > doc.rindex("</w:tbl>")
    rels = parts["_rels/.rels"]
    assert "relationships/officeDocument" in rels and "metadata/core-properties" in rels
    assert "relationships/extended-properties" in rels
    assert "<dc:title>Leave letter</dc:title>" in parts["docProps/core.xml"]


def test_xlsx_package_numbers_header_and_formula():
    parts = check_package(office.build_xlsx(EXPENSES, sheet_name="Expenses"))
    sheet = parts["xl/worksheets/sheet1.xml"]
    assert '<c r="B2"><v>8000</v></c>' in sheet  # numeric text stored as a number
    assert '<c r="B3"><v>4000</v></c>' in sheet
    assert f'<c r="B4" s="{office.XF_THOUSANDS2}"><v>1500.5</v></c>' in sheet
    assert f'<c r="C2" s="{office.XF_PERCENT}"><v>0.4</v></c>' in sheet
    assert '<c r="B5"><f>SUM(B2:B4)</f></c>' in sheet
    assert re.search(r'<c r="A1" s="1" t="s">', sheet) and 'state="frozen"' in sheet and "<cols>" in sheet
    assert 'fullCalcOnLoad="1"' in parts["xl/workbook.xml"]
    assert '<sheet name="Expenses"' in parts["xl/workbook.xml"]
    assert "sharedStrings" in parts["xl/_rels/workbook.xml.rels"]


def test_pptx_package_has_master_layouts_theme_and_16_9():
    parts = check_package(office.build_pptx(SLIDES, title="Climate Change"))
    pres = parts["ppt/presentation.xml"]
    assert '<p:sldSz cx="12192000" cy="6858000"/>' in pres
    assert pres.count("<p:sldId ") == 6  # the title slide + 5
    assert 'id="2147483648"' in pres
    master = parts["ppt/slideMasters/slideMaster1.xml"]
    assert 'id="2147483649"' in master and 'id="2147483650"' in master and "<p:txStyles>" in master
    assert 'type="title"' in parts["ppt/slideLayouts/slideLayout1.xml"]
    assert 'type="obj"' in parts["ppt/slideLayouts/slideLayout2.xml"]
    assert "<a:clrScheme" in parts["ppt/theme/theme1.xml"]
    assert "slideLayout1.xml" in parts["ppt/slides/_rels/slide1.xml.rels"]  # title slide
    assert "slideLayout2.xml" in parts["ppt/slides/_rels/slide2.xml.rels"]
    assert "slideLayout1.xml" in parts["ppt/slides/_rels/slide6.xml.rels"]  # "Thank you" has no bullets
    assert "Floods &amp; droughts &lt;severe&gt;" in parts["ppt/slides/slide4.xml"]
    assert ">- Burning" not in parts["ppt/slides/slide3.xml"]  # the bullet marker was dropped
    assert '<a:rPr lang="en-US" b="1"/><a:t>human</a:t>' in parts["ppt/slides/slide2.xml"]


def test_invalid_xml_characters_are_removed_and_text_escaped(tmp_path):
    nasty = "A\x01B\x0bC \ufffe & <tag> \"q\" \ud800 end"
    path = tmp_path / "n.docx"
    path.write_bytes(office.build_docx(nasty, title="T & <x>"))
    check_package(path.read_bytes())
    text, _ = office.read_document(path)
    assert "ABC  & <tag> \"q\"  end" in text and "T & <x>" in text
    x = tmp_path / "n.xlsx"
    x.write_bytes(office.build_xlsx([["h\x02"], ["<b>&"]], sheet_name="a[b]:c*?/\\"))
    check_package(x.read_bytes())
    assert office.read_document(x)[0] == "Sheet a b c:\nh\n<b>&"


def test_light_markdown_blocks():
    blocks = office.parse_blocks("# Title\nline one\nline two\n\n- a\n  - sub\n1. x\n\n2. y\nPara\n3. z\n---\n| a | b |\n|---|---|\n| 1 | 2 |")
    kinds = [(b.kind, b.text, b.level, b.list_id) for b in blocks]
    assert kinds[0] == ("h", "Title", 1, 0)
    assert kinds[1] == ("p", "line one\nline two", 0, 0)
    assert kinds[2] == ("ul", "a", 0, 0) and kinds[3] == ("ul", "sub", 1, 0)
    assert kinds[4][0] == "ol" and kinds[5][0] == "ol" and kinds[4][3] == kinds[5][3]  # blank line keeps the list
    assert kinds[7][0] == "ol" and kinds[7][3] != kinds[4][3]  # a paragraph ends it
    assert blocks[8].kind == "hr" and blocks[9].rows == [["a", "b"], ["1", "2"]]
    assert office.parse_inline("**Rent:** 8000 and 5*3*2") == [("Rent:", True, False), (" 8000 and 5*3*2", False, False)]


def test_numbers_and_formulas_are_parsed_safely():
    assert office.parse_number("8000") == (8000, 0)
    assert office.parse_number("1,00,000") == (100000, office.XF_THOUSANDS)
    assert office.parse_number("-2.5") == (-2.5, 0)
    for text in ("007", "+919876543210", "12345678901234567", "1.2.3", "Rs 500", "1,0"):
        assert office.parse_number(text) is None, text
    assert office.safe_formula("=sum(b2:b5)") == "SUM(B2:B5)"
    assert office.safe_formula("=B2*1.5+$C$3") == "B2*1.5+$C$3"
    for bad in ("=cmd|' /C calc'!A0", '=HYPERLINK("http://x","y")', "=WEBSERVICE(A1)", "=Sheet2!A1", "=SUM(A1"):
        assert office.safe_formula(bad) is None, bad
    csv_text = office.build_csv([["a", "b"], ["=cmd|' /C calc'!A0", "-5"], ["@x", "=SUM(B1:B2)"]])
    assert "'=cmd|' /C calc'!A0" in csv_text and ",-5" in csv_text and "'@x" in csv_text
    assert ",=SUM(B1:B2)" in csv_text


# -- create ---------------------------------------------------------------------------------

def test_create_word_letter_saves_opens_and_reads_back(env, ctx):
    result = run(env, ctx, action="create", kind="word", name="leave-letter", content=LETTER, title="Leave Application")
    assert result.ok, result.message
    target = env.docs / "leave-letter.docx"
    assert result.message == "Saved leave-letter.docx in Documents and opened it."
    assert result.data["path"] == str(target) and env.opened == [str(target)]
    assert not SYMBOLS.search(result.message.replace("leave-letter.docx", ""))
    text, complete = office.read_document(target)
    assert complete and text.startswith("Leave Application\nDear Mr. Sharma,")
    assert "five days" in text and "**" not in text and "- Reports sent to Priya" in text and "Regards,\nRavi" in text


def test_kind_comes_from_the_extension_and_conflicts_follow_kind(env, ctx):
    assert run(env, ctx, action="create", name="budget.xlsx", rows=[["a"], ["1"]], open=False).ok
    assert (env.docs / "budget.xlsx").is_file()
    assert run(env, ctx, action="create", name="notes.xlsx", kind="word", content="hi", open=False).ok
    assert (env.docs / "notes.docx").is_file() and not (env.docs / "notes.xlsx.docx").exists()
    assert run(env, ctx, action="create", name="old.doc", content="hi", open=False).ok
    assert (env.docs / "old.docx").is_file()
    assert run(env, ctx, action="create", name="deck", slides=[{"title": "A", "bullets": ["b"]}], open=False).ok
    assert (env.docs / "deck.pptx").is_file()
    assert run(env, ctx, action="create", name="table", rows=[["a"], ["1"]], open=False).ok
    assert (env.docs / "table.xlsx").is_file()


def test_names_are_sanitized(env, ctx):
    assert clean_file_name('my: "plan" <v2>?*|') == "my plan v2"
    assert clean_file_name("CON") == "CON_" and clean_file_name("lpt1.final") == "lpt1.final_"
    assert clean_file_name("..hidden.. ") == "hidden"
    assert len(clean_file_name("x" * 300)) == 100
    result = run(env, ctx, action="create", kind="text", name="a" * 150, content="hi", open=False)
    assert result.ok and len(env.tool.resolve(result.data["path"]).name) <= 100
    result = run(env, ctx, action="create", kind="text", name="..\\..\\escape", content="hi", open=False)
    assert result.ok and result.data["path"] == str(env.docs / "escape.txt")  # a name never walks up
    assert not (env.tmp / "escape.txt").exists() and not (env.home / "escape.txt").exists()
    result = run(env, ctx, action="create", name="report.pdf", content="hi", open=False)
    assert result.ok and result.data["path"] == str(env.docs / "report.docx")


def test_name_without_one_uses_the_title_and_never_overwrites(env, ctx):
    first = run(env, ctx, action="create", kind="word", title="Weekly Report", content="x", open=False)
    second = run(env, ctx, action="create", kind="word", title="Weekly Report", content="y", open=False)
    assert first.ok and second.ok
    assert (env.docs / "Weekly Report.docx").is_file() and (env.docs / "Weekly Report 2.docx").is_file()


def test_folders_resolve_like_the_files_tool(env, ctx):
    result = run(env, ctx, action="create", kind="text", name="todo", folder="desktop", content="x", open=False)
    assert result.ok and result.message == "Saved todo.txt in Desktop."
    assert (env.desktop / "todo.txt").is_file()
    result = run(env, ctx, action="create", kind="text", name="Desktop\\path-in-name.txt", content="x", open=False)
    assert result.ok and (env.desktop / "path-in-name.txt").is_file()
    result = run(env, ctx, action="create", kind="text", name="r", folder="Documents\\Reports\\2026", content="x",
                 open=False)
    assert result.ok and (env.docs / "Reports" / "2026" / "r.txt").is_file()
    assert result.message == "Saved r.txt in 2026."


def test_missing_folder_outside_home_is_refused(env, ctx):
    outside = env.tmp / "elsewhere" / "deep"
    result = run(env, ctx, action="create", kind="text", name="x", folder=str(outside), content="x", open=False)
    assert not result.ok and result.error_type is ErrorType.NOT_FOUND
    assert not outside.exists()


def test_credential_and_system_locations_are_refused(env, ctx, monkeypatch):
    assert risk(env, action="create", kind="text", name="x", folder="~\\.ssh", content="x") is R.RESTRICTED
    assert risk(env, action="create", kind="text", name="x", folder="C:\\Windows\\System32", content="x") is R.RESTRICTED
    assert risk(env, action="read", path="~\\.ssh\\id_rsa") is R.RESTRICTED
    result = run(env, ctx, action="create", kind="text", name="x", folder="~\\.ssh", content="x", open=False)
    assert not result.ok and result.error_type is ErrorType.PERMISSION_DENIED
    assert not (env.home / ".ssh").exists()

    fake_system = env.tmp / "fake-system"
    fake_system.mkdir()
    monkeypatch.setattr(document, "is_system_location", lambda p: str(fake_system) in str(p))
    result = run(env, ctx, action="create", kind="text", name="x", folder=str(fake_system), content="x", open=False)
    assert not result.ok and result.error_type is ErrorType.PERMISSION_DENIED
    assert list(fake_system.iterdir()) == []


def test_existing_file_needs_overwrite_and_raises_risk(env, ctx):
    target = env.docs / "plan.txt"
    target.write_text("original")
    assert risk(env, action="create", name="plan.txt", content="new") is R.LOW
    result = run(env, ctx, action="create", name="plan.txt", content="new")
    assert not result.ok and "already" in result.message and not NO_RETRY.search(result.message)
    assert target.read_text() == "original" and env.opened == []
    args = DocumentArgs(action="create", name="plan.txt", content="new", overwrite=True)
    assert env.tool.assess_risk(args) is R.SENSITIVE
    assert env.tool.confirm_question(args) == "Replace the existing plan.txt in Documents?"
    assert env.tool.describe(args) == "replace plan.txt in Documents"
    assert env.tool.preflight(DocumentArgs(action="create", name="plan.txt", content="new")).ok is False
    assert env.tool.preflight(args) is None
    result = env.tool.execute(args, ctx)
    assert result.ok and result.message == "Replaced plan.txt in Documents and opened it."
    assert "new" in target.read_text()
    assert risk(env, action="create", name="fresh.txt", content="x", overwrite=True) is R.LOW


def test_open_false_and_opener_failure(env, ctx):
    result = run(env, ctx, action="create", kind="word", name="quiet", content="x", open=False)
    assert result.ok and result.message == "Saved quiet.docx in Documents." and env.opened == []

    def broken(path):
        raise OSError("no app")

    tool = DocumentTool(opener=broken, home=env.home, folders=env.folders)
    result = tool.execute(DocumentArgs(action="create", kind="word", name="loud", content="x"), ctx)
    assert result.ok and result.message == "Saved loud.docx in Documents, but Windows couldn't open it."


def test_missing_content_is_reported_before_asking(env, ctx):
    for kwargs in ({"kind": "word"}, {"kind": "excel"}, {"kind": "powerpoint"}, {"kind": "csv"}):
        result = run(env, ctx, action="create", name="empty", **kwargs)
        assert not result.ok and result.error_type is ErrorType.INVALID_COMMAND
        assert not NO_RETRY.search(result.message)
    assert list(env.docs.iterdir()) == []


def test_excel_from_rows_and_from_text(env, ctx):
    result = run(env, ctx, action="create", kind="excel", name="expenses", rows=EXPENSES, title="November", open=False)
    assert result.ok
    text, _ = office.read_document(env.docs / "expenses.xlsx")
    assert text.splitlines()[:4] == ["Sheet November:", "Item | Amount | Share", "Rent | 8000 | 0.4", "Food | 4000 | 0.2"]
    assert run(env, ctx, action="create", kind="excel", name="fromtext", content="a,b\n1,2", open=False).ok
    assert "a | b\n1 | 2" in office.read_document(env.docs / "fromtext.xlsx")[0]


def test_csv_text_and_markdown(env, ctx):
    assert run(env, ctx, action="create", kind="csv", name="data", rows=[["name", "city"], ["Ravi", "Pune"]],
               open=False).ok
    raw = (env.docs / "data.csv").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf") and b"Ravi,Pune\r\n" in raw
    assert run(env, ctx, action="create", kind="text", name="t", title="Todo", content="# Big\n- **milk**",
               open=False).ok
    assert (env.docs / "t.txt").read_text(encoding="utf-8") == "Todo\n\nBig\n- milk\n"
    assert run(env, ctx, action="create", kind="markdown", name="m", title="Todo", content="- **milk**",
               rows=[["a|b", "c"]], open=False).ok
    md = (env.docs / "m.md").read_text(encoding="utf-8")
    assert md.startswith("# Todo\n\n- **milk**\n\n| a\\|b | c |\n| --- | --- |")


def test_powerpoint_from_slides_and_from_text(env, ctx):
    result = run(env, ctx, action="create", kind="powerpoint", name="climate", title="Climate Change", slides=SLIDES,
                 open=False)
    assert result.ok and result.message == "Saved climate.pptx in Documents."
    text, _ = office.read_document(env.docs / "climate.pptx")
    assert text.startswith("Slide 1: Climate Change\n\nSlide 2: What is climate change\nLong-term shift")
    assert "Slide 6: Thank you" in text and "Burning fossil fuels" in text
    assert run(env, ctx, action="create", kind="powerpoint", name="fromtext", content="# One\n- a\n- b\n# Two\n- c",
               open=False).ok
    text, _ = office.read_document(env.docs / "fromtext.pptx")
    assert text == "Slide 1: One\na\nb\n\nSlide 2: Two\nc"


def test_many_bullets_shrink_then_split():
    bullets = [f"Point number {i} with a fairly long explanation that wraps onto a second line" for i in range(15)]
    parts = check_package(office.build_pptx([{"title": "Lots", "bullets": bullets}]))
    assert 'sz="1' in parts["ppt/slides/slide1.xml"]  # a smaller explicit size
    assert "Lots (continued)" in parts["ppt/slides/slide2.xml"]


# -- limits and schema -------------------------------------------------------------------------

def test_limits_are_enforced_by_the_schema():
    with pytest.raises(ValidationError):
        DocumentArgs(action="create", content="x" * 20001)
    with pytest.raises(ValidationError):
        DocumentArgs(action="create", rows=[["x"] * 51])
    with pytest.raises(ValidationError):
        DocumentArgs(action="create", rows=[["x"]] * 2001)
    with pytest.raises(ValidationError):
        DocumentArgs(action="create", slides=[{"title": "s"}] * 31)
    with pytest.raises(ValidationError):
        DocumentArgs(action="create", kind="pdf")
    with pytest.raises(ValidationError):
        DocumentArgs(action="create", unknown=1)
    args = DocumentArgs(action="create", rows=[["a", 1, 2.5, None]])
    assert args.rows == [["a", 1, 2.5, None]]


def test_schema_is_small_and_flat():
    spec = DocumentTool.spec()
    text = json.dumps(spec.input_schema)
    assert "$ref" not in text and "$defs" not in text
    assert len(text) < 1800 and len(spec.description) < 160
    assert spec.input_schema["properties"]["slides"]["anyOf"][0]["items"]["additionalProperties"] is False


# -- read -------------------------------------------------------------------------------------

def test_read_is_untrusted_read_only_and_finds_bare_names(env, ctx):
    (env.desktop / "minutes.docx").write_bytes(office.build_docx("Meeting at **noon**."))
    assert risk(env, action="read", path="Desktop\\minutes.docx") is R.READ_ONLY
    result = run(env, ctx, action="read", path="Desktop\\minutes.docx")
    assert result.ok and result.untrusted and result.data["content"] == "Meeting at noon."
    assert result.message == "Read minutes.docx, 16 characters."
    assert "untrusted_content" in result.to_observation()
    by_name = run(env, ctx, action="read", path="minutes")
    assert by_name.ok and by_name.data["path"] == str(env.desktop / "minutes.docx")


def test_read_long_document_is_cut_with_a_note(env, ctx):
    lines = "\n\n".join(f"Paragraph {i} " + "words " * 20 for i in range(200))
    (env.docs / "long.docx").write_bytes(office.build_docx(lines))
    result = run(env, ctx, action="read", path="Documents\\long.docx")
    assert result.ok and result.data["truncated"] is True
    assert len(result.data["content"]) <= 6000
    assert "first" in result.message and "characters" in result.message


def test_read_unsupported_missing_and_damaged(env, ctx):
    for name, expected in (("scan.pdf", "PDF"), ("old.doc", ".doc"), ("old.xls", ".xls"), ("old.ppt", ".ppt")):
        (env.docs / name).write_bytes(b"x")
        result = run(env, ctx, action="read", path=f"Documents\\{name}")
        assert not result.ok and expected in result.message and not NO_RETRY.search(result.message)
    missing = run(env, ctx, action="read", path="Documents\\nope.docx")
    assert not missing.ok and missing.error_type is ErrorType.NOT_FOUND
    (env.docs / "bad.docx").write_bytes(b"not a zip")
    damaged = run(env, ctx, action="read", path="Documents\\bad.docx")
    assert not damaged.ok and "damaged" in damaged.message
    folder = run(env, ctx, action="read", path="Documents")
    assert not folder.ok


def test_read_plain_text_encodings(env, ctx):
    (env.docs / "u.txt").write_bytes("caf\u00e9 \u20b9500".encode("utf-8-sig"))
    (env.docs / "w.csv").write_bytes("caf\u00e9,1".encode("cp1252"))
    (env.docs / "s.md").write_bytes("# T\nhi".encode("utf-16"))
    assert run(env, ctx, action="read", path="Documents\\u.txt").data["content"] == "caf\u00e9 \u20b9500"
    assert run(env, ctx, action="read", path="Documents\\w.csv").data["content"] == "caf\u00e9,1"
    assert run(env, ctx, action="read", path="Documents\\s.md").data["content"] == "# T\nhi"


def test_xlsx_reader_handles_dates_inline_strings_and_gaps(tmp_path):
    sheet = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
             '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
             '<row r="1"><c r="A1" t="inlineStr"><is><t>When</t></is></c><c r="C1" t="b"><v>1</v></c></row>'
             '<row r="2"><c r="A2" s="1"><v>46000</v></c><c r="B2"><v>2.50</v></c></row>'
             '</sheetData></worksheet>')
    styles = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
              '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
              '<cellXfs count="2"><xf numFmtId="0"/><xf numFmtId="14"/></cellXfs></styleSheet>')
    data = office.build_xlsx([["x"]])
    src = zipfile.ZipFile(io.BytesIO(data))
    path = tmp_path / "d.xlsx"
    with zipfile.ZipFile(path, "w") as out:
        for name in src.namelist():
            body = src.read(name)
            if name == "xl/worksheets/sheet1.xml":
                body = sheet.encode()
            elif name == "xl/styles.xml":
                body = styles.encode()
            out.writestr(name, body)
    text, _ = office.read_document(path)
    assert text == "Sheet Sheet1:\nWhen |  | TRUE\n2025-12-09 | 2.5"


# -- round trips with the real libraries (dev-only installs) -------------------------------------

def test_python_docx_round_trip(tmp_path):
    docx = pytest.importorskip("docx")
    path = tmp_path / "letter.docx"
    path.write_bytes(office.build_docx(LETTER, title="Leave Application", rows=EXPENSES))
    doc = docx.Document(str(path))
    texts = [p.text for p in doc.paragraphs]
    assert texts[0] == "Leave Application" and doc.paragraphs[0].style.name == "Heading 1"
    assert "Handover" in texts and doc.paragraphs[texts.index("Handover")].style.name == "Heading 2"
    assert any(p.style.name == "List Paragraph" for p in doc.paragraphs)
    bold = [r.text for p in doc.paragraphs for r in p.runs if r.bold]
    assert "five days" in bold
    table = doc.tables[0]
    assert table.cell(0, 0).text == "Item" and table.cell(1, 1).text == "8000"
    assert doc.core_properties.title == "Leave Application"
    doc.add_paragraph("added by python-docx")
    doc.save(str(path))
    assert "added by python-docx" in office.read_document(path)[0]


def test_openpyxl_round_trip(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    path = tmp_path / "expenses.xlsx"
    path.write_bytes(office.build_xlsx(EXPENSES, sheet_name="Expenses"))
    wb = openpyxl.load_workbook(str(path))
    ws = wb["Expenses"]
    assert ws["A1"].value == "Item" and ws["A1"].font.b
    assert ws["B2"].value == 8000 and isinstance(ws["B2"].value, int)
    assert ws["B4"].value == 1500.5 and ws["B4"].number_format == "#,##0.00"
    assert ws["C2"].value == 0.4 and ws["C2"].number_format == "0%"
    assert ws["B5"].value == "=SUM(B2:B4)"
    assert ws.freeze_panes == "A2" and ws.column_dimensions["A"].width >= 10
    ws["D1"] = "added"
    wb.save(str(path))
    assert "added" in office.read_document(path)[0]


def test_python_pptx_round_trip_and_add_slide(tmp_path):
    pptx = pytest.importorskip("pptx")
    path = tmp_path / "climate.pptx"
    path.write_bytes(office.build_pptx(SLIDES, title="Climate Change"))
    prs = pptx.Presentation(str(path))
    assert (prs.slide_width, prs.slide_height) == (12192000, 6858000)
    assert len(prs.slides) == 6
    assert [layout.name for layout in prs.slide_layouts] == ["Title Slide", "Title and Content"]
    assert prs.slides[0].shapes.title.text == "Climate Change"
    second = prs.slides[1]
    assert second.shapes.title.text == "What is climate change"
    body = [s for s in second.placeholders if s.placeholder_format.idx == 1][0]
    assert body.text_frame.paragraphs[1].text == "Mostly human caused"
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Added"
    slide.placeholders[1].text = "by python-pptx"
    prs.save(str(path))
    again = pptx.Presentation(str(path))
    assert len(again.slides) == 7
    assert "Slide 7: Added\nby python-pptx" in office.read_document(path)[0]
