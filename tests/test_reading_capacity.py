"""Reading more: PDFs, and paging through long documents and web pages with `start`.

The PDFs are built here, byte by byte, so no binary fixture is needed; pypdf reads them like any other.
"""

from __future__ import annotations

import pytest

from app import office
from app.errors import ErrorType
from app.tools.document import READ_CHARS, DocumentArgs
from app.tools.files import FilesArgs
from app.tools.web import WebArgs

from tests.test_document import ctx, env  # noqa: F401  (fixtures)
from tests.test_files import env as files_env  # noqa: F401
from tests.test_web import FakeNet, FakeResponse, web_tool

pypdf = pytest.importorskip("pypdf")


def make_pdf(pages: list[list[str]]) -> bytes:
    """A small valid PDF: one page per entry, each line of text drawn in Helvetica."""
    objects: list[bytes] = []
    count = len(pages)
    page_ids = [3 + 2 * i for i in range(count)]
    font_id = 3 + 2 * count
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{p} 0 R" for p in page_ids).encode()
    objects.append(b"<< /Type /Pages /Kids [" + kids + b"] /Count " + str(count).encode() + b" >>")
    for index, lines in enumerate(pages):
        content_id = page_ids[index] + 1
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content_id} 0 R "
                       f"/Resources << /Font << /F1 {font_id} 0 R >> >> >>".encode())
        ops = ["BT", "/F1 11 Tf", "14 TL", "50 750 Td"]
        for line in lines:
            safe = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            ops += [f"({safe}) Tj", "T*"]
        ops.append("ET")
        stream = "\n".join(ops).encode("latin-1")
        objects.append(b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def read_doc(env, ctx, **kwargs):
    return env.tool.execute(DocumentArgs(action="read", **kwargs), ctx)


# --- PDFs ------------------------------------------------------------------------------------------

def test_pdf_text_with_page_markers(env, ctx):
    (env.docs / "Rental Agreement.pdf").write_bytes(make_pdf([
        ["Rental agreement between Asha and Ravi", "Monthly rent is 18000 rupees"],
        ["The deposit is two months of rent", "Notice period: 30 days"],
    ]))
    result = read_doc(env, ctx, path="Documents\\Rental Agreement.pdf")
    assert result.ok and result.untrusted
    text = result.data["content"]
    assert "[Page 1 of 2]" in text and "[Page 2 of 2]" in text
    assert "Monthly rent is 18000 rupees" in text and "Notice period: 30 days" in text
    assert text.index("Monthly rent") < text.index("Notice period")
    assert result.data["truncated"] is False


def test_a_bare_pdf_name_is_found(env, ctx):
    (env.desktop / "boarding pass.pdf").write_bytes(make_pdf([["Gate 14, seat 22A"]]))
    result = read_doc(env, ctx, name="boarding pass")
    assert result.ok and "seat 22A" in result.data["content"]


def test_a_pdf_without_text_says_it_may_be_scanned(env, ctx):
    (env.docs / "scan.pdf").write_bytes(make_pdf([[]]))
    result = read_doc(env, ctx, path="Documents\\scan.pdf")
    assert result.ok and "no text" in result.message and "scanned" in result.message


def test_a_password_protected_pdf_is_refused_plainly(env, ctx, tmp_path):
    writer = pypdf.PdfWriter(clone_from=pypdf.PdfReader(_write(tmp_path / "plain.pdf", make_pdf([["Salary slip"]]))))
    writer.encrypt(user_password="letmein", algorithm="RC4-128")
    with open(env.docs / "locked.pdf", "wb") as handle:
        writer.write(handle)
    result = read_doc(env, ctx, path="Documents\\locked.pdf")
    assert not result.ok and "password protected" in result.message
    assert "Salary" not in result.message


def test_a_pdf_with_an_empty_password_opens(env, ctx, tmp_path):
    writer = pypdf.PdfWriter(clone_from=pypdf.PdfReader(_write(tmp_path / "plain.pdf", make_pdf([["Open me"]]))))
    writer.encrypt(user_password="", owner_password="owner", algorithm="RC4-128")
    with open(env.docs / "restricted.pdf", "wb") as handle:
        writer.write(handle)
    result = read_doc(env, ctx, path="Documents\\restricted.pdf")
    assert result.ok and "Open me" in result.data["content"]


def test_a_damaged_pdf(env, ctx):
    (env.docs / "broken.pdf").write_bytes(b"%PDF-1.4\nthis is not really a pdf")
    result = read_doc(env, ctx, path="Documents\\broken.pdf")
    assert not result.ok and "isn't a readable PDF" in result.message


def test_pdf_reading_stops_at_the_limit(tmp_path):
    lines = [f"Line {i} of a very long report about nothing much at all" for i in range(40)]
    path = _write(tmp_path / "long.pdf", make_pdf([lines] * 30))
    text, complete = office.read_document(path, limit=3000)
    assert not complete and 3000 <= len(text) < 3200


def test_without_pypdf_the_reason_is_spoken(tmp_path, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_pypdf(name, *args, **kwargs):
        if name == "pypdf" or name.startswith("pypdf."):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_pypdf)
    path = _write(tmp_path / "a.pdf", make_pdf([["x"]]))
    with pytest.raises(office.OfficeError, match="pip install pypdf"):
        office.read_document(path)


# --- paging through long documents ------------------------------------------------------------

def long_text(lines: int = 900) -> str:
    return "\n".join(f"Paragraph {i}: the quarterly figures were reviewed and noted." for i in range(lines))


def test_document_pages_cover_everything_once(env, ctx):
    text = long_text()
    (env.docs / "minutes.txt").write_text(text, encoding="utf-8")
    seen, start, calls = [], 0, 0
    while True:
        result = read_doc(env, ctx, path="Documents\\minutes.txt", start=start)
        assert result.ok and len(result.data["content"]) <= READ_CHARS
        seen.append(result.data["content"])
        calls += 1
        if not result.data["truncated"]:
            break
        assert f"start={result.data['next_start']}" in result.message
        start = result.data["next_start"]
    joined = "\n".join(seen)
    assert calls == pytest.approx(len(text) / READ_CHARS, abs=2)
    for i in (0, 450, 899):
        assert joined.count(f"Paragraph {i}:") == 1


def test_document_paging_goes_past_the_first_100k_characters(env, ctx):
    text = long_text(3000)  # about 186,000 characters
    assert len(text) > office.READ_LIMIT
    (env.docs / "book.txt").write_text(text, encoding="utf-8")
    result = read_doc(env, ctx, path="Documents\\book.txt", start=150_000)
    assert result.ok and "characters 150000 to" in result.message
    assert "Paragraph 2" in result.data["content"]


def test_document_start_past_the_end(env, ctx):
    (env.docs / "short.txt").write_text("Just one line.", encoding="utf-8")
    result = read_doc(env, ctx, path="Documents\\short.txt", start=500)
    assert result.ok and "end of short.txt" in result.message and result.data["content"] == ""


def test_document_start_is_bounded():
    with pytest.raises(ValueError):
        DocumentArgs(action="read", path="x.txt", start=-1)


# --- the files tool hands documents to the document reader -------------------------------------

def test_files_read_on_a_pdf_gives_its_text(files_env, ctx):
    (files_env.docs / "invoice.pdf").write_bytes(make_pdf([["Invoice total: 4500 rupees"]]))
    result = files_env.tool.execute(FilesArgs(action="read", path="Documents\\invoice.pdf"), ctx)
    assert result.ok and result.untrusted
    assert "Invoice total: 4500 rupees" in result.data["content"]


def test_files_read_on_a_long_pdf_points_to_paging(files_env, ctx):
    lines = [f"Clause {i}: the tenant shall keep the premises in good order" for i in range(45)]
    (files_env.docs / "lease.pdf").write_bytes(make_pdf([lines] * 6))
    result = files_env.tool.execute(FilesArgs(action="read", path="Documents\\lease.pdf"), ctx)
    assert result.ok and result.data["truncated"] and result.data["next_start"] == len(result.data["content"])
    assert "document tool" in result.message


def test_files_read_on_a_damaged_pdf(files_env, ctx):
    (files_env.docs / "bad.pdf").write_bytes(b"%PDF-1.4 nope")
    result = files_env.tool.execute(FilesArgs(action="read", path="Documents\\bad.pdf"), ctx)
    assert not result.ok and result.error_type is ErrorType.INVALID_COMMAND and "PDF" in result.message


# --- paging through long web pages -------------------------------------------------------------

def article(paragraphs: int = 200) -> str:
    body = "".join(f"<p>Section {i}: rainfall in the region was above the seasonal average.</p>"
                   for i in range(paragraphs))
    return f"<html><head><title>Monsoon report</title></head><body><article>{body}</article></body></html>"


def test_web_read_pages_through_a_long_article(ctx):
    net = FakeNet({"https://news.example/": lambda request: FakeResponse(article())})
    tool = web_tool(net)
    first = tool.execute(WebArgs(action="read", url="https://news.example/monsoon"), ctx)
    assert first.ok and first.data["truncated"]
    nxt = first.data["next_start"]
    assert f"start={nxt}" in first.message
    second = tool.execute(WebArgs(action="read", url="https://news.example/monsoon", start=nxt), ctx)
    assert second.ok and f"characters {nxt} to" in second.message
    last_first = first.data["text"].rsplit("Section ", 1)[1].split(":")[0]
    assert f"Section {int(last_first) + 1}:" in second.data["text"] or f"Section {last_first}:" in second.data["text"]


def test_web_read_start_past_the_end(ctx):
    net = FakeNet({"https://news.example/": lambda request: FakeResponse(article(3))})
    result = web_tool(net).execute(WebArgs(action="read", url="https://news.example/x", start=999_999), ctx)
    assert result.ok and "end of" in result.message and result.data["text"] == ""


def _write(path, data: bytes):
    path.write_bytes(data)
    return path
