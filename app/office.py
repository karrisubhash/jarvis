"""Office documents without Office: standard OOXML writers (.docx, .xlsx, .pptx) and plain-text
readers, standard library only (zipfile + xml), so the packaged app needs nothing extra.

The writers aim at files that Word, Excel, PowerPoint, WPS Office and LibreOffice open without a
repair prompt: every part has a content type and a relationship, elements follow the ECMA-376
schema order, text is escaped, and characters XML 1.0 forbids are removed.

Content is a light markdown: "# " heading 1, "## " heading 2, "- " / "* " bullet, "1. " numbered
item, a blank line between paragraphs, **bold** and *italic* spans, "| a | b |" table rows.
"""

from __future__ import annotations

import csv
import io
import math
import posixpath
import re
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape as _escape

NS_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
NS_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
NS_S = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
NS_A = "http://schemas.openxmlformats.org/drawingml/2006/main"
NS_P = "http://schemas.openxmlformats.org/presentationml/2006/main"
NS_CT = "http://schemas.openxmlformats.org/package/2006/content-types"
NS_PKG_REL = "http://schemas.openxmlformats.org/package/2006/relationships"

REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/"
REL_CORE = "http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties"

CT_RELS = "application/vnd.openxmlformats-package.relationships+xml"
CT_CORE = "application/vnd.openxmlformats-package.core-properties+xml"
CT_APP = "application/vnd.openxmlformats-officedocument.extended-properties+xml"
_OD = "application/vnd.openxmlformats-officedocument."

_DECL = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'

# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

# XML 1.0: #x9 | #xA | #xD | [#x20-#xD7FF] | [#xE000-#xFFFD] | [#x10000-#x10FFFF]. Lone surrogates go too.
_XML_BAD = re.compile(r"[^\t\n\r -퟿-�\U00010000-\U0010ffff]")


def clean(text: Any) -> str:
    """str(text) without the characters XML 1.0 forbids (control characters, lone surrogates, U+FFFE/F)."""
    return _XML_BAD.sub("", "" if text is None else str(text))


def esc(text: Any) -> str:
    return _escape(clean(text))


def attr(text: Any) -> str:
    return _escape(clean(text), {'"': "&quot;"})


_INLINE = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*|(?<![\w*])\*(?=[^\s*])(.+?)(?<=[^\s*])\*(?![\w*])")


def parse_inline(text: str) -> list[tuple[str, bool, bool]]:
    """'a **b** *c*' -> [('a ', False, False), ('b', True, False), (' ', ...), ('c', False, True)]."""
    out: list[tuple[str, bool, bool]] = []
    pos = 0
    for match in _INLINE.finditer(text):
        if match.start() > pos:
            out.append((text[pos:match.start()], False, False))
        if match.group(1) is not None:
            out.append((match.group(1), True, False))
        else:
            out.append((match.group(2), False, True))
        pos = match.end()
    if pos < len(text):
        out.append((text[pos:], False, False))
    return [seg for seg in out if seg[0]]


def plain(text: Any) -> str:
    """Text without the **bold** / *italic* markers."""
    return "".join(seg for seg, _, _ in parse_inline(clean(text)))


def format_number(value: float | int) -> str:
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, int):
        return str(value)
    if math.isfinite(value) and value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.15g}"


def cell_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (bool, int, float)):
        return format_number(value)
    return clean(value)


_PLAIN_NUM = re.compile(r"^-?(?:0|[1-9]\d*)(?:\.\d+)?$")
# 1,234,567 (western) or 12,34,567 (Indian) grouping
_GROUPED_NUM = re.compile(r"^-?(?:[1-9]\d{0,2}(?:,\d{3})+|[1-9]\d?(?:,\d{2})+,\d{3})(?:\.\d+)?$")

# Excel cell formats (indexes into cellXfs below)
XF_HEADER, XF_THOUSANDS, XF_THOUSANDS2, XF_PERCENT, XF_PERCENT2, XF_WRAP = 1, 2, 3, 4, 5, 6


def parse_number(text: str) -> tuple[int | float, int] | None:
    """'8000' -> (8000, 0); '8,000.50' -> (8000.5, XF_THOUSANDS2); '15%' -> (0.15, XF_PERCENT).
    None for text, and for things that only look numeric: '007', '+91...', more than 15 digits."""
    s = text.strip()
    percent = s.endswith("%")
    if percent:
        s = s[:-1].strip()
    if _PLAIN_NUM.match(s):
        grouped = False
    elif _GROUPED_NUM.match(s):
        grouped = True
    else:
        return None
    if sum(ch.isdigit() for ch in s) > 15:
        return None
    raw = s.replace(",", "")
    decimals = "." in raw
    if percent:
        return float(raw) / 100, XF_PERCENT2 if decimals else XF_PERCENT
    value: int | float = float(raw) if decimals else int(raw)
    if grouped:
        return value, XF_THOUSANDS2 if decimals else XF_THOUSANDS
    return value, 0


_SAFE_FUNCS = frozenset({"SUM", "AVERAGE", "MIN", "MAX", "COUNT", "COUNTA", "ROUND", "ROUNDUP", "ROUNDDOWN",
                         "ABS", "PRODUCT", "MEDIAN", "SQRT", "POWER", "INT", "MOD"})
_FORMULA_CHARS = re.compile(r"^[A-Z0-9$:(),.+\-*/^% ]+$")
_FORMULA_WORD = re.compile(r"\$?[A-Z]+\$?\d*")
_CELL_REF = re.compile(r"^\$?[A-Z]{1,3}\$?[1-9]\d{0,6}$")


def safe_formula(text: str) -> str | None:
    """'=SUM(B2:B5)' -> 'SUM(B2:B5)'. Only arithmetic on cell references and a few harmless
    functions; anything else (DDE '|', HYPERLINK, WEBSERVICE, other sheets, strings) is None and
    is stored as plain text, so a document can never carry a live link or command."""
    if not text.startswith("=") or len(text) > 500:
        return None
    body = text[1:].strip().upper()
    if not body or not _FORMULA_CHARS.match(body) or body.count("(") != body.count(")"):
        return None
    for match in _FORMULA_WORD.finditer(body):
        word = match.group(0)
        if body[match.end():].lstrip().startswith("("):
            if word not in _SAFE_FUNCS:
                return None
        elif not _CELL_REF.match(word):
            return None
    return body


# ---------------------------------------------------------------------------
# Light markdown -> blocks
# ---------------------------------------------------------------------------

@dataclass
class Block:
    kind: str  # "h", "p", "ul", "ol", "table", "hr"
    text: str = ""
    level: int = 0
    rows: list[list[str]] = field(default_factory=list)
    number: int = 0
    list_id: int = 0


_HEADING = re.compile(r"^(#{1,6})\s+(.+?)(?:\s+#+)?\s*$")
_BULLET = re.compile(r"^([ \t]*)[-*•+]\s+(.*)$")
_NUMBERED = re.compile(r"^([ \t]*)(\d{1,3})[.)]\s+(.*)$")
_RULE = re.compile(r"^(?:-{3,}|\*{3,}|_{3,})$")
_TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")


def _level(indent: str) -> int:
    return 1 if len(indent.expandtabs(4)) >= 2 else 0


def _split_table_row(line: str) -> list[str]:
    inner = line.strip()[1:-1]
    return [plain(cell.strip()) for cell in inner.split("|")]


def _is_table_separator(line: str) -> bool:
    return "-" in line and set(line) <= set("|:- \t")


def parse_blocks(content: str) -> list[Block]:
    blocks: list[Block] = []
    para: list[str] = []
    table: list[list[str]] = []
    list_id = 0
    current_ol = 0  # the numbered list still open (0 = none)
    in_list = False

    def end_para() -> None:
        if para:
            blocks.append(Block("p", text="\n".join(para)))
            para.clear()

    def end_table() -> None:
        if table:
            blocks.append(Block("table", rows=[row[:] for row in table]))
            table.clear()

    text = clean(content).replace("\r\n", "\n").replace("\r", "\n")
    for raw in text.split("\n"):
        line = raw.rstrip()
        stripped = line.strip()
        if _TABLE_ROW.match(line):
            end_para()
            in_list, current_ol = False, 0
            if not _is_table_separator(stripped):
                table.append(_split_table_row(stripped))
            continue
        end_table()
        if not stripped:
            end_para()
            continue
        if _RULE.match(stripped.replace(" ", "")):
            end_para()
            in_list, current_ol = False, 0
            blocks.append(Block("hr"))
            continue
        match = _HEADING.match(stripped)
        if match:
            end_para()
            in_list, current_ol = False, 0
            blocks.append(Block("h", text=match.group(2).strip(), level=len(match.group(1))))
            continue
        match = _NUMBERED.match(line)
        if match:
            end_para()
            if not (in_list and current_ol):
                list_id += 1
                current_ol = list_id
            blocks.append(Block("ol", text=match.group(3).strip(), level=_level(match.group(1)),
                                number=int(match.group(2)), list_id=current_ol))
            in_list = True
            continue
        match = _BULLET.match(line)
        if match:
            end_para()
            blocks.append(Block("ul", text=match.group(2).strip(), level=_level(match.group(1))))
            in_list = True
            continue
        if in_list and not para and line[:1] in (" ", "\t") and blocks and blocks[-1].kind in ("ul", "ol"):
            blocks[-1].text += " " + stripped  # a wrapped list item
            continue
        para.append(stripped)
        in_list, current_ol = False, 0
    end_para()
    end_table()
    return blocks


def normalize_rows(rows: Iterable[Sequence[Any]] | None) -> list[list[Any]]:
    """Rows as lists, trailing empty rows dropped."""
    grid = [list(row) for row in (rows or [])]
    while grid and all(cell_text(c).strip() == "" for c in grid[-1]):
        grid.pop()
    return grid


def rows_from_text(content: str) -> list[list[str]]:
    """Rows for a sheet when only text was given: a markdown table, else comma or tab separated lines."""
    tables = [b for b in parse_blocks(content) if b.kind == "table"]
    if tables:
        return tables[0].rows
    lines = [line for line in clean(content).replace("\r\n", "\n").split("\n") if line.strip()]
    delimiter = "\t" if any("\t" in line for line in lines) else ","
    return [[cell.strip() for cell in row] for row in csv.reader(lines, delimiter=delimiter)]


def slides_from_text(content: str, limit: int = 30) -> list[dict[str, Any]]:
    """Slides when only text was given: each heading starts a slide, its lines become bullets."""
    slides: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for block in parse_blocks(content):
        if block.kind == "h":
            current = {"title": plain(block.text), "bullets": []}
            slides.append(current)
            continue
        if block.kind == "hr":
            current = None
            continue
        if current is None:
            current = {"title": "", "bullets": []}
            slides.append(current)
        if block.kind == "table":
            current["bullets"].extend(" | ".join(row) for row in block.rows)
        elif block.kind == "p":
            current["bullets"].extend(line for line in block.text.split("\n") if line.strip())
        else:
            current["bullets"].append(block.text)
    return slides[:limit]


# ---------------------------------------------------------------------------
# Package (zip) plumbing
# ---------------------------------------------------------------------------

class _Package:
    def __init__(self) -> None:
        self.parts: dict[str, str] = {}
        self.overrides: dict[str, str] = {}

    def add(self, name: str, xml: str, content_type: str | None = None) -> None:
        self.parts[name] = xml
        if content_type:
            self.overrides["/" + name] = content_type

    def to_bytes(self) -> bytes:
        types = [_DECL, f'<Types xmlns="{NS_CT}">',
                 f'<Default Extension="rels" ContentType="{CT_RELS}"/>',
                 '<Default Extension="xml" ContentType="application/xml"/>']
        types += [f'<Override PartName="{name}" ContentType="{ct}"/>' for name, ct in self.overrides.items()]
        types.append("</Types>")
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", "".join(types))
            for name, xml in self.parts.items():
                zf.writestr(name, xml)
        return buffer.getvalue()


def _rels(items: Sequence[tuple[str, str, str]]) -> str:
    body = "".join(f'<Relationship Id="{rid}" Type="{rtype}" Target="{target}"/>' for rid, rtype, target in items)
    return f'{_DECL}<Relationships xmlns="{NS_PKG_REL}">{body}</Relationships>'


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _core(title: str) -> str:
    when = _now()
    title_xml = f"<dc:title>{esc(title)}</dc:title>" if title else ""
    return (f'{_DECL}<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
            'xmlns:dcmitype="http://purl.org/dc/dcmitype/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
            f"{title_xml}<dc:creator>Jarvis</dc:creator><cp:lastModifiedBy>Jarvis</cp:lastModifiedBy>"
            f'<dcterms:created xsi:type="dcterms:W3CDTF">{when}</dcterms:created>'
            f'<dcterms:modified xsi:type="dcterms:W3CDTF">{when}</dcterms:modified></cp:coreProperties>')


def _app(extra: str = "") -> str:
    return (f'{_DECL}<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" '
            'xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">'
            f"<Application>Jarvis</Application>{extra}</Properties>")


def _package_rels() -> str:
    return _rels([("rId1", REL + "officeDocument", "{main}"), ("rId2", REL_CORE, "docProps/core.xml"),
                  ("rId3", REL + "extended-properties", "docProps/app.xml")])


def _start_package(main: str, title: str, app_extra: str = "") -> _Package:
    pkg = _Package()
    pkg.add("_rels/.rels", _package_rels().replace("{main}", main))
    pkg.add("docProps/core.xml", _core(title), CT_CORE)
    pkg.add("docProps/app.xml", _app(app_extra), CT_APP)
    return pkg


# ---------------------------------------------------------------------------
# Word (.docx)
# ---------------------------------------------------------------------------

_W_TEXT_WIDTH = 9026  # A4 width 11906 twips minus two 1440 margins


def _heading_style(level: int, size: int, color: str, before: int, after: int) -> str:
    return (f'<w:style w:type="paragraph" w:styleId="Heading{level}"><w:name w:val="heading {level}"/>'
            '<w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:uiPriority w:val="9"/><w:qFormat/>'
            f'<w:pPr><w:keepNext/><w:keepLines/><w:spacing w:before="{before}" w:after="{after}"/>'
            f'<w:outlineLvl w:val="{level - 1}"/></w:pPr>'
            '<w:rPr><w:rFonts w:ascii="Calibri Light" w:hAnsi="Calibri Light" w:cs="Calibri Light"/>'
            f'<w:color w:val="{color}"/><w:sz w:val="{size}"/><w:szCs w:val="{size}"/></w:rPr></w:style>')


_W_BORDER = '<w:{0} w:val="single" w:sz="4" w:space="0" w:color="8EAADB"/>'
_W_BORDERS = "".join(_W_BORDER.format(side) for side in ("top", "left", "bottom", "right", "insideH", "insideV"))

_W_STYLES = (
    f'{_DECL}<w:styles xmlns:w="{NS_W}">'
    '<w:docDefaults><w:rPrDefault><w:rPr>'
    '<w:rFonts w:ascii="Calibri" w:eastAsia="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>'
    '<w:sz w:val="22"/><w:szCs w:val="22"/><w:lang w:val="en-US" w:eastAsia="en-US" w:bidi="ar-SA"/>'
    '</w:rPr></w:rPrDefault>'
    '<w:pPrDefault><w:pPr><w:spacing w:after="160" w:line="259" w:lineRule="auto"/></w:pPr></w:pPrDefault>'
    '</w:docDefaults>'
    '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/></w:style>'
    + _heading_style(1, 32, "2F5496", 240, 120)
    + _heading_style(2, 26, "2F5496", 200, 80)
    + _heading_style(3, 24, "1F3763", 160, 60)
    + '<w:style w:type="paragraph" w:styleId="ListParagraph"><w:name w:val="List Paragraph"/>'
    '<w:basedOn w:val="Normal"/><w:uiPriority w:val="34"/><w:qFormat/>'
    '<w:pPr><w:ind w:left="720"/><w:contextualSpacing/></w:pPr></w:style>'
    '<w:style w:type="character" w:default="1" w:styleId="DefaultParagraphFont">'
    '<w:name w:val="Default Paragraph Font"/><w:uiPriority w:val="1"/><w:semiHidden/><w:unhideWhenUsed/></w:style>'
    '<w:style w:type="table" w:default="1" w:styleId="TableNormal"><w:name w:val="Normal Table"/>'
    '<w:uiPriority w:val="99"/><w:semiHidden/><w:unhideWhenUsed/>'
    '<w:tblPr><w:tblInd w:w="0" w:type="dxa"/><w:tblCellMar><w:top w:w="0" w:type="dxa"/>'
    '<w:left w:w="108" w:type="dxa"/><w:bottom w:w="0" w:type="dxa"/><w:right w:w="108" w:type="dxa"/>'
    '</w:tblCellMar></w:tblPr></w:style>'
    '<w:style w:type="table" w:styleId="TableGrid"><w:name w:val="Table Grid"/><w:basedOn w:val="TableNormal"/>'
    '<w:uiPriority w:val="39"/><w:pPr><w:spacing w:after="0" w:line="240" w:lineRule="auto"/></w:pPr>'
    f'<w:tblPr><w:tblBorders>{_W_BORDERS}</w:tblBorders></w:tblPr></w:style>'
    '<w:style w:type="numbering" w:default="1" w:styleId="NoList"><w:name w:val="No List"/>'
    '<w:uiPriority w:val="99"/><w:semiHidden/><w:unhideWhenUsed/></w:style>'
    '</w:styles>'
)

_W_SETTINGS = (
    f'{_DECL}<w:settings xmlns:w="{NS_W}"><w:zoom w:percent="100"/><w:defaultTabStop w:val="720"/>'
    '<w:characterSpacingControl w:val="doNotCompress"/><w:compat>'
    '<w:compatSetting w:name="compatibilityMode" w:uri="http://schemas.microsoft.com/office/word" w:val="15"/>'
    '</w:compat></w:settings>'
)

_W_SECTION = ('<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" '
              'w:left="1440" w:header="708" w:footer="708" w:gutter="0"/><w:cols w:space="708"/>'
              '<w:docGrid w:linePitch="360"/></w:sectPr>')

_W_RULE = ('<w:p><w:pPr><w:pBdr><w:bottom w:val="single" w:sz="6" w:space="1" w:color="auto"/></w:pBdr></w:pPr>'
           '</w:p>')


def _w_text(segment: str) -> str:
    parts: list[str] = []
    for i, line in enumerate(segment.split("\n")):
        if i:
            parts.append("<w:br/>")
        for j, chunk in enumerate(line.split("\t")):
            if j:
                parts.append("<w:tab/>")
            if chunk:
                parts.append(f'<w:t xml:space="preserve">{esc(chunk)}</w:t>')
    return "".join(parts)


def _w_runs(text: str, bold: bool = False) -> str:
    runs: list[str] = []
    for segment, is_bold, is_italic in parse_inline(text):
        props = ("<w:b/><w:bCs/>" if bold or is_bold else "") + ("<w:i/><w:iCs/>" if is_italic else "")
        rpr = f"<w:rPr>{props}</w:rPr>" if props else ""
        runs.append(f"<w:r>{rpr}{_w_text(segment)}</w:r>")
    return "".join(runs)


def _w_para(text: str, *, style: str | None = None, num: tuple[int, int] | None = None,
            spacing_after: int | None = None, jc: str | None = None, bold: bool = False) -> str:
    ppr = []
    if style:
        ppr.append(f'<w:pStyle w:val="{style}"/>')
    if num:
        ppr.append(f'<w:numPr><w:ilvl w:val="{num[0]}"/><w:numId w:val="{num[1]}"/></w:numPr>')
    if spacing_after is not None:
        ppr.append(f'<w:spacing w:after="{spacing_after}"/>')
    if jc:
        ppr.append(f'<w:jc w:val="{jc}"/>')
    props = f"<w:pPr>{''.join(ppr)}</w:pPr>" if ppr else ""
    return f"<w:p>{props}{_w_runs(clean(text), bold)}</w:p>"


def _grid(rows: Sequence[Sequence[Any]]) -> list[list[str]]:
    texts = [[cell_text(c) for c in row] for row in rows]
    width = max((len(r) for r in texts), default=0)
    return [r + [""] * (width - len(r)) for r in texts] if width else []


def _w_widths(grid: list[list[str]], total: int) -> list[int]:
    ncols = len(grid[0])
    lens = []
    for c in range(ncols):
        longest = max((len(line) for row in grid for line in (row[c].split("\n") or [""])), default=0)
        lens.append(max(3, min(50, longest)))
    floor = min(600, total // ncols)
    widths = [max(floor, int(total * n / sum(lens))) for n in lens]
    return widths


def _w_table(rows: Sequence[Sequence[Any]]) -> str:
    grid = _grid(rows)
    if not grid:
        return ""
    widths = _w_widths(grid, _W_TEXT_WIDTH)
    out = [f'<w:tbl><w:tblPr><w:tblStyle w:val="TableGrid"/><w:tblW w:w="{sum(widths)}" w:type="dxa"/>'
           f'<w:tblBorders>{_W_BORDERS}</w:tblBorders></w:tblPr>',
           "<w:tblGrid>" + "".join(f'<w:gridCol w:w="{w}"/>' for w in widths) + "</w:tblGrid>"]
    for r, row in enumerate(grid):
        header = r == 0
        out.append("<w:tr><w:trPr><w:tblHeader/></w:trPr>" if header else "<w:tr>")
        for c, text in enumerate(row):
            shade = '<w:shd w:val="clear" w:color="auto" w:fill="D9E2F3"/>' if header else ""
            jc = "right" if not header and parse_number(text) else None
            out.append(f'<w:tc><w:tcPr><w:tcW w:w="{widths[c]}" w:type="dxa"/>{shade}</w:tcPr>'
                       f"{_w_para(text, spacing_after=0, jc=jc, bold=header)}</w:tc>")
        out.append("</w:tr>")
    out.append("</w:tbl>")
    return "".join(out)


def _w_lvl(ilvl: int, fmt: str, text: str, left: int, start: int = 1) -> str:
    return (f'<w:lvl w:ilvl="{ilvl}"><w:start w:val="{start}"/><w:numFmt w:val="{fmt}"/>'
            f'<w:lvlText w:val="{attr(text)}"/><w:lvlJc w:val="left"/>'
            f'<w:pPr><w:ind w:left="{left}" w:hanging="360"/></w:pPr></w:lvl>')


def _w_numbering(starts: Mapping[int, int]) -> str:
    """numId 1 = bullets; each numbered list k gets its own abstractNum k / numId k+1, so every
    list restarts at its own first number in every app."""
    abstract = [
        '<w:abstractNum w:abstractNumId="0"><w:nsid w:val="4A1B0000"/><w:multiLevelType w:val="hybridMultilevel"/>'
        + _w_lvl(0, "bullet", "•", 720) + _w_lvl(1, "bullet", "–", 1440) + "</w:abstractNum>"]
    nums = ['<w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num>']
    for list_id, start in sorted(starts.items()):
        abstract.append(
            f'<w:abstractNum w:abstractNumId="{list_id}"><w:nsid w:val="{0x4A1B0000 + list_id:08X}"/>'
            '<w:multiLevelType w:val="hybridMultilevel"/>'
            + _w_lvl(0, "decimal", "%1.", 720, max(1, start)) + _w_lvl(1, "lowerLetter", "%2.", 1440)
            + "</w:abstractNum>")
        nums.append(f'<w:num w:numId="{list_id + 1}"><w:abstractNumId w:val="{list_id}"/></w:num>')
    return f'{_DECL}<w:numbering xmlns:w="{NS_W}">{"".join(abstract)}{"".join(nums)}</w:numbering>'


def build_docx(content: str = "", *, title: str = "", rows: Sequence[Sequence[Any]] | None = None) -> bytes:
    """A Word document: optional title (heading 1), light-markdown content, then an optional table."""
    blocks = parse_blocks(content or "")
    heading = plain(title).strip()
    if heading and blocks and blocks[0].kind == "h" and plain(blocks[0].text).strip().casefold() == heading.casefold():
        heading = ""  # the content already starts with the same heading
    starts: dict[int, int] = {}
    for block in blocks:
        if block.kind == "ol":
            starts.setdefault(block.list_id, block.number)

    body: list[str] = []
    if heading:
        body.append(_w_para(heading, style="Heading1"))
    for block in blocks:
        if block.kind == "h":
            body.append(_w_para(block.text, style=f"Heading{min(block.level, 3)}"))
        elif block.kind == "p":
            body.append(_w_para(block.text))
        elif block.kind == "ul":
            body.append(_w_para(block.text, style="ListParagraph", num=(block.level, 1)))
        elif block.kind == "ol":
            body.append(_w_para(block.text, style="ListParagraph", num=(block.level, block.list_id + 1)))
        elif block.kind == "table" and block.rows:
            body.append(_w_table(block.rows))
            body.append("<w:p/>")  # keeps adjacent tables apart; Word wants a paragraph after a final table
        elif block.kind == "hr":
            body.append(_W_RULE)
    grid = normalize_rows(rows)
    if grid:
        body.append(_w_table(grid))
        body.append("<w:p/>")
    if not body:
        body.append("<w:p/>")
    document = (f'{_DECL}<w:document xmlns:w="{NS_W}" xmlns:r="{NS_R}"><w:body>{"".join(body)}{_W_SECTION}'
                "</w:body></w:document>")

    core_title = heading or next((plain(b.text) for b in blocks if b.kind == "h"), "")
    pkg = _start_package("word/document.xml", core_title)
    pkg.add("word/document.xml", document, _OD + "wordprocessingml.document.main+xml")
    pkg.add("word/_rels/document.xml.rels", _rels([("rId1", REL + "styles", "styles.xml"),
                                                   ("rId2", REL + "numbering", "numbering.xml"),
                                                   ("rId3", REL + "settings", "settings.xml")]))
    pkg.add("word/styles.xml", _W_STYLES, _OD + "wordprocessingml.styles+xml")
    pkg.add("word/numbering.xml", _w_numbering(starts), _OD + "wordprocessingml.numbering+xml")
    pkg.add("word/settings.xml", _W_SETTINGS, _OD + "wordprocessingml.settings+xml")
    return pkg.to_bytes()


# ---------------------------------------------------------------------------
# Excel (.xlsx)
# ---------------------------------------------------------------------------

_X_STYLES = (
    f'{_DECL}<styleSheet xmlns="{NS_S}">'
    '<fonts count="2"><font><sz val="11"/><name val="Calibri"/><family val="2"/></font>'
    '<font><b/><sz val="11"/><name val="Calibri"/><family val="2"/></font></fonts>'
    '<fills count="3"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill>'
    '<fill><patternFill patternType="solid"><fgColor rgb="FFD9E1F2"/><bgColor indexed="64"/></patternFill></fill>'
    '</fills>'
    '<borders count="2"><border><left/><right/><top/><bottom/><diagonal/></border>'
    '<border><left/><right/><top/><bottom style="thin"><color rgb="FF8EA9DB"/></bottom><diagonal/></border></borders>'
    '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
    '<cellXfs count="7">'
    '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
    '<xf numFmtId="0" fontId="1" fillId="2" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1"/>'
    '<xf numFmtId="3" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/>'
    '<xf numFmtId="4" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/>'
    '<xf numFmtId="9" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/>'
    '<xf numFmtId="10" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/>'
    '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0" applyAlignment="1">'
    '<alignment vertical="top" wrapText="1"/></xf>'
    '</cellXfs>'
    '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>'
    '<dxfs count="0"/><tableStyles count="0" defaultTableStyle="TableStyleMedium2" defaultPivotStyle="PivotStyleLight16"/>'
    '</styleSheet>'
)


def col_letter(index: int) -> str:
    """0 -> A, 25 -> Z, 26 -> AA."""
    letters = ""
    index += 1
    while index:
        index, rem = divmod(index - 1, 26)
        letters = chr(65 + rem) + letters
    return letters


def sheet_title(name: str) -> str:
    text = re.sub(r"[\[\]:*?/\\]", " ", plain(name))
    text = " ".join(text.split()).strip("'")[:31].strip()
    return "Sheet1" if not text or text.casefold() == "history" else text


def _num_xml(value: int | float) -> str:
    return str(value) if isinstance(value, int) else repr(float(value))


def _x_cell(value: Any) -> tuple[str, str, int, str] | None:
    """(type, payload, style, shown) for one cell; None for an empty one."""
    if value is None:
        return None
    if isinstance(value, bool):
        return "b", "1" if value else "0", 0, "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        if (isinstance(value, float) and not math.isfinite(value)) or abs(value) >= 1e15:
            return "s", str(value), 0, str(value)
        return "n", _num_xml(value), 0, format_number(value)
    text = clean(value)
    if not text.strip():
        return None
    formula = safe_formula(text)
    if formula:
        return "f", formula, 0, "0" * 10
    parsed = parse_number(text)
    if parsed:
        number, style = parsed
        return "n", _num_xml(number), style, text
    return "s", text, XF_WRAP if "\n" in text else 0, text


def build_xlsx(rows: Sequence[Sequence[Any]], *, sheet_name: str = "Sheet1") -> bytes:
    """One worksheet; the first row is a bold, frozen header. Numeric text is stored as numbers."""
    grid = normalize_rows(rows)
    strings: dict[str, int] = {}
    shared: list[str] = []
    string_refs = 0
    widths: dict[int, float] = {}
    xml_rows: list[str] = []
    has_formula = False
    max_col = 0
    for r, row in enumerate(grid, start=1):
        cells: list[str] = []
        for c, value in enumerate(row):
            info = _x_cell(value)
            if info is None:
                continue
            kind, payload, style, shown = info
            if r == 1:
                style = XF_HEADER
            ref = f"{col_letter(c)}{r}"
            s_attr = f' s="{style}"' if style else ""
            if kind == "s":
                index = strings.get(payload)
                if index is None:
                    index = strings[payload] = len(shared)
                    shared.append(payload)
                string_refs += 1
                cells.append(f'<c r="{ref}"{s_attr} t="s"><v>{index}</v></c>')
            elif kind == "n":
                cells.append(f'<c r="{ref}"{s_attr}><v>{payload}</v></c>')
            elif kind == "b":
                cells.append(f'<c r="{ref}"{s_attr} t="b"><v>{payload}</v></c>')
            else:
                has_formula = True
                cells.append(f'<c r="{ref}"{s_attr}><f>{esc(payload)}</f></c>')
            longest = max(len(line) for line in shown.split("\n"))
            widths[c] = max(widths.get(c, 0.0), longest * (1.2 if r == 1 else 1.0))
            max_col = max(max_col, c + 1)
        if cells:
            xml_rows.append(f'<row r="{r}">{"".join(cells)}</row>')

    dimension = f"A1:{col_letter(max_col - 1)}{len(grid)}" if max_col else "A1"
    if len(grid) > 1 and max_col:
        view = ('<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
                '<selection pane="bottomLeft" activeCell="A2" sqref="A2"/>')
    else:
        view = '<selection activeCell="A1" sqref="A1"/>'
    cols = ""
    if widths:
        cols = "<cols>" + "".join(
            f'<col min="{c + 1}" max="{c + 1}" width="{min(60.0, max(10.0, w + 2)):.2f}" customWidth="1"/>'
            for c, w in sorted(widths.items())) + "</cols>"
    sheet = (f'{_DECL}<worksheet xmlns="{NS_S}" xmlns:r="{NS_R}"><dimension ref="{dimension}"/>'
             f'<sheetViews><sheetView tabSelected="1" workbookViewId="0">{view}</sheetView></sheetViews>'
             f'<sheetFormatPr defaultRowHeight="15"/>{cols}<sheetData>{"".join(xml_rows)}</sheetData>'
             '<pageMargins left="0.7" right="0.7" top="0.75" bottom="0.75" header="0.3" footer="0.3"/>'
             "</worksheet>")
    name = sheet_title(sheet_name)
    calc = '<calcPr calcId="191029" fullCalcOnLoad="1"/>' if has_formula else ""
    workbook = (f'{_DECL}<workbook xmlns="{NS_S}" xmlns:r="{NS_R}"><workbookPr/>'
                '<bookViews><workbookView xWindow="240" yWindow="120" windowWidth="16000" windowHeight="9000"/>'
                f'</bookViews><sheets><sheet name="{attr(name)}" sheetId="1" r:id="rId1"/></sheets>{calc}</workbook>')
    wb_rels = [("rId1", REL + "worksheet", "worksheets/sheet1.xml"), ("rId2", REL + "styles", "styles.xml")]
    if shared:
        wb_rels.append(("rId3", REL + "sharedStrings", "sharedStrings.xml"))

    pkg = _start_package("xl/workbook.xml", name)
    pkg.add("xl/workbook.xml", workbook, _OD + "spreadsheetml.sheet.main+xml")
    pkg.add("xl/_rels/workbook.xml.rels", _rels(wb_rels))
    pkg.add("xl/worksheets/sheet1.xml", sheet, _OD + "spreadsheetml.worksheet+xml")
    pkg.add("xl/styles.xml", _X_STYLES, _OD + "spreadsheetml.styles+xml")
    if shared:
        items = "".join(f'<si><t xml:space="preserve">{esc(s)}</t></si>' for s in shared)
        pkg.add("xl/sharedStrings.xml",
                f'{_DECL}<sst xmlns="{NS_S}" count="{string_refs}" uniqueCount="{len(shared)}">{items}</sst>',
                _OD + "spreadsheetml.sharedStrings+xml")
    return pkg.to_bytes()


# ---------------------------------------------------------------------------
# PowerPoint (.pptx), 16:9
# ---------------------------------------------------------------------------

SLIDE_W, SLIDE_H = 12192000, 6858000
_TITLE_BOX = (838200, 365125, 10515600, 1325563)
_BODY_BOX = (838200, 1825625, 10515600, 4351338)
_CTR_TITLE_BOX = (1524000, 1122363, 9144000, 2387600)
_SUBTITLE_BOX = (1524000, 3602038, 9144000, 1655762)
_P_NS = f'xmlns:a="{NS_A}" xmlns:r="{NS_R}" xmlns:p="{NS_P}"'
_GRP = ('<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/>'
        '<a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>')
_RECT = '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'

_THEME = (
    f'{_DECL}<a:theme xmlns:a="{NS_A}" name="Office Theme"><a:themeElements>'
    '<a:clrScheme name="Office">'
    '<a:dk1><a:sysClr val="windowText" lastClr="000000"/></a:dk1><a:lt1><a:sysClr val="window" lastClr="FFFFFF"/></a:lt1>'
    '<a:dk2><a:srgbClr val="1F3864"/></a:dk2><a:lt2><a:srgbClr val="E7E6E6"/></a:lt2>'
    '<a:accent1><a:srgbClr val="4472C4"/></a:accent1><a:accent2><a:srgbClr val="ED7D31"/></a:accent2>'
    '<a:accent3><a:srgbClr val="A5A5A5"/></a:accent3><a:accent4><a:srgbClr val="FFC000"/></a:accent4>'
    '<a:accent5><a:srgbClr val="5B9BD5"/></a:accent5><a:accent6><a:srgbClr val="70AD47"/></a:accent6>'
    '<a:hlink><a:srgbClr val="0563C1"/></a:hlink><a:folHlink><a:srgbClr val="954F72"/></a:folHlink>'
    '</a:clrScheme>'
    '<a:fontScheme name="Office">'
    '<a:majorFont><a:latin typeface="Calibri Light"/><a:ea typeface=""/><a:cs typeface=""/></a:majorFont>'
    '<a:minorFont><a:latin typeface="Calibri"/><a:ea typeface=""/><a:cs typeface=""/></a:minorFont>'
    '</a:fontScheme>'
    '<a:fmtScheme name="Office"><a:fillStyleLst>'
    '<a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
    '<a:solidFill><a:schemeClr val="phClr"><a:tint val="50000"/></a:schemeClr></a:solidFill>'
    '<a:solidFill><a:schemeClr val="phClr"><a:shade val="80000"/></a:schemeClr></a:solidFill>'
    '</a:fillStyleLst><a:lnStyleLst>'
    + "".join(f'<a:ln w="{w}" cap="flat" cmpd="sng" algn="ctr"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
              '<a:prstDash val="solid"/><a:miter lim="800000"/></a:ln>' for w in (6350, 12700, 19050))
    + '</a:lnStyleLst><a:effectStyleLst>'
    + "<a:effectStyle><a:effectLst/></a:effectStyle>" * 3
    + '</a:effectStyleLst><a:bgFillStyleLst>'
    '<a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
    '<a:solidFill><a:schemeClr val="phClr"><a:tint val="95000"/></a:schemeClr></a:solidFill>'
    '<a:solidFill><a:schemeClr val="phClr"><a:shade val="98000"/></a:schemeClr></a:solidFill>'
    '</a:bgFillStyleLst></a:fmtScheme></a:themeElements><a:objectDefaults/><a:extraClrSchemeLst/></a:theme>'
)


def _lvl_ppr(n: int, marl: int, size: int, bullet: bool = True, before: str = '<a:spcPts val="1000"/>',
             color: str = "tx1", font: str = "mn") -> str:
    bu = '<a:buFont typeface="Arial"/><a:buChar char="•"/>' if bullet else "<a:buNone/>"
    indent = -228600 if bullet else 0
    return (f'<a:lvl{n}pPr marL="{marl}" indent="{indent}" algn="l" defTabSz="914400" rtl="0" eaLnBrk="1" '
            f'latinLnBrk="0" hangingPunct="1"><a:lnSpc><a:spcPct val="90000"/></a:lnSpc><a:spcBef>{before}</a:spcBef>'
            f'{bu}<a:defRPr sz="{size}" kern="1200"><a:solidFill><a:schemeClr val="{color}"/></a:solidFill>'
            f'<a:latin typeface="+{font}-lt"/><a:ea typeface="+{font}-ea"/><a:cs typeface="+{font}-cs"/>'
            f"</a:defRPr></a:lvl{n}pPr>")


def _ph_shape(shape_id: int, name: str, ph: str, box: tuple[int, int, int, int], paragraphs: str,
              body_pr: str = "<a:bodyPr/>", lst_style: str = "<a:lstStyle/>", geometry: bool = False) -> str:
    x, y, cx, cy = box
    return (f'<p:sp><p:nvSpPr><p:cNvPr id="{shape_id}" name="{name}"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr>'
            f'<p:nvPr>{ph}</p:nvPr></p:nvSpPr><p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/>'
            f'</a:xfrm>{_RECT if geometry else ""}</p:spPr><p:txBody>{body_pr}{lst_style}{paragraphs}</p:txBody></p:sp>')


def _prompt(text: str, lvl: int | None = None) -> str:
    ppr = f'<a:pPr lvl="{lvl}"/>' if lvl is not None else ""
    return f'<a:p>{ppr}<a:r><a:rPr lang="en-US"/><a:t>{text}</a:t></a:r></a:p>'


def _master_xml() -> str:
    title = _ph_shape(2, "Title Placeholder 1", '<p:ph type="title"/>', _TITLE_BOX,
                      _prompt("Click to edit Master title style"),
                      '<a:bodyPr vert="horz" lIns="91440" tIns="45720" rIns="91440" bIns="45720" rtlCol="0" '
                      'anchor="ctr"><a:normAutofit/></a:bodyPr>', geometry=True)
    body = _ph_shape(3, "Text Placeholder 2", '<p:ph type="body" idx="1"/>', _BODY_BOX,
                     _prompt("Edit Master text styles", 0) + _prompt("Second level", 1),
                     '<a:bodyPr vert="horz" lIns="91440" tIns="45720" rIns="91440" bIns="45720" rtlCol="0">'
                     '<a:normAutofit/></a:bodyPr>', geometry=True)
    bar = ('<p:sp><p:nvSpPr><p:cNvPr id="4" name="Accent Bar"/><p:cNvSpPr/><p:nvPr userDrawn="1"/></p:nvSpPr>'
           f'<p:spPr><a:xfrm><a:off x="0" y="{SLIDE_H - 137160}"/><a:ext cx="{SLIDE_W}" cy="137160"/></a:xfrm>{_RECT}'
           '<a:solidFill><a:schemeClr val="accent1"/></a:solidFill><a:ln><a:noFill/></a:ln></p:spPr></p:sp>')
    title_style = _lvl_ppr(1, 0, 4400, bullet=False, before='<a:spcPct val="0"/>', color="tx2", font="mj")
    body_style = (_lvl_ppr(1, 228600, 2800) + _lvl_ppr(2, 685800, 2400, before='<a:spcPts val="500"/>')
                  + _lvl_ppr(3, 1143000, 2000, before='<a:spcPts val="500"/>'))
    other_style = '<a:defPPr><a:defRPr lang="en-US"/></a:defPPr>' + _lvl_ppr(1, 0, 1800, bullet=False,
                                                                              before='<a:spcPts val="0"/>')
    return (f'{_DECL}<p:sldMaster {_P_NS}><p:cSld><p:bg><p:bgRef idx="1001"><a:schemeClr val="bg1"/></p:bgRef></p:bg>'
            f"<p:spTree>{_GRP}{title}{body}{bar}</p:spTree></p:cSld>"
            '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" '
            'accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'
            '<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/><p:sldLayoutId id="2147483650" r:id="rId2"/>'
            f"</p:sldLayoutIdLst><p:txStyles><p:titleStyle>{title_style}</p:titleStyle>"
            f"<p:bodyStyle>{body_style}</p:bodyStyle><p:otherStyle>{other_style}</p:otherStyle></p:txStyles>"
            "</p:sldMaster>")


def _layout_xml(kind: str) -> str:
    if kind == "title":
        shapes = (_ph_shape(2, "Title 1", '<p:ph type="ctrTitle"/>', _CTR_TITLE_BOX,
                            _prompt("Click to edit Master title style"),
                            '<a:bodyPr anchor="b"><a:normAutofit/></a:bodyPr>',
                            '<a:lstStyle><a:lvl1pPr algn="ctr"><a:defRPr sz="5400"/></a:lvl1pPr></a:lstStyle>')
                  + _ph_shape(3, "Subtitle 2", '<p:ph type="subTitle" idx="1"/>', _SUBTITLE_BOX,
                              _prompt("Click to edit Master subtitle style"),
                              '<a:bodyPr><a:normAutofit/></a:bodyPr>',
                              '<a:lstStyle><a:lvl1pPr marL="0" indent="0" algn="ctr"><a:buNone/>'
                              '<a:defRPr sz="2400"/></a:lvl1pPr></a:lstStyle>'))
        head, name = 'type="title" preserve="1"', "Title Slide"
    else:
        shapes = (_ph_shape(2, "Title 1", '<p:ph type="title"/>', _TITLE_BOX, _prompt("Click to edit Master title style"))
                  + _ph_shape(3, "Content Placeholder 2", '<p:ph idx="1"/>', _BODY_BOX,
                              _prompt("Edit Master text styles", 0) + _prompt("Second level", 1)))
        head, name = 'type="obj" preserve="1"', "Title and Content"
    return (f'{_DECL}<p:sldLayout {_P_NS} {head}><p:cSld name="{name}"><p:spTree>{_GRP}{shapes}</p:spTree></p:cSld>'
            "<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>")


def _a_runs(text: str, size: int | None = None) -> str:
    runs = []
    for segment, bold, italic in parse_inline(text):
        props = ' lang="en-US"' + (f' sz="{size * 100}"' if size else "") + (' b="1"' if bold else "")
        props += ' i="1"' if italic else ""
        runs.append(f"<a:r><a:rPr{props}/><a:t>{esc(segment)}</a:t></a:r>")
    return "".join(runs)


def _a_para(text: str, size: int | None = None) -> str:
    runs = _a_runs(text, size)
    return f"<a:p>{runs}</a:p>" if runs else '<a:p><a:endParaRPr lang="en-US"/></a:p>'


def _one_line(text: Any) -> str:
    return " ".join(clean(text).split())


_BULLET_MARK = re.compile(r"^(?:[-*•–+]|\d{1,3}[.)])\s+")


def _body_size(bullets: Sequence[str]) -> int:
    """The largest font size (pt) at which the bullets fit the content box, estimated."""
    for size in (28, 24, 20, 18, 16, 14):
        per_line = max(10, int((_BODY_BOX[2] / 12700 - 30) / (size * 0.5)))
        lines = sum(max(1, math.ceil(len(b) / per_line)) for b in bullets)
        if lines * size * 1.08 + len(bullets) * 10 <= 330:
            return size
    return 12


def _title_size(title: str, centred: bool) -> int | None:
    if len(title) > 100:
        return 28
    if len(title) > 60:
        return 32 if not centred else 40
    return None


def _slide_xml(layout: str, title: str, bullets: Sequence[str]) -> str:
    shapes: list[str] = []
    if layout == "title":
        shapes.append(_ph_shape(2, "Title 1", '<p:ph type="ctrTitle"/>', _CTR_TITLE_BOX,
                                _a_para(title, _title_size(title, True))))
    else:
        if title:
            shapes.append(_ph_shape(2, "Title 1", '<p:ph type="title"/>', _TITLE_BOX,
                                    _a_para(title, _title_size(title, False))))
        if bullets:
            size = _body_size(bullets)
            paragraphs = "".join(_a_para(b, size if size != 28 else None) for b in bullets)
            shapes.append(_ph_shape(3, "Content Placeholder 2", '<p:ph idx="1"/>', _BODY_BOX, paragraphs,
                                    "<a:bodyPr><a:normAutofit/></a:bodyPr>"))
    return (f"{_DECL}<p:sld {_P_NS}><p:cSld><p:spTree>{_GRP}{''.join(shapes)}</p:spTree></p:cSld>"
            "<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>")


MAX_BULLETS_PER_SLIDE = 12


def _plan_slides(slides: Sequence[Any], title: str) -> list[tuple[str, str, list[str]]]:
    planned: list[tuple[str, str, list[str]]] = []
    heading = _one_line(plain(title))
    if heading:
        planned.append(("title", heading, []))
    for slide in slides:
        get = slide.get if isinstance(slide, Mapping) else lambda key, default=None: getattr(slide, key, default)
        slide_title = _one_line(plain(get("title", "") or ""))
        bullets = [_BULLET_MARK.sub("", _one_line(b)) for b in (get("bullets", None) or [])]
        bullets = [b for b in bullets if b]
        if not bullets:
            if slide_title and not (planned and planned[-1][0] == "title" and planned[-1][1].casefold()
                                    == slide_title.casefold()):
                planned.append(("title", slide_title, []))
            continue
        for start in range(0, len(bullets), MAX_BULLETS_PER_SLIDE):
            part = bullets[start:start + MAX_BULLETS_PER_SLIDE]
            name = slide_title if start == 0 or not slide_title else f"{slide_title} (continued)"
            planned.append(("obj", name, part))
    return planned or [("title", "", [])]


def build_pptx(slides: Sequence[Any], *, title: str = "") -> bytes:
    """A 16:9 deck. `title` adds a title slide first; a slide without bullets uses the title layout,
    the others "Title and Content". Each slide is {title, bullets}."""
    planned = _plan_slides(slides, title)
    n = len(planned)
    pres_rels = [("rId1", REL + "slideMaster", "slideMasters/slideMaster1.xml")]
    pres_rels += [(f"rId{i + 2}", REL + "slide", f"slides/slide{i + 1}.xml") for i in range(n)]
    pres_rels += [(f"rId{n + 2}", REL + "presProps", "presProps.xml"), (f"rId{n + 3}", REL + "viewProps", "viewProps.xml"),
                  (f"rId{n + 4}", REL + "theme", "theme/theme1.xml"), (f"rId{n + 5}", REL + "tableStyles", "tableStyles.xml")]
    slide_ids = "".join(f'<p:sldId id="{256 + i}" r:id="rId{i + 2}"/>' for i in range(n))
    presentation = (f'{_DECL}<p:presentation {_P_NS} saveSubsetFonts="1">'
                    '<p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
                    f'<p:sldIdLst>{slide_ids}</p:sldIdLst><p:sldSz cx="{SLIDE_W}" cy="{SLIDE_H}"/>'
                    '<p:notesSz cx="6858000" cy="9144000"/><p:defaultTextStyle>'
                    '<a:defPPr><a:defRPr lang="en-US"/></a:defPPr>'
                    + _lvl_ppr(1, 0, 1800, bullet=False, before='<a:spcPts val="0"/>')
                    + "</p:defaultTextStyle></p:presentation>")

    core_title = next((t for _, t, _ in planned if t), "")
    pkg = _start_package("ppt/presentation.xml", core_title,
                         f"<PresentationFormat>Widescreen</PresentationFormat><Slides>{n}</Slides>")
    pkg.add("ppt/presentation.xml", presentation, _OD + "presentationml.presentation.main+xml")
    pkg.add("ppt/_rels/presentation.xml.rels", _rels(pres_rels))
    pkg.add("ppt/slideMasters/slideMaster1.xml", _master_xml(), _OD + "presentationml.slideMaster+xml")
    pkg.add("ppt/slideMasters/_rels/slideMaster1.xml.rels",
            _rels([("rId1", REL + "slideLayout", "../slideLayouts/slideLayout1.xml"),
                   ("rId2", REL + "slideLayout", "../slideLayouts/slideLayout2.xml"),
                   ("rId3", REL + "theme", "../theme/theme1.xml")]))
    for i, kind in enumerate(("title", "obj"), start=1):
        pkg.add(f"ppt/slideLayouts/slideLayout{i}.xml", _layout_xml(kind), _OD + "presentationml.slideLayout+xml")
        pkg.add(f"ppt/slideLayouts/_rels/slideLayout{i}.xml.rels",
                _rels([("rId1", REL + "slideMaster", "../slideMasters/slideMaster1.xml")]))
    for i, (layout, slide_title, bullets) in enumerate(planned, start=1):
        pkg.add(f"ppt/slides/slide{i}.xml", _slide_xml(layout, slide_title, bullets), _OD + "presentationml.slide+xml")
        layout_part = "slideLayout1.xml" if layout == "title" else "slideLayout2.xml"
        pkg.add(f"ppt/slides/_rels/slide{i}.xml.rels",
                _rels([("rId1", REL + "slideLayout", f"../slideLayouts/{layout_part}")]))
    pkg.add("ppt/theme/theme1.xml", _THEME, _OD + "theme+xml")
    pkg.add("ppt/presProps.xml", f"{_DECL}<p:presentationPr {_P_NS}/>", _OD + "presentationml.presProps+xml")
    pkg.add("ppt/viewProps.xml",
            f'{_DECL}<p:viewPr {_P_NS}><p:normalViewPr><p:restoredLeft sz="15620"/><p:restoredTop sz="94660"/>'
            '</p:normalViewPr><p:gridSpacing cx="76200" cy="76200"/></p:viewPr>',
            _OD + "presentationml.viewProps+xml")
    pkg.add("ppt/tableStyles.xml",
            f'{_DECL}<a:tblStyleLst xmlns:a="{NS_A}" def="' + "{5C22544A-7EE6-4342-B048-85BDC9FD1C3A}" + '"/>',
            _OD + "presentationml.tableStyles+xml")
    return pkg.to_bytes()


# ---------------------------------------------------------------------------
# Plain text, markdown, CSV
# ---------------------------------------------------------------------------

def _csv_cell(value: Any) -> str:
    text = cell_text(value)
    if isinstance(value, str) and text[:1] in ("=", "+", "-", "@", "\t", "\r"):
        if parse_number(text) is None and not safe_formula(text):
            return "'" + text  # a spreadsheet would otherwise run it as a formula
    return text


def build_csv(rows: Sequence[Sequence[Any]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\r\n")
    for row in normalize_rows(rows):
        writer.writerow([_csv_cell(v) for v in row])
    return buffer.getvalue()


def _md_cell(value: Any) -> str:
    return " ".join(cell_text(value).replace("|", "\\|").split())


def build_text(content: str = "", *, title: str = "", rows: Sequence[Sequence[Any]] | None = None,
               markdown: bool = False) -> str:
    """A .md file keeps the markdown; a .txt file gets plain lines (no # or ** markers)."""
    body = clean(content or "").replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    heading = _one_line(plain(title))
    lines = body.split("\n") if body else []
    first = next((line.strip() for line in lines if line.strip()), "")
    match = _HEADING.match(first)
    if heading and match and plain(match.group(2)).strip().casefold() == heading.casefold():
        heading = ""
    parts: list[str] = []
    grid = normalize_rows(rows)
    if markdown:
        if heading:
            parts.append(f"# {heading}")
        if body:
            parts.append(body)
        if grid:
            width = max(len(r) for r in grid)
            table = ["| " + " | ".join(_md_cell(c) for c in r + [""] * (width - len(r))) + " |" for r in grid]
            table.insert(1, "|" + " --- |" * width)
            parts.append("\n".join(table))
        return "\n\n".join(parts) + "\n"
    if heading:
        parts.append(heading)
    if body:
        out = []
        for line in lines:
            match = _HEADING.match(line.strip())
            out.append(plain(match.group(2)) if match else plain(line))
        parts.append("\n".join(out))
    if grid:
        parts.append("\n".join("\t".join(cell_text(c) for c in r) for r in grid))
    return ("\n\n".join(parts) + "\n").replace("\n", "\r\n")


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------

class OfficeError(Exception):
    """A document that can't be read or written; the message is fit to be spoken."""


READ_LIMIT = 100_000           # characters collected before stopping
_PART_CAP = 40_000_000         # largest single XML part parsed whole (bytes, uncompressed)
_TEXT_CAP = 2_000_000          # bytes read from a plain text file

WORD_SUFFIXES = {".docx", ".docm", ".dotx", ".dotm"}
EXCEL_SUFFIXES = {".xlsx", ".xlsm", ".xltx", ".xltm"}
POWERPOINT_SUFFIXES = {".pptx", ".pptm", ".ppsx", ".potx"}
TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".csv", ".tsv"}
PDF_SUFFIXES = {".pdf"}
READABLE_SUFFIXES = WORD_SUFFIXES | EXCEL_SUFFIXES | POWERPOINT_SUFFIXES | TEXT_SUFFIXES | PDF_SUFFIXES

_UNSUPPORTED = {
    ".doc": "I can't read old Word .doc files yet, only .docx.",
    ".xls": "I can't read old Excel .xls files yet, only .xlsx.",
    ".ppt": "I can't read old PowerPoint .ppt files yet, only .pptx.",
    ".rtf": "I can't read RTF files yet.",
    ".odt": "I can't read OpenDocument files yet.",
    ".ods": "I can't read OpenDocument files yet.",
    ".odp": "I can't read OpenDocument files yet.",
}


class _Full(Exception):
    pass


class _Collector:
    def __init__(self, limit: int):
        self.lines: list[str] = []
        self.size = 0
        self.limit = limit
        self.complete = True

    def add(self, line: str) -> None:
        if self.size >= self.limit:
            self.complete = False
            raise _Full
        self.lines.append(line)
        self.size += len(line) + 1

    def text(self) -> str:
        joined = "\n".join(line.rstrip() for line in self.lines)
        return re.sub(r"\n{3,}", "\n\n", joined).strip()


def _local(tag: Any) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _rel_id(el: ET.Element) -> str:
    for key, value in el.attrib.items():
        if key.endswith("}id"):
            return value
    return ""


def _load(zf: zipfile.ZipFile, name: str) -> ET.Element:
    info = zf.getinfo(name)
    if info.file_size > _PART_CAP:
        raise OfficeError("That document is too big for me to read.")
    with zf.open(info) as handle:
        return ET.parse(handle).getroot()


def _part_rels(zf: zipfile.ZipFile, part: str) -> dict[str, tuple[str, str]]:
    """{rId: (type, part name)} for a part ('' = the package)."""
    folder, base = posixpath.split(part)
    try:
        root = _load(zf, posixpath.join(folder, "_rels", base + ".rels"))
    except KeyError:
        return {}
    found: dict[str, tuple[str, str]] = {}
    for rel in root:
        if _local(rel.tag) != "Relationship" or rel.get("TargetMode") == "External":
            continue
        target = rel.get("Target", "")
        name = target.lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.join(folder, target))
        found[rel.get("Id", "")] = (rel.get("Type", ""), name)
    return found


def _main_part(zf: zipfile.ZipFile, default: str) -> str:
    for rtype, name in _part_rels(zf, "").values():
        if rtype.endswith("/officeDocument"):
            return name
    return default


_WRAPPERS = {"sdt", "sdtContent", "customXml", "smartTag"}
_SKIP_IN_RUNS = {"pPr", "rPr", "Fallback", "instrText", "delText", "sdtPr"}


def _children(el: ET.Element, name: str) -> Iterable[ET.Element]:
    """Direct children called `name`, looking through content-control wrappers."""
    for child in el:
        local = _local(child.tag)
        if local == name:
            yield child
        elif local in _WRAPPERS:
            yield from _children(child, name)


def _w_para_text(el: ET.Element, parts: list[str] | None = None) -> str:
    top = parts is None
    parts = [] if parts is None else parts
    for child in el:
        name = _local(child.tag)
        if name in _SKIP_IN_RUNS:
            continue
        if name == "t":
            parts.append(child.text or "")
        elif name == "tab":
            parts.append("\t")
        elif name in ("br", "cr"):
            parts.append("\n")
        elif name == "noBreakHyphen":
            parts.append("-")
        else:
            _w_para_text(child, parts)
    return "".join(parts) if top else ""


def _w_walk(el: ET.Element, out: _Collector) -> None:
    for child in el:
        name = _local(child.tag)
        if name == "p":
            ppr = next((c for c in child if _local(c.tag) == "pPr"), None)
            listed = ppr is not None and any(_local(c.tag) == "numPr" for c in ppr)
            text = _w_para_text(child)
            out.add(f"- {text}" if listed and text.strip() else text)
        elif name == "tbl":
            for row in _children(child, "tr"):
                cells = []
                for cell in _children(row, "tc"):
                    texts = [_w_para_text(p) for p in cell.iter() if _local(p.tag) == "p"]
                    cells.append(" ".join(t.strip() for t in texts if t.strip()))
                out.add(" | ".join(cells))
            out.add("")
        elif name in _WRAPPERS:
            _w_walk(child, out)


def _read_docx(zf: zipfile.ZipFile, out: _Collector) -> None:
    root = _load(zf, _main_part(zf, "word/document.xml"))
    body = next((c for c in root if _local(c.tag) == "body"), None)
    if body is not None:
        _w_walk(body, out)


def _si_text(si: ET.Element) -> str:
    parts = []
    for child in si:
        name = _local(child.tag)
        if name == "t":
            parts.append(child.text or "")
        elif name == "r":
            parts.extend(t.text or "" for t in child if _local(t.tag) == "t")
    return "".join(parts)


_BUILTIN_DATE_FORMATS = set(range(14, 23)) | {45, 46, 47}


def _is_date_format(code: str) -> bool:
    stripped = re.sub(r'"[^"]*"|\[[^\]]*\]|\\.', "", code)
    return bool(re.search(r"[dmyhs]", stripped, re.IGNORECASE)) and "general" not in stripped.lower()


def _date_styles(zf: zipfile.ZipFile, name: str) -> set[int]:
    root = _load(zf, name)
    custom = {}
    for el in root.iter():
        if _local(el.tag) == "numFmt":
            try:
                custom[int(el.get("numFmtId", "-1"))] = el.get("formatCode", "")
            except ValueError:
                continue
    xfs = next((c for c in root if _local(c.tag) == "cellXfs"), None)
    found: set[int] = set()
    if xfs is None:
        return found
    for index, xf in enumerate(c for c in xfs if _local(c.tag) == "xf"):
        try:
            fmt = int(xf.get("numFmtId", "0"))
        except ValueError:
            continue
        if fmt in _BUILTIN_DATE_FORMATS or (fmt in custom and _is_date_format(custom[fmt])):
            found.add(index)
    return found


def _excel_date(serial: float, date1904: bool) -> str:
    if serial < 0 or serial > 2958465:
        return format_number(serial)
    base = datetime(1904, 1, 1) if date1904 else datetime(1899, 12, 30)
    moment = base + timedelta(seconds=round(serial * 86400))
    if serial < 1:
        return moment.strftime("%H:%M")
    if moment.hour == moment.minute == moment.second == 0:
        return moment.strftime("%Y-%m-%d")
    return moment.strftime("%Y-%m-%d %H:%M")


def _col_index(ref: str) -> int:
    index = 0
    for ch in ref:
        if not ch.isalpha():
            break
        index = index * 26 + (ord(ch.upper()) - 64)
    return index - 1


def _x_value(cell: ET.Element, shared: list[str], dates: set[int], date1904: bool) -> str:
    kind = cell.get("t", "n")
    value_el = next((c for c in cell if _local(c.tag) == "v"), None)
    value = (value_el.text or "") if value_el is not None else ""
    if kind == "s":
        try:
            return shared[int(value)]
        except (ValueError, IndexError):
            return ""
    if kind == "inlineStr":
        inline = next((c for c in cell if _local(c.tag) == "is"), None)
        return _si_text(inline) if inline is not None else ""
    if kind == "b":
        return "TRUE" if value.strip() in ("1", "true") else "FALSE"
    if kind in ("str", "e", "d") or not value:
        return value
    try:
        number = float(value)
    except ValueError:
        return value
    try:
        style = int(cell.get("s", "0"))
    except ValueError:
        style = 0
    if style in dates:
        return _excel_date(number, date1904)
    return format_number(number)


def _read_xlsx(zf: zipfile.ZipFile, out: _Collector) -> None:
    wb_name = _main_part(zf, "xl/workbook.xml")
    workbook = _load(zf, wb_name)
    rels = _part_rels(zf, wb_name)
    shared: list[str] = []
    dates: set[int] = set()
    for rtype, name in rels.values():
        if rtype.endswith("/sharedStrings") and name in zf.namelist():
            shared = [_si_text(si) for si in _load(zf, name) if _local(si.tag) == "si"]
        elif rtype.endswith("/styles") and name in zf.namelist():
            dates = _date_styles(zf, name)
    date1904 = any(_local(e.tag) == "workbookPr" and e.get("date1904") in ("1", "true") for e in workbook)
    for sheet in (e for e in workbook.iter() if _local(e.tag) == "sheet"):
        rel = rels.get(_rel_id(sheet))
        if not rel or rel[1] not in zf.namelist():
            continue
        out.add(f"Sheet {sheet.get('name', '')}:")
        with zf.open(rel[1]) as handle:
            for _, el in ET.iterparse(handle, events=("end",)):
                if _local(el.tag) != "row":
                    continue
                values: dict[int, str] = {}
                next_col = 0
                for cell in el:
                    if _local(cell.tag) != "c":
                        continue
                    ref = cell.get("r")
                    col = _col_index(ref) if ref else next_col
                    next_col = col + 1
                    text = _x_value(cell, shared, dates, date1904)
                    if text.strip():
                        values[col] = " ".join(text.split())
                el.clear()
                if values:
                    out.add(" | ".join(values.get(i, "") for i in range(max(values) + 1)))
        out.add("")


def _a_text(p: ET.Element) -> str:
    parts = []
    for el in p.iter():
        name = _local(el.tag)
        if name == "t":
            parts.append(el.text or "")
        elif name == "br":
            parts.append("\n")
    return "".join(parts)


def _slide_text(root: ET.Element) -> tuple[str, list[str]]:
    title: list[str] = []
    lines: list[str] = []

    def visit(el: ET.Element) -> None:
        for child in el:
            name = _local(child.tag)
            if name == "sp":
                ph = next((e for e in child.iter() if _local(e.tag) == "ph"), None)
                ph_type = (ph.get("type") or "obj") if ph is not None else ""
                if ph_type in ("sldNum", "dt", "ftr", "hdr"):
                    continue
                texts = [_a_text(p).strip() for p in child.iter() if _local(p.tag) == "p"]
                texts = [t for t in texts if t]
                (title if ph_type in ("title", "ctrTitle") else lines).extend(texts)
            elif name == "graphicFrame":
                for table in (e for e in child.iter() if _local(e.tag) == "tbl"):
                    for row in (r for r in table if _local(r.tag) == "tr"):
                        cells = [" ".join(_a_text(p).strip() for p in tc.iter() if _local(p.tag) == "p").strip()
                                 for tc in row if _local(tc.tag) == "tc"]
                        lines.append(" | ".join(cells))
            elif name == "grpSp":
                visit(child)

    tree = next((e for e in root.iter() if _local(e.tag) == "spTree"), None)
    if tree is not None:
        visit(tree)
    return " ".join(" ".join(t.split()) for t in title), lines


def _read_pptx(zf: zipfile.ZipFile, out: _Collector) -> None:
    pres_name = _main_part(zf, "ppt/presentation.xml")
    presentation = _load(zf, pres_name)
    rels = _part_rels(zf, pres_name)
    slide_ids = [e for e in presentation.iter() if _local(e.tag) == "sldId"]
    for number, slide in enumerate(slide_ids, start=1):
        rel = rels.get(_rel_id(slide))
        if not rel or rel[1] not in zf.namelist():
            continue
        title, lines = _slide_text(_load(zf, rel[1]))
        out.add(f"Slide {number}: {title}" if title else f"Slide {number}:")
        for line in lines:
            out.add(line)
        out.add("")


def _read_plain(path: Path, out: _Collector) -> None:
    with open(path, "rb") as handle:
        raw = handle.read(_TEXT_CAP + 1)
    truncated = len(raw) > _TEXT_CAP
    if truncated:
        raw = raw[:_TEXT_CAP]
        out.complete = False
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16", errors="replace")
    else:
        if b"\x00" in raw[:8192]:
            raise OfficeError(f"{path.name} doesn't look like a text file.")
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            if truncated and exc.start >= len(raw) - 3:  # a multi-byte character cut at the cap
                text = raw[:exc.start].decode("utf-8-sig", errors="replace")
            else:  # not UTF-8: the Windows ANSI code page is the usual alternative
                text = raw.decode("cp1252", errors="replace")
    for line in clean(text).replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        out.add(line)


def _read_pdf(path: Path, out: _Collector) -> None:
    """Text of each page, headed "[Page n of N]" so answers can say where something is. Scanned pages
    (pictures of text) have no text layer and come back empty."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise OfficeError("Reading PDFs needs the pypdf package: run pip install pypdf.") from exc
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            try:
                opened = reader.decrypt("")  # many PDFs are "encrypted" with an empty password
            except Exception:
                opened = 0
            if not opened:
                raise OfficeError(f"{path.name} is password protected, so I can't read it.")
        total = len(reader.pages)
        for number, page in enumerate(reader.pages, 1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            out.add(f"[Page {number} of {total}]")
            for line in text.splitlines():
                out.add(line)
            out.add("")
    except (OfficeError, _Full):
        raise
    except Exception as exc:  # pypdf raises many kinds of error for damaged files
        raise OfficeError(f"{path.name} isn't a readable PDF. It may be damaged.") from exc


_READERS = (
    (WORD_SUFFIXES, "Word", _read_docx),
    (EXCEL_SUFFIXES, "Excel", _read_xlsx),
    (POWERPOINT_SUFFIXES, "PowerPoint", _read_pptx),
)


def read_document(path: Path, limit: int = READ_LIMIT) -> tuple[str, bool]:
    """(plain text, complete). complete is False when the text stopped at `limit` characters.
    Raises OfficeError (a spoken sentence) for formats it can't read or damaged files."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in _UNSUPPORTED:
        raise OfficeError(_UNSUPPORTED[suffix])
    out = _Collector(limit)
    try:
        if suffix in TEXT_SUFFIXES:
            _read_plain(path, out)
        elif suffix in PDF_SUFFIXES:
            _read_pdf(path, out)
        else:
            reader = next(((label, fn) for suffixes, label, fn in _READERS if suffix in suffixes), None)
            if reader is None:
                raise OfficeError("I can only read Word, Excel, PowerPoint, PDF, text, markdown and CSV files.")
            label, fn = reader
            try:
                with zipfile.ZipFile(path) as zf:
                    fn(zf, out)
            except (zipfile.BadZipFile, ET.ParseError, KeyError, ValueError, EOFError) as exc:
                raise OfficeError(f"{path.name} isn't a readable {label} file. It may be damaged or password "
                                  "protected.") from exc
    except _Full:
        pass
    return out.text(), out.complete
