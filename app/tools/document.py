"""Documents (README §22): create Word, Excel, PowerPoint, text, markdown and CSV files from what the
model writes, and read office documents back as plain text.

The files are built by `app.office` (standard library only). Where they go is decided here, with
the same rules as the files tool: the folder is resolved with `resolve_path`, credential and system
locations are refused, a missing folder is only created inside the user's home or known folders,
and an existing file is never replaced unless `overwrite` is set (which raises the risk).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Callable, Literal, Mapping, Union

from pydantic import BaseModel, ConfigDict, Field

from app import office
from app.errors import ErrorType, TaskCancelled, ToolError
from app.security.risk import RiskLevel
from app.tools.base import Tool, ToolArgs, ToolContext, ToolResult
from app.tools.files import credential_reason, is_system_location, known_folders, resolve_path

READ_CHARS = 6000
MAX_READ_START = 5_000_000  # paging stops here (about 1,500 book pages)
MAX_CONTENT_CHARS = 20_000
MAX_ROWS = 2000
MAX_COLUMNS = 50
MAX_SLIDES = 30
MAX_NAME_CHARS = 100
MAX_FILE_BYTES = 100_000_000

Kind = Literal["word", "excel", "powerpoint", "text", "markdown", "csv"]

EXTENSIONS: dict[str, str] = {"word": ".docx", "excel": ".xlsx", "powerpoint": ".pptx", "text": ".txt",
                              "markdown": ".md", "csv": ".csv"}
_EXT_KIND = {".docx": "word", ".doc": "word", ".xlsx": "excel", ".xls": "excel", ".pptx": "powerpoint",
             ".ppt": "powerpoint", ".txt": "text", ".md": "markdown", ".markdown": "markdown", ".csv": "csv"}
_DEFAULT_NAMES = {"word": "Document", "excel": "Spreadsheet", "powerpoint": "Presentation", "text": "Notes",
                  "markdown": "Notes", "csv": "Data"}
_LABELS = {"word": "Word document", "excel": "Excel sheet", "powerpoint": "presentation", "text": "text file",
           "markdown": "markdown file", "csv": "CSV file"}

_REASON_TEXT = {
    "credential": "That is a credential or key location, so I'm not allowed to touch it.",
    "system": "That is a protected Windows system folder, so I won't change it.",
}

Cell = Union[Annotated[str, Field(max_length=2000)], int, float, None]


def _inline_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Pydantic puts nested models in $defs; inline them so every provider gets a plain schema."""
    defs = schema.pop("$defs", {})

    def resolve(node: Any) -> Any:
        if isinstance(node, list):
            return [resolve(item) for item in node]
        if not isinstance(node, dict):
            return node
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            target = resolve(defs.get(ref.rsplit("/", 1)[-1], {}))
            return {**target, **{k: resolve(v) for k, v in node.items() if k != "$ref"}}
        return {key: resolve(value) for key, value in node.items()}

    return resolve(schema)


class Slide(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: str = Field("", max_length=200)
    bullets: list[Annotated[str, Field(max_length=500)]] = Field(default_factory=list, max_length=20)


class DocumentArgs(ToolArgs):
    action: Literal["create", "read"]
    kind: Kind | None = Field(None, description="Optional if name has an extension.")
    name: str | None = Field(None, max_length=200, description="File name.")
    folder: str | None = Field(None, max_length=300, description="Default Documents.")
    path: str | None = Field(None, max_length=500, description="File to read.")
    start: int = Field(0, ge=0, le=MAX_READ_START, description="read: resume at next_start.")
    title: str | None = Field(None, max_length=200, description="Heading, first slide or sheet name.")
    content: str | None = Field(None, max_length=MAX_CONTENT_CHARS,
                                description="Lines: # heading, - bullet, 1. item, **bold**.")
    rows: list[Annotated[list[Cell], Field(max_length=MAX_COLUMNS)]] | None = Field(
        None, max_length=MAX_ROWS, description="Excel/CSV rows; first is the header.")
    slides: list[Slide] | None = Field(None, max_length=MAX_SLIDES, description="PowerPoint slides.")
    open: bool = Field(True, description="Open it after saving.")
    overwrite: bool = Field(False, description="Replace an existing file.")

    @classmethod
    def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return _inline_refs(super().model_json_schema(*args, **kwargs))


# ---------------------------------------------------------------------------
# Names and folders
# ---------------------------------------------------------------------------

_INVALID_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}


def clean_file_name(raw: str, max_chars: int = MAX_NAME_CHARS) -> str:
    """A safe file name stem: no path separators or characters Windows forbids, no trailing dots or
    spaces, not a reserved device name, at most `max_chars` characters."""
    text = office.plain(raw)
    text = _INVALID_NAME.sub(" ", text)
    text = " ".join(text.split()).strip(". ")
    text = text[:max_chars].rstrip(". ")
    if text.split(".")[0].lower() in _RESERVED:
        text = f"{text}_"
    return text


_DROPPED_EXT = (".pdf", ".rtf", ".odt", ".ods", ".odp")  # formats it can't write: "report.pdf" -> report.docx


def _split_known_extension(name: str) -> tuple[str, str | None]:
    lower = name.lower()
    for ext, kind in _EXT_KIND.items():
        if lower.endswith(ext) and len(name) > len(ext):
            return name[: -len(ext)], kind
    for ext in _DROPPED_EXT:
        if lower.endswith(ext) and len(name) > len(ext):
            return name[: -len(ext)], None
    return name, None


def _norm(path: Path) -> tuple[str, ...]:
    return tuple(os.path.normcase(part) for part in path.parts)


def _inside(path: Path, root: Path) -> bool:
    a, b = _norm(path), _norm(root)
    return len(a) >= len(b) and a[: len(b)] == b


@dataclass(frozen=True)
class _CreatePlan:
    kind: str
    folder: Path
    target: Path
    where: str
    make_folder: bool
    exists: bool
    blocked: str = ""


# ---------------------------------------------------------------------------
# The tool
# ---------------------------------------------------------------------------

class DocumentTool(Tool):
    name = "document"
    description = ("Create a Word, Excel, PowerPoint, text, markdown or CSV file from content you write, or read "
                   "one or a PDF. Saves in Documents unless a folder is given.")
    risk_level = RiskLevel.READ_ONLY  # raised per action in assess_risk
    Args = DocumentArgs
    timeout_s = 60

    def __init__(self, opener: Callable[[str], None] | None = None, home: Path | None = None,
                 folders: Mapping[str, Path] | None = None):
        self._open = opener or os.startfile
        self._home = (Path(home) if home is not None else Path.home()).resolve()
        self._folders = None if folders is None else {k.lower(): Path(v) for k, v in folders.items()}

    @property
    def folders(self) -> dict[str, Path]:
        known = self._folders if self._folders is not None else {k: Path(v) for k, v in known_folders().items()}
        return {**known, "home": known.get("home", self._home)}

    def resolve(self, raw: str) -> Path:
        return resolve_path(raw, home=self._home, folders=self.folders)

    def _where(self, folder: Path) -> str:
        for key, path in self.folders.items():
            try:
                same = _norm(Path(path).resolve()) == _norm(folder)
            except OSError:
                same = False
            if same:
                return "your home folder" if key == "home" else key.title()
        return folder.name or str(folder)

    def _may_create_folder(self, folder: Path) -> bool:
        roots = [self._home, *self.folders.values()]
        return any(_inside(folder, Path(root)) for root in roots)

    # -- create: where the file goes --------------------------------------------------

    def _plan_create(self, args: DocumentArgs) -> _CreatePlan:
        raw_name = (args.name or "").strip().strip("\"'")
        raw_folder = (args.folder or "").strip()
        if not raw_name and args.path:
            raw_name = args.path.strip().strip("\"'")
        if re.search(r"[\\/]", raw_name):  # "Desktop\\letter.docx" in the name
            head, _, tail = raw_name.replace("/", "\\").rpartition("\\")
            raw_name = tail
            if not raw_folder and head and ".." not in head.split("\\"):  # a name never walks up
                raw_folder = head
        if not raw_name and raw_folder:  # "Desktop\\letter.docx" in the folder
            last = re.split(r"[\\/]", raw_folder.rstrip("\\/"))[-1]
            if _split_known_extension(last)[1]:
                raw_name = last
                raw_folder = raw_folder.rstrip("\\/")[: -len(last)] or ""

        stem, ext_kind = _split_known_extension(raw_name)
        kind = args.kind or ext_kind or self._infer_kind(args)
        ext = EXTENSIONS[kind]
        stem = clean_file_name(stem, MAX_NAME_CHARS - len(ext))
        auto_name = not stem
        if auto_name:
            stem = clean_file_name(args.title or "", MAX_NAME_CHARS - len(ext)) or _DEFAULT_NAMES[kind]

        folder = self.resolve(raw_folder or "Documents")
        target = folder / f"{stem}{ext}"
        if auto_name and not args.overwrite:
            number = 2
            while target.exists() and number < 100:
                target = folder / f"{stem} {number}{ext}"
                number += 1
        where = self._where(folder)

        blocked = ""
        if credential_reason(target) or credential_reason(folder):
            blocked = "credential"
        elif is_system_location(target):
            blocked = "system"
        if blocked:
            return _CreatePlan(kind, folder, target, where, False, False, blocked)

        make_folder = False
        if folder.exists():
            if not folder.is_dir():
                raise ToolError(f"{folder.name} is a file, not a folder.", ErrorType.INVALID_COMMAND)
        elif self._may_create_folder(folder):
            make_folder = True
        else:
            raise ToolError(f"I couldn't find the folder {folder}.", ErrorType.NOT_FOUND)
        if target.is_dir():
            raise ToolError(f"There's a folder called {target.name} there already.", ErrorType.INVALID_COMMAND)
        return _CreatePlan(kind, folder, target, where, make_folder, target.exists())

    @staticmethod
    def _infer_kind(args: DocumentArgs) -> str:
        if args.slides:
            return "powerpoint"
        if args.rows and not args.content:
            return "excel"
        return "word"

    # -- risk, confirmation ---------------------------------------------------------------

    def assess_risk(self, args: DocumentArgs) -> RiskLevel:
        try:
            if args.action == "read":
                return RiskLevel.RESTRICTED if credential_reason(self._read_target(args)) else RiskLevel.READ_ONLY
            plan = self._plan_create(args)
        except ToolError:
            return RiskLevel.READ_ONLY if args.action == "read" else RiskLevel.LOW
        if plan.blocked:
            return RiskLevel.RESTRICTED
        return RiskLevel.SENSITIVE if plan.exists and args.overwrite else RiskLevel.LOW

    def preflight(self, args: DocumentArgs) -> ToolResult | None:
        if args.action != "create":
            return None
        try:
            plan = self._plan_create(args)
        except ToolError as exc:
            return ToolResult.failure(str(exc), exc.error_type)
        if plan.blocked:
            return ToolResult.failure(_REASON_TEXT[plan.blocked], ErrorType.PERMISSION_DENIED)
        if plan.exists and not args.overwrite:
            return self._exists(plan)
        return self._missing_content(plan.kind, args)

    def confirm_question(self, args: DocumentArgs) -> str | None:
        if args.action != "create" or not args.overwrite:
            return None
        try:
            plan = self._plan_create(args)
        except ToolError:
            return None
        return f"Replace the existing {plan.target.name} in {plan.where}?" if plan.exists else None

    def describe(self, args: DocumentArgs) -> str:
        try:
            if args.action == "read":
                return f"read {self._read_target(args)}"
            plan = self._plan_create(args)
        except ToolError:
            return f"{args.action} a document"
        verb = "replace" if plan.exists and args.overwrite else "create"
        return f"{verb} {plan.target.name} in {plan.where}"

    # -- execution ---------------------------------------------------------------------

    def execute(self, args: DocumentArgs, ctx: ToolContext) -> ToolResult:
        try:
            if args.action == "read":
                return self._do_read(args, ctx)
            return self._do_create(args, ctx)
        except TaskCancelled:
            raise
        except ToolError as exc:
            return ToolResult.failure(str(exc), exc.error_type)
        except office.OfficeError as exc:
            return ToolResult.failure(str(exc), ErrorType.INVALID_COMMAND)
        except PermissionError:
            return ToolResult.failure("Windows denied access there. If the file is open in another app, close it "
                                      "first.", ErrorType.PERMISSION_DENIED)
        except OSError as exc:
            return ToolResult.failure(f"Windows couldn't do that: {exc.strerror or exc}.", ErrorType.APPLICATION)

    @staticmethod
    def _exists(plan: _CreatePlan) -> ToolResult:
        return ToolResult.failure(f"There's already a {plan.target.name} in {plan.where}, so I left it alone. "
                                  "Should I replace it, or use a new name?", ErrorType.INVALID_COMMAND,
                                  path=str(plan.target))

    @staticmethod
    def _missing_content(kind: str, args: DocumentArgs) -> ToolResult | None:
        has_text = bool((args.content or "").strip())
        if kind in ("word", "text", "markdown") and not (has_text or args.title or args.rows):
            return ToolResult.failure("What should the document say?", ErrorType.INVALID_COMMAND)
        if kind in ("excel", "csv") and not (args.rows or has_text):
            return ToolResult.failure("What should go in the sheet? I need the rows.", ErrorType.INVALID_COMMAND)
        if kind == "powerpoint" and not (args.slides or has_text or args.title):
            return ToolResult.failure("What should the slides say?", ErrorType.INVALID_COMMAND)
        return None

    @staticmethod
    def _render(kind: str, args: DocumentArgs, stem: str) -> bytes:
        content = args.content or ""
        title = args.title or ""
        if kind == "word":
            return office.build_docx(content, title=title, rows=args.rows)
        if kind == "excel":
            rows = args.rows if args.rows else office.rows_from_text(content)
            return office.build_xlsx(rows, sheet_name=title or stem)
        if kind == "powerpoint":
            slides = [s.model_dump() for s in args.slides] if args.slides else office.slides_from_text(content, MAX_SLIDES)
            return office.build_pptx(slides, title=title)
        if kind == "csv":
            text = office.build_csv(args.rows or office.rows_from_text(content))  # cells that look like formulas are defused
            return text.encode("utf-8-sig")  # the BOM makes Excel read UTF-8 (rupee signs, names) correctly
        return office.build_text(content, title=title, rows=args.rows, markdown=kind == "markdown").encode("utf-8")

    def _do_create(self, args: DocumentArgs, ctx: ToolContext) -> ToolResult:
        plan = self._plan_create(args)
        if plan.blocked:
            return ToolResult.failure(_REASON_TEXT[plan.blocked], ErrorType.PERMISSION_DENIED)
        if plan.exists and not args.overwrite:
            return self._exists(plan)
        missing = self._missing_content(plan.kind, args)
        if missing is not None:
            return missing
        data = self._render(plan.kind, args, plan.target.stem)
        ctx.cancel.raise_if_cancelled()
        if plan.make_folder:
            plan.folder.mkdir(parents=True, exist_ok=True)
        _write_atomic(plan.target, data)

        name, where = plan.target.name, plan.where
        verb = "Replaced" if plan.exists else "Saved"
        opened = False
        if args.open:
            try:
                self._open(str(plan.target))
                opened = True
            except OSError:
                return ToolResult.success(f"{verb} {name} in {where}, but Windows couldn't open it.",
                                          path=str(plan.target), kind=plan.kind, opened=False)
        message = f"{verb} {name} in {where}" + (" and opened it." if opened else ".")
        return ToolResult.success(message, path=str(plan.target), kind=plan.kind, opened=opened)

    # -- read ---------------------------------------------------------------------------

    def _read_target(self, args: DocumentArgs) -> Path:
        raw = (args.path or "").strip()
        if not raw and args.name:
            raw = f"{args.folder}\\{args.name}" if args.folder else args.name
        if not raw:
            raise ToolError("Which file should I read?", ErrorType.INVALID_COMMAND)
        path = self.resolve(raw)
        if path.exists() or re.search(r"[\\/:]", raw):
            return path
        # A bare name ("budget.xlsx", "leave letter"): look in the usual places.
        name = raw.strip().strip("\"'")
        candidates = [name]
        if Path(name).suffix.lower() not in office.READABLE_SUFFIXES:
            candidates = [name + ext for ext in (".docx", ".xlsx", ".pptx", ".pdf", ".txt", ".md", ".csv")] + [name]
        folders = self.folders
        for key in ("documents", "desktop", "downloads", "home"):
            base = folders.get(key)
            if base is None:
                continue
            for candidate in candidates:
                found = Path(base) / candidate
                if found.is_file():
                    return found.resolve()
        return path

    def _do_read(self, args: DocumentArgs, ctx: ToolContext) -> ToolResult:
        path = self._read_target(args)
        if credential_reason(path):
            return ToolResult.failure(_REASON_TEXT["credential"], ErrorType.PERMISSION_DENIED)
        if not path.exists():
            return ToolResult.failure(f"I couldn't find {path.name or path}.", ErrorType.NOT_FOUND, path=str(path))
        if path.is_dir():
            return ToolResult.failure(f"{path.name} is a folder, not a file.", ErrorType.INVALID_COMMAND)
        if path.stat().st_size > MAX_FILE_BYTES:
            return ToolResult.failure(f"{path.name} is too big for me to read.", ErrorType.INVALID_COMMAND)
        ctx.cancel.raise_if_cancelled()
        start = args.start
        # Collect just past the part asked for, so "is there more?" is known without reading it all.
        text, complete = office.read_document(path, limit=max(office.READ_LIMIT, start + READ_CHARS + 1))
        if not text.strip():
            scanned = " It may be scanned pictures of pages; open it and ask me to look at the screen."                 if path.suffix.lower() in office.PDF_SUFFIXES else ""
            return ToolResult.success(f"{path.name} has no text in it.{scanned}", path=str(path), content="")
        if start >= len(text):
            return ToolResult.success(f"That's the end of {path.name}: it has {len(text)} characters.",
                                      path=str(path), content="", truncated=False)
        rest = text[start:]
        shown = _cut(rest, READ_CHARS)
        end = start + len(shown)
        more = len(shown) < len(rest) or not complete
        total = f"{len(text)} characters" if complete else "a long document"
        if start:
            message = f"Read {path.name}, characters {start} to {end} of {total}."
        elif more:
            message = f"Read {path.name}. It's long, so this is the first {len(shown)} characters of {total}."
        else:
            message = f"Read {path.name}, {len(text)} characters."
        data: dict[str, Any] = {"path": str(path), "content": shown.lstrip(), "truncated": more}
        if more:
            data["next_start"] = end
            message += f" For more, read again with start={end}."
        result = ToolResult.success(message, **data)
        result.untrusted = True
        return result


def _cut(text: str, limit: int) -> str:
    """At most `limit` characters, ending at a line break when one is near the end."""
    if len(text) <= limit:
        return text
    head = text[:limit]
    newline = head.rfind("\n")
    return head[:newline].rstrip() if newline >= limit * 0.8 else head.rstrip()


def _write_atomic(path: Path, data: bytes) -> None:
    """Write next to the target, then swap it in, so a failure never leaves half a document."""
    temp = path.with_name(f".{path.stem[:40]}.{os.getpid()}.jarvis-tmp")
    try:
        with open(temp, "wb") as handle:
            handle.write(data)
        os.replace(temp, path)
    finally:
        try:
            temp.unlink()
        except FileNotFoundError:
            pass
