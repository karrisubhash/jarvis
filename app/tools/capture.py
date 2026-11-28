"""Screen capture without Pillow: GDI BitBlt into a DIB section (ctypes), a pure-Python PNG
encoder (zlib + struct), a numpy box-filter downscale and CF_DIB clipboard copies.

All coordinates and sizes are physical pixels: every capture runs inside a per-monitor
DPI-aware thread context, so a 1920x1080 screen at 150% scaling captures as 1920x1080.
"""

from __future__ import annotations

import contextlib
import ctypes
import struct
import threading
import time
import zlib
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

from app.errors import ErrorType, ToolError

_MAX_SIDE = 32_767  # GDI's limit for a bitmap side


@dataclass(frozen=True)
class Image:
    width: int
    height: int
    bgra: bytes  # top-down rows, 4 bytes per pixel: B, G, R, A


def _check(image: Image) -> None:
    if image.width < 1 or image.height < 1 or len(image.bgra) != image.width * image.height * 4:
        raise ToolError("The picture data is damaged.", ErrorType.TOOL_FAILURE)


def _pixels(image: Image) -> np.ndarray:
    """(height, width, 4) read-only view of the pixels."""
    _check(image)
    return np.frombuffer(image.bgra, dtype=np.uint8).reshape(image.height, image.width, 4)


# ---------------------------------------------------------------------------
# Win32 (ctypes; private library objects so argtypes never leak to other modules)
# ---------------------------------------------------------------------------

class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
                ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG),
                ("biYPelsPerMeter", wintypes.LONG), ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD)]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", _BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 1)]


class _Win32:
    def __init__(self) -> None:
        handle = ctypes.c_void_p
        self.user32 = u = ctypes.WinDLL("user32", use_last_error=True)
        self.gdi32 = g = ctypes.WinDLL("gdi32", use_last_error=True)
        self.dwmapi = d = ctypes.WinDLL("dwmapi")
        u.GetDC.argtypes, u.GetDC.restype = [handle], handle
        u.ReleaseDC.argtypes, u.ReleaseDC.restype = [handle, handle], ctypes.c_int
        u.GetSystemMetrics.argtypes, u.GetSystemMetrics.restype = [ctypes.c_int], ctypes.c_int
        u.IsWindow.argtypes, u.IsWindow.restype = [handle], wintypes.BOOL
        u.IsIconic.argtypes, u.IsIconic.restype = [handle], wintypes.BOOL
        u.GetWindowRect.argtypes, u.GetWindowRect.restype = [handle, ctypes.POINTER(wintypes.RECT)], wintypes.BOOL
        g.CreateCompatibleDC.argtypes, g.CreateCompatibleDC.restype = [handle], handle
        g.CreateDIBSection.argtypes = [handle, ctypes.POINTER(_BITMAPINFO), wintypes.UINT,
                                       ctypes.POINTER(ctypes.c_void_p), handle, wintypes.DWORD]
        g.CreateDIBSection.restype = handle
        g.SelectObject.argtypes, g.SelectObject.restype = [handle, handle], handle
        g.BitBlt.argtypes = [handle, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, handle,
                             ctypes.c_int, ctypes.c_int, wintypes.DWORD]
        g.BitBlt.restype = wintypes.BOOL
        g.DeleteObject.argtypes, g.DeleteObject.restype = [handle], wintypes.BOOL
        g.DeleteDC.argtypes, g.DeleteDC.restype = [handle], wintypes.BOOL
        g.GdiFlush.argtypes, g.GdiFlush.restype = [], wintypes.BOOL
        d.DwmGetWindowAttribute.argtypes = [handle, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
        d.DwmGetWindowAttribute.restype = ctypes.c_long


_win32: _Win32 | None = None
_win32_lock = threading.Lock()


def _api() -> _Win32:
    global _win32
    with _win32_lock:
        if _win32 is None:
            try:
                _win32 = _Win32()
            except (OSError, AttributeError) as exc:
                raise ToolError("Screen capture needs Windows.", ErrorType.APPLICATION) from exc
        return _win32


@contextlib.contextmanager
def _physical_pixels() -> Iterator[None]:
    from app.tools.desktop import _dpi_aware  # lazy: desktop.py pulls in the app resolver

    with _dpi_aware():
        yield


_SRCCOPY, _CAPTUREBLT = 0x00CC0020, 0x40000000


def _grab(left: int, top: int, width: int, height: int) -> Image:
    """BitBlt a screen rectangle into a top-down 32-bit DIB section. Call inside _physical_pixels()."""
    g = _api().gdi32
    return _draw(width, height, lambda memory_dc, screen_dc: g.BitBlt(
        memory_dc, 0, 0, width, height, screen_dc, left, top, _SRCCOPY | _CAPTUREBLT))


def _draw(width: int, height: int, paint: Callable[[Any, Any], Any]) -> Image:
    """A top-down 32-bit DIB section of this size, filled by `paint(memory_dc, screen_dc)` (which returns
    false on failure). Call inside _physical_pixels()."""
    if width < 1 or height < 1 or width > _MAX_SIDE or height > _MAX_SIDE:
        raise ToolError("That area is empty or too large to capture.", ErrorType.INVALID_COMMAND)
    api = _api()
    u, g = api.user32, api.gdi32
    screen_dc = u.GetDC(None)
    if not screen_dc:
        raise ToolError("Windows didn't let me read the screen.", ErrorType.APPLICATION)
    memory_dc = bitmap = old = None
    try:
        memory_dc = g.CreateCompatibleDC(screen_dc)
        info = _BITMAPINFO()
        header = info.bmiHeader
        header.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        header.biWidth, header.biHeight = width, -height  # negative height: top-down rows
        header.biPlanes, header.biBitCount, header.biCompression = 1, 32, 0  # BI_RGB
        bits = ctypes.c_void_p()
        bitmap = g.CreateDIBSection(screen_dc, ctypes.byref(info), 0, ctypes.byref(bits), None, 0)
        if not memory_dc or not bitmap or not bits.value:
            raise ToolError("Windows couldn't make room for the screenshot.", ErrorType.APPLICATION)
        old = g.SelectObject(memory_dc, bitmap)
        if not paint(memory_dc, screen_dc):
            raise ToolError("Windows didn't let me capture the screen.", ErrorType.APPLICATION)
        g.GdiFlush()
        data = bytearray(ctypes.string_at(bits.value, width * height * 4))
    finally:
        if memory_dc and old:
            g.SelectObject(memory_dc, old)
        if bitmap:
            g.DeleteObject(bitmap)
        if memory_dc:
            g.DeleteDC(memory_dc)
        u.ReleaseDC(None, screen_dc)
    data[3::4] = b"\xff" * (width * height)  # GDI leaves alpha undefined
    return Image(width, height, bytes(data))


def _virtual_screen() -> tuple[int, int, int, int]:
    """(left, top, right, bottom) of all monitors together. Call inside _physical_pixels()."""
    metrics = _api().user32.GetSystemMetrics
    left, top = metrics(76), metrics(77)  # SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN
    return left, top, left + metrics(78), top + metrics(79)  # SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN


def capture_screen() -> Image:
    """The whole virtual desktop (all monitors), in physical pixels."""
    with _physical_pixels():
        left, top, right, bottom = _virtual_screen()
        return _grab(left, top, right - left, bottom - top)


def capture_rect(left: int, top: int, right: int, bottom: int) -> Image:
    """A rectangle of the screen in physical pixels (right and bottom exclusive)."""
    if right <= left or bottom <= top:
        raise ToolError("That area of the screen is empty.", ErrorType.INVALID_COMMAND)
    with _physical_pixels():
        return _grab(left, top, right - left, bottom - top)


def capture_window(hwnd: int) -> Image:
    """The window's on-screen rectangle as it currently looks (anything covering it is included)."""
    api = _api()
    u = api.user32
    with _physical_pixels():
        if not hwnd or not u.IsWindow(hwnd):
            raise ToolError("That window is gone.", ErrorType.NOT_FOUND)
        if u.IsIconic(hwnd):
            raise ToolError("That window is minimized, so there's nothing of it on screen.", ErrorType.INVALID_COMMAND)
        rect = wintypes.RECT()
        # DWMWA_EXTENDED_FRAME_BOUNDS: the visible frame, without the invisible resize borders.
        if api.dwmapi.DwmGetWindowAttribute(hwnd, 9, ctypes.byref(rect), ctypes.sizeof(rect)) != 0:
            if not u.GetWindowRect(hwnd, ctypes.byref(rect)):
                raise ToolError("Windows didn't tell me where that window is.", ErrorType.APPLICATION)
        v_left, v_top, v_right, v_bottom = _virtual_screen()
        left, top = max(rect.left, v_left), max(rect.top, v_top)
        right, bottom = min(rect.right, v_right), min(rect.bottom, v_bottom)
        if right <= left or bottom <= top:
            raise ToolError("That window isn't on the screen.", ErrorType.INVALID_COMMAND)
        return _grab(left, top, right - left, bottom - top)


_PW_RENDERFULLCONTENT = 2


def render_window(hwnd: int) -> Image:
    """The window as it draws itself (PrintWindow with full-content rendering), even when other windows
    cover it. A minimized window can't be drawn. Some GPU-drawn apps come out black: check with is_blank()."""
    api = _api()
    u = api.user32
    u.PrintWindow.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wintypes.UINT]  # private WinDLL: safe to set
    u.PrintWindow.restype = wintypes.BOOL
    with _physical_pixels():
        if not hwnd or not u.IsWindow(hwnd):
            raise ToolError("That window is gone.", ErrorType.NOT_FOUND)
        if u.IsIconic(hwnd):
            raise ToolError("That window is minimized, so there's nothing of it to see.", ErrorType.INVALID_COMMAND)
        outer = wintypes.RECT()
        if not u.GetWindowRect(hwnd, ctypes.byref(outer)):
            raise ToolError("Windows didn't tell me where that window is.", ErrorType.APPLICATION)
        frame = wintypes.RECT()
        if api.dwmapi.DwmGetWindowAttribute(hwnd, 9, ctypes.byref(frame), ctypes.sizeof(frame)) != 0:
            frame = outer
        width, height = outer.right - outer.left, outer.bottom - outer.top
        whole = _draw(width, height, lambda memory_dc, _screen: u.PrintWindow(hwnd, memory_dc, _PW_RENDERFULLCONTENT))
    # Keep the visible frame only (without the invisible resize borders around it).
    x0, y0 = max(0, frame.left - outer.left), max(0, frame.top - outer.top)
    x1, y1 = min(width, frame.right - outer.left), min(height, frame.bottom - outer.top)
    if x1 <= x0 or y1 <= y0:
        return whole
    rows = _pixels(whole)[y0:y1, x0:x1]
    return Image(x1 - x0, y1 - y0, np.ascontiguousarray(rows).tobytes())


def is_blank(image: Image) -> bool:
    """Nearly all one colour (a window that rendered black or white instead of its contents)."""
    pixels = _pixels(image)[..., :3]
    step = max(1, max(image.width, image.height) // 200)
    sample = pixels[::step, ::step].reshape(-1, 3).astype(np.int16)
    return bool(np.abs(sample - sample[0]).max() < 8)


# ---------------------------------------------------------------------------
# Image processing
# ---------------------------------------------------------------------------

def _bins(length: int, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Start index and length of each of `size` runs covering 0..length (size <= length)."""
    starts = (np.arange(size, dtype=np.int64) * length) // size  # strictly increasing when size <= length
    return starts, np.diff(np.append(starts, length))


def downscale(image: Image, max_side: int) -> Image:
    """Shrink so the longer side is at most `max_side`, keeping the aspect ratio. Each output pixel is
    the rounded mean of the block of input pixels it covers (a box filter: text stays legible)."""
    if max_side < 1:
        raise ToolError("The size limit must be at least one pixel.", ErrorType.INVALID_COMMAND)
    pixels = _pixels(image)
    longest = max(image.width, image.height)
    if longest <= max_side:
        return image
    scale = max_side / longest
    width = max(1, min(image.width, round(image.width * scale)))
    height = max(1, min(image.height, round(image.height * scale)))
    row_starts, row_counts = _bins(image.height, height)
    col_starts, col_counts = _bins(image.width, width)
    widest = int(row_counts.max()) * int(col_counts.max())
    limit = widest * 255 + widest // 2  # the largest sum plus the rounding term
    dtype = np.uint16 if limit <= 0xFFFF else np.uint32 if limit <= 0xFFFFFFFF else np.uint64
    sums: np.ndarray = pixels
    if height < image.height:
        sums = np.add.reduceat(sums, row_starts, axis=0, dtype=dtype)
    if width < image.width:
        sums = np.add.reduceat(sums, col_starts, axis=1, dtype=dtype)
    counts = (row_counts[:, None] * col_counts[None, :]).astype(dtype)[:, :, None]
    sums = sums.astype(dtype, copy=False)
    pixels = ((sums + counts // 2) // counts).astype(np.uint8)
    return Image(width, height, np.ascontiguousarray(pixels).tobytes())


_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _chunk(kind: bytes, body: bytes) -> bytes:
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)


def encode_png(image: Image) -> bytes:
    """8-bit RGB PNG (alpha dropped), every row with filter type 0."""
    pixels = _pixels(image)
    width, height = image.width, image.height
    rows = np.zeros((height, 1 + width * 3), dtype=np.uint8)  # column 0: the filter byte
    rows[:, 1:] = pixels[:, :, 2::-1].reshape(height, width * 3)  # B, G, R -> R, G, B
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)  # depth 8, colour type 2 (RGB)
    return (_PNG_SIGNATURE + _chunk(b"IHDR", header) + _chunk(b"IDAT", zlib.compress(rows.tobytes(), 6))
            + _chunk(b"IEND", b""))


def save_png(image: Image, path: Path) -> None:
    data = encode_png(image)
    try:
        Path(path).write_bytes(data)
    except OSError as exc:
        raise ToolError(f"I couldn't save the picture: {exc.strerror or exc}.", ErrorType.APPLICATION) from exc


# ---------------------------------------------------------------------------
# Clipboard
# ---------------------------------------------------------------------------

_PELS_PER_METER_96_DPI = 3780


def _dib_stride(width: int) -> int:
    return (width * 3 + 3) // 4 * 4  # 24-bit rows are padded to 4 bytes


def dib_header(width: int, height: int) -> bytes:
    """BITMAPINFOHEADER for a bottom-up 24-bit BI_RGB bitmap (the most widely understood CF_DIB)."""
    return struct.pack("<IiiHHIIiiII", 40, width, height, 1, 24, 0, _dib_stride(width) * height,
                       _PELS_PER_METER_96_DPI, _PELS_PER_METER_96_DPI, 0, 0)


def dib_bytes(image: Image) -> bytes:
    """The CF_DIB clipboard payload: header, then bottom-up B, G, R rows."""
    pixels = _pixels(image)
    width, height = image.width, image.height
    rows = np.zeros((height, _dib_stride(width)), dtype=np.uint8)
    rows[:, : width * 3] = pixels[::-1, :, :3].reshape(height, width * 3)
    return dib_header(width, height) + rows.tobytes()


def copy_image_to_clipboard(image: Image, retries: int = 8, delay_s: float = 0.06) -> None:
    """Replace the clipboard with the picture (CF_DIB), so it can be pasted into any app."""
    data = dib_bytes(image)
    try:
        import pywintypes
        import win32clipboard
    except ImportError as exc:  # pragma: no cover - non-Windows
        raise ToolError("Copying pictures needs pywin32.", ErrorType.APPLICATION) from exc
    for attempt in range(retries):  # other apps hold the clipboard open for a moment
        try:
            win32clipboard.OpenClipboard()
            break
        except pywintypes.error:
            time.sleep(delay_s * (attempt + 1))
    else:
        raise ToolError("Another app is holding the clipboard, so I couldn't copy the picture.", ErrorType.APPLICATION)
    try:
        win32clipboard.EmptyClipboard()
        win32clipboard.SetClipboardData(win32clipboard.CF_DIB, data)
    except pywintypes.error as exc:
        raise ToolError("Windows didn't take the picture onto the clipboard.", ErrorType.APPLICATION) from exc
    finally:
        win32clipboard.CloseClipboard()
