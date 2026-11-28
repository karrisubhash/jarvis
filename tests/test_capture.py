"""Screen capture helpers: PNG encoding, downscaling and the CF_DIB payload. Nothing here reads the
real screen or touches the real clipboard."""

import struct
import zlib

import numpy as np
import pytest

from app.errors import ToolError
from app.tools import capture
from app.tools.capture import Image, copy_image_to_clipboard, dib_bytes, dib_header, downscale, encode_png, save_png


def random_image(width, height, seed=1):
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, size=(height, width, 4), dtype=np.uint8)
    pixels[..., 3] = 255
    return Image(width, height, pixels.tobytes())


def decode_png(data):
    """Minimal decoder for the encoder's output (8-bit RGB, filter 0), checking every CRC."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, kinds, header = 8, b"", [], None
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        kind, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + length]
        (crc,) = struct.unpack(">I", data[pos + 8 + length:pos + 12 + length])
        assert crc == zlib.crc32(kind + body) & 0xFFFFFFFF
        kinds.append(kind)
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            idat += body
        pos += 12 + length
    assert kinds[0] == b"IHDR" and kinds[-1] == b"IEND"
    width, height, depth, colour, compression, filtering, interlace = header
    assert (depth, colour, compression, filtering, interlace) == (8, 2, 0, 0, 0)
    raw = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(height, 1 + width * 3)
    assert (raw[:, 0] == 0).all()
    return width, height, raw[:, 1:].reshape(height, width, 3)


@pytest.mark.parametrize("width, height", [(1, 1), (7, 3), (64, 40)])
def test_png_round_trip(width, height):
    image = random_image(width, height)
    w, h, rgb = decode_png(encode_png(image))
    bgra = np.frombuffer(image.bgra, np.uint8).reshape(height, width, 4)
    assert (w, h) == (width, height)
    assert (rgb[..., 0] == bgra[..., 2]).all() and (rgb[..., 1] == bgra[..., 1]).all()
    assert (rgb[..., 2] == bgra[..., 0]).all()


def test_png_known_pixel():
    # One pixel: B=10, G=20, R=30 -> RGB 30, 20, 10.
    _, _, rgb = decode_png(encode_png(Image(1, 1, bytes([10, 20, 30, 255]))))
    assert rgb.tolist() == [[[30, 20, 10]]]


def test_damaged_image_is_refused():
    with pytest.raises(ToolError):
        encode_png(Image(2, 2, b"\x00" * 15))
    with pytest.raises(ToolError):
        encode_png(Image(0, 0, b""))


def test_save_png(tmp_path):
    image = random_image(5, 4)
    path = tmp_path / "shot.png"
    save_png(image, path)
    assert decode_png(path.read_bytes())[:2] == (5, 4)
    with pytest.raises(ToolError):
        save_png(image, tmp_path / "missing" / "folder" / "shot.png")


@pytest.mark.parametrize("size, max_side, expected", [
    ((1920, 1080), 1280, (1280, 720)),
    ((1080, 1920), 960, (540, 960)),
    ((3840, 2160), 1600, (1600, 900)),
    ((1000, 10), 100, (100, 1)),
    ((101, 33), 100, (100, 33)),
])
def test_downscale_sizes(size, max_side, expected):
    small = downscale(Image(size[0], size[1], bytes(size[0] * size[1] * 4)), max_side)
    assert (small.width, small.height) == expected
    assert len(small.bgra) == expected[0] * expected[1] * 4


def test_downscale_keeps_small_images():
    image = random_image(100, 50)
    assert downscale(image, 100) is image
    assert downscale(image, 4000) is image
    with pytest.raises(ToolError):
        downscale(image, 0)


def test_downscale_averages_blocks():
    # 4x2 -> 2x1: each output pixel is the rounded mean of a 2x2 block.
    pixels = np.zeros((2, 4, 4), np.uint8)
    pixels[:, :2, 0] = [[0, 10], [20, 31]]      # mean 15.25 -> 15
    pixels[:, 2:, 0] = [[255, 255], [255, 254]]  # mean 254.75 -> 255
    pixels[..., 3] = 255
    small = downscale(Image(4, 2, pixels.tobytes()), 2)
    out = np.frombuffer(small.bgra, np.uint8).reshape(1, 2, 4)
    assert out[0, :, 0].tolist() == [15, 255] and out[0, :, 3].tolist() == [255, 255]


def test_downscale_large_factor_does_not_overflow():
    image = Image(600, 1, b"\xff" * 600 * 4)
    small = downscale(image, 2)
    assert small.bgra == b"\xff" * 8


def test_dib_header():
    fields = struct.unpack("<IiiHHIIiiII", dib_header(3, 2))
    size, width, height, planes, bits, compression, image_size = fields[:7]
    assert (size, width, height, planes, bits, compression) == (40, 3, 2, 1, 24, 0)
    assert image_size == 12 * 2  # 3 pixels * 3 bytes = 9, padded to 12 per row


def test_dib_bytes_is_bottom_up_bgr_with_padding():
    # 3x2 image: top row pixels 1..3, bottom row 4..6 (each channel = pixel number * 10 + channel).
    pixels = np.zeros((2, 3, 4), np.uint8)
    for y in range(2):
        for x in range(3):
            n = y * 3 + x + 1
            pixels[y, x] = [n * 10, n * 10 + 1, n * 10 + 2, 255]
    data = dib_bytes(Image(3, 2, pixels.tobytes()))
    assert len(data) == 40 + 12 * 2
    rows = data[40:]
    assert list(rows[:12]) == [40, 41, 42, 50, 51, 52, 60, 61, 62, 0, 0, 0]  # bottom row first
    assert list(rows[12:]) == [10, 11, 12, 20, 21, 22, 30, 31, 32, 0, 0, 0]


class FakeClipboard:
    def __init__(self, busy=0):
        self.busy, self.calls, self.data = busy, [], None

    def install(self, monkeypatch):
        import pywintypes
        import win32clipboard

        def open_():
            self.calls.append("open")
            if self.busy:
                self.busy -= 1
                raise pywintypes.error(5, "OpenClipboard", "Access is denied.")

        def set_data(fmt, data):
            self.calls.append("set")
            self.data = (fmt, data)

        monkeypatch.setattr(win32clipboard, "OpenClipboard", open_)
        monkeypatch.setattr(win32clipboard, "EmptyClipboard", lambda: self.calls.append("empty"))
        monkeypatch.setattr(win32clipboard, "SetClipboardData", set_data)
        monkeypatch.setattr(win32clipboard, "CloseClipboard", lambda: self.calls.append("close"))
        return self


def test_copy_image_to_clipboard_uses_cf_dib(monkeypatch):
    import win32clipboard

    fake = FakeClipboard(busy=2).install(monkeypatch)
    image = random_image(3, 2)
    copy_image_to_clipboard(image, delay_s=0)
    assert fake.calls == ["open", "open", "open", "empty", "set", "close"]
    assert fake.data == (win32clipboard.CF_DIB, dib_bytes(image))


def test_copy_image_gives_up_when_the_clipboard_stays_busy(monkeypatch):
    fake = FakeClipboard(busy=99).install(monkeypatch)
    with pytest.raises(ToolError):
        copy_image_to_clipboard(random_image(2, 2), retries=3, delay_s=0)
    assert fake.calls == ["open"] * 3


def test_capture_rect_rejects_an_empty_area_before_touching_the_screen(monkeypatch):
    monkeypatch.setattr(capture, "_api", lambda: pytest.fail("the screen must not be read"))
    with pytest.raises(ToolError):
        capture.capture_rect(10, 10, 10, 50)
    with pytest.raises(ToolError):
        capture.capture_rect(10, 60, 50, 50)
