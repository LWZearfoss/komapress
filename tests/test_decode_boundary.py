"""Python/Pillow image decoding boundary & archive resilience tests."""

from __future__ import annotations

import io
import struct
import zipfile
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from komapress.config import EncoderConfig
from komapress.image_ops import decode_gray_image, is_valid_archive_image, natural_sort_key
from komapress.xtc import encode_chapter_source
from tests.conftest import image_to_bytes


def test_decode_16bit_pngs_and_i16_trns_no_clipping() -> None:
    """16-bit PNGs (including dark 16-bit and I;16 with tRNS chunk) scale by 255/65535 and composite tRNS to 255."""
    g16 = np.linspace(0, 4000, 256, dtype=np.uint16)[None, :].repeat(32, axis=0)
    d1 = np.asarray(decode_gray_image(image_to_bytes(Image.fromarray(g16), fmt="PNG")))
    assert d1.max() <= 18 and d1.mean() <= 10.0

    g16_blk = np.full((32, 32), 200, dtype=np.uint16)
    d2 = np.asarray(decode_gray_image(image_to_bytes(Image.fromarray(g16_blk), fmt="PNG")))
    assert d2.max() <= 2

    g16_trns = np.full((32, 32), 4000, dtype=np.uint16)
    g16_trns[:, :16] = 0
    buf = io.BytesIO()
    Image.fromarray(g16_trns).save(buf, format="PNG", transparency=0)
    d3 = np.asarray(decode_gray_image(buf.getvalue()))
    assert np.all(d3[:, :16] == 255)
    assert d3[:, 16:].max() <= 18

    # H-PAR-10: raw PNG 16-bit grayscale with explicit tRNS chunk
    def _chunk(ct: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + ct + data + struct.pack(">I", zlib.crc32(ct + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", 16, 16, 16, 0, 0, 0, 0)
    raw_rows = b"".join(b"\x00" + struct.pack(">H", 0 if y < 8 else 32768) * 16 for y in range(16))
    png16 = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"tRNS", struct.pack(">H", 0))
        + _chunk(b"IDAT", zlib.compress(raw_rows))
        + _chunk(b"IEND", b"")
    )
    dec16 = np.asarray(decode_gray_image(png16), dtype=np.uint8)
    assert int(dec16[0, 0]) == 255 and int(dec16[-1, 0]) == 128


def test_decode_all_transparency_exotic_modes_and_exif() -> None:
    """RGBA, LA, PA, P+tRNS, RGB+tRNS, L+tRNS, CMYK, 1-bit, I, F, animated GIF/WebP, truncated JPEG, EXIF."""
    rgb = Image.new("RGB", (48, 48), (0, 0, 0))
    rgb.putpixel((24, 24), (200, 0, 0))
    assert float(np.asarray(decode_gray_image(image_to_bytes(rgb, fmt="PNG", transparency=(0, 0, 0)))).mean()) >= 250.0

    lum = Image.new("L", (48, 48), 0)
    lum.putpixel((24, 24), 40)
    assert float(np.asarray(decode_gray_image(image_to_bytes(lum, fmt="PNG", transparency=0))).mean()) >= 250.0

    pal = Image.new("P", (48, 48), 0)
    pal.putpalette([0, 0, 0, 20, 20, 20] + [0] * (768 - 6))
    pal.putpixel((24, 24), 1)
    assert float(np.asarray(decode_gray_image(image_to_bytes(pal, fmt="PNG", transparency=0))).mean()) >= 250.0

    rgba = Image.new("RGBA", (48, 48), (0, 0, 0, 0))
    rgba.putpixel((24, 24), (0, 0, 0, 255))
    d_rgba = np.asarray(decode_gray_image(image_to_bytes(rgba, fmt="PNG")))
    assert d_rgba[0, 0] == 255 and d_rgba[24, 24] == 0

    bw = Image.new("1", (32, 32), 0)
    bw.putpixel((10, 10), 1)
    d_bw = np.asarray(decode_gray_image(image_to_bytes(bw, fmt="PNG")))
    assert d_bw[0, 0] == 0 and d_bw[10, 10] == 255

    i_im = Image.fromarray(np.full((32, 32), 32768, dtype=np.int32), mode="I")
    assert 126 <= int(np.asarray(decode_gray_image(image_to_bytes(i_im, fmt="TIFF")))[0, 0]) <= 129

    f_im = Image.fromarray(np.full((32, 32), 0.5, dtype=np.float32), mode="F")
    assert 126 <= int(np.asarray(decode_gray_image(image_to_bytes(f_im, fmt="TIFF")))[0, 0]) <= 129

    cmyk = Image.new("CMYK", (48, 48), (0, 0, 0, 255))
    assert np.asarray(decode_gray_image(image_to_bytes(cmyk, fmt="JPEG"))).mean() < 20.0

    f0 = Image.new("RGB", (48, 48), (20, 20, 20))
    f1 = Image.new("RGB", (48, 48), (240, 240, 240))
    gbuf = io.BytesIO()
    f0.save(gbuf, format="GIF", save_all=True, append_images=[f1], duration=100, loop=0)
    assert np.asarray(decode_gray_image(gbuf.getvalue())).mean() < 40.0

    wbuf = io.BytesIO()
    f0.save(wbuf, format="WEBP", save_all=True, append_images=[f1], duration=100)
    assert np.asarray(decode_gray_image(wbuf.getvalue())).mean() < 40.0

    jbytes = image_to_bytes(Image.new("L", (200, 300), 180), fmt="JPEG", quality=90)
    assert decode_gray_image(jbytes[: int(len(jbytes) * 0.75)]).size == (200, 300)

    # EXIF orientation 6 (Rotate 90 CW -> upright 200x300)
    im = Image.new("L", (300, 200), 220)
    exif = im.getexif()
    exif[0x0112] = 6
    ebuf = io.BytesIO()
    im.save(ebuf, format="JPEG", exif=exif)
    assert decode_gray_image(ebuf.getvalue()).size == (200, 300)


def test_cmyk_jpeg_archive_hygiene_and_corrupt_cbz_resilience(tmp_path: Path) -> None:
    """CMYK JPEG decodes cleanly, archive filter rejects junk, and corrupt CBZ pages are skipped."""
    assert is_valid_archive_image("ch01/001.jpg")
    assert not is_valid_archive_image("__MACOSX/._001.jpg")
    assert not is_valid_archive_image(".DS_Store")
    assert not is_valid_archive_image("Thumbs.db")
    assert sorted(["10.png", "2.png", "1.png"], key=natural_sort_key) == ["1.png", "2.png", "10.png"]

    cmyk = Image.new("CMYK", (320, 480), (0, 0, 0, 0))
    drc = ImageDraw.Draw(cmyk)
    drc.rectangle([30, 30, 290, 450], fill=(0, 0, 0, 60), outline=(0, 0, 0, 240), width=6)
    buf = io.BytesIO()
    cmyk.save(buf, format="JPEG", quality=92)
    gray = decode_gray_image(buf.getvalue())
    arr = np.asarray(gray, dtype=np.uint8)
    assert gray.mode == "L" and gray.size == (320, 480)
    assert float(arr[:20, :].mean()) > 235.0
    assert float(arr[30:36, 40:280].mean()) < 60.0

    good_buf = io.BytesIO()
    gray.save(good_buf, format="PNG")
    good_png = good_buf.getvalue()
    cbz = tmp_path / "mixed_corrupt.cbz"
    with zipfile.ZipFile(cbz, "w") as zf:
        zf.writestr("001.png", good_png)
        zf.writestr("002.jpg", b"\xff\xd8NOT_A_VALID_JPEG_STREAM")
        zf.writestr("003.png", b"")
        zf.writestr("004.png", good_png)

    cfg = EncoderConfig(width=200, height=300, layout_mode="whole", skip_blank_pages=False)
    pages = encode_chapter_source(cbz, cfg)
    assert len(pages) == 2
