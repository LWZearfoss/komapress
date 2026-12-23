"""Tests for v1.2.0 QoL features: ComicInfo.xml, EPUB/PDF/CBR sources, and XTG/XTH progress bar."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from komapress.cli import main as cli_main
from komapress.config import EncoderConfig
from komapress.dither import render_canvas_to_page
from komapress.metadata import (
    extract_comic_metadata,
    merge_comic_metadata,
    parse_comic_info_xml,
    parse_epub_opf_metadata,
)
from komapress.overlay import _build_visual_bar_strip, stamp_progress_bar_on_page
from komapress.sources import is_supported_source, iter_source_images
from komapress.xtc import (
    build_xtc_volume,
    decode_page_blob,
    encode_chapter_source,
    inspect_xtc,
    read_xtc_page,
)
from tests.conftest import image_to_bytes, make_grid_page, write_synthetic_cbz


def _write_synthetic_epub(
    path: Path,
    pages: list[tuple[str, bytes]],
    *,
    title: str = "Synthetic EPUB Comic",
    author: str = "Studio Example",
    publisher: str = "Press Co",
    language: str = "en",
    progression: str = "rtl",
    use_svg_image: bool = False,
) -> Path:
    """Create a valid fixed-layout image EPUB with deliberate non-alphabetical spine order."""
    manifest_items = []
    spine_items = []
    xhtml_files: list[tuple[str, bytes]] = []

    for idx, (img_name, _raw) in enumerate(pages):
        pid = f"p{idx}"
        iid = f"img{idx}"
        manifest_items.append(f'<item id="{iid}" href="Images/{img_name}" media-type="image/png"/>')
        manifest_items.append(f'<item id="{pid}" href="Text/page_{idx}.xhtml" media-type="application/xhtml+xml"/>')
        spine_items.append(f'<itemref idref="{pid}"/>')
        if use_svg_image:
            body = (
                f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">'
                f'<image xlink:href="../Images/{img_name}" width="1000" height="1450"/></svg>'
            )
        else:
            body = f'<img src="../Images/{img_name}" alt="page"/>'
        xhtml = (
            f'<?xml version="1.0" encoding="utf-8"?>'
            f'<html xmlns="http://www.w3.org/1999/xhtml"><body>{body}</body></html>'
        ).encode()
        xhtml_files.append((f"OEBPS/Text/page_{idx}.xhtml", xhtml))

    opf = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        f"<dc:title>{title}</dc:title>"
        f"<dc:creator>{author}</dc:creator>"
        f"<dc:publisher>{publisher}</dc:publisher>"
        f"<dc:language>{language}</dc:language>"
        "</metadata>"
        f"<manifest>{''.join(manifest_items)}</manifest>"
        f'<spine page-progression-direction="{progression}">{"".join(spine_items)}</spine>'
        "</package>"
    ).encode()

    container = (
        b'<?xml version="1.0"?>'
        b'<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        b'<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>'
        b"</rootfiles></container>"
    )

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("mimetype", b"application/epub+zip")
        zf.writestr("META-INF/container.xml", container)
        zf.writestr("OEBPS/content.opf", opf)
        for name, data in xhtml_files:
            zf.writestr(name, data)
        for img_name, raw in pages:
            zf.writestr(f"OEBPS/Images/{img_name}", raw)
    return path


def test_comic_info_xml_parsing_edge_cases_and_merge():
    xml = (
        b"\xef\xbb\xbf<?xml version='1.0' encoding='utf-8'?>"
        b"<ComicInfo>"
        b"<Series>Starlight Chronicles</Series>"
        b"<Title>Departure</Title>"
        b"<Number>1</Number>"
        b"<Volume>1</Volume>"
        b"<Writer>A. Sato, B. Tanaka</Writer>"
        b"<Penciller>a. sato, C. Mori</Penciller>"
        b"<Publisher>Ink House</Publisher>"
        b"<LanguageISO>en</LanguageISO>"
        b"<Manga>YesAndRightToLeft</Manga>"
        b"</ComicInfo>"
    )
    meta = parse_comic_info_xml(xml)
    assert meta.series == "Starlight Chronicles"
    assert meta.title == "Departure"
    assert meta.author == "A. Sato, B. Tanaka, C. Mori"  # case-insensitive dedup!
    assert meta.publisher == "Ink House"
    assert meta.language == "en"
    assert meta.rtl_hint is True
    assert meta.display_title() == "Starlight Chronicles #1 - Departure"

    # Western LTR comic
    ltr_meta = parse_comic_info_xml(b"<ComicInfo><Series>Cape Quest</Series><Manga>No</Manga></ComicInfo>")
    assert ltr_meta.rtl_hint is False
    assert ltr_meta.display_title() == "Cape Quest"

    # Malformed & oversized XML fail softly
    assert parse_comic_info_xml(b"<ComicInfo><Broken>").is_empty()
    assert parse_comic_info_xml(b"x" * (2 * 1024 * 1024 + 10)).is_empty()

    # Multi-chapter merge prefers Series + Volume over Chapter 1's individual title
    ch2 = parse_comic_info_xml(b"<ComicInfo><Series>Starlight Chronicles</Series><Title>Arrival</Title><Volume>1</Volume></ComicInfo>")
    merged = merge_comic_metadata([meta, ch2])
    assert merged.display_title() == "Starlight Chronicles Vol. 1"
    assert merged.author == "A. Sato, B. Tanaka, C. Mori"
    assert merged.rtl_hint is True


def test_comic_info_extraction_cbz_dir_and_cli_auto_metadata(tmp_path: Path, capsys):
    p1, _ = make_grid_page(rows=2, cols=2)
    xml = (
        b"<ComicInfo><Series>Alpine Tales</Series><Volume>2</Volume>"
        b"<Writer>K. Yamada</Writer><Publisher>Peak Press</Publisher>"
        b"<LanguageISO>ja</LanguageISO><Manga>No</Manga></ComicInfo>"
    )
    cbz = write_synthetic_cbz(
        tmp_path / "ch01.cbz",
        [
            ("__MACOSX/._ComicInfo.xml", b"<ComicInfo><Title>Bogus</Title></ComicInfo>"),
            ("ComicInfo.xml", xml),
            ("001.png", image_to_bytes(p1)),
        ],
    )
    meta = extract_comic_metadata(cbz)
    assert meta.series == "Alpine Tales" and meta.author == "K. Yamada" and meta.rtl_hint is False

    # Directory extraction
    d = tmp_path / "folder_chap"
    d.mkdir()
    (d / "comicinfo.xml").write_bytes(xml)
    p1.save(d / "001.png")
    assert extract_comic_metadata(d).publisher == "Peak Press"

    # CLI auto-populates title, author, publisher, language AND --auto-direction sets LTR!
    out_xtc = tmp_path / "auto_meta.xtc"
    rc = cli_main(["convert", str(cbz), "-o", str(out_xtc), "--auto-direction"])
    assert rc == 0
    ins = inspect_xtc(out_xtc)
    assert ins.title == "Alpine Tales Vol. 2"
    assert ins.author == "K. Yamada"
    assert ins.publisher == "Peak Press"
    assert ins.language == "ja"
    assert ins.read_direction == 0  # LTR from Manga="No"!

    assert cli_main(["inspect", str(out_xtc)]) == 0
    txt = capsys.readouterr().out
    assert "Peak Press" in txt and "ja" in txt and "LTR" in txt


def test_epub_comic_spine_order_svg_and_metadata(tmp_path: Path):
    # Deliberately name images z_first.png and a_second.png to verify OPF spine order beats filename sort!
    im_dark = Image.new("L", (400, 600), 40)
    im_bright = Image.new("L", (400, 600), 230)
    epub_path = _write_synthetic_epub(
        tmp_path / "comic.epub",
        [("z_first.png", image_to_bytes(im_dark)), ("a_second.png", image_to_bytes(im_bright))],
        title="Spine Order Test",
        author="H. Author",
        publisher="EPUB Pub",
        language="en-US",
        progression="ltr",
        use_svg_image=True,
    )
    assert is_supported_source(epub_path)

    meta = extract_comic_metadata(epub_path)
    assert meta.title == "Spine Order Test"
    assert meta.author == "H. Author"
    assert meta.publisher == "EPUB Pub"
    assert meta.rtl_hint is False

    items = list(iter_source_images(epub_path))
    assert [Path(n).name for n, _ in items] == ["z_first.png", "a_second.png"]

    cfg = EncoderConfig(width=200, height=300, layout_mode="whole")
    pages = encode_chapter_source(epub_path, cfg)
    assert len(pages) == 2
    # Page 0 came from z_first.png (dark) and page 1 from a_second.png (bright)
    assert float(decode_page_blob(pages[0]).mean()) < 100.0
    assert float(decode_page_blob(pages[1]).mean()) > 200.0

    # OPF parser handles malformed XML safely
    assert parse_epub_opf_metadata(b"<package><broken>").is_empty()


def test_misnamed_zip_cbr_auto_rescue_and_missing_rar_pdf_clean_errors(tmp_path: Path, monkeypatch):
    # Misnamed .cbr that is actually a ZIP archive MUST work with zero external tools!
    p1, _ = make_grid_page(rows=2, cols=2)
    fake_cbr = write_synthetic_cbz(
        tmp_path / "issue01.cbr",
        [
            ("ComicInfo.xml", b"<ComicInfo><Title>Zip In CBR</Title><Writer>M. Writer</Writer></ComicInfo>"),
            ("001.png", image_to_bytes(p1)),
        ],
    )
    assert is_supported_source(fake_cbr)
    assert extract_comic_metadata(fake_cbr).title == "Zip In CBR"
    pages = encode_chapter_source(fake_cbr, EncoderConfig(width=200, height=300, layout_mode="whole"))
    assert len(pages) == 1

    # True non-ZIP .cbr and .pdf without optional deps produce clean CLI exit code 2 (no traceback!)
    real_rar = tmp_path / "real.cbr"
    real_rar.write_bytes(b"Rar!\x1a\x07\x01\x00not-a-real-archive")
    fake_pdf = tmp_path / "book.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")

    import builtins
    import shutil

    orig_import = builtins.__import__

    def _block_optional(name, *args, **kwargs):
        if name in ("pypdfium2", "rarfile"):
            raise ImportError(f"blocked {name}")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_optional)
    monkeypatch.setattr(shutil, "which", lambda _cmd: None)

    assert cli_main(["convert", str(fake_pdf), "-o", str(tmp_path / "pdf.xtc")]) == 2
    assert cli_main(["convert", str(real_rar), "-o", str(tmp_path / "rar.xtc")]) == 2


@pytest.mark.parametrize("bit_depth", [1, 2])
@pytest.mark.parametrize("dims", [(552, 768), (483, 799)])
@pytest.mark.parametrize("rot", [None, "cw", "ccw"])
def test_progress_bar_overlay_bit_exact_xtg_xth_rotations_and_non_div8(
    bit_depth: int, dims: tuple[int, int], rot: str | None
):
    """Progress bar stamped directly on XTG/XTH blobs MUST match the exact visual bottom strip
    across 1-bit & 2-bit, portrait & cw/ccw landscape rotations, and non-div-8 screen dimensions."""
    w, h = dims
    cfg = EncoderConfig(
        width=w,
        height=h,
        bit_depth=bit_depth,
        layout_mode="whole" if rot is None else "landscape_halves",
        landscape_rotation="cw" if rot is None else rot,
    )
    # Create a pure mid-gray/dark canvas so white halo + black bar + ticks are unmistakably tested
    base_size = (w, h) if rot is None else (h, w)
    canvas = Image.new("L", base_size, 0)
    raw_blob = render_canvas_to_page(canvas, cfg)

    # Cover skip leaves page 0 untouched
    assert stamp_progress_bar_on_page(
        raw_blob, 0, 10, chapter_starts=[0, 5], bar_height=4, skip_cover=True, landscape_rotation=rot
    ) == raw_blob

    # Stamp page 4 of 10 with chapter ticks at pages 2 and 7
    stamped = stamp_progress_bar_on_page(
        raw_blob, 4, 10, chapter_starts=[0, 2, 7], bar_height=4, skip_cover=True, landscape_rotation=rot
    )
    assert len(stamped) == len(raw_blob)

    dec = decode_page_blob(stamped)
    # Undo physical rotation back to viewer's visual orientation
    if rot == "cw":
        visual = np.rot90(dec, k=1)
    elif rot == "ccw":
        visual = np.rot90(dec, k=3)
    else:
        visual = dec

    lw = visual.shape[1]
    expected_strip = _build_visual_bar_strip(lw, 4, 10, [0, 2, 7], 4, bit_depth)
    actual_strip = visual[-5:, :]
    assert np.array_equal(actual_strip, expected_strip), (
        f"Mismatch for bit_depth={bit_depth}, dims={dims}, rot={rot}"
    )


def test_build_volume_and_cli_progress_bar_end_to_end(tmp_path: Path):
    cfg = EncoderConfig(width=200, height=300, bit_depth=1, layout_mode="whole", progress_bar=True, progress_bar_height=4)
    p1 = render_canvas_to_page(Image.new("L", (200, 300), 255), cfg)
    p2 = render_canvas_to_page(Image.new("L", (200, 300), 255), cfg)
    p3 = render_canvas_to_page(Image.new("L", (200, 300), 255), cfg)
    p4 = render_canvas_to_page(Image.new("L", (200, 300), 255), cfg)

    out = tmp_path / "prog.xtc"
    build_xtc_volume(
        out,
        title="Progress Test",
        author="Tester",
        chapters=[("Ch 1", [p1, p2]), ("Ch 2", [p3, p4])],
        config=cfg,
        publisher="Demo",
        language="en",
    )
    meta = inspect_xtc(out)
    assert meta.page_count == 4 and meta.publisher == "Demo" and meta.language == "en"
    # Page 0 skipped (all white); page 1 is 50% filled; page 3 is 100% filled!
    assert (read_xtc_page(out, 0)[-4:, :] == 255).all()
    row_p1 = read_xtc_page(out, 1)[-2, :]
    assert (row_p1[:98] == 0).all()
    assert (row_p1[102:198] == 255).all()
    row_p3 = read_xtc_page(out, 3)[-2, :]
    # Page 3 is 100% filled except chapter-2 white tick at x=100!
    assert row_p3[100] == 255 and (row_p3[:99] == 0).all() and (row_p3[101:] == 0).all()

    # CLI --progress-bar + --preview-dir exports the actual stamped bar in preview PNGs!
    cbz = write_synthetic_cbz(
        tmp_path / "bars.cbz",
        [("001.png", image_to_bytes(Image.new("L", (400, 600), 255))), ("002.png", image_to_bytes(Image.new("L", (400, 600), 255)))],
    )
    prev = tmp_path / "prev"
    out_cli = tmp_path / "cli_prog.xtc"
    rc = cli_main([
        "convert", str(cbz), "-o", str(out_cli),
        "--width", "200", "--height", "300", "--layout", "whole",
        "--progress-bar", "--progress-bar-height", "5",
        "--preview-dir", str(prev),
    ])
    assert rc == 0
    # Preview page 2 MUST contain the stamped black bottom bar!
    p2_png = np.asarray(Image.open(prev / "page_0002.png"))
    assert float((p2_png[-5:, :] == 0).mean()) > 0.90


def test_v12_security_xml_bombs_encodings_svg_epub_utf16_and_macos_dotfiles(tmp_path: Path):
    """Adversarial regression suite covering:
    - Shift_JIS & unknown XML encodings (no crash; Japanese Shift_JIS parses cleanly!)
    - Billion Laughs & quadratic XML entity expansion rejection (zero expansion!)
    - Spoofed ZIP uncompressed-size header zip-bomb bounded read
    - Fixed-layout EPUB with `image/svg+xml` spine items, `<svg:image>` prefixed tags, UTF-16 XHTML,
      and `./` / backslash member paths
    - macOS AppleDouble `._01.cbz` dotfiles skipped by directory discovery
    - Multi-chapter metadata merge (1-of-N chapters & mixed volumes)."""
    import struct
    import tracemalloc

    # 1. Shift_JIS Japanese ComicInfo.xml parses cleanly AND unknown encoding fails softly (no LookupError!)
    sjis_xml = '<?xml version="1.0" encoding="shift_jis"?><ComicInfo><Title>テスト漫画</Title><Manga>Yes</Manga></ComicInfo>'.encode(
        "shift_jis"
    )
    m_sjis = parse_comic_info_xml(sjis_xml)
    assert m_sjis.title == "テスト漫画" and m_sjis.rtl_hint is True
    assert parse_comic_info_xml(b'<?xml version="1.0" encoding="bogus-999"?><ComicInfo><Title>X</Title></ComicInfo>').title == "X"

    # 2. Billion Laughs & 1.5MB quadratic entity blowup MUST be rejected with tiny peak memory!
    billion = (
        b'<?xml version="1.0"?><!DOCTYPE lolz ['
        b'<!ENTITY lol "lol">'
        b'<!ENTITY lol2 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">'
        b'<!ENTITY lol3 "&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;">'
        b"]><ComicInfo><Title>&lol3;</Title></ComicInfo>"
    )
    quad = (
        b'<?xml version="1.0"?><!DOCTYPE x [<!ENTITY big "'
        + (b"A" * 500_000)
        + b'">]><ComicInfo><Title>'
        + (b"&big;" * 40)
        + b"</Title></ComicInfo>"
    )
    tracemalloc.start()
    try:
        assert parse_comic_info_xml(billion).is_empty()
        assert parse_comic_info_xml(quad).is_empty()
        _cur, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 15 * 1024 * 1024, f"XML entity blowup leaked memory: {peak / (1024 * 1024):.1f} MB"

    # 3. Spoofed-header 20 MiB zip-bomb ComicInfo.xml MUST stay bounded (< 10 MiB peak) and return empty!
    bomb_cbz = tmp_path / "bomb.cbz"
    with zipfile.ZipFile(bomb_cbz, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("ComicInfo.xml", b" " * (20 * 1024 * 1024))
    raw_zip = bytearray(bomb_cbz.read_bytes())
    # Patch all occurrences of 20 MiB little-endian uint32 to spoofed 10 bytes
    pat = struct.pack("<I", 20 * 1024 * 1024)
    rep = struct.pack("<I", 10)
    assert raw_zip.count(pat) >= 2
    bomb_cbz.write_bytes(bytes(raw_zip).replace(pat, rep))
    tracemalloc.start()
    try:
        assert extract_comic_metadata(bomb_cbz).is_empty()
        _cur, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 12 * 1024 * 1024, f"Spoofed ZIP bomb decompressed unbounded: {peak / (1024 * 1024):.1f} MB"

    # 4. Fixed-layout EPUB with `image/svg+xml` spine item, `<svg:image>` prefix, UTF-16 XHTML, and `./` paths
    im1 = Image.new("L", (300, 450), 30)
    im2 = Image.new("L", (300, 450), 230)
    svg_epub = tmp_path / "svg_utf16.epub"
    with zipfile.ZipFile(svg_epub, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr(
            "./META-INF/container.xml",
            b'<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            b'<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>',
        )
        zf.writestr(
            "./OEBPS/content.opf",
            b'<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
            b'<manifest>'
            b'<item id="s1" href="Pages/p1.svg" media-type="image/svg+xml"/>'
            b'<item id="s2" href="Pages/p2.xhtml" media-type="application/xhtml+xml"/>'
            b'<item id="i1" href="Images/z_one.png" media-type="image/png"/>'
            b'<item id="i2" href="Images/a_two.png" media-type="image/png"/>'
            b'</manifest><spine><itemref idref="s1"/><itemref idref="s2"/></spine></package>',
        )
        zf.writestr(
            "./OEBPS/Pages/p1.svg",
            b'<svg:svg xmlns:svg="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">'
            b'<svg:image xlink:href="../Images/z_one.png"/></svg:svg>',
        )
        zf.writestr(
            "./OEBPS/Pages/p2.xhtml",
            '<html xmlns:xhtml="http://www.w3.org/1999/xhtml"><body><xhtml:img src="../Images/a_two.png"/></body></html>'.encode(
                "utf-16"
            ),
        )
        zf.writestr("./OEBPS/Images/z_one.png", image_to_bytes(im1))
        zf.writestr("./OEBPS/Images/a_two.png", image_to_bytes(im2))

    items = list(iter_source_images(svg_epub))
    assert [Path(n).name for n, _ in items] == ["z_one.png", "a_two.png"]
    pages = encode_chapter_source(svg_epub, EncoderConfig(width=200, height=300, layout_mode="whole"))
    assert len(pages) == 2

    # 5. macOS AppleDouble `._01.cbz` ignored in directory conversion
    mac_dir = tmp_path / "mac_vol"
    mac_dir.mkdir()
    (mac_dir / "._01.cbz").write_bytes(b"not-a-zip-appledouble")
    write_synthetic_cbz(mac_dir / "01.cbz", [("001.png", image_to_bytes(im1))])
    out_mac = tmp_path / "mac_out.xtc"
    assert cli_main(["convert", str(mac_dir), "-o", str(out_mac), "--width", "200", "--height", "300", "--layout", "whole"]) == 0
    assert inspect_xtc(out_mac).page_count == 1

    # 6. Multi-chapter merge: 1-of-N chapters drops Chapter 1 title in favor of Series; mixed volumes clear volume
    m1 = parse_comic_info_xml(b"<ComicInfo><Series>Saga</Series><Title>Ep 1</Title><Volume>1</Volume></ComicInfo>")
    m2 = parse_comic_info_xml(b"<ComicInfo><Series>Saga</Series><Title>Ep 2</Title><Volume>2</Volume></ComicInfo>")
    assert merge_comic_metadata([m1, parse_comic_info_xml(b"")]).display_title() == "Saga Vol. 1"
    assert merge_comic_metadata([m1, m2]).display_title() == "Saga"

