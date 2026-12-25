"""Tests for multi-format exporters: CBZ (+ComicInfo.xml) and Fixed-Layout Pre-Paginated EPUB 3.0."""

from __future__ import annotations

import io
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Literal

import pytest
from PIL import Image

from komapress.exporters import build_cbz_volume, build_epub_volume
from komapress.metadata import extract_comic_metadata
from komapress.sources import iter_source_images


@pytest.mark.parametrize("rtl", [True, False])
@pytest.mark.parametrize("img_fmt", ["png", "webp", "jpeg"])
def test_cbz_exporter_roundtrip_metadata_and_images(tmp_path: Path, rtl: bool, img_fmt: Literal["png", "webp", "jpeg"]):
    c1 = Image.new("L", (400, 600), 200)
    c2 = Image.new("L", (400, 600), 100)
    out = tmp_path / f"vol_{img_fmt}_{int(rtl)}.cbz"
    n_pages, n_chaps = build_cbz_volume(
        out,
        title='Demo & "Quotes" <Vol 1>',
        author="A. Creator",
        chapters=[("Chapter 1", [c1]), ("Chapter 2", [c2])],
        publisher="Indie Press",
        language="ja",
        rtl=rtl,
        image_format=img_fmt,
    )
    assert (n_pages, n_chaps) == (2, 2)

    meta = extract_comic_metadata(out)
    assert meta.title == 'Demo & "Quotes" <Vol 1>'
    assert meta.author == "A. Creator"
    assert meta.publisher == "Indie Press"
    assert meta.language == "ja"
    assert meta.rtl_hint is rtl

    imgs = list(iter_source_images(out))
    assert len(imgs) == 2
    assert Image.open(io.BytesIO(imgs[0][1])).size == (400, 600)


@pytest.mark.parametrize("rtl", [True, False])
def test_epub3_fixed_layout_exporter_spec_and_roundtrip(tmp_path: Path, rtl: bool):
    c1 = Image.new("L", (552, 768), 220)
    c2 = Image.new("L", (552, 768), 90)
    out = tmp_path / f"vol_{int(rtl)}.epub"
    n_pages, n_chaps = build_epub_volume(
        out,
        title='Manga & "Test" <1>',
        author="Author Name",
        chapters=[("Ch 1 — Start", [c1]), ("Ch 2 — End", [c2])],
        publisher="Test Pub",
        language="en",
        rtl=rtl,
    )
    assert (n_pages, n_chaps) == (2, 2)

    with zipfile.ZipFile(out, "r") as zf:
        infos = zf.infolist()
        assert infos[0].filename == "mimetype"
        assert infos[0].compress_type == zipfile.ZIP_STORED
        assert zf.read("mimetype") == b"application/epub+zip"
        opf = zf.read("OEBPS/content.opf").decode("utf-8")
        assert 'rendition:layout">pre-paginated<' in opf
        assert f'page-progression-direction="{"rtl" if rtl else "ltr"}"' in opf
        assert 'properties="cover-image"' in opf
        assert "Ch 1 — Start" in zf.read("OEBPS/nav.xhtml").decode("utf-8")
        assert "Ch 2 — End" in zf.read("OEBPS/toc.ncx").decode("utf-8")
        p1_xhtml = zf.read("OEBPS/text/page_0001.xhtml").decode("utf-8")
        assert 'content="width=552, height=768"' in p1_xhtml

    meta = extract_comic_metadata(out)
    assert meta.title == 'Manga & "Test" <1>'
    assert meta.author == "Author Name"
    assert meta.publisher == "Test Pub"
    assert meta.language == "en"
    assert meta.rtl_hint is rtl
    imgs = list(iter_source_images(out))
    assert len(imgs) == 2
    assert Image.open(io.BytesIO(imgs[0][1])).size == (552, 768)


def test_exporters_sanitize_xml_control_chars_and_blank_fields(tmp_path: Path):
    """Exporters strip XML 1.0 illegal control chars, fall back on blank metadata, and emit valid EPUB 3 OPF."""
    c = Image.new("L", (240, 360), 200)
    epub_p = tmp_path / "dirty.epub"
    build_epub_volume(
        epub_p,
        title="Bad\x0bTitle\x00",
        author="   ",
        chapters=[("Ch\x001\x0c", [c])],
        language="   ",
    )
    with zipfile.ZipFile(epub_p) as zf:
        opf_txt = zf.read("OEBPS/content.opf").decode("utf-8")
        assert 'prefix="rendition: http://www.idpf.org/vocab/rendition/#"' in opf_txt
        assert ET.fromstring(opf_txt) is not None
        ET.fromstring(zf.read("OEBPS/nav.xhtml"))
        ET.fromstring(zf.read("OEBPS/toc.ncx"))
    meta_ep = extract_comic_metadata(epub_p)
    assert meta_ep.title == "BadTitle"
    assert meta_ep.language == "en"

    cbz_p = tmp_path / "dirty.cbz"
    build_cbz_volume(cbz_p, title="Bad\x0bCbz", author="Auth\x00", chapters=[("Ch\x001", [c])])
    with zipfile.ZipFile(cbz_p) as zf:
        ET.fromstring(zf.read("ComicInfo.xml"))
