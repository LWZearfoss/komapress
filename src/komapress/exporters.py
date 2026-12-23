"""Multi-format e-reader exporters: CBZ (with ComicInfo.xml) and Fixed-Layout Pre-Paginated EPUB 3.0."""

from __future__ import annotations

import datetime
import io
import os
import re
import threading
import uuid
import zipfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Literal
from xml.sax.saxutils import escape

from PIL import Image

ExportImageFormat = Literal["png", "webp", "jpeg"]

# XML 1.0 forbids NUL and ASCII C0 control characters other than TAB (\x09), LF (\x0a), CR (\x0d)
_XML10_ILLEGAL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")


def _clean_xml(text: str) -> str:
    return _XML10_ILLEGAL_RE.sub("", text)


def _esc_text(text: str) -> str:
    return escape(_clean_xml(text))


def _esc_attr(text: str) -> str:
    return escape(_clean_xml(text), {'"': "&quot;", "'": "&apos;"})

_IMAGE_EXT_AND_MIME: dict[str, tuple[str, str]] = {
    "png": (".png", "image/png"),
    "webp": (".webp", "image/webp"),
    "jpeg": (".jpg", "image/jpeg"),
}


def _encode_canvas_image(canvas: Image.Image, image_format: ExportImageFormat, jpeg_quality: int = 88) -> bytes:
    """Encode a grayscale PIL canvas into PNG, WebP, or JPEG bytes."""
    buf = io.BytesIO()
    if image_format == "png":
        canvas.save(buf, format="PNG", optimize=True)
    elif image_format == "webp":
        canvas.save(buf, format="WEBP", quality=jpeg_quality, method=4)
    elif image_format == "jpeg":
        img = canvas if canvas.mode in ("L", "RGB") else canvas.convert("L")
        img.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
    else:
        raise ValueError(f"Unsupported image_format: {image_format!r} (expected 'png', 'webp', or 'jpeg')")
    return buf.getvalue()


def _build_comic_info_xml(
    *,
    title: str,
    author: str,
    publisher: str,
    language: str,
    rtl: bool,
    page_count: int,
    chapter_starts: list[tuple[str, int]],
) -> bytes:
    """Generate a ComicRack / Komga / Kavita / KOReader compatible ComicInfo.xml document."""
    lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        '<ComicInfo xmlns:xsd="http://www.w3.org/2001/XMLSchema" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">',
    ]
    title_c = _clean_xml(title).strip()
    author_c = _clean_xml(author).strip()
    pub_c = _clean_xml(publisher).strip()
    lang_c = _clean_xml(language).strip()
    if title_c:
        lines.append(f"  <Title>{_esc_text(title_c)}</Title>")
        lines.append(f"  <Series>{_esc_text(title_c)}</Series>")
    if author_c:
        lines.append(f"  <Writer>{_esc_text(author_c)}</Writer>")
    if pub_c:
        lines.append(f"  <Publisher>{_esc_text(pub_c)}</Publisher>")
    if lang_c:
        lines.append(f"  <LanguageISO>{_esc_text(lang_c)}</LanguageISO>")
    lines.append(f"  <PageCount>{page_count}</PageCount>")
    lines.append(f"  <Manga>{'YesAndRightToLeft' if rtl else 'No'}</Manga>")
    lines.append("  <BlackAndWhite>Yes</BlackAndWhite>")
    if page_count > 0:
        chap_by_page = {idx: name for name, idx in chapter_starts}
        lines.append("  <Pages>")
        for idx in range(page_count):
            attrs = [f'Image="{idx}"']
            if idx == 0:
                attrs.append('Type="FrontCover"')
            if idx in chap_by_page:
                bm = _esc_attr(chap_by_page[idx])
                attrs.append(f'Bookmark="{bm}"')
            if len(attrs) > 1 or idx == 0:
                lines.append(f"    <Page {' '.join(attrs)} />")
        lines.append("  </Pages>")
    lines.append("</ComicInfo>")
    return ("\n".join(lines) + "\n").encode("utf-8")


def build_cbz_volume(
    output_path: Path,
    title: str,
    author: str,
    chapters: Iterable[tuple[str, Sequence[Image.Image]]],
    *,
    publisher: str = "",
    language: str = "",
    rtl: bool = True,
    image_format: ExportImageFormat = "png",
    jpeg_quality: int = 88,
) -> tuple[int, int]:
    """Assemble rendered grayscale canvases into a CBZ archive with embedded ComicInfo.xml."""
    if image_format not in _IMAGE_EXT_AND_MIME:
        raise ValueError(f"Unsupported image_format: {image_format!r}")
    ext, _mime = _IMAGE_EXT_AND_MIME[image_format]

    all_canvases: list[Image.Image] = []
    chap_starts: list[tuple[str, int]] = []
    for chap_name, chap_canvases in chapters:
        if not chap_canvases:
            continue
        chap_starts.append((chap_name, len(all_canvases)))
        all_canvases.extend(chap_canvases)

    if not all_canvases:
        raise ValueError("Cannot build empty CBZ volume")

    comic_info = _build_comic_info_xml(
        title=title,
        author=author,
        publisher=publisher,
        language=language,
        rtl=rtl,
        page_count=len(all_canvases),
        chapter_starts=chap_starts,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_name(f"{output_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    digits = max(4, len(str(len(all_canvases))))
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr("ComicInfo.xml", comic_info, compress_type=zipfile.ZIP_DEFLATED)
            for idx, canv in enumerate(all_canvases, start=1):
                img_bytes = _encode_canvas_image(canv, image_format, jpeg_quality=jpeg_quality)
                zf.writestr(f"{idx:0{digits}d}{ext}", img_bytes, compress_type=zipfile.ZIP_STORED)
        os.replace(tmp, output_path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise

    return len(all_canvases), len(chap_starts)


def build_epub_volume(
    output_path: Path,
    title: str,
    author: str,
    chapters: Iterable[tuple[str, Sequence[Image.Image]]],
    *,
    publisher: str = "",
    language: str = "en",
    rtl: bool = True,
    image_format: ExportImageFormat = "png",
    jpeg_quality: int = 88,
) -> tuple[int, int]:
    """Assemble rendered canvases into a Fixed-Layout Pre-Paginated EPUB 3.0 volume.

    Compatible with Kindle (Send-to-Kindle), Kobo, Boox, KOReader, Apple Books, and Thorium:
    - Uncompressed `mimetype` first entry per OCF specification
    - `rendition:layout=pre-paginated` + exact viewport `<meta>` matching canvas pixel dimensions
    - `page-progression-direction="rtl"` (manga) or `"ltr"` (Western comics)
    - Both EPUB 3 `nav.xhtml` and EPUB 2 `toc.ncx` chapter tables of contents
    """
    if image_format not in _IMAGE_EXT_AND_MIME:
        raise ValueError(f"Unsupported image_format: {image_format!r}")
    ext, img_mime = _IMAGE_EXT_AND_MIME[image_format]

    all_canvases: list[Image.Image] = []
    chap_starts: list[tuple[str, int]] = []
    for chap_name, chap_canvases in chapters:
        if not chap_canvases:
            continue
        chap_starts.append((chap_name, len(all_canvases)))
        all_canvases.extend(chap_canvases)

    if not all_canvases:
        raise ValueError("Cannot build empty EPUB volume")

    eff_title = _clean_xml(title).strip() or _clean_xml(output_path.stem).strip() or "Untitled"
    eff_author = _clean_xml(author).strip()
    eff_publisher = _clean_xml(publisher).strip()
    eff_lang = _clean_xml(language).strip() or "en"
    book_uuid = f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_URL, f'komapress:{eff_title}:{eff_author}:{len(all_canvases)}')}"
    ppd = "rtl" if rtl else "ltr"
    modified = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    digits = max(4, len(str(len(all_canvases))))

    container_xml = (
        b'<?xml version="1.0" encoding="UTF-8"?>\n'
        b'<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n'
        b"  <rootfiles>\n"
        b'    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>\n'
        b"  </rootfiles>\n"
        b"</container>\n"
    )

    page_css = (
        b"@page { margin: 0; padding: 0; }\n"
        b"html, body { margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden; background: #ffffff; }\n"
        b"img { display: block; width: 100%; height: 100%; object-fit: contain; }\n"
    )

    manifest_items = [
        '    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>',
        '    <item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>',
        '    <item id="css" href="styles/page.css" media-type="text/css"/>',
    ]
    spine_items: list[str] = []
    xhtml_entries: list[tuple[str, bytes]] = []

    for idx, canv in enumerate(all_canvases, start=1):
        pw, ph = canv.size
        stem = f"page_{idx:0{digits}d}"
        img_href = f"images/{stem}{ext}"
        xhtml_href = f"text/{stem}.xhtml"
        img_props = ' properties="cover-image"' if idx == 1 else ""
        manifest_items.append(
            f'    <item id="img_{idx:0{digits}d}" href="{img_href}" media-type="{img_mime}"{img_props}/>'
        )
        manifest_items.append(
            f'    <item id="p_{idx:0{digits}d}" href="{xhtml_href}" media-type="application/xhtml+xml"/>'
        )
        spine_items.append(f'    <itemref idref="p_{idx:0{digits}d}"/>')

        xhtml = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            "<!DOCTYPE html>\n"
            f'<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="{_esc_attr(eff_lang)}">\n'
            "<head>\n"
            f"  <title>{_esc_text(eff_title)} - Page {idx}</title>\n"
            f'  <meta name="viewport" content="width={pw}, height={ph}"/>\n'
            '  <link rel="stylesheet" type="text/css" href="../styles/page.css"/>\n'
            "</head>\n"
            "<body>\n"
            f'  <img src="../{img_href}" alt="Page {idx}"/>\n'
            "</body>\n"
            "</html>\n"
        ).encode()
        xhtml_entries.append((f"OEBPS/{xhtml_href}", xhtml))

    # Build EPUB 3 nav.xhtml and EPUB 2 toc.ncx
    nav_lis: list[str] = []
    ncx_pts: list[str] = []
    toc_entries = chap_starts if chap_starts else [(eff_title, 0)]
    for order, (cname, start_0) in enumerate(toc_entries, start=1):
        target_href = f"text/page_{start_0 + 1:0{digits}d}.xhtml"
        safe_cname = _esc_text(_clean_xml(cname).strip() or f"Chapter {order}")
        nav_lis.append(f'      <li><a href="{target_href}">{safe_cname}</a></li>')
        ncx_pts.append(
            f'    <navPoint id="navPoint-{order}" playOrder="{order}">\n'
            f"      <navLabel><text>{safe_cname}</text></navLabel>\n"
            f'      <content src="{target_href}"/>\n'
            "    </navPoint>"
        )

    nav_xhtml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<!DOCTYPE html>\n"
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">\n'
        f"<head><title>{_esc_text(eff_title)}</title></head>\n"
        "<body>\n"
        '  <nav epub:type="toc" id="toc">\n'
        f"    <h1>{_esc_text(eff_title)}</h1>\n"
        "    <ol>\n"
        + "\n".join(nav_lis)
        + "\n    </ol>\n"
        "  </nav>\n"
        "</body>\n"
        "</html>\n"
    ).encode("utf-8")

    toc_ncx = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">\n'
        "  <head>\n"
        f'    <meta name="dtb:uid" content="{_esc_attr(book_uuid)}"/>\n'
        '    <meta name="dtb:depth" content="1"/>\n'
        "  </head>\n"
        f"  <docTitle><text>{_esc_text(eff_title)}</text></docTitle>\n"
        "  <navMap>\n"
        + "\n".join(ncx_pts)
        + "\n  </navMap>\n"
        "</ncx>\n"
    ).encode("utf-8")

    meta_lines = [
        f'    <dc:identifier id="bookid">{_esc_text(book_uuid)}</dc:identifier>',
        f"    <dc:title>{_esc_text(eff_title)}</dc:title>",
        f"    <dc:language>{_esc_text(eff_lang)}</dc:language>",
    ]
    if eff_author:
        meta_lines.append(f"    <dc:creator>{_esc_text(eff_author)}</dc:creator>")
    if eff_publisher:
        meta_lines.append(f"    <dc:publisher>{_esc_text(eff_publisher)}</dc:publisher>")
    meta_lines.extend([
        f'    <meta property="dcterms:modified">{modified}</meta>',
        '    <meta property="rendition:layout">pre-paginated</meta>',
        '    <meta property="rendition:orientation">auto</meta>',
        '    <meta property="rendition:spread">none</meta>',
        f'    <meta name="cover" content="img_{1:0{digits}d}"/>',
    ])

    content_opf = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="bookid" '
        'prefix="rendition: http://www.idpf.org/vocab/rendition/#">\n'
        '  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
        + "\n".join(meta_lines)
        + "\n  </metadata>\n"
        "  <manifest>\n"
        + "\n".join(manifest_items)
        + "\n  </manifest>\n"
        f'  <spine toc="ncx" page-progression-direction="{ppd}">\n'
        + "\n".join(spine_items)
        + "\n  </spine>\n"
        "</package>\n"
    ).encode("utf-8")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_name(f"{output_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with zipfile.ZipFile(tmp, "w") as zf:
            # OCF spec: `mimetype` MUST be the very first entry and uncompressed (ZIP_STORED)
            zf.writestr("mimetype", b"application/epub+zip", compress_type=zipfile.ZIP_STORED)
            zf.writestr("META-INF/container.xml", container_xml, compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("OEBPS/content.opf", content_opf, compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("OEBPS/nav.xhtml", nav_xhtml, compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("OEBPS/toc.ncx", toc_ncx, compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("OEBPS/styles/page.css", page_css, compress_type=zipfile.ZIP_DEFLATED)
            for idx, canv in enumerate(all_canvases, start=1):
                img_bytes = _encode_canvas_image(canv, image_format, jpeg_quality=jpeg_quality)
                zf.writestr(f"OEBPS/images/page_{idx:0{digits}d}{ext}", img_bytes, compress_type=zipfile.ZIP_STORED)
            for xhtml_path, xhtml_bytes in xhtml_entries:
                zf.writestr(xhtml_path, xhtml_bytes, compress_type=zipfile.ZIP_DEFLATED)
        os.replace(tmp, output_path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise

    return len(all_canvases), len(chap_starts)
