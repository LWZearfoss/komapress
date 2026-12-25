"""Unified multi-format comic source reader (CBZ/ZIP, EPUB comics, PDF, CBR/RAR, folders, images)."""

from __future__ import annotations

import io
import logging
import posixpath
import shutil
import subprocess
import tempfile
import urllib.parse
import zipfile
from collections.abc import Iterator
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from komapress._io_safe import (
    MAX_XML_BYTES,
    PDFIUM_LOCK,
    decode_text_bytes,
    normalize_archive_key,
    parse_xml_safe,
    read_zip_bounded,
)
from komapress.image_ops import is_valid_archive_image, natural_sort_key

log = logging.getLogger("komapress")

ARCHIVE_EXTS = {".cbz", ".zip", ".epub", ".pdf", ".cbr", ".rar"}


def is_supported_source(path: Path) -> bool:
    """Return True if `path` is a supported comic archive, PDF, EPUB, image file, or directory."""
    if path.is_dir():
        return True
    if not path.is_file():
        return False
    return path.suffix.lower() in ARCHIVE_EXTS or is_valid_archive_image(path.name)


def _is_zip_signature(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            sig = f.read(4)
        return sig in (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")
    except OSError:
        return False


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].rsplit(":", 1)[-1].strip().lower()


class _HtmlImageExtractor(HTMLParser):
    """Lightweight stdlib HTML/XHTML/SVG extractor collecting `<img src>` and `<image href>` links."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.refs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = _local_tag(tag)
        if t not in ("img", "image"):
            return
        for k, v in attrs:
            if not v:
                continue
            lk = k.rsplit(":", 1)[-1].lower()
            if (t == "img" and lk == "src") or (t == "image" and lk == "href"):
                self.refs.append(v.strip())


def _resolve_epub_path(base_dir: str, href: str) -> str | None:
    """Resolve an EPUB relative href safely inside the archive (rejecting `..` escapes)."""
    clean = href.split("#", 1)[0].split("?", 1)[0].strip()
    if not clean or "://" in clean or clean.startswith("data:"):
        return None
    decoded = urllib.parse.unquote(clean).replace("\\", "/")
    if decoded.startswith("/"):
        joined = posixpath.normpath(decoded.lstrip("/"))
    else:
        joined = posixpath.normpath(posixpath.join(base_dir, decoded))
    if joined in ("", ".") or joined.startswith("../") or joined == "..":
        return None
    return joined


def _iter_epub_images(source_path: Path) -> Iterator[tuple[str, bytes]]:
    """Extract comic images in exact OPF spine reading order from a fixed-layout/image EPUB."""
    with zipfile.ZipFile(source_path, "r") as zf:
        names = zf.namelist()
        by_norm: dict[str, str] = {}
        by_norm_lower: dict[str, str] = {}
        for n in names:
            kn = normalize_archive_key(n)
            if kn:
                by_norm.setdefault(kn, n)
                by_norm_lower.setdefault(kn.lower(), n)

        def _lookup(p: str | None) -> str | None:
            if not p:
                return None
            kn = normalize_archive_key(p)
            return by_norm.get(kn) or by_norm_lower.get(kn.lower())

        opf_name: str | None = None
        cont_name = _lookup("META-INF/container.xml")
        if cont_name:
            raw = read_zip_bounded(zf, cont_name, MAX_XML_BYTES)
            croot = parse_xml_safe(raw, MAX_XML_BYTES) if raw else None
            if croot is not None:
                for elem in croot.iter():
                    if _local_tag(elem.tag) == "rootfile":
                        fp = _resolve_epub_path("", elem.attrib.get("full-path") or "")
                        opf_name = _lookup(fp)
                        if opf_name:
                            break

        if not opf_name:
            opfs = sorted(
                [n for n in names if n.lower().endswith(".opf") and "__MACOSX" not in n],
                key=lambda n: (normalize_archive_key(n).count("/"), n.lower()),
            )
            opf_name = opfs[0] if opfs else None

        ordered_imgs: list[str] = []
        seen: set[str] = set()

        if opf_name:
            raw_opf = read_zip_bounded(zf, opf_name, MAX_XML_BYTES)
            oroot = parse_xml_safe(raw_opf, MAX_XML_BYTES) if raw_opf else None
            if oroot is not None:
                opf_dir = posixpath.dirname(normalize_archive_key(opf_name))
                manifest: dict[str, tuple[str, str]] = {}
                spine_ids: list[str] = []
                for elem in oroot.iter():
                    tag = _local_tag(elem.tag)
                    if tag == "item":
                        iid = elem.attrib.get("id") or ""
                        href = elem.attrib.get("href") or ""
                        mtype = (elem.attrib.get("media-type") or "").lower()
                        resolved = _lookup(_resolve_epub_path(opf_dir, href))
                        if iid and resolved:
                            manifest[iid] = (resolved, mtype)
                    elif tag == "itemref":
                        idref = elem.attrib.get("idref") or ""
                        if idref:
                            spine_ids.append(idref)

                for sid in spine_ids:
                    entry = manifest.get(sid)
                    if not entry:
                        continue
                    item_path, mtype = entry
                    item_norm = normalize_archive_key(item_path)
                    # Raster image directly in spine (exclude image/svg+xml which wraps embedded raster images!)
                    if (mtype.startswith("image/") and "svg" not in mtype) or is_valid_archive_image(item_norm):
                        if item_path not in seen:
                            seen.add(item_path)
                            ordered_imgs.append(item_path)
                        continue
                    doc_bytes = read_zip_bounded(zf, item_path, MAX_XML_BYTES)
                    if not doc_bytes:
                        continue
                    try:
                        parser = _HtmlImageExtractor()
                        parser.feed(decode_text_bytes(doc_bytes))
                        parser.close()
                        item_dir = posixpath.dirname(item_norm)
                        for ref in parser.refs:
                            img_path = _lookup(_resolve_epub_path(item_dir, ref))
                            if (
                                img_path
                                and is_valid_archive_image(normalize_archive_key(img_path))
                                and img_path not in seen
                            ):
                                seen.add(img_path)
                                ordered_imgs.append(img_path)
                    except Exception as exc:
                        log.warning("Skipping unreadable EPUB spine item %s: %s", item_path, exc)

        # Fallback if spine had no image references (e.g. non-standard EPUB)
        if not ordered_imgs:
            ordered_imgs = sorted(
                [n for n in names if is_valid_archive_image(normalize_archive_key(n))],
                key=lambda n: natural_sort_key(normalize_archive_key(n)),
            )

        for img_name in ordered_imgs:
            try:
                yield img_name, _read_zip_image_bounded(zf, img_name)
            except Exception as exc:
                log.warning("Skipping unreadable EPUB image %s in %s: %s", img_name, source_path.name, exc)


MAX_ARCHIVE_IMAGE_BYTES = 64 * 1024 * 1024  # 64 MiB per decoded image entry (zip-bomb protection)


def _read_bounded_entry(fh: Any, max_bytes: int, label: str) -> bytes:
    """Read an archive stream up to `max_bytes`, rejecting decompression bombs before OOM."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = fh.read(min(1024 * 1024, max_bytes - total + 1))
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise ValueError(f"Archive entry {label!r} exceeds maximum allowed size ({max_bytes} bytes)")
        chunks.append(chunk)
    return b"".join(chunks)


def _read_zip_image_bounded(
    zf: zipfile.ZipFile, member: str | zipfile.ZipInfo, max_bytes: int = MAX_ARCHIVE_IMAGE_BYTES
) -> bytes:
    info = member if isinstance(member, zipfile.ZipInfo) else zf.getinfo(member)
    if info.file_size > max_bytes:
        raise ValueError(f"Archive entry {info.filename!r} declared size {info.file_size} exceeds limit ({max_bytes} bytes)")
    with zf.open(info, "r") as fh:
        return _read_bounded_entry(fh, max_bytes, info.filename)


def _iter_zip_images(source_path: Path) -> Iterator[tuple[str, bytes]]:
    with zipfile.ZipFile(source_path, "r") as zf:
        # H-PAR-09: Iterate ZipInfo entries directly so duplicate archive filenames are all preserved
        infos = sorted(
            [info for info in zf.infolist() if is_valid_archive_image(normalize_archive_key(info.filename))],
            key=lambda info: natural_sort_key(normalize_archive_key(info.filename)),
        )
        for info in infos:
            try:
                yield info.filename, _read_zip_image_bounded(zf, info)
            except Exception as exc:
                log.warning("Skipping unreadable archive entry %s in %s: %s", info.filename, source_path.name, exc)


def _iter_pdf_images(source_path: Path, pdf_target_height: int = 1600) -> Iterator[tuple[str, bytes]]:
    """Render PDF comic pages using thread-safe optional `pypdfium2` or fallback `pdftoppm` CLI."""
    target_h = max(200, int(pdf_target_height))
    try:
        import pypdfium2 as pdfium  # type: ignore[import-not-found]

        # Render each page under PDFIUM_LOCK (libpdfium is NOT thread-safe), releasing lock while yielding
        # so downstream panel detection, packing, and C11 dithering run in parallel across worker threads!
        with PDFIUM_LOCK:
            doc = pdfium.PdfDocument(str(source_path))
            n_pages = len(doc)
        try:
            for idx in range(n_pages):
                with PDFIUM_LOCK:
                    page = doc[idx]
                    try:
                        ph = max(1.0, float(page.get_height()))
                        scale = max(0.25, min(4.0, target_h / ph))
                        bmp = page.render(scale=scale)
                        try:
                            pil_img = bmp.to_pil().convert("RGB")
                        finally:
                            bmp.close()
                    finally:
                        page.close()
                buf = io.BytesIO()
                pil_img.save(buf, format="BMP")
                yield f"page_{idx + 1:04d}.bmp", buf.getvalue()
        finally:
            with PDFIUM_LOCK:
                doc.close()
        return
    except ImportError:
        pass

    pdftoppm = shutil.which("pdftoppm")
    if pdftoppm:
        dpi = max(72, min(300, int(round(target_h / 10.0))))
        with tempfile.TemporaryDirectory(prefix="kp_pdf_") as td:
            out_prefix = str(Path(td) / "page")
            try:
                subprocess.run(
                    [pdftoppm, "-png", "-r", str(dpi), "--", str(source_path.resolve()), out_prefix],
                    check=True,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=300,
                )
            except subprocess.CalledProcessError as exc:
                err = exc.stderr.decode("utf-8", errors="ignore").strip()
                raise ValueError(f"Failed to render PDF {source_path.name}: {err or exc}") from exc
            files = sorted(
                [p for p in Path(td).iterdir() if p.is_file() and is_valid_archive_image(p.name)],
                key=lambda p: natural_sort_key(p.name),
            )
            for p in files:
                yield p.name, p.read_bytes()
        return

    raise RuntimeError(
        f"PDF input ({source_path.name}) requires 'pypdfium2' "
        "(install via `pip install 'komapress[pdf]'`) or `pdftoppm` on PATH."
    )


def _iter_cbr_images(source_path: Path) -> Iterator[tuple[str, bytes]]:
    """Read CBR/RAR archives (auto-rescuing ZIP-magic `.cbr` files, then `rarfile`, then CLI fallback)."""
    # Many `.cbr` files in the wild are misnamed ZIP archives — handle natively with zero deps!
    if _is_zip_signature(source_path):
        yield from _iter_zip_images(source_path)
        return

    try:
        import rarfile  # type: ignore[import-not-found]
    except ImportError:
        rarfile = None

    if rarfile is not None:
        try:
            with rarfile.RarFile(str(source_path), "r") as rf:
                names = sorted(
                    [n for n in rf.namelist() if is_valid_archive_image(normalize_archive_key(n))],
                    key=lambda n: natural_sort_key(normalize_archive_key(n)),
                )
                for n in names:
                    try:
                        rinfo = rf.getinfo(n)
                        if getattr(rinfo, "file_size", 0) > MAX_ARCHIVE_IMAGE_BYTES:
                            raise ValueError(
                                f"CBR entry {n!r} declared size {rinfo.file_size} exceeds limit ({MAX_ARCHIVE_IMAGE_BYTES} bytes)"
                            )
                        with rf.open(n, "r") as rfh:
                            yield n, _read_bounded_entry(rfh, MAX_ARCHIVE_IMAGE_BYTES, n)
                    except rarfile.RarCannotExec:
                        raise
                    except Exception as exc:
                        log.warning("Skipping unreadable CBR entry %s in %s: %s", n, source_path.name, exc)
            return
        except rarfile.RarCannotExec:
            # Missing external unrar/bsdtar backend for rarfile -> fall through to CLI fallback or clear error
            pass
        except rarfile.Error as exc:
            raise ValueError(f"Failed to read CBR/RAR archive {source_path.name}: {exc}") from exc

    # Safe CLI fallback (`bsdtar`, `7z`, or `unrar`) with strict symlink & path-containment guards
    bsdtar = shutil.which("bsdtar")
    sevenz = shutil.which("7z") or shutil.which("7zz")
    unrar = shutil.which("unrar")

    if bsdtar or sevenz or unrar:
        with tempfile.TemporaryDirectory(prefix="kp_cbr_") as td:
            root = Path(td).resolve()
            resolved_src = str(source_path.resolve())
            if bsdtar:
                cmd = [bsdtar, "-xf", resolved_src, "-C", str(root)]
            elif sevenz:
                cmd = [sevenz, "x", "-y", f"-o{root}", "--", resolved_src]
            else:
                assert unrar is not None
                cmd = [unrar, "x", "-o+", "-idq", "--", resolved_src, str(root) + "/"]
            try:
                subprocess.run(
                    cmd,
                    check=True,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=180,
                )
            except subprocess.CalledProcessError as exc:
                err = exc.stderr.decode("utf-8", errors="ignore").strip()
                raise ValueError(f"Failed to extract CBR/RAR archive {source_path.name}: {err or exc}") from exc

            safe_files: list[Path] = []
            for p in root.rglob("*"):
                if p.is_symlink() or not p.is_file():
                    continue
                resolved = p.resolve()
                if not resolved.is_relative_to(root):
                    continue
                rel = str(p.relative_to(root))
                if is_valid_archive_image(rel):
                    safe_files.append(p)
            safe_files.sort(key=lambda p: natural_sort_key(str(p.relative_to(root))))
            for p in safe_files:
                yield str(p.relative_to(root)), p.read_bytes()
        return

    raise RuntimeError(
        f"CBR/RAR input ({source_path.name}) requires 'rarfile' "
        "(install via `pip install 'komapress[cbr]'`) plus an extractor (`bsdtar`, `7z`, or `unrar`) on PATH."
    )


def iter_source_images(source_path: Path, *, pdf_target_height: int = 1600) -> Iterator[tuple[str, bytes]]:
    """Yield ordered `(label, raw_image_bytes)` from a directory, image, CBZ/ZIP, EPUB, PDF, or CBR/RAR."""
    if not source_path.exists():
        raise FileNotFoundError(f"Source path does not exist: {source_path}")

    if source_path.is_dir():
        files = sorted(
            [
                p
                for p in source_path.rglob("*")
                if p.is_file() and is_valid_archive_image(str(p.relative_to(source_path)))
            ],
            key=lambda p: natural_sort_key(str(p.relative_to(source_path))),
        )
        for p in files:
            try:
                yield str(p.relative_to(source_path)), p.read_bytes()
            except Exception as exc:
                log.warning("Skipping unreadable image %s: %s", p, exc)
        return

    if is_valid_archive_image(source_path.name):
        yield source_path.name, source_path.read_bytes()
        return

    ext = source_path.suffix.lower()
    if ext == ".epub":
        yield from _iter_epub_images(source_path)
    elif ext in (".cbz", ".zip"):
        yield from _iter_zip_images(source_path)
    elif ext == ".pdf":
        yield from _iter_pdf_images(source_path, pdf_target_height=pdf_target_height)
    elif ext in (".cbr", ".rar"):
        yield from _iter_cbr_images(source_path)
    else:
        # Unknown extension: try ZIP as fallback (preserves backwards compatibility with unnamed zip files)
        yield from _iter_zip_images(source_path)
