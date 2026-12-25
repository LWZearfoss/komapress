"""ComicInfo.xml, EPUB OPF, and PDF metadata extraction (zero mandatory dependencies)."""

from __future__ import annotations

import logging
import posixpath
import re
import shutil
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path

from komapress._io_safe import (
    MAX_XML_BYTES,
    PDFIUM_LOCK,
    normalize_archive_key,
    parse_xml_safe,
    read_rar_bounded,
    read_zip_bounded,
)

log = logging.getLogger("komapress")

_BSDTAR_GLOB_RE = re.compile(r"([\\*?\[])")


@dataclass(frozen=True, slots=True)
class ComicMetadata:
    """Normalized comic/manga metadata extracted from ComicInfo.xml, EPUB OPF, or PDF."""

    title: str = ""
    series: str = ""
    number: str = ""
    volume: str = ""
    author: str = ""
    publisher: str = ""
    language: str = ""
    manga: str = ""
    rtl_hint: bool | None = None

    def display_title(self, fallback: str = "") -> str:
        """Build a clean human-readable volume/chapter title from available metadata."""
        if self.title and self.series and self.series.lower() not in self.title.lower():
            if self.number:
                return f"{self.series} #{self.number} - {self.title}"
            return f"{self.series} - {self.title}"
        if self.title:
            return self.title
        if self.series and self.volume:
            return f"{self.series} Vol. {self.volume}"
        if self.series and self.number:
            return f"{self.series} #{self.number}"
        if self.series:
            return self.series
        return fallback

    def is_empty(self) -> bool:
        return not any((
            self.title,
            self.series,
            self.number,
            self.volume,
            self.author,
            self.publisher,
            self.language,
            self.manga,
        )) and self.rtl_hint is None


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].strip().lower()


def _dedupe_names(parts: list[str]) -> str:
    seen: set[str] = set()
    out: list[str] = []
    for chunk in parts:
        for name in chunk.split(","):
            clean = " ".join(name.split()).strip()
            if clean and clean.lower() not in seen:
                seen.add(clean.lower())
                out.append(clean)
    return ", ".join(out)


def parse_comic_info_xml(xml_bytes: bytes) -> ComicMetadata:
    """Parse a ComicRack `ComicInfo.xml` payload into `ComicMetadata`.

    Safely handles Shift_JIS/UTF-16/UTF-8 encodings, rejects DTD/entity attacks, and returns
    an empty `ComicMetadata()` on malformed or oversized XML instead of failing conversion.
    """
    root = parse_xml_safe(xml_bytes, limit=MAX_XML_BYTES)
    if root is None:
        return ComicMetadata()

    fields: dict[str, str] = {}
    for child in root:
        if child.text is not None:
            val = " ".join(child.text.split()).strip()
            if val:
                key = _local_tag(child.tag)
                fields.setdefault(key, val)

    title = fields.get("title", "")
    series = fields.get("series", "")
    number = fields.get("number", "")
    volume = fields.get("volume", "")
    author = _dedupe_names([
        fields.get("writer", ""),
        fields.get("penciller", ""),
        fields.get("author", ""),
    ])
    publisher = fields.get("publisher", "")
    language = fields.get("languageiso", "") or fields.get("language", "")
    manga = fields.get("manga", "")

    manga_norm = manga.strip().lower()
    rtl_hint: bool | None
    if manga_norm in ("yesandrighttoleft", "yes"):
        rtl_hint = True
    elif manga_norm == "no":
        rtl_hint = False
    else:
        rtl_hint = None

    return ComicMetadata(
        title=title,
        series=series,
        number=number,
        volume=volume,
        author=author,
        publisher=publisher,
        language=language,
        manga=manga,
        rtl_hint=rtl_hint,
    )


def parse_epub_opf_metadata(opf_bytes: bytes) -> ComicMetadata:
    """Parse Dublin Core metadata and spine `page-progression-direction` from an EPUB OPF file."""
    root = parse_xml_safe(opf_bytes, limit=MAX_XML_BYTES)
    if root is None:
        return ComicMetadata()

    title = ""
    creators: list[str] = []
    publisher = ""
    language = ""
    rtl_hint: bool | None = None

    for elem in root.iter():
        tag = _local_tag(elem.tag)
        if tag == "title" and not title and elem.text:
            title = " ".join(elem.text.split()).strip()
        elif tag == "creator" and elem.text:
            creators.append(elem.text)
        elif tag == "publisher" and not publisher and elem.text:
            publisher = " ".join(elem.text.split()).strip()
        elif tag == "language" and not language and elem.text:
            language = " ".join(elem.text.split()).strip()
        elif tag == "spine":
            ppd = (elem.attrib.get("page-progression-direction") or "").strip().lower()
            if ppd == "rtl":
                rtl_hint = True
            elif ppd == "ltr":
                rtl_hint = False

    return ComicMetadata(
        title=title,
        author=_dedupe_names(creators),
        publisher=publisher,
        language=language,
        manga="YesAndRightToLeft" if rtl_hint is True else ("No" if rtl_hint is False else ""),
        rtl_hint=rtl_hint,
    )


def _is_hidden_member(name: str) -> bool:
    norm = normalize_archive_key(name)
    parts = norm.split("/")
    return any(p == "__MACOSX" or p.startswith(".") for p in parts if p)


def _find_comic_info_member(names: list[str]) -> str | None:
    cands = [
        n
        for n in names
        if not n.endswith("/")
        and not _is_hidden_member(n)
        and posixpath.basename(normalize_archive_key(n)).lower() == "comicinfo.xml"
    ]
    if not cands:
        return None
    cands.sort(key=lambda n: (normalize_archive_key(n).count("/"), n.lower()))
    return cands[0]


def _is_zip_file(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            sig = f.read(4)
        return sig in (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")
    except OSError:
        return False


def _extract_epub_opf_bytes(zf: zipfile.ZipFile) -> bytes | None:
    names = zf.namelist()
    by_norm_lower = {normalize_archive_key(n).lower(): n for n in names}
    opf_path: str | None = None

    cont_name = by_norm_lower.get("meta-inf/container.xml")
    if cont_name:
        raw = read_zip_bounded(zf, cont_name, MAX_XML_BYTES)
        root = parse_xml_safe(raw, MAX_XML_BYTES) if raw else None
        if root is not None:
            for elem in root.iter():
                if _local_tag(elem.tag) == "rootfile":
                    from urllib.parse import unquote

                    raw_fp = elem.attrib.get("full-path") or ""
                    for cand_fp in (normalize_archive_key(raw_fp), normalize_archive_key(unquote(raw_fp))):
                        if cand_fp:
                            opf_path = by_norm_lower.get(cand_fp.lower())
                            if opf_path:
                                break
                    if opf_path:
                        break

    if not opf_path:
        opfs = [n for n in names if not _is_hidden_member(n) and n.lower().endswith(".opf")]
        if opfs:
            opfs.sort(key=lambda n: (normalize_archive_key(n).count("/"), n.lower()))
            opf_path = opfs[0]

    if not opf_path:
        return None
    return read_zip_bounded(zf, opf_path, MAX_XML_BYTES)


def _extract_rar_comic_info(path: Path) -> bytes | None:
    try:
        import rarfile  # type: ignore[import-not-found]

        with rarfile.RarFile(str(path), "r") as rf:
            member = _find_comic_info_member(rf.namelist())
            if member:
                return read_rar_bounded(rf, member, MAX_XML_BYTES)
        return None
    except ImportError:
        pass
    except Exception:
        pass

    # Zero-temp-dir, bounded streaming fallback via bsdtar -xOf (escapes bracketed [ScanGroup] globs!)
    bsdtar = shutil.which("bsdtar")
    if bsdtar:
        resolved_src = str(path.resolve())
        try:
            res = subprocess.run(
                [bsdtar, "-tf", resolved_src],
                check=True,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=15,
            )
            member = _find_comic_info_member(res.stdout.splitlines())
            if member:
                escaped = _BSDTAR_GLOB_RE.sub(r"\\\1", member)
                with subprocess.Popen(
                    [bsdtar, "-xOf", resolved_src, "--", escaped],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                ) as proc:
                    assert proc.stdout is not None
                    data = proc.stdout.read(MAX_XML_BYTES + 1)
                    proc.stdout.close()
                    if len(data) > MAX_XML_BYTES:
                        proc.kill()
                        proc.wait(timeout=5)
                        return None
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5)
                        return None
                    if proc.returncode == 0:
                        return data
        except Exception:
            return None
    return None


def extract_comic_metadata(source_path: Path) -> ComicMetadata:
    """Extract `ComicMetadata` from a CBZ/ZIP, EPUB, CBR/RAR, PDF, or directory source.

    Always fails softly (returns empty `ComicMetadata()` if absent, malformed, or unreadable).
    """
    if not source_path.exists():
        return ComicMetadata()

    if source_path.is_dir():
        cands = [
            p
            for p in source_path.rglob("*")
            if p.is_file()
            and not _is_hidden_member(str(p.relative_to(source_path)))
            and p.name.lower() == "comicinfo.xml"
        ]
        if cands:
            cands.sort(key=lambda p: (len(p.relative_to(source_path).parts), str(p).lower()))
            try:
                if cands[0].stat().st_size <= MAX_XML_BYTES:
                    return parse_comic_info_xml(cands[0].read_bytes())
            except Exception:
                return ComicMetadata()
        return ComicMetadata()

    ext = source_path.suffix.lower()

    if ext == ".epub":
        try:
            with zipfile.ZipFile(source_path, "r") as zf:
                opf_bytes = _extract_epub_opf_bytes(zf)
                meta = parse_epub_opf_metadata(opf_bytes) if opf_bytes else ComicMetadata()
                ci_name = _find_comic_info_member(zf.namelist())
                if ci_name:
                    ci_raw = read_zip_bounded(zf, ci_name, MAX_XML_BYTES)
                    ci = parse_comic_info_xml(ci_raw) if ci_raw else ComicMetadata()
                    if not ci.is_empty():
                        return ComicMetadata(
                            title=ci.title or meta.title,
                            series=ci.series or meta.series,
                            number=ci.number or meta.number,
                            volume=ci.volume or meta.volume,
                            author=ci.author or meta.author,
                            publisher=ci.publisher or meta.publisher,
                            language=ci.language or meta.language,
                            manga=ci.manga or meta.manga,
                            rtl_hint=ci.rtl_hint if ci.rtl_hint is not None else meta.rtl_hint,
                        )
                return meta
        except Exception:
            return ComicMetadata()

    if ext in (".cbz", ".zip") or (ext in (".cbr", ".rar") and _is_zip_file(source_path)):
        try:
            with zipfile.ZipFile(source_path, "r") as zf:
                ci_name = _find_comic_info_member(zf.namelist())
                if ci_name:
                    ci_raw = read_zip_bounded(zf, ci_name, MAX_XML_BYTES)
                    if ci_raw:
                        return parse_comic_info_xml(ci_raw)
        except Exception:
            return ComicMetadata()
        return ComicMetadata()

    if ext in (".cbr", ".rar"):
        try:
            raw = _extract_rar_comic_info(source_path)
            return parse_comic_info_xml(raw) if raw else ComicMetadata()
        except Exception:
            return ComicMetadata()

    if ext == ".pdf":
        try:
            import pypdfium2 as pdfium  # type: ignore[import-not-found]

            with PDFIUM_LOCK:
                doc = pdfium.PdfDocument(str(source_path))
                try:
                    title = (doc.get_metadata_value("Title") or "").strip()
                    author = (doc.get_metadata_value("Author") or "").strip()
                    return ComicMetadata(title=title, author=author)
                finally:
                    doc.close()
        except Exception:
            return ComicMetadata()

    return ComicMetadata()


def merge_comic_metadata(items: list[ComicMetadata]) -> ComicMetadata:
    """Merge metadata from one or more chapters into a volume-level `ComicMetadata`."""
    non_empty = [m for m in items if not m.is_empty()]
    if not non_empty:
        return ComicMetadata()
    if len(items) == 1:
        return non_empty[0]

    series = next((m.series for m in non_empty if m.series), "")
    volumes = list(dict.fromkeys(m.volume for m in non_empty if m.volume))
    volume = volumes[0] if len(volumes) == 1 else ""
    author = next((m.author for m in non_empty if m.author), "")
    publisher = next((m.publisher for m in non_empty if m.publisher), "")
    language = next((m.language for m in non_empty if m.language), "")
    manga = next((m.manga for m in non_empty if m.manga), "")
    rtl_hint = next((m.rtl_hint for m in non_empty if m.rtl_hint is not None), None)
    # Multi-chapter volume prefers Series (+ Volume) over a single chapter's individual title
    title = "" if series else next((m.title for m in non_empty if m.title), "")
    return ComicMetadata(
        title=title,
        series=series,
        volume=volume,
        author=author,
        publisher=publisher,
        language=language,
        manga=manga,
        rtl_hint=rtl_hint,
    )
