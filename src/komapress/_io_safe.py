"""Shared bounded-I/O, safe XML parsing, and thread-safety primitives for komapress."""

from __future__ import annotations

import re
import threading
import xml.etree.ElementTree as ET
import zipfile
from typing import Any

MAX_XML_BYTES = 2 * 1024 * 1024  # 2 MiB hard streaming limit against zip/XML bombs

# PDFium (libpdfium.so via pypdfium2) is NOT thread-safe across concurrent documents/renders.
PDFIUM_LOCK = threading.Lock()

_XML_DECL_ENC_RE = re.compile(
    rb'<\?xml[^>]*encoding\s*=\s*["\']([A-Za-z0-9._-]+)["\']',
    re.IGNORECASE,
)
_XML_STR_DECL_RE = re.compile(
    r'^\s*<\?xml[^?]*\?>\s*',
    re.IGNORECASE,
)


def normalize_archive_key(name: str) -> str:
    """Normalize archive member paths (`\\` -> `/`, strip leading `./` and `/`)."""
    s = name.replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    s = s.lstrip("/")
    while "//" in s:
        s = s.replace("//", "/")
    return s


def read_zip_bounded(zf: zipfile.ZipFile, name: str, limit: int = MAX_XML_BYTES) -> bytes | None:
    """Stream at most `limit` bytes from a ZIP member (immune to spoofed uncompressed-size headers)."""
    try:
        info = zf.getinfo(name)
        if info.file_size > limit:
            return None
        with zf.open(info, "r") as fh:
            data = fh.read(limit + 1)
        return None if len(data) > limit else data
    except Exception:
        return None


def read_rar_bounded(rf: Any, name: str, limit: int = MAX_XML_BYTES) -> bytes | None:
    """Stream at most `limit` bytes from a `rarfile.RarFile` member."""
    try:
        info = rf.getinfo(name)
        if getattr(info, "file_size", 0) > limit:
            return None
        with rf.open(name, "r") as fh:
            data = fh.read(limit + 1)
        return None if len(data) > limit else bytes(data)
    except Exception:
        return None


def decode_text_bytes(raw: bytes) -> str:
    """Decode XML/XHTML bytes handling UTF-16 BOM, UTF-8 BOM, and declared multi-byte encodings (Shift_JIS, etc.)."""
    if not raw:
        return ""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return raw.decode("utf-16")
        except UnicodeDecodeError:
            return raw.decode("utf-16", errors="ignore")
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw[3:].decode("utf-8", errors="ignore")

    m = _XML_DECL_ENC_RE.search(raw[:256])
    if m:
        enc = m.group(1).decode("ascii", errors="ignore").strip()
        if enc:
            try:
                return raw.decode(enc)
            except (LookupError, UnicodeDecodeError):
                return raw.decode("utf-8", errors="ignore")
    return raw.decode("utf-8", errors="ignore")


def parse_xml_safe(raw: bytes, limit: int = MAX_XML_BYTES) -> ET.Element | None:
    """Parse XML safely with strict size bounds, entity/DTD attack rejection, and non-UTF-8 encoding support.

    Returns `None` on oversized, malformed, or entity-bearing payloads instead of raising or expanding.
    """
    if not raw or len(raw) > limit:
        return None

    text = decode_text_bytes(raw)
    if not text:
        return None
    # Fast pre-check blocking DTD entity expansion (Billion Laughs & quadratic blowup)
    if "<!ENTITY" in text.upper():
        return None
    # Strip XML declaration so Expat parses our decoded Unicode string without multi-byte encoding errors
    clean_xml = _XML_STR_DECL_RE.sub("", text, count=1)

    parser = ET.XMLParser()
    expat = getattr(parser, "parser", None)
    if expat is not None:
        def _forbid(*_args: object) -> None:
            raise ValueError("XML entity declarations are forbidden")

        expat.EntityDeclHandler = _forbid
        expat.UnparsedEntityDeclHandler = _forbid
        expat.ExternalEntityRefHandler = lambda *_args: 0
        if hasattr(expat, "SetParamEntityParsing"):
            expat.SetParamEntityParsing(0)

    try:
        parser.feed(clean_xml)
        return parser.close()
    except (ET.ParseError, ValueError, LookupError):
        return None
