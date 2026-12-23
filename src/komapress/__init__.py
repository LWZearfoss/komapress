"""komapress — Upright smart-panel manga & comic encoder for CrossPoint XTC/XTCH, CBZ, and EPUB 3 e-readers."""

from __future__ import annotations

from komapress._native import is_native_available
from komapress._ordering import order_panel_boxes
from komapress.audit import (
    PageAuditReport,
    ScreenAuditMetrics,
    audit_chapter_source,
    audit_image_bytes,
)
from komapress.config import EncoderConfig
from komapress.detectors import (
    ClassicalPanelDetector,
    OnnxPanelDetector,
    PanelDetector,
    get_detector,
    list_detectors,
    register_detector,
    unregister_detector,
)
from komapress.devices import DEVICE_PRESETS, DevicePreset, get_device_preset, list_device_presets
from komapress.dither import render_canvas_to_page
from komapress.exporters import build_cbz_volume, build_epub_volume
from komapress.image_ops import (
    IMAGE_EXTS,
    decode_gray_image,
    estimate_skew_angle,
    is_blank_page,
    is_valid_archive_image,
    natural_sort_key,
    normalize_levels,
    prune_page_numbers,
    split_spread_smart,
    trim_margins,
)
from komapress.metadata import (
    ComicMetadata,
    extract_comic_metadata,
    merge_comic_metadata,
    parse_comic_info_xml,
    parse_epub_opf_metadata,
)
from komapress.overlay import render_page_number_chip, stamp_progress_bar_on_page
from komapress.packer import compose_screen, pack_upright_dp, smart_split_landscape_halves
from komapress.panels import PanelRegion, detect_panel_regions, detect_panels, infer_canvas_bg
from komapress.sources import ARCHIVE_EXTS, is_supported_source, iter_source_images
from komapress.xtc import (
    XtcChapter,
    XtcMetadata,
    XtcPageEntry,
    build_xtc_volume,
    decode_page_blob,
    decode_xtg_page,
    decode_xth_page,
    encode_chapter_canvases,
    encode_chapter_source,
    encode_image_bytes,
    encode_image_to_canvases,
    get_or_encode_chapter_cached,
    inspect_xtc,
    read_xtc_page,
    read_xtc_thumbnail,
)

__version__ = "2.1.0"

__all__ = [
    "__version__",
    "ARCHIVE_EXTS",
    "ClassicalPanelDetector",
    "ComicMetadata",
    "DEVICE_PRESETS",
    "DevicePreset",
    "EncoderConfig",
    "IMAGE_EXTS",
    "OnnxPanelDetector",
    "PageAuditReport",
    "PanelDetector",
    "PanelRegion",
    "ScreenAuditMetrics",
    "XtcChapter",
    "XtcMetadata",
    "XtcPageEntry",
    "audit_chapter_source",
    "audit_image_bytes",
    "build_cbz_volume",
    "build_epub_volume",
    "build_xtc_volume",
    "compose_screen",
    "decode_gray_image",
    "decode_page_blob",
    "decode_xtg_page",
    "decode_xth_page",
    "detect_panel_regions",
    "detect_panels",
    "encode_chapter_canvases",
    "encode_chapter_source",
    "encode_image_bytes",
    "encode_image_to_canvases",
    "estimate_skew_angle",
    "extract_comic_metadata",
    "get_detector",
    "get_device_preset",
    "get_or_encode_chapter_cached",
    "infer_canvas_bg",
    "inspect_xtc",
    "is_blank_page",
    "is_native_available",
    "is_supported_source",
    "is_valid_archive_image",
    "iter_source_images",
    "list_detectors",
    "list_device_presets",
    "merge_comic_metadata",
    "natural_sort_key",
    "normalize_levels",
    "order_panel_boxes",
    "pack_upright_dp",
    "parse_comic_info_xml",
    "parse_epub_opf_metadata",
    "prune_page_numbers",
    "read_xtc_page",
    "read_xtc_thumbnail",
    "register_detector",
    "render_canvas_to_page",
    "render_page_number_chip",
    "smart_split_landscape_halves",
    "split_spread_smart",
    "stamp_progress_bar_on_page",
    "trim_margins",
    "unregister_detector",
]
