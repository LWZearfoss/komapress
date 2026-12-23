"""komapress — Upright smart-panel manga & comic encoder for CrossPoint XTC/XTCH e-ink readers."""

from __future__ import annotations

from komapress._native import is_native_available
from komapress.config import EncoderConfig
from komapress.devices import DEVICE_PRESETS, DevicePreset, get_device_preset, list_device_presets
from komapress.dither import render_canvas_to_page
from komapress.image_ops import (
    IMAGE_EXTS,
    decode_gray_image,
    estimate_skew_angle,
    is_valid_archive_image,
    natural_sort_key,
    normalize_levels,
    split_spread_smart,
    trim_margins,
)
from komapress.packer import compose_screen, pack_upright_dp, smart_split_landscape_halves
from komapress.panels import detect_panels, infer_canvas_bg
from komapress.xtc import (
    XtcChapter,
    XtcMetadata,
    XtcPageEntry,
    build_xtc_volume,
    decode_page_blob,
    decode_xtg_page,
    decode_xth_page,
    encode_chapter_source,
    encode_image_bytes,
    encode_image_to_canvases,
    get_or_encode_chapter_cached,
    inspect_xtc,
    read_xtc_page,
)

__version__ = "1.1.0"

__all__ = [
    "__version__",
    "DEVICE_PRESETS",
    "DevicePreset",
    "EncoderConfig",
    "IMAGE_EXTS",
    "XtcChapter",
    "XtcMetadata",
    "XtcPageEntry",
    "build_xtc_volume",
    "compose_screen",
    "decode_gray_image",
    "decode_page_blob",
    "decode_xtg_page",
    "decode_xth_page",
    "detect_panels",
    "encode_chapter_source",
    "encode_image_bytes",
    "encode_image_to_canvases",
    "estimate_skew_angle",
    "get_device_preset",
    "get_or_encode_chapter_cached",
    "infer_canvas_bg",
    "inspect_xtc",
    "is_native_available",
    "is_valid_archive_image",
    "list_device_presets",
    "natural_sort_key",
    "normalize_levels",
    "pack_upright_dp",
    "read_xtc_page",
    "render_canvas_to_page",
    "smart_split_landscape_halves",
    "split_spread_smart",
    "trim_margins",
]
