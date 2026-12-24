"""Immutable encoder configuration for komapress."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

LayoutMode = Literal["smart_panels", "whole", "landscape_halves"]
DitherMode = Literal["hybrid", "hybrid_ostro", "ostromoukhov", "floyd", "atkinson"]
LandscapeRotation = Literal["cw", "ccw"]
BitDepth = Literal[1, 2]

DEFAULT_WIDTH = 552
DEFAULT_HEIGHT = 768
WEBTOON_ASPECT_RATIO = 2.65


@dataclass(frozen=True, slots=True)
class EncoderConfig:
    """Configuration controlling panel detection, layout packing, dithering, and XTC output.

    All fields are immutable so a single config instance can be safely shared across worker threads.
    """

    width: int = DEFAULT_WIDTH
    height: int = DEFAULT_HEIGHT
    rtl: bool = True
    bit_depth: BitDepth = 1
    layout_mode: LayoutMode = "smart_panels"
    dither_mode: DitherMode = "hybrid"
    gamma: float = 1.06
    dither_strength: float = 0.94
    threshold: float = 128.0
    split_spreads: bool = True
    panel_gap: int = 12
    target_zoom: float = 1.48
    max_zoom: float = 2.45
    min_solo_ratio: float = 0.61
    landscape_rotation: LandscapeRotation = "cw"
    margin_pad: int = 2
    auto_deskew: bool = True
    progress_bar: bool = False
    progress_bar_height: int = 4
    progress_bar_skip_cover: bool = True
    page_numbers: bool = False
    prune_page_numbers: bool = True
    skip_blank_pages: bool = False
    diagonal_panels: bool = True
    split_wide_panels: bool = False
    embed_thumbnail: bool = False
    detector: str = "classical"
    detector_model: str = ""
    pdf_target_height: int = 1600
    bezel_insets: tuple[int, int, int, int] = (0, 0, 0, 0)
    footer_corner_pad: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.width, int) or isinstance(self.width, bool) or not (1 <= self.width <= 32768):
            raise ValueError(f"width must be an int in [1, 32768], got {self.width!r}")
        if not isinstance(self.height, int) or isinstance(self.height, bool) or not (1 <= self.height <= 32768):
            raise ValueError(f"height must be an int in [1, 32768], got {self.height!r}")
        if isinstance(self.bit_depth, bool) or self.bit_depth not in (1, 2):
            raise ValueError(f"bit_depth must be 1 (XTC) or 2 (XTCH), got {self.bit_depth!r}")
        if self.layout_mode not in ("smart_panels", "whole", "landscape_halves"):
            raise ValueError(f"Invalid layout_mode: {self.layout_mode!r}")
        if self.dither_mode not in ("hybrid", "hybrid_ostro", "ostromoukhov", "floyd", "atkinson"):
            raise ValueError(f"Invalid dither_mode: {self.dither_mode!r}")
        if self.landscape_rotation not in ("cw", "ccw"):
            raise ValueError(f"Invalid landscape_rotation: {self.landscape_rotation!r}")
        if not (math.isfinite(self.gamma) and self.gamma > 0.0):
            raise ValueError(f"gamma must be finite and > 0, got {self.gamma}")
        if not (math.isfinite(self.dither_strength) and 0.0 <= self.dither_strength <= 1.0):
            raise ValueError(f"dither_strength must be finite and in [0.0, 1.0], got {self.dither_strength}")
        if not (math.isfinite(self.threshold) and 0.0 <= self.threshold <= 255.0):
            raise ValueError(f"threshold must be finite and in [0.0, 255.0], got {self.threshold}")
        if not isinstance(self.panel_gap, int) or isinstance(self.panel_gap, bool) or self.panel_gap < 0:
            raise ValueError(f"panel_gap must be an int >= 0, got {self.panel_gap!r}")
        if not isinstance(self.margin_pad, int) or isinstance(self.margin_pad, bool) or self.margin_pad < 0:
            raise ValueError(f"margin_pad must be an int >= 0, got {self.margin_pad!r}")
        if not (math.isfinite(self.target_zoom) and self.target_zoom >= 1.0):
            raise ValueError(f"target_zoom must be finite and >= 1.0, got {self.target_zoom}")
        if not (math.isfinite(self.max_zoom) and self.max_zoom >= self.target_zoom):
            raise ValueError(f"max_zoom must be finite and >= target_zoom, got {self.max_zoom}")
        if not (math.isfinite(self.min_solo_ratio) and 0.0 < self.min_solo_ratio <= 1.0):
            raise ValueError(f"min_solo_ratio must be finite and in (0.0, 1.0], got {self.min_solo_ratio}")
        if (
            not isinstance(self.progress_bar_height, int)
            or isinstance(self.progress_bar_height, bool)
            or not (2 <= self.progress_bar_height <= 24)
        ):
            raise ValueError(f"progress_bar_height must be an int in [2, 24], got {self.progress_bar_height!r}")
        if (
            not isinstance(self.pdf_target_height, int)
            or isinstance(self.pdf_target_height, bool)
            or not (200 <= self.pdf_target_height <= 8000)
        ):
            raise ValueError(f"pdf_target_height must be an int in [200, 8000], got {self.pdf_target_height!r}")
        if not isinstance(self.detector, str) or not self.detector.strip():
            raise ValueError(f"detector must be a non-empty string, got {self.detector!r}")
        if not isinstance(self.detector_model, str):
            raise ValueError(f"detector_model must be a string, got {self.detector_model!r}")
        if (
            not isinstance(self.bezel_insets, tuple)
            or len(self.bezel_insets) != 4
            or any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in self.bezel_insets)
        ):
            raise ValueError(f"bezel_insets must be a 4-tuple of non-negative ints (top,right,bottom,left), got {self.bezel_insets!r}")
        it, ir, ib, il = self.bezel_insets
        if (il + ir > 0 and il + ir >= self.width // 2) or (it + ib > 0 and it + ib >= self.height // 2):
            raise ValueError(
                f"bezel_insets {self.bezel_insets} leave too little visible area for {self.width}x{self.height}"
            )
        if (
            not isinstance(self.footer_corner_pad, int)
            or isinstance(self.footer_corner_pad, bool)
            or self.footer_corner_pad < 0
            or (self.footer_corner_pad > 0 and self.footer_corner_pad >= min(self.width, self.height) // 3)
        ):
            raise ValueError(f"footer_corner_pad must be a non-negative int < min(W,H)//3, got {self.footer_corner_pad!r}")

    @property
    def row_bytes(self) -> int:
        return (self.width + 7) // 8

    @property
    def col_bytes(self) -> int:
        return (self.height + 7) // 8

    @property
    def xtg_data_size(self) -> int:
        return self.row_bytes * self.height

    @property
    def xth_data_size(self) -> int:
        return self.width * self.col_bytes * 2

    @property
    def page_data_size(self) -> int:
        return self.xtg_data_size if self.bit_depth == 1 else self.xth_data_size

    @property
    def page_size(self) -> int:
        return 22 + self.page_data_size

    @property
    def file_extension(self) -> str:
        return ".xtc" if self.bit_depth == 1 else ".xtch"

    def cache_signature(self) -> str:
        """Deterministic string capturing every parameter that affects rendered bytes."""
        sig = (
            f"kp5:{self.width}x{self.height}:bd={self.bit_depth}:rtl={int(self.rtl)}"
            f":lm={self.layout_mode}:dm={self.dither_mode}:g={self.gamma:.4f}"
            f":s={self.dither_strength:.4f}:t={self.threshold:.2f}:sp={int(self.split_spreads)}"
            f":gap={self.panel_gap}:tz={self.target_zoom:.3f}:mz={self.max_zoom:.3f}"
            f":msr={self.min_solo_ratio:.3f}:rot={self.landscape_rotation}:pad={self.margin_pad}"
            f":dsk={int(self.auto_deskew)}:pf={int(self.prune_page_numbers)}:dp={int(self.diagonal_panels)}"
        )
        if self.bezel_insets != (0, 0, 0, 0):
            it, ir, ib, il = self.bezel_insets
            sig += f":bi={it},{ir},{ib},{il}"
        if self.footer_corner_pad > 0:
            sig += f":fcp={self.footer_corner_pad}"
        if self.pdf_target_height != 1600:
            sig += f":pdfh={self.pdf_target_height}"
        if self.skip_blank_pages:
            sig += ":sb=1"
        if self.split_wide_panels:
            sig += ":swp=1"
        if self.progress_bar:
            sig += f":pb={self.progress_bar_height}"
        if self.page_numbers:
            sig += ":pn=1"
        if self.detector != "classical" or self.detector_model:
            sig += f":det={self.detector}:{self.detector_model}"
        return sig

    def with_overrides(self, **kwargs: object) -> EncoderConfig:
        """Return a new EncoderConfig with selected fields replaced."""
        return replace(self, **kwargs)
