"""Closed-form Global DP upright panel packer, canvas compositor, and landscape-halves slicer (thin C11 wrapper)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import overload

import numpy as np
from PIL import Image

from komapress._capi import (
    compose_screen_u8_c,
    pack_upright_dp_c,
    rotate_insets_for_landscape_c,
    smart_split_landscape_halves_boxes_u8,
)
from komapress.config import DEFAULT_HEIGHT, DEFAULT_WIDTH, LandscapeRotation


def rotate_insets_for_landscape(
    insets: tuple[int, int, int, int],
    landscape_rotation: LandscapeRotation | None,
) -> tuple[int, int, int, int]:
    """Map native portrait bezel insets `(top, right, bottom, left)` into logical viewing coordinates via C11."""
    rot_mode = 1 if landscape_rotation == "cw" else (2 if landscape_rotation == "ccw" else 0)
    return rotate_insets_for_landscape_c(insets, rot_mode)


def pack_upright_dp(
    gray: Image.Image | np.ndarray,
    boxes: list[list[int]],
    rtl: bool = True,
    target_w: int = DEFAULT_WIDTH,
    target_h: int = DEFAULT_HEIGHT,
    target_zoom: float = 1.48,
    max_zoom: float = 2.45,
    min_solo_ratio: float = 0.61,
    gap: int = 12,
    min_scales: Sequence[float] | None = None,
) -> list[tuple[list[list[int]], list[float], str]]:
    """Optimal Global Dynamic Programming packer (1-4 consecutive panels per upright screen) via C11."""
    W, H = (int(gray.shape[1]), int(gray.shape[0])) if isinstance(gray, np.ndarray) else gray.size
    base_scale = min(target_w / float(W), target_h / float(H))
    if len(boxes) <= 1:
        return [([[0, 0, W, H]], [base_scale], "whole")]
    return pack_upright_dp_c(
        W,
        H,
        boxes,
        rtl=rtl,
        target_w=target_w,
        target_h=target_h,
        target_zoom=target_zoom,
        max_zoom=max_zoom,
        min_solo_ratio=min_solo_ratio,
        gap=gap,
        min_scales=min_scales,
    )


def compose_screen_u8(
    gray: Image.Image | np.ndarray,
    grp: list[list[int]],
    scales: list[float],
    layout: str,
    rtl: bool = True,
    target_w: int = DEFAULT_WIDTH,
    target_h: int = DEFAULT_HEIGHT,
    gap: int = 12,
    bg: int = 255,
    polygons: Sequence[Sequence[tuple[int, int]] | None] | None = None,
    masks: Sequence[np.ndarray | None] | None = None,
    bottom_reserve: int = 0,
    insets: tuple[int, int, int, int] = (0, 0, 0, 0),
    descreen_halftones: bool = False,
) -> np.ndarray:
    """Compose 1-4 panels directly onto a `(target_h, target_w)` uint8 canvas via single-source C11."""
    gray_arr = (
        gray
        if (isinstance(gray, np.ndarray) and gray.dtype == np.uint8)
        else np.asarray(gray, dtype=np.uint8)
    )
    return compose_screen_u8_c(
        gray_arr,
        grp,
        scales,
        layout,
        rtl=rtl,
        target_w=target_w,
        target_h=target_h,
        gap=gap,
        bg=bg,
        polygons=polygons,
        masks=masks,
        bottom_reserve=bottom_reserve,
        insets=insets,
        descreen_halftones=descreen_halftones,
    )


def compose_screen(
    gray: Image.Image,
    grp: list[list[int]],
    scales: list[float],
    layout: str,
    rtl: bool = True,
    target_w: int = DEFAULT_WIDTH,
    target_h: int = DEFAULT_HEIGHT,
    gap: int = 12,
    bg: int = 255,
    polygons: Sequence[Sequence[tuple[int, int]] | None] | None = None,
    masks: Sequence[np.ndarray | None] | None = None,
    bottom_reserve: int = 0,
    insets: tuple[int, int, int, int] = (0, 0, 0, 0),
    descreen_halftones: bool = False,
) -> Image.Image:
    """Compose 1-4 panels onto a `(target_w, target_h)` canvas with polygon/pixel masks, bezel insets & footer reserve."""
    return Image.fromarray(
        compose_screen_u8(
            gray,
            grp,
            scales,
            layout,
            rtl=rtl,
            target_w=target_w,
            target_h=target_h,
            gap=gap,
            bg=bg,
            polygons=polygons,
            masks=masks,
            bottom_reserve=bottom_reserve,
            insets=insets,
            descreen_halftones=descreen_halftones,
        ),
        mode="L",
    )


@overload
def smart_split_landscape_halves(gray: Image.Image, pad: int = 2) -> list[Image.Image]: ...
@overload
def smart_split_landscape_halves(gray: np.ndarray, pad: int = 2) -> list[np.ndarray]: ...
def smart_split_landscape_halves(
    gray: Image.Image | np.ndarray, pad: int = 2
) -> list[Image.Image] | list[np.ndarray]:
    """Split a trimmed manga page cleanly into landscape-friendly halves (or webtoon strips) via C11."""
    if isinstance(gray, np.ndarray):
        h, w = int(gray.shape[0]), int(gray.shape[1])
        if w <= 0 or h <= 0 or (h / float(w)) <= 1.05:
            return [gray]
        boxes = smart_split_landscape_halves_boxes_u8(gray, pad=pad)
        if len(boxes) == 1 and boxes[0] == (0, 0, w, h):
            return [gray]
        return [np.ascontiguousarray(gray[y0:y1, x0:x1]) for x0, y0, x1, y1 in boxes]
    arr = np.asarray(gray, dtype=np.uint8)
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if w <= 0 or h <= 0 or (h / float(w)) <= 1.05:
        return [gray]
    boxes = smart_split_landscape_halves_boxes_u8(arr, pad=pad)
    if len(boxes) == 1 and boxes[0] == (0, 0, w, h):
        return [gray]
    return [gray.crop((x0, y0, x1, y1)) for x0, y0, x1, y1 in boxes]
