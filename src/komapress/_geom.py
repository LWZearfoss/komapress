"""Shared 1D binary morphology, perimeter sampling, and geometric constants for komapress."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Reference page dimension (px) for continuous dimensionless DPI scaling (`dpi_scale = max(0.45, max_dim / REF_PAGE_DIM)`)
REF_PAGE_DIM = 1450.0

# Shared photometric luminance thresholds (8-bit grayscale 0..255)
WHITE_GUTTER_THR = 205
DARK_BORDER_THR = 155
PAPER_WHITE_THR = 232
BUBBLE_INK_THR = 150
BLACK_GUTTER_THR = 38
WHITE_TEXT_THR = 195
CRISP_INK_THR = 140


@dataclass(frozen=True, slots=True)
class PanelRegion:
    """Detected panel bounding box plus optional polygon or exact 2D pixel clip mask."""

    box: tuple[int, int, int, int]
    polygon: tuple[tuple[int, int], ...] | None = None
    mask: np.ndarray | None = field(default=None, compare=False, repr=False)


def dilate_u8(mask: np.ndarray, radius: int) -> np.ndarray:
    """Fast O(H*W*r) separable square morphological dilation on a binary uint8 mask."""
    if radius <= 0:
        return mask
    h, w = mask.shape
    if h == 0 or w == 0:
        return mask
    tmp = mask.copy()
    for d in range(1, radius + 1):
        if d < w:
            tmp[:, d:] |= mask[:, :-d]
            tmp[:, :-d] |= mask[:, d:]
    out = tmp.copy()
    for d in range(1, radius + 1):
        if d < h:
            out[d:, :] |= tmp[:-d, :]
            out[:-d, :] |= tmp[d:, :]
    return out


def sample_border_ring(arr: np.ndarray, inset: int = 0, thickness: int = 1) -> np.ndarray:
    """Sample all four sides of a rectangular perimeter ring at `inset` with band `thickness`."""
    H, W = arr.shape
    t = max(1, thickness)
    if inset == 0 and t == 1:
        return np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    m = max(0, inset)
    if H <= 2 * (m + t) or W <= 2 * (m + t):
        return np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    return np.concatenate([
        arr[m : m + t, m : W - m].ravel(),
        arr[H - m - t : H - m, m : W - m].ravel(),
        arr[m : H - m, m : m + t].ravel(),
        arr[m : H - m, W - m - t : W - m].ravel(),
    ])


def find_runs(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """Vectorized run-length finder returning half-open (start, end) spans of True with len >= min_len."""
    n = mask.size
    if n < min_len or not mask.any():
        return []
    padded = np.empty(n + 2, dtype=np.bool_)
    padded[0] = False
    padded[1:-1] = mask
    padded[-1] = False
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    starts = edges[0::2]
    ends = edges[1::2]
    keep = (ends - starts) >= min_len
    if not keep.any():
        return []
    return [(int(s), int(e)) for s, e in zip(starts[keep], ends[keep], strict=True)]


def cluster_indices(mask: np.ndarray, max_gap: int) -> list[tuple[int, int]]:
    """Vectorized 1D index clustering returning half-open (start, end) spans merging gaps <= max_gap."""
    xs = np.flatnonzero(mask)
    if xs.size == 0:
        return []
    if xs.size == 1:
        x0 = int(xs[0])
        return [(x0, x0 + 1)]
    splits = np.flatnonzero(np.diff(xs) > max_gap) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [xs.size]))
    return [(int(xs[int(s)]), int(xs[int(e) - 1]) + 1) for s, e in zip(starts, ends, strict=True)]


def max_bridged_run(line_bool: np.ndarray) -> int:
    """Longest contiguous True run in a 1D mask after bridging 1px ink anti-aliasing gaps."""
    n = line_bool.size
    if n == 0 or not line_bool.any():
        return 0
    if n >= 3:
        # Bridge single-pixel gaps (T F T -> T T T) without joining distinct letters in prose text
        bridged = line_bool.copy()
        bridged[1:-1] |= line_bool[:-2] & line_bool[2:]
    else:
        bridged = line_bool
    padded = np.empty(n + 2, dtype=np.bool_)
    padded[0] = False
    padded[1:-1] = bridged
    padded[-1] = False
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    if edges.size < 2:
        return 0
    return int((edges[1::2] - edges[0::2]).max())


def line_is_continuous_border(line_bool: np.ndarray, min_frac: float) -> bool:
    """Distinguish a genuine straight comic panel frame from a horizontal line of dense prose text."""
    L = line_bool.size
    if L < 16 or float(line_bool.mean()) < min_frac:
        return False
    # Prose lines have 40-120 ink<->white transitions and tiny max dark runs (<15px);
    # real panel borders (even broken by speech bubbles) have long continuous straight segments!
    if max_bridged_run(line_bool) >= max(10, int(0.16 * L)):
        return True
    trans = int((line_bool[1:] != line_bool[:-1]).sum())
    return trans <= max(12, int(0.025 * L))


def has_continuous_border_in_band(band_bool: np.ndarray, min_frac: float) -> bool:
    """Return True if any row in `band_bool` is a continuous straight panel border."""
    return any(line_is_continuous_border(band_bool[r], min_frac) for r in range(band_bool.shape[0]))


def border_col_mask(edge_bool: np.ndarray, min_run: int) -> np.ndarray:
    """Return a 1D boolean mask marking columns belonging to continuous >=min_run dark border runs."""
    L = edge_bool.shape[1]
    out = np.zeros(L, dtype=np.bool_)
    if edge_bool.size == 0 or L < min_run:
        return out
    for r in range(edge_bool.shape[0]):
        row = edge_bool[r]
        if int(row.sum()) < min_run:
            continue
        bridged = row.copy()
        if L >= 3:
            bridged[1:-1] |= row[:-2] & row[2:]
        for s, e in find_runs(bridged, min_run):
            out[s:e] = True
    return out
