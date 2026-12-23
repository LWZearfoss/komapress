"""Pluggable panel detector protocol, registry, classical backend, and optional ONNX backend."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from PIL import Image

from komapress.config import DEFAULT_HEIGHT, DEFAULT_WIDTH
from komapress.panels import PanelRegion, _order_boxes, detect_panel_regions, infer_canvas_bg


@runtime_checkable
class PanelDetector(Protocol):
    """Protocol implemented by every pluggable panel detection backend."""

    def detect(
        self,
        gray: Image.Image,
        *,
        rtl: bool = True,
        target_w: int = DEFAULT_WIDTH,
        target_h: int = DEFAULT_HEIGHT,
    ) -> tuple[list[PanelRegion], int]:
        """Return `(ordered_panel_regions, canvas_bg_gray)` for a grayscale comic/manga page."""
        ...


class ClassicalPanelDetector:
    """Default zero-dependency classical panel detector (XY-cut + 8-CC + diagonal polygon masking)."""

    def __init__(
        self,
        *,
        diagonal_panels: bool = True,
        split_wide_panels: bool = False,
    ) -> None:
        self.diagonal_panels = diagonal_panels
        self.split_wide_panels = split_wide_panels

    def detect(
        self,
        gray: Image.Image,
        *,
        rtl: bool = True,
        target_w: int = DEFAULT_WIDTH,
        target_h: int = DEFAULT_HEIGHT,
    ) -> tuple[list[PanelRegion], int]:
        return detect_panel_regions(
            gray,
            rtl=rtl,
            target_w=target_w,
            target_h=target_h,
            diagonal_panels=self.diagonal_panels,
            split_wide_panels=self.split_wide_panels,
        )


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Pure-NumPy greedy Non-Maximum Suppression over `(N, 4)` `[x0, y0, x1, y1]` boxes."""
    if boxes.shape[0] == 0:
        return []
    order = np.argsort(-scores)
    x0 = boxes[:, 0]
    y0 = boxes[:, 1]
    x1 = boxes[:, 2]
    y1 = boxes[:, 3]
    areas = np.maximum(0.0, x1 - x0) * np.maximum(0.0, y1 - y0)
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        ix0 = np.maximum(x0[i], x0[rest])
        iy0 = np.maximum(y0[i], y0[rest])
        ix1 = np.minimum(x1[i], x1[rest])
        iy1 = np.minimum(y1[i], y1[rest])
        inter = np.maximum(0.0, ix1 - ix0) * np.maximum(0.0, iy1 - iy0)
        union = areas[i] + areas[rest] - inter
        safe_union = np.where(union > 0.0, union, 1.0)
        iou = np.where(union > 0.0, inter / safe_union, 0.0)
        order = rest[iou <= iou_threshold]
    return keep


OnnxOutputFormat = Literal["auto", "yolov8", "yolov5", "xyxy"]


def _decode_onnx_boxes(
    raw_out: np.ndarray,
    *,
    score_threshold: float,
    panel_class_id: int | None,
    output_format: OnnxOutputFormat = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize common YOLO / ONNX detection output tensors into `(N, 4)` xyxy + `(N,)` scores.

    Supports:
    - `xyxy`: `(N, 6)` or `(1, N, 6)` pre-NMS `[x0, y0, x1, y1, score, class_id]`
    - `yolov8`: `(1, 4+C, N)` YOLOv8/v11 `[cx, cy, w, h, cls0, ...]`
    - `yolov5`: `(1, N, 5+C)` YOLOv5 `[cx, cy, w, h, obj_conf, cls0, ...]`
    """
    empty_b = np.empty((0, 4), dtype=np.float32)
    empty_s = np.empty((0,), dtype=np.float32)

    arr = np.asarray(raw_out, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return empty_b, empty_s

    fmt = output_format
    if fmt == "auto":
        is_xyxy_like = False
        if arr.shape[1] == 6:
            # Evaluate heuristic ONLY on active finite rows so padded zero-score rows never misclassify!
            finite_r = np.isfinite(arr).all(axis=1)
            active = arr[finite_r & (arr[:, 4] > 1e-4)]
            if active.shape[0] > 0:
                valid_xyxy = bool((active[:, 2] > active[:, 0]).all() and (active[:, 3] > active[:, 1]).all())
                int_cls = bool(np.allclose(active[:, 5], np.round(active[:, 5]), atol=1e-4))
                # Distinguish pre-NMS xyxy (0-indexed class IDs) from saturated 1-class YOLOv5 (cls0 == 1.0)
                cls_looks_id = bool(
                    (active[:, 5] == 0.0).any()
                    or active[:, 5].max() > 1.0 + 1e-4
                    or (panel_class_id is not None and panel_class_id >= 1)
                )
                is_xyxy_like = valid_xyxy and int_cls and cls_looks_id

        if is_xyxy_like:
            fmt = "xyxy"
        elif arr.shape[0] < arr.shape[1] and arr.shape[0] >= 5:
            fmt = "yolov8"
        elif (
            arr.shape[0] == arr.shape[1]
            and arr.shape[0] >= 5
            and np.isfinite(arr).all()
            and float(arr[:4, :].max()) > 2.0
            and float(arr[4:, :].max()) <= 1.0 + 1e-4
            and float(arr[4:, :].min()) >= -1e-4
        ):
            # Square (4+C, 4+C) YOLOv8 tensor (e.g. (6, 6)): first 4 rows are pixel coords, rest are probs
            fmt = "yolov8"
        elif arr.shape[1] >= 5:
            fmt = "yolov5"
        else:
            return empty_b, empty_s

    if fmt == "xyxy" and arr.shape[1] >= 6:
        finite = np.isfinite(arr[:, :6]).all(axis=1)
        arr_f = arr[finite]
        if arr_f.shape[0] == 0:
            return empty_b, empty_s
        boxes = arr_f[:, :4]
        scores = arr_f[:, 4]
        cls_ids = np.rint(arr_f[:, 5]).astype(np.int32)
        mask = (scores >= score_threshold) & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        if panel_class_id is not None:
            mask &= cls_ids == panel_class_id
        return boxes[mask], scores[mask]

    if fmt == "yolov8" and arr.shape[0] >= 5:
        rows = arr.T  # -> (N, 4+C)
        cls_scores = rows[:, 4:]
        if panel_class_id is not None:
            if not (0 <= panel_class_id < cls_scores.shape[1]):
                return empty_b, empty_s
            scores = cls_scores[:, panel_class_id]
        else:
            scores = cls_scores.max(axis=1)
        finite = np.isfinite(rows[:, :4]).all(axis=1) & np.isfinite(scores)
        rows = rows[finite]
        scores = scores[finite]
        if rows.shape[0] == 0:
            return empty_b, empty_s
        cx, cy, bw, bh = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
        boxes = np.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], axis=1)
        mask = (scores >= score_threshold) & (bw > 0.0) & (bh > 0.0) & np.isfinite(boxes).all(axis=1)
        return boxes[mask], scores[mask]

    if fmt == "yolov5" and arr.shape[1] >= 5:
        obj = arr[:, 4]
        if arr.shape[1] > 5:
            cls_scores = arr[:, 5:]
            if panel_class_id is not None:
                if not (0 <= panel_class_id < cls_scores.shape[1]):
                    return empty_b, empty_s
                scores = obj * cls_scores[:, panel_class_id]
            else:
                scores = obj * cls_scores.max(axis=1)
        else:
            if panel_class_id is not None and panel_class_id != 0:
                return empty_b, empty_s
            scores = obj
        finite = np.isfinite(arr[:, :4]).all(axis=1) & np.isfinite(scores)
        arr_f = arr[finite]
        scores = scores[finite]
        if arr_f.shape[0] == 0:
            return empty_b, empty_s
        cx, cy, bw, bh = arr_f[:, 0], arr_f[:, 1], arr_f[:, 2], arr_f[:, 3]
        boxes = np.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], axis=1)
        mask = (scores >= score_threshold) & (bw > 0.0) & (bh > 0.0) & np.isfinite(boxes).all(axis=1)
        return boxes[mask], scores[mask]

    return empty_b, empty_s


class OnnxPanelDetector:
    """Optional ONNX Runtime neural panel detector (e.g. YOLOv8/v11 manga-panel models).

    Requires `onnxruntime` (`pip install 'komapress[onnx]'`). Falls back cleanly to full-page
    when fewer than 2 valid panels are detected, and sorts detected boxes using komapress's
    topological RTL/LTR reading-order algorithm.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        score_threshold: float = 0.45,
        iou_threshold: float = 0.45,
        input_size: int | tuple[int, int] = 640,
        panel_class_id: int | None = None,
        output_format: OnnxOutputFormat = "auto",
        session: Any | None = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path else None
        self.score_threshold = float(score_threshold)
        self.iou_threshold = float(iou_threshold)
        if isinstance(input_size, tuple):
            ih, iw = int(input_size[0]), int(input_size[1])
        else:
            ih = iw = int(input_size)
        if ih <= 0 or iw <= 0:
            raise ValueError(f"input_size dimensions must be > 0, got {(ih, iw)}")
        self.input_h = ih
        self.input_w = iw
        self.input_size = max(ih, iw)
        self.panel_class_id = panel_class_id
        self.output_format: OnnxOutputFormat = output_format

        if session is not None:
            self._session = session
        else:
            if self.model_path is None or not self.model_path.is_file():
                raise FileNotFoundError(
                    f"ONNX panel detector model not found: {self.model_path!r} (pass --model /path/to/model.onnx)"
                )
            try:
                import onnxruntime as ort  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "ONNX panel detector requires onnxruntime: pip install 'komapress[onnx]'"
                ) from exc
            self._session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])

        inp = self._session.get_inputs()[0]
        self._input_name: str = inp.name
        shape = getattr(inp, "shape", None)
        if shape and len(shape) == 4:
            if isinstance(shape[2], int) and shape[2] > 0:
                self.input_h = int(shape[2])
            if isinstance(shape[3], int) and shape[3] > 0:
                self.input_w = int(shape[3])
            self.input_size = max(self.input_h, self.input_w)

    def _preprocess(self, gray: Image.Image) -> tuple[np.ndarray, float, int, int]:
        W, H = gray.size
        in_w, in_h = self.input_w, self.input_h
        scale = min(in_w / float(max(1, W)), in_h / float(max(1, H)))
        nw = max(1, int(round(W * scale)))
        nh = max(1, int(round(H * scale)))
        pad_x = (in_w - nw) // 2
        pad_y = (in_h - nh) // 2

        resized = gray.resize((nw, nh), Image.Resampling.BILINEAR)
        letter = Image.new("L", (in_w, in_h), 114)
        letter.paste(resized, (pad_x, pad_y))
        arr = np.asarray(letter, dtype=np.float32) * (1.0 / 255.0)
        # Standard RGB NCHW tensor (1, 3, input_h, input_w)
        tensor = np.broadcast_to(arr[None, None, :, :], (1, 3, in_h, in_w)).copy()
        return tensor, scale, pad_x, pad_y

    def detect(
        self,
        gray: Image.Image,
        *,
        rtl: bool = True,
        target_w: int = DEFAULT_WIDTH,
        target_h: int = DEFAULT_HEIGHT,
    ) -> tuple[list[PanelRegion], int]:
        del target_w, target_h  # reading order & crop bounds depend on source page geometry
        W, H = gray.size
        g = np.asarray(gray, dtype=np.uint8)
        bg_val = infer_canvas_bg(g)
        if W < 64 or H < 64:
            return [PanelRegion((0, 0, W, H))], bg_val

        tensor, scale, pad_x, pad_y = self._preprocess(gray)
        outputs = self._session.run(None, {self._input_name: tensor})
        if not outputs:
            return [PanelRegion((0, 0, W, H))], bg_val

        raw_boxes, raw_scores = _decode_onnx_boxes(
            outputs[0],
            score_threshold=self.score_threshold,
            panel_class_id=self.panel_class_id,
            output_format=self.output_format,
        )
        if raw_boxes.shape[0] == 0:
            return [PanelRegion((0, 0, W, H))], bg_val

        keep = _nms_xyxy(raw_boxes, raw_scores, self.iou_threshold)
        page_area = float(W * H)
        min_side = max(32, int(round(min(W, H) * 0.05)))
        boxes: list[list[int]] = []
        for idx in keep:
            bx0 = max(0, min(W, int(round((float(raw_boxes[idx, 0]) - pad_x) / scale))))
            by0 = max(0, min(H, int(round((float(raw_boxes[idx, 1]) - pad_y) / scale))))
            bx1 = max(0, min(W, int(round((float(raw_boxes[idx, 2]) - pad_x) / scale))))
            by1 = max(0, min(H, int(round((float(raw_boxes[idx, 3]) - pad_y) / scale))))
            bw, bh = bx1 - bx0, by1 - by0
            if min(bw, bh) >= min_side and (bw * bh) / page_area >= 0.018:
                boxes.append([bx0, by0, bx1, by1])

        if len(boxes) < 2:
            return [PanelRegion((0, 0, W, H))], bg_val

        tol = max(6, int(round(0.012 * max(W, H))))
        ordered = _order_boxes(boxes, rtl=rtl, tol=tol)
        return [PanelRegion((b[0], b[1], b[2], b[3])) for b in ordered], bg_val


DetectorFactory = Callable[..., PanelDetector]

_DETECTOR_REGISTRY: dict[str, DetectorFactory] = {
    "classical": ClassicalPanelDetector,
    "onnx": OnnxPanelDetector,
}


def register_detector(name: str, factory: DetectorFactory) -> None:
    """Register a custom panel detector backend by lowercase slug name."""
    key = name.strip().lower()
    if not key:
        raise ValueError("Detector name must be a non-empty string")
    _DETECTOR_REGISTRY[key] = factory


def unregister_detector(name: str) -> None:
    """Remove a previously registered custom panel detector (cannot remove built-ins)."""
    key = name.strip().lower()
    if key in ("classical", "onnx"):
        raise ValueError(f"Cannot unregister built-in detector: {key!r}")
    _DETECTOR_REGISTRY.pop(key, None)


def list_detectors() -> list[str]:
    """Return sorted list of registered panel detector backend names."""
    return sorted(_DETECTOR_REGISTRY.keys())


def get_detector(name: str = "classical", **kwargs: Any) -> PanelDetector:
    """Instantiate a registered panel detector backend by name."""
    key = name.strip().lower()
    factory = _DETECTOR_REGISTRY.get(key)
    if factory is None:
        avail = ", ".join(list_detectors())
        raise KeyError(f"Unknown panel detector {name!r}. Available: {avail}")
    return factory(**kwargs)
