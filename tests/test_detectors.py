"""Tests for pluggable PanelDetector registry and ONNX neural panel detector decoding."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from PIL import Image

from komapress.config import EncoderConfig
from komapress.detectors import (
    ClassicalPanelDetector,
    OnnxPanelDetector,
    _decode_onnx_boxes,
    get_detector,
    list_detectors,
    register_detector,
    unregister_detector,
)
from komapress.panels import PanelRegion
from komapress.xtc import encode_image_to_canvases
from tests.conftest import image_to_bytes


def test_detector_registry_and_custom_backend_pipeline():
    assert "classical" in list_detectors() and "onnx" in list_detectors()
    assert isinstance(get_detector("classical"), ClassicalPanelDetector)

    with pytest.raises(KeyError):
        get_detector("nonexistent_detector")
    with pytest.raises(ValueError):
        unregister_detector("classical")

    calls: list[tuple[int, int]] = []

    class _HalfSplitDetector:
        def detect(self, gray: Image.Image, *, rtl: bool = True, target_w: int = 552, target_h: int = 768):
            del rtl, target_w, target_h
            W, H = gray.size
            calls.append((W, H))
            return [PanelRegion((0, 0, W, H // 2)), PanelRegion((0, H // 2, W, H))], 255

    register_detector("test_half_split", lambda: _HalfSplitDetector())
    try:
        assert "test_half_split" in list_detectors()
        im = Image.new("L", (600, 900), 180)
        cfg = EncoderConfig(width=300, height=400, detector="test_half_split", auto_deskew=False)
        canvases = encode_image_to_canvases(image_to_bytes(im, "PNG"), cfg)
        assert len(calls) == 1
        assert len(canvases) >= 1
    finally:
        unregister_detector("test_half_split")
        assert "test_half_split" not in list_detectors()


@pytest.mark.parametrize("tensor_mode", ["yolov8", "prenms", "yolov5"])
def test_onnx_panel_detector_mock_session_and_nms(tensor_mode: str):
    """OnnxPanelDetector decodes YOLOv8, YOLOv5, and pre-NMS outputs with NMS & RTL/LTR ordering."""
    class _FakeInput:
        name = "images"
        shape = [1, 3, 640, 640]

    class _FakeSession:
        def get_inputs(self) -> list[Any]:
            return [_FakeInput()]

        def run(self, _out_names: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            inp = feed["images"]
            assert inp.shape == (1, 3, 640, 640) and inp.dtype == np.float32
            if tensor_mode == "prenms":
                out = np.array([[[
                    120, 60, 300, 580, 0.92, 0,
                    124, 64, 298, 576, 0.70, 0,
                    340, 60, 520, 580, 0.88, 0,
                    150, 100, 200, 150, 0.20, 0,
                ]]], dtype=np.float32).reshape(1, 4, 6)
                return [out]
            if tensor_mode == "yolov8":
                cols = np.array([
                    [210, 320, 180, 520, 0.92],
                    [211, 320, 174, 512, 0.70],
                    [430, 320, 180, 520, 0.88],
                    [175, 125, 50, 50, 0.20],
                    [100, 100, 20, 20, 0.05],
                    [200, 200, 20, 20, 0.04],
                    [300, 300, 20, 20, 0.03],
                    [400, 400, 20, 20, 0.02],
                ], dtype=np.float32).T[None, :, :]
                return [cols]
            rows = np.array([[
                [210, 320, 180, 520, 0.95, 0.95],
                [211, 320, 174, 512, 0.80, 0.85],
                [430, 320, 180, 520, 0.92, 0.95],
                [175, 125, 50, 50, 0.30, 0.50],
            ]], dtype=np.float32)
            return [rows]

    det = OnnxPanelDetector("unused.onnx", session=_FakeSession())
    page = Image.new("L", (800, 1200), 255)
    regs_rtl, bg = det.detect(page, rtl=True)
    regs_ltr, _ = det.detect(page, rtl=False)
    assert bg == 255
    assert len(regs_rtl) == 2 and len(regs_ltr) == 2
    assert regs_rtl[0].box[0] > regs_rtl[1].box[0]
    assert regs_ltr[0].box[0] < regs_ltr[1].box[0]

    with pytest.raises(FileNotFoundError):
        OnnxPanelDetector("/nonexistent/does_not_exist.onnx")


def test_onnx_adversarial_nan_class_filter_auto_formats_and_nonsquare():
    """ONNX decoder rejects NaN/Inf, honors out-of-range class IDs, handles auto edge cases & non-square inputs."""
    class _NanSession:
        def get_inputs(self):
            return [type("Inp", (), {"name": "x", "shape": [1, 3, 640, 480]})()]

        def run(self, _o, feed):
            assert feed["x"].shape == (1, 3, 640, 480)
            return [np.array([[
                [float("nan"), 60, 300, 580, 0.92, 0],
                [10, float("inf"), 300, 580, 0.92, 0],
                [10, 60, 300, 580, float("inf"), 0],
            ]], dtype=np.float32)]

    det = OnnxPanelDetector("unused.onnx", output_format="xyxy", session=_NanSession())
    assert (det.input_h, det.input_w) == (640, 480)
    regs, _ = det.detect(Image.new("L", (800, 1200), 255))
    assert len(regs) == 1

    with pytest.raises(ValueError, match="input_size"):
        OnnxPanelDetector("unused.onnx", input_size=0, session=_NanSession())

    y8 = np.zeros((1, 6, 10), dtype=np.float32)
    y8[0, :, 0] = [200, 200, 100, 100, 0.95, 0.02]
    b8, _ = _decode_onnx_boxes(y8, score_threshold=0.4, panel_class_id=5, output_format="yolov8")
    assert len(b8) == 0

    y5 = np.array([[[200, 200, 100, 100, 0.95, 0.90, 0.05]]], dtype=np.float32)
    b5, _ = _decode_onnx_boxes(y5, score_threshold=0.4, panel_class_id=5, output_format="yolov5")
    assert len(b5) == 0

    y5_sat = np.array([[[100, 100, 200, 200, 0.95, 1.0]]], dtype=np.float32)
    bs, _ = _decode_onnx_boxes(y5_sat, score_threshold=0.4, panel_class_id=0, output_format="auto")
    assert len(bs) == 1 and np.allclose(bs[0], [0, 0, 200, 200])

    xyxy_pad = np.array([[
        [120, 60, 300, 580, 0.92, 0],
        [340, 60, 520, 580, 0.88, 0],
        [100, 100, 99, 100, 0.0, 0],
    ]], dtype=np.float32)
    bp, _ = _decode_onnx_boxes(xyxy_pad, score_threshold=0.4, panel_class_id=0, output_format="auto")
    assert len(bp) == 2

    y8_sq = np.zeros((1, 6, 6), dtype=np.float32)
    y8_sq[0, :, 0] = [200, 300, 150, 200, 0.92, 0.05]
    bsq, _ = _decode_onnx_boxes(y8_sq, score_threshold=0.4, panel_class_id=0, output_format="auto")
    assert len(bsq) == 1


def test_onnx_detr_magi_multi_output_and_overlap_exclusion_masking():
    """OnnxPanelDetector decodes DETR/Magi-style (logits, pred_boxes) AND attaches exact Jordan-curve overlap masks."""
    from PIL import ImageDraw

    W, H = 1000, 1400
    im = Image.new("L", (W, H), 255)
    dr = ImageDraw.Draw(im)
    # Stepped left panel + overlapping top-right panel with protruding speech bubble
    dr.polygon([(20, 20), (560, 20), (560, 520), (625, 520), (625, 1360), (20, 1360)], fill=170, outline=10)
    dr.line([(20, 20), (560, 20), (560, 520), (625, 520), (625, 1360), (20, 1360), (20, 20)], fill=10, width=5)
    dr.rectangle([620, 20, 980, 490], fill=185, outline=10, width=5)
    dr.ellipse([578, 140, 675, 360], fill=255, outline=10, width=4)
    dr.rectangle([598, 220, 622, 280], fill=15)

    # Letterbox transform for 640x640 input: scale=640/1400, nw=457, pad_x=91, pad_y=0
    scale = 640.0 / float(H)
    pad_x = (640 - int(round(W * scale))) // 2

    def _to_norm_cxcywh(x0: int, y0: int, x1: int, y1: int) -> list[float]:
        lx0, lx1 = x0 * scale + pad_x, x1 * scale + pad_x
        ly0, ly1 = y0 * scale, y1 * scale
        return [
            0.5 * (lx0 + lx1) / 640.0,
            0.5 * (ly0 + ly1) / 640.0,
            (lx1 - lx0) / 640.0,
            (ly1 - ly0) / 640.0,
        ]

    class _FakeDetrSession:
        def get_inputs(self) -> list[Any]:
            return [type("Inp", (), {"name": "pixel_values", "shape": [1, 3, 640, 640]})()]

        def run(self, _o: Any, _feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            # Magi / DETR multi-output: (1, N, C) raw logits + (1, N, 4) normalized cxcywh
            logits = np.array([[[3.2, -4.0], [2.8, -3.5], [-4.0, 2.5]]], dtype=np.float32)
            boxes = np.array([[
                _to_norm_cxcywh(20, 20, 625, 1360),
                _to_norm_cxcywh(578, 20, 980, 490),
                _to_norm_cxcywh(100, 100, 200, 200),
            ]], dtype=np.float32)
            return [logits, boxes]

    det = OnnxPanelDetector("unused_magi.onnx", panel_class_id=0, output_format="detr", session=_FakeDetrSession())
    regs, bg = det.detect(im, rtl=True)
    assert bg == 255 and len(regs) == 2
    # RTL ordering puts top-right panel first, stepped left panel second
    assert regs[0].box[2] > 900 and regs[1].box[0] < 40
    # Post-processing automatically attached exact 2D CC overlap exclusion mask to left panel!
    assert regs[1].mask is not None, "DETR/ONNX detector failed to attach Jordan-curve overlap mask!"


def test_detr_width4_validation_4class_probs_output_names_and_oob_class():
    """Regression suite for DETR / Magi ONNX decoder edge cases:
    (1) Neither output width 4 returns empty (never bogus (K, 6) boxes) so `auto` falls back cleanly,
    (2) 4-class probability tensor + normalized boxes in [0, 1] keeps canonical `(logits, pred_boxes)` order
        and respects ONNX output names (`pred_boxes` vs `logits`),
    (3) Out-of-range `panel_class_id` returns empty (matching YOLOv8/YOLOv5 contract)."""
    from komapress.detectors import _decode_detr_outputs

    # (1) Two (1, N, 6) tensors -> neither has width 4 -> MUST return empty (0, 4)
    bad0 = np.ones((1, 3, 6), dtype=np.float32) * 0.9
    bad1 = np.ones((1, 3, 6), dtype=np.float32) * 0.8
    b_bad, s_bad = _decode_detr_outputs([bad0, bad1], in_w=640, in_h=640, score_threshold=0.5, panel_class_id=0)
    assert b_bad.shape == (0, 4) and s_bad.shape == (0,)

    # (2a) 4-class sigmoid probabilities in [0, 1] + normalized cxcywh boxes in [0, 1] (no output names)
    probs4 = np.array([[[0.95, 0.02, 0.01, 0.02], [0.05, 0.90, 0.02, 0.03]]], dtype=np.float32)
    boxes4 = np.array([[[0.25, 0.50, 0.40, 0.80], [0.75, 0.50, 0.40, 0.80]]], dtype=np.float32)
    b4, s4 = _decode_detr_outputs([probs4, boxes4], in_w=640, in_h=640, score_threshold=0.5, panel_class_id=0)
    assert b4.shape == (1, 4) and s4.shape == (1,)
    assert abs(float(s4[0]) - 0.95) < 1e-4
    assert np.allclose(b4[0], [32.0, 64.0, 288.0, 576.0], atol=1e-2)

    # (2b) Swapped order with explicit ONNX output names (`pred_boxes`, `scores`)
    b4s, s4s = _decode_detr_outputs(
        [boxes4, probs4],
        in_w=640,
        in_h=640,
        score_threshold=0.5,
        panel_class_id=0,
        output_names=("pred_boxes", "class_scores"),
    )
    assert b4s.shape == (1, 4) and abs(float(s4s[0]) - 0.95) < 1e-4
    assert np.allclose(b4s[0], [32.0, 64.0, 288.0, 576.0], atol=1e-2)

    # (2c) All-positive 4-class raw logits (max > 1.5) + normalized [0, 1] boxes MUST NOT swap!
    pos_logits4 = np.array([[[2.5, 0.3, 0.2, 0.1], [0.2, 3.0, 0.1, 0.4]]], dtype=np.float32)
    b4p, s4p = _decode_detr_outputs([pos_logits4, boxes4], in_w=640, in_h=640, score_threshold=0.7, panel_class_id=0)
    assert b4p.shape == (1, 4) and abs(float(s4p[0]) - (1.0 / (1.0 + np.exp(-2.5)))) < 1e-4
    assert np.allclose(b4p[0], [32.0, 64.0, 288.0, 576.0], atol=1e-2)

    # (3) Out-of-range `panel_class_id` MUST return empty instead of falling back to max across all classes
    b_oob, s_oob = _decode_detr_outputs(
        [probs4, boxes4], in_w=640, in_h=640, score_threshold=0.5, panel_class_id=5
    )
    assert b_oob.shape == (0, 4) and s_oob.shape == (0,)
    b_neg, s_neg = _decode_detr_outputs(
        [probs4, boxes4], in_w=640, in_h=640, score_threshold=0.5, panel_class_id=-1
    )
    assert b_neg.shape == (0, 4) and s_neg.shape == (0,)
