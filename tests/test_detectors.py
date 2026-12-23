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
