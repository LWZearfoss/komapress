"""Tests for pluggable PanelDetector protocol, registry, and pipeline integration."""

from __future__ import annotations

import pytest
from PIL import Image

from komapress.config import EncoderConfig
from komapress.detectors import (
    ClassicalPanelDetector,
    PanelDetector,
    get_detector,
    list_detectors,
    register_detector,
    unregister_detector,
)
from komapress.panels import PanelRegion
from komapress.xtc import encode_image_to_canvases
from tests.conftest import image_to_bytes


def test_detector_registry_and_custom_backend_pipeline() -> None:
    assert list_detectors() == ["classical"]
    det = get_detector("classical")
    assert isinstance(det, ClassicalPanelDetector)
    assert isinstance(det, PanelDetector)

    with pytest.raises(KeyError):
        get_detector("nonexistent_detector")
    with pytest.raises(ValueError):
        unregister_detector("classical")
    with pytest.raises(ValueError):
        register_detector("   ", lambda: det)

    calls: list[tuple[int, int]] = []

    class _HalfSplitDetector:
        def detect(self, gray: Image.Image, *, rtl: bool = True, target_w: int = 552, target_h: int = 768):
            del rtl, target_w, target_h
            W, H = gray.size
            calls.append((W, H))
            return [PanelRegion((0, 0, W, H // 2)), PanelRegion((0, H // 2, W, H))], 255

    assert isinstance(_HalfSplitDetector(), PanelDetector)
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
