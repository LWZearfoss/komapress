"""Pluggable panel detector protocol, registry, and zero-dependency classical backend."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from PIL import Image

from komapress.config import DEFAULT_HEIGHT, DEFAULT_WIDTH
from komapress.panels import PanelRegion, detect_panel_regions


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


DetectorFactory = Callable[..., PanelDetector]

_DETECTOR_REGISTRY: dict[str, DetectorFactory] = {
    "classical": ClassicalPanelDetector,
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
    if key == "classical":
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
