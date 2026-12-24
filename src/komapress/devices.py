"""Built-in e-ink device presets for CrossPoint and general micro e-readers."""

from __future__ import annotations

from dataclasses import dataclass

from komapress.config import EncoderConfig


@dataclass(frozen=True, slots=True)
class DevicePreset:
    """Hardware screen profile for a target e-ink device."""

    slug: str
    name: str
    width: int
    height: int
    ppi: int
    notes: str = ""
    bezel_insets: tuple[int, int, int, int] = (0, 0, 0, 0)
    footer_corner_pad: int = 0

    def to_config(self, **overrides: object) -> EncoderConfig:
        """Build an EncoderConfig sized and bezel-inset for this device."""
        eff_w = overrides.get("width", self.width)
        eff_h = overrides.get("height", self.height)
        native_dims = (eff_w, eff_h) == (self.width, self.height)
        default_insets = self.bezel_insets if native_dims else (0, 0, 0, 0)
        default_corner = self.footer_corner_pad if native_dims else 0
        if "bezel_insets" in overrides and overrides["bezel_insets"] == (0, 0, 0, 0) and "footer_corner_pad" not in overrides:
            default_corner = 0
        defaults: dict[str, object] = {
            "width": self.width,
            "height": self.height,
            "bezel_insets": default_insets,
            "footer_corner_pad": default_corner,
        }
        defaults.update(overrides)
        return EncoderConfig(**defaults)  # type: ignore[arg-type]


DEVICE_PRESETS: dict[str, DevicePreset] = {
    "eego-a4": DevicePreset(
        slug="eego-a4",
        name="EEGO A4 / A4 Lite",
        width=552,
        height=768,
        ppi=238,
        notes='3.98" CrossPoint / Eegoread micro e-reader (recessed bezel + rounded corners)',
        # CrossPoint/Free-Ink BoardConfig viewableInsets={24, 8, 16, 8} + optical glass clearance,
        # bottomCornerRadius=40 -> 32px footer horizontal clearance keeps bar & page number 100% visible.
        bezel_insets=(26, 12, 18, 12),
        footer_corner_pad=32,
    ),
    "xteink-x4": DevicePreset(
        slug="xteink-x4",
        name="Xteink X4",
        width=480,
        height=800,
        ppi=219,
        notes='4.3" CrossPoint / Xteink X4',
    ),
    "xteink-x4-pro": DevicePreset(
        slug="xteink-x4-pro",
        name="Xteink X4 Pro / X4 Classic",
        width=480,
        height=800,
        ppi=219,
        notes='4.3" CrossPoint / Xteink X4 Pro (recessed bezel)',
        bezel_insets=(10, 8, 4, 8),
    ),
    "xteink-x3": DevicePreset(
        slug="xteink-x3",
        name="Xteink X3",
        width=528,
        height=792,
        ppi=259,
        notes='3.7" high-PPI CrossPoint / Xteink X3',
    ),
    "kindle-basic": DevicePreset(
        slug="kindle-basic",
        name="Kindle (6\" 300 PPI)",
        width=1072,
        height=1448,
        ppi=300,
        notes='6" standard e-ink panel (PNG/preview or custom viewer)',
    ),
    "kobo-clara": DevicePreset(
        slug="kobo-clara",
        name="Kobo Clara (6\" 300 PPI)",
        width=1072,
        height=1448,
        ppi=300,
        notes='6" Carta HD panel',
    ),
}


def get_device_preset(slug: str) -> DevicePreset:
    """Look up a device preset by slug (case-insensitive, accepts underscores)."""
    key = slug.strip().lower().replace("_", "-")
    if key not in DEVICE_PRESETS:
        valid = ", ".join(sorted(DEVICE_PRESETS))
        raise KeyError(f"Unknown device preset {slug!r}. Available presets: {valid}")
    return DEVICE_PRESETS[key]


def list_device_presets() -> list[DevicePreset]:
    """Return all built-in device presets in deterministic order."""
    return list(DEVICE_PRESETS.values())
