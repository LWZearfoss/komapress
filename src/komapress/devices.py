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

    def to_config(self, **overrides: object) -> EncoderConfig:
        """Build an EncoderConfig sized for this device."""
        return EncoderConfig(width=self.width, height=self.height, **overrides)  # type: ignore[arg-type]


DEVICE_PRESETS: dict[str, DevicePreset] = {
    "eego-a4": DevicePreset(
        slug="eego-a4",
        name="EEGO A4 / A4 Lite",
        width=552,
        height=768,
        ppi=238,
        notes='3.98" CrossPoint / Eegoread micro e-reader',
    ),
    "xteink-x4": DevicePreset(
        slug="xteink-x4",
        name="Xteink X4 / X4 Pro",
        width=480,
        height=800,
        ppi=219,
        notes='4.3" CrossPoint / Xteink X4 series',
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
