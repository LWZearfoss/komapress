/** Built-in e-ink device presets, exact hardware bezel safe-area insets, and encoder defaults. */

const CROSSPOINT_DEFAULTS = Object.freeze({
  format: "xtc",
  bitDepth: 1,
  ditherMode: "hybrid_ostro",
  layoutMode: "smart_panels",
  landscapeRotation: "cw",
  splitSpreads: true,
  prunePageNumbers: true,
  diagonalPanels: true,
  splitWidePanels: false,
  skipBlankPages: true,
  progressBar: true,
  progressBarHeight: 4,
  pageNumbers: true,
  embedThumbnail: false,
  gamma: 1.06,
  ditherStrength: 0.94,
  ditherThreshold: 128.0,
  panelGap: 12,
  marginPad: 2,
  targetZoom: 1.48,
  maxZoom: 2.45,
  minSoloRatio: 0.61,
  bezelSafeArea: false,
  bezelInsets: [0, 0, 0, 0],
  footerCornerPad: 0,
});

const LARGE_EINK_BASE = Object.freeze({
  bitDepth: 1,
  ditherMode: "hybrid_ostro",
  layoutMode: "smart_panels",
  landscapeRotation: "cw",
  splitSpreads: true,
  prunePageNumbers: true,
  diagonalPanels: true,
  splitWidePanels: false,
  skipBlankPages: true,
  progressBar: false,
  progressBarHeight: 4,
  pageNumbers: false,
  embedThumbnail: false,
  ditherStrength: 0.94,
  ditherThreshold: 128.0,
  marginPad: 2,
  bezelSafeArea: false,
  bezelInsets: [0, 0, 0, 0],
  footerCornerPad: 0,
});

function makeCrosspointPreset(id, name, width, height, ppi, note, bezelInsets = [0, 0, 0, 0], footerCornerPad = 0) {
  const hasBezel = bezelInsets.some((v) => v > 0) || footerCornerPad > 0;
  return {
    id,
    group: "CrossPoint Readers",
    name,
    width,
    height,
    ppi,
    note,
    bezelInsets: bezelInsets.slice(),
    footerCornerPad,
    defaults: {
      ...CROSSPOINT_DEFAULTS,
      width,
      height,
      bezelSafeArea: hasBezel,
      bezelInsets: bezelInsets.slice(),
      footerCornerPad,
    },
  };
}

function makeLargePreset(group, id, name, width, height, ppi, note, format) {
  const widthIn = ppi > 0 ? width / ppi : 2.3;
  const tier = widthIn >= 4.6
    ? { targetZoom: 1.18, maxZoom: 1.75, minSoloRatio: 0.52, panelGap: 10, gamma: 1.04 }
    : widthIn >= 3.2
      ? { targetZoom: 1.32, maxZoom: 2.15, minSoloRatio: 0.56, panelGap: 10, gamma: 1.04 }
      : { targetZoom: 1.48, maxZoom: 2.45, minSoloRatio: 0.61, panelGap: 12, gamma: 1.06 };
  return {
    id,
    group,
    name,
    width,
    height,
    ppi,
    note,
    bezelInsets: [0, 0, 0, 0],
    footerCornerPad: 0,
    defaults: {
      ...LARGE_EINK_BASE,
      ...tier,
      width,
      height,
      format,
    },
  };
}

export const DEVICE_PRESETS = [
  // CrossPoint Readers (exact hardware viewableInsets & corner clearances from FreeInk SDK BoardConfig.h)
  makeCrosspointPreset("eego-a4", "EEGO A4 / A4 Lite", 552, 768, 238, '3.98" CrossPoint · Recessed Bezel', [24, 8, 16, 8], 40),
  makeCrosspointPreset("xteink-x4", "Xteink X4", 480, 800, 219, '4.3" CrossPoint', [9, 3, 3, 3], 0),
  makeCrosspointPreset("xteink-x4-pro", "Xteink X4 Pro / X4 Classic", 480, 800, 219, '4.3" CrossPoint · Recessed Bezel', [9, 7, 3, 7], 0),
  makeCrosspointPreset("xteink-x3", "Xteink X3", 528, 792, 259, '3.7" CrossPoint', [9, 3, 3, 3], 0),
  makeCrosspointPreset("metalio-eink4-plus", "Metalio E-Ink4 Plus", 684, 1216, 300, '4.7" CrossPoint · Bottom Bezel', [2, 2, 12, 2], 0),
  makeCrosspointPreset("metalio-eink4", "Metalio E-Ink4", 480, 800, 233, '3.97" CrossPoint', [9, 3, 3, 3], 0),
  makeCrosspointPreset("m5stack-papermono", "M5Stack PaperMono", 480, 800, 233, '3.97" CrossPoint · Recessed Bezel', [9, 7, 3, 7], 0),
  makeCrosspointPreset("m5paper", "M5Paper / M5PaperS3", 540, 960, 235, '4.7" CrossPoint', [9, 3, 3, 3], 0),
  makeCrosspointPreset("lilygo-t5s3", "LilyGo T5 E-Paper S3 Pro", 540, 960, 235, '4.7" CrossPoint · Side Bezel', [9, 8, 3, 8], 0),
  makeCrosspointPreset("waveshare-397", 'Waveshare 3.97" / Sticky / Picco', 480, 800, 233, '3.97" CrossPoint', [9, 3, 3, 3], 0),
  makeCrosspointPreset("onepage", "OnePage", 480, 800, 233, '3.97" CrossPoint · Full Frame', [0, 0, 0, 0], 0),

  // Kindle
  makeLargePreset("Kindle", "kindle-basic", 'Kindle 6" (Basic)', 1072, 1448, 300, '6" Carta · Native Chrome', "epub"),
  makeLargePreset("Kindle", "kindle-paperwhite", 'Kindle Paperwhite 6.8" (11th Gen)', 1236, 1648, 300, '6.8" Carta 1200 · Native Chrome', "epub"),
  makeLargePreset("Kindle", "kindle-paperwhite-12", 'Kindle Paperwhite 7" / Oasis / Colorsoft', 1264, 1680, 300, '7" Carta 1300 · Native Chrome', "epub"),
  makeLargePreset("Kindle", "kindle-scribe", 'Kindle Scribe 10.2"', 1860, 2480, 300, '10.2" Carta · Native Chrome', "epub"),

  // Kobo
  makeLargePreset("Kobo", "kobo-clara", 'Kobo Clara BW / 2E / Colour (6")', 1072, 1448, 300, '6" Carta · Native Chrome', "cbz"),
  makeLargePreset("Kobo", "kobo-libra", 'Kobo Libra 2 / Colour (7")', 1264, 1680, 300, '7" Carta · Native Chrome', "cbz"),
  makeLargePreset("Kobo", "kobo-sage", 'Kobo Sage (8")', 1440, 1920, 300, '8" Carta 1200 · Native Chrome', "cbz"),
  makeLargePreset("Kobo", "kobo-elipsa", 'Kobo Elipsa 2E (10.3")', 1404, 1872, 227, '10.3" Carta · Native Chrome', "cbz"),

  // BOOX, PocketBook & reMarkable
  makeLargePreset("BOOX, PocketBook & reMarkable", "boox-palma", 'BOOX Palma / Palma 2 (6.13")', 824, 1648, 300, '6.13" Mobile Carta', "cbz"),
  makeLargePreset("BOOX, PocketBook & reMarkable", "boox-page", 'BOOX Page / Go 7 / Leaf 2 (7")', 1264, 1680, 300, '7" Carta 1200', "cbz"),
  makeLargePreset("BOOX, PocketBook & reMarkable", "boox-go-103", 'BOOX Go 10.3 / Note Air4 C (10.3")', 1860, 2480, 300, '10.3" Carta 1200', "cbz"),
  makeLargePreset("BOOX, PocketBook & reMarkable", "pocketbook-era", 'PocketBook Era (7")', 1264, 1680, 300, '7" Carta 1200', "cbz"),
  makeLargePreset("BOOX, PocketBook & reMarkable", "pocketbook-inkpad-4", 'PocketBook InkPad 4 (7.8")', 1404, 1872, 300, '7.8" Carta 1200', "cbz"),
  makeLargePreset("BOOX, PocketBook & reMarkable", "remarkable-2", 'reMarkable 2 (10.3")', 1404, 1872, 226, '10.3" Canvas', "cbz"),
  makeLargePreset("BOOX, PocketBook & reMarkable", "remarkable-paper-pro", 'reMarkable Paper Pro (11.8")', 1620, 2160, 229, '11.8" Gallery 3', "cbz"),

  // Custom
  {
    id: "custom",
    group: "Custom",
    name: "Custom Size & Insets…",
    width: 552,
    height: 768,
    ppi: null,
    note: "Manual W × H & Bezel Insets",
    bezelInsets: [0, 0, 0, 0],
    footerCornerPad: 0,
    defaults: null,
  },
];

export const FORMAT_LABELS = Object.freeze({
  xtc: "1-bit XTC",
  xtch: "2-bit XTCH",
  epub: "EPUB 3.0",
  cbz: "Grayscale CBZ",
});

export const DEFAULT_CONFIG = {
  device: "eego-a4",
  ...DEVICE_PRESETS[0].defaults,
  rtl: true,
  title: "",
  author: "",
  publisher: "",
  language: "en",
};

export function getPreset(id) {
  return DEVICE_PRESETS.find((p) => p.id === id) || DEVICE_PRESETS[0];
}

/** Return optimal defaults for a named device preset (or null for custom). */
export function getPresetDefaults(id) {
  const preset = getPreset(id);
  return preset.defaults ? { ...preset.defaults, bezelInsets: preset.defaults.bezelInsets.slice() } : null;
}
