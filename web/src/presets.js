/** Built-in e-ink device presets, optimal per-device defaults, and encoder configuration. */

export const WEBTOON_ASPECT_RATIO = 2.65;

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
  bezelSafeArea: false,
  bezelInsets: [0, 0, 0, 0],
  footerCornerPad: 0,
});

const LARGE_EINK_DEFAULTS = Object.freeze({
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
  gamma: 1.04,
  ditherStrength: 0.94,
  ditherThreshold: 128.0,
  panelGap: 10,
  marginPad: 2,
  targetZoom: 1.35,
  maxZoom: 2.25,
  bezelSafeArea: false,
  bezelInsets: [0, 0, 0, 0],
  footerCornerPad: 0,
});

export const DEVICE_PRESETS = [
  {
    id: "eego-a4",
    name: "EEGO A4 / A4 Lite",
    width: 552,
    height: 768,
    ppi: 238,
    note: '3.98" CrossPoint · Recessed Bezel',
    bezelInsets: [26, 12, 18, 12],
    footerCornerPad: 32,
    defaults: {
      ...CROSSPOINT_DEFAULTS,
      width: 552,
      height: 768,
      bezelSafeArea: true,
      bezelInsets: [26, 12, 18, 12],
      footerCornerPad: 32,
    },
  },
  {
    id: "xteink-x4",
    name: "Xteink X4",
    width: 480,
    height: 800,
    ppi: 219,
    note: '4.3" CrossPoint',
    bezelInsets: [0, 0, 0, 0],
    footerCornerPad: 0,
    defaults: { ...CROSSPOINT_DEFAULTS, width: 480, height: 800, bezelSafeArea: false },
  },
  {
    id: "xteink-x4-pro",
    name: "Xteink X4 Pro / Classic",
    width: 480,
    height: 800,
    ppi: 219,
    note: '4.3" CrossPoint · Recessed Bezel',
    bezelInsets: [10, 8, 4, 8],
    footerCornerPad: 0,
    defaults: {
      ...CROSSPOINT_DEFAULTS,
      width: 480,
      height: 800,
      bezelSafeArea: true,
      bezelInsets: [10, 8, 4, 8],
      footerCornerPad: 0,
    },
  },
  {
    id: "xteink-x3",
    name: "Xteink X3",
    width: 528,
    height: 792,
    ppi: 259,
    note: '3.7" CrossPoint',
    defaults: { ...CROSSPOINT_DEFAULTS, width: 528, height: 792 },
  },
  {
    id: "kindle-basic",
    name: 'Kindle 6"',
    width: 1072,
    height: 1448,
    ppi: 300,
    note: '6" Carta · Native Chrome',
    defaults: { ...LARGE_EINK_DEFAULTS, width: 1072, height: 1448, format: "epub" },
  },
  {
    id: "kobo-clara",
    name: "Kobo Clara",
    width: 1072,
    height: 1448,
    ppi: 300,
    note: '6" Carta HD · Native Chrome',
    defaults: { ...LARGE_EINK_DEFAULTS, width: 1072, height: 1448, format: "cbz" },
  },
  {
    id: "custom",
    name: "Custom Size…",
    width: 552,
    height: 768,
    ppi: null,
    note: "Manual W × H",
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
  return preset.defaults ? { ...preset.defaults } : null;
}
