/** Built-in e-ink device presets and default encoder configuration. */

export const DEVICE_PRESETS = [
  { id: "eego-a4", name: "EEGO A4 / A4 Lite", width: 552, height: 768, ppi: 238, note: '3.98" CrossPoint' },
  { id: "xteink-x4", name: "Xteink X4 / X4 Pro", width: 480, height: 800, ppi: 219, note: '4.3" CrossPoint' },
  { id: "xteink-x3", name: "Xteink X3", width: 528, height: 792, ppi: 259, note: '3.7" CrossPoint' },
  { id: "kindle-basic", name: "Kindle 6\" (300 PPI)", width: 1072, height: 1448, ppi: 300, note: '6" Carta' },
  { id: "kobo-clara", name: "Kobo Clara (300 PPI)", width: 1072, height: 1448, ppi: 300, note: '6" Carta HD' },
  { id: "custom", name: "Custom Dimensions", width: 552, height: 768, ppi: 238, note: "Manual W × H" },
];

export const DEFAULT_CONFIG = {
  device: "eego-a4",
  width: 552,
  height: 768,
  format: "xtc", // "xtc" | "xtch" | "cbz" | "epub"
  bitDepth: 1, // 1 (XTG) | 2 (XTH)
  layoutMode: "smart_panels", // "smart_panels" | "whole" | "landscape_halves"
  landscapeRotation: "cw", // "cw" | "ccw"
  ditherMode: "hybrid_ostro", // "hybrid_ostro" | "hybrid" | "ostromoukhov" | "floyd" | "atkinson"
  rtl: true,
  splitSpreads: true,
  prunePageNumbers: true,
  diagonalPanels: true,
  splitWidePanels: false,
  skipBlankPages: false,
  progressBar: false,
  progressBarHeight: 4,
  pageNumbers: false,
  embedThumbnail: false,
  gamma: 1.06,
  ditherStrength: 0.94,
  ditherThreshold: 128.0,
  panelGap: 6,
  marginPad: 6,
  targetZoom: 1.45,
  maxZoom: 2.45,
  title: "",
  author: "",
  publisher: "",
  language: "en",
};

export function getPreset(id) {
  return DEVICE_PRESETS.find((p) => p.id === id) || DEVICE_PRESETS[0];
}
