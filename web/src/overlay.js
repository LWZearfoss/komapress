/** Bit-exact XTG/XTH reading progress bar and 5x7 synthetic page-number overlay stamper. */

import { XTG_HEADER_SIZE } from "./wasm.js";

const FONT_5X7 = {
  "0": [0x0e, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0e],
  "1": [0x04, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x0e],
  "2": [0x0e, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1f],
  "3": [0x1e, 0x01, 0x01, 0x0e, 0x01, 0x01, 0x1e],
  "4": [0x02, 0x06, 0x0a, 0x12, 0x1f, 0x02, 0x02],
  "5": [0x1f, 0x10, 0x1e, 0x01, 0x01, 0x11, 0x0e],
  "6": [0x0e, 0x10, 0x1e, 0x11, 0x11, 0x11, 0x0e],
  "7": [0x1f, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
  "8": [0x0e, 0x11, 0x11, 0x0e, 0x11, 0x11, 0x0e],
  "9": [0x0e, 0x11, 0x11, 0x0f, 0x01, 0x01, 0x0e],
  "/": [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
};

export function renderPageNumberChip(pageIdx, totalPages) {
  const text = `${pageIdx + 1}/${Math.max(1, totalPages)}`;
  const padX = 4;
  const padY = 2;
  const h = 7 + 2 * padY;
  const w = text.length * 6 - 1 + 2 * padX;
  const chip = new Uint8Array(w * h);
  chip.fill(255);
  let cx = padX;
  for (const ch of text) {
    const rows = FONT_5X7[ch] || FONT_5X7["0"];
    for (let r = 0; r < 7; r++) {
      const bits = rows[r];
      const y = padY + r;
      for (let c = 0; c < 5; c++) {
        if ((bits >> (4 - c)) & 1) chip[y * w + cx + c] = 0;
      }
    }
    cx += 6;
  }
  return { chip, w, h };
}

function buildVisualBarStrip(width, pageIdx, totalPages, chapterStarts, barHeight, bitDepth) {
  const stripH = barHeight + 1;
  const strip = new Uint8Array(width * stripH);
  strip.fill(255); // row 0 is white contrast halo
  const filled = Math.max(1, Math.min(width, Math.round((width * (pageIdx + 1)) / Math.max(1, totalPages))));
  const unfilledTone = bitDepth === 2 ? 170 : 255;

  for (let y = 1; y < stripH; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      if (y === 1 || y === stripH - 1) {
        strip[rowOff + x] = x < filled ? 0 : (x === 0 || x === width - 1 ? 0 : unfilledTone);
      } else {
        strip[rowOff + x] = x < filled ? 0 : (x === 0 || x === width - 1 ? 0 : unfilledTone);
      }
    }
  }
  // 1px border outline around track + chapter tick marks
  for (let x = 0; x < width; x++) {
    strip[1 * width + x] = 0;
    strip[(stripH - 1) * width + x] = 0;
  }
  if (totalPages > 1) {
    for (const cs of chapterStarts || []) {
      if (cs <= 0 || cs >= totalPages) continue;
      const tx = Math.max(1, Math.min(width - 2, Math.round((width * cs) / totalPages)));
      const tickColor = tx < filled ? 255 : 0;
      for (let y = 1; y < stripH; y++) strip[y * width + tx] = tickColor;
    }
  }
  return { strip, w: width, h: stripH };
}

/**
 * Stamp progress bar and/or 5x7 synthetic page numbers onto a grayscale WxH image (before or after dithering)
 * OR directly onto a packed XTG/XTH blob (for XTC/XTCH export without touching cached pages).
 */
export function stampOverlayOnGray(gray, w, h, pageIdx, totalPages, chapterStarts, opts) {
  const { showProgressBar = false, showPageNumbers = false, barHeight = 4, bitDepth = 1, skipCover = true } = opts;
  if (!showProgressBar && !showPageNumbers) return gray;
  if (skipCover && pageIdx === 0 && totalPages > 1) return gray;

  const out = new Uint8Array(gray);
  let chipW = 0;
  if (showPageNumbers) {
    const { chip, w: cw, h: ch } = renderPageNumberChip(pageIdx, totalPages);
    if (cw < w && ch < h) {
      chipW = cw;
      const x0 = w - cw;
      const y0 = h - ch;
      for (let y = 0; y < ch; y++) {
        out.set(chip.subarray(y * cw, (y + 1) * cw), (y0 + y) * w + x0);
      }
    }
  }
  if (showProgressBar) {
    const bw = Math.max(0, w - chipW);
    if (bw >= 16 && barHeight + 1 < h) {
      const { strip, h: sh } = buildVisualBarStrip(bw, pageIdx, totalPages, chapterStarts, barHeight, bitDepth);
      const y0 = h - sh;
      for (let y = 0; y < sh; y++) {
        out.set(strip.subarray(y * bw, (y + 1) * bw), (y0 + y) * w);
      }
    }
  }
  return out;
}

/**
 * Patch progress bar & 5x7 page numbers directly onto an XTG (1-bit) or XTH (2-bit) blob,
 * handling both upright portrait and rotated landscape_halves ("cw" / "ccw").
 */
export function stampOverlayOnBlob(blob, pageIdx, totalPages, chapterStarts, opts) {
  const { showProgressBar = false, showPageNumbers = false, barHeight = 4, skipCover = true, landscapeRotation = null } = opts;
  if (!showProgressBar && !showPageNumbers) return blob;
  if (skipCover && pageIdx === 0 && totalPages > 1) return blob;

  const isXth = blob[2] === 0x48; // 'H'
  const bitDepth = isXth ? 2 : 1;
  const dv = new DataView(blob.buffer, blob.byteOffset, XTG_HEADER_SIZE);
  const w = dv.getUint16(4, true);
  const h = dv.getUint16(6, true);
  const lw = landscapeRotation ? h : w;
  const lh = landscapeRotation ? w : h;

  const out = new Uint8Array(blob);
  const rowBytes = (w + 7) >> 3;
  const colBytes = (h + 7) >> 3;
  const planeSize = w * colBytes;

  const setPhysicalPixel = (px, py, val) => {
    if (px < 0 || px >= w || py < 0 || py >= h) return;
    if (!isXth) {
      const idx = XTG_HEADER_SIZE + py * rowBytes + (px >> 3);
      const bit = 0x80 >> (px & 7);
      if (val >= 128) out[idx] |= bit;
      else out[idx] &= ~bit;
    } else {
      // XTH 2-bit column-major RTL (matches src/komapress/overlay.py & csrc/eink_fast.c):
      // pv=(b1<<1)|b2: 0(00)->255 White, 1(01)->85 DarkGrey, 2(10)->170 LightGrey, 3(11)->0 Black
      const colIdx = w - 1 - px;
      const byteOff = colIdx * colBytes + (py >> 3);
      const bit = 0x80 >> (py & 7);
      const b1 = (val < 43 || (val >= 128 && val < 213)) ? 1 : 0;
      const b2 = val < 128 ? 1 : 0;
      const p1 = XTG_HEADER_SIZE + byteOff;
      const p2 = XTG_HEADER_SIZE + planeSize + byteOff;
      if (b1) out[p1] |= bit; else out[p1] &= ~bit;
      if (b2) out[p2] |= bit; else out[p2] &= ~bit;
    }
  };

  const setVisualPixel = (vx, vy, val) => {
    if (landscapeRotation === "cw") {
      // Visual (vx, vy) rotated 90 deg CW -> physical (w - 1 - vy, vx)
      setPhysicalPixel(w - 1 - vy, vx, val);
    } else if (landscapeRotation === "ccw") {
      // Visual (vx, vy) rotated 90 deg CCW -> physical (vy, h - 1 - vx)
      setPhysicalPixel(vy, h - 1 - vx, val);
    } else {
      setPhysicalPixel(vx, vy, val);
    }
  };

  let chipW = 0;
  if (showPageNumbers) {
    const { chip, w: cw, h: ch } = renderPageNumberChip(pageIdx, totalPages);
    if (cw < lw && ch < lh) {
      chipW = cw;
      const x0 = lw - cw;
      const y0 = lh - ch;
      for (let y = 0; y < ch; y++) {
        for (let x = 0; x < cw; x++) {
          setVisualPixel(x0 + x, y0 + y, chip[y * cw + x]);
        }
      }
    }
  }

  if (showProgressBar) {
    const bw = Math.max(0, lw - chipW);
    if (bw >= 16 && barHeight + 1 < lh) {
      const { strip, h: sh } = buildVisualBarStrip(bw, pageIdx, totalPages, chapterStarts, barHeight, bitDepth);
      const y0 = lh - sh;
      for (let y = 0; y < sh; y++) {
        for (let x = 0; x < bw; x++) {
          setVisualPixel(x, y0 + y, strip[y * bw + x]);
        }
      }
    }
  }

  return out;
}
