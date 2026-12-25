/** Browser image decoding boundary + thin C11-WASM preprocessing wrappers. */

import {
  colSlicesBubbleU8Wasm,
  decolorizeRgbaToGrayWasm,
  estimateSkewAngleU8Wasm,
  inferCanvasBgU8Wasm,
  isBlankPageU8Wasm,
  isWasmReady,
  normalizeLevelsU8Wasm,
  prunePageNumbersU8Wasm,
  rasterizePolyU8Wasm,
  resizeU8Wasm,
  rotateU890Wasm,
  splitSpreadBoxesU8Wasm,
  stripScannerEdgeLinesU8Wasm,
  trimMarginsBoxU8Wasm,
} from "./wasm.js";

function makeCanvas(w, h) {
  if (typeof OffscreenCanvas !== "undefined") return new OffscreenCanvas(w, h);
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  return c;
}

/** Decode encoded image bytes (JPEG/PNG/WebP/GIF) into 8-bit grayscale { gray, w, h }. */
export async function decodeImageBytesToGray(bytes, mime = "image/jpeg") {
  const blob = bytes instanceof Blob ? bytes : new Blob([bytes], { type: mime });
  const bmp = await createImageBitmap(blob);
  const w = bmp.width;
  const h = bmp.height;
  const canvas = makeCanvas(w, h);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(bmp, 0, 0);
  if (typeof bmp.close === "function") bmp.close();
  const rgba = ctx.getImageData(0, 0, w, h).data;
  const gray = isWasmReady()
    ? decolorizeRgbaToGrayWasm(rgba, w, h)
    : (() => {
        const g = new Uint8Array(w * h);
        for (let i = 0, j = 0; i < g.length; i++, j += 4) {
          g[i] = Math.round(0.299 * rgba[j] + 0.587 * rgba[j + 1] + 0.114 * rgba[j + 2]);
        }
        return g;
      })();
  return { gray, w, h };
}

/** Detect blank / uniform scanner separator pages via single-source C11-WASM. */
export function isBlankPage(gray, w, h) {
  return isBlankPageU8Wasm(gray, w, h);
}

/** Crop [x0, y0, x1, y1) from grayscale image. */
export function cropGray(gray, sw, sh, box) {
  const x0 = Math.max(0, Math.min(sw, Math.floor(box[0])));
  const y0 = Math.max(0, Math.min(sh, Math.floor(box[1])));
  const x1 = Math.max(x0 + 1, Math.min(sw, Math.ceil(box[2])));
  const y1 = Math.max(y0 + 1, Math.min(sh, Math.ceil(box[3])));
  const cw = x1 - x0;
  const ch = y1 - y0;
  const out = new Uint8Array(cw * ch);
  for (let y = 0; y < ch; y++) {
    const srcOff = (y0 + y) * sw + x0;
    out.set(gray.subarray(srcOff, srcOff + cw), y * cw);
  }
  return { gray: out, w: cw, h: ch };
}

/** Rotate grayscale WxH image 90 deg CW or CCW via C11-WASM (null/empty dir is a no-op copy). */
export function rotateGray90(gray, w, h, dir = "cw") {
  if (!dir) return { gray: new Uint8Array(gray), w, h };
  const code = dir === "cw" ? 1 : 2;
  return { gray: rotateU890Wasm(gray, w, h, code), w: h, h: w };
}

/** High-quality grayscale resize: freestanding C11-WASM Lanczos-3/Bicubic, with OffscreenCanvas fallback when useWasm=false. */
export function resizeGray(gray, sw, sh, dw, dh, { useWasm = true } = {}) {
  if (sw === dw && sh === dh) return new Uint8Array(gray);
  if (useWasm && isWasmReady()) {
    return resizeU8Wasm(gray, sw, sh, dw, dh, dw <= sw && dh <= sh);
  }
  const srcC = makeCanvas(sw, sh);
  const sctx = srcC.getContext("2d");
  const imgData = sctx.createImageData(sw, sh);
  const d = imgData.data;
  for (let i = 0, j = 0; i < gray.length; i++, j += 4) {
    const v = gray[i];
    d[j] = v; d[j + 1] = v; d[j + 2] = v; d[j + 3] = 255;
  }
  sctx.putImageData(imgData, 0, 0);
  const dstC = makeCanvas(dw, dh);
  const dctx = dstC.getContext("2d", { willReadFrequently: true });
  dctx.imageSmoothingEnabled = true;
  dctx.imageSmoothingQuality = "high";
  dctx.drawImage(srcC, 0, 0, sw, sh, 0, 0, dw, dh);
  const outRgba = dctx.getImageData(0, 0, dw, dh).data;
  const out = new Uint8Array(dw * dh);
  for (let i = 0, j = 0; i < out.length; i++, j += 4) out[i] = outRgba[j];
  return out;
}

/** Apply polygon mask in box-local coordinates via C11-WASM exact scanline rasterizer. */
export function maskGrayWithPolygon(gray, w, h, box, polygon, bg) {
  if (!polygon || polygon.length < 3) return gray;
  const mask = rasterizePolyU8Wasm(polygon, box[0], box[1], w, h);
  return maskGrayWithBinaryMask(gray, mask, bg);
}

/** Apply a box-local 0/255 binary keep mask, painting excluded pixels (mask < 128) to `bg`. */
export function maskGrayWithBinaryMask(gray, mask, bg) {
  if (!mask || mask.length !== gray.length) return gray;
  const out = new Uint8Array(gray);
  for (let i = 0; i < out.length; i++) {
    if (mask[i] < 128) out[i] = bg;
  }
  return out;
}

/** Infer optimal canvas background (0 for dark bleed, 255 for bright/paper) via single-source C11-WASM. */
export function inferCanvasBg(gray, w, h) {
  return inferCanvasBgU8Wasm(gray, w, h);
}

/** Detect speech bubbles straddling vertical fold column `x` via single-source C11-WASM. */
export function colSlicesBubble(gray, w, h, x) {
  return colSlicesBubbleU8Wasm(gray, w, h, x);
}

/** Split landscape double-page (or 3-page foldout) spreads via single-source C11-WASM. */
export function splitSpreadSmart(gray, w, h, rtl = true, autoRotate = false) {
  if (w <= h * 1.15) return [{ gray, w, h }];
  const boxes = splitSpreadBoxesU8Wasm(gray, w, h, rtl, autoRotate);
  if (boxes.length === 1) return [{ gray, w, h }];
  return boxes.map((b) => cropGray(gray, w, h, b));
}

/** Estimate small-angle scan skew (±0.6..±3.8 deg) via single-source C11-WASM. */
export function estimateSkewAngle(gray, w, h) {
  return estimateSkewAngleU8Wasm(gray, w, h);
}

/** Clear physical-edge-contiguous detached scanner/spine lines & specks in-place via single-source C11-WASM. */
export function stripScannerEdgeLines(ink, w, h, edgePx = null) {
  if (edgePx != null && edgePx <= 0) return;
  stripScannerEdgeLinesU8Wasm(ink, w, h, edgePx == null ? 0 : edgePx);
}

/** Prune outer-margin print folios / page numbers via single-source C11-WASM. */
export function prunePageNumbers(gray, w, h) {
  return prunePageNumbersU8Wasm(gray, w, h);
}

/** Trim outer scanner margins (white, yellowed, or black) via single-source C11-WASM. */
export function trimMargins(gray, w, h, pad = 2) {
  const box = trimMarginsBoxU8Wasm(gray, w, h, 1.5, pad);
  if (!box) return { gray, w, h };
  return cropGray(gray, w, h, box);
}

/** O(256) histogram-LUT clamped auto-levels + lifted-black shadow-floor taper via single-source C11-WASM. */
export function normalizeLevels(gray, w, h) {
  return normalizeLevelsU8Wasm(gray, w, h);
}
