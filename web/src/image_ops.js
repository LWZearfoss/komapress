/** Grayscale decoding, spread splitting, 2D CC folio pruning, margin trim, auto-levels, and resampling. */

import { ccLabelU8Wasm, folioClusterBboxesWasm, isWasmReady, resizeU8Wasm } from "./wasm.js";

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
  const gray = new Uint8Array(w * h);
  for (let i = 0, j = 0; i < gray.length; i++, j += 4) {
    gray[i] = Math.round(0.299 * rgba[j] + 0.587 * rgba[j + 1] + 0.114 * rgba[j + 2]);
  }
  return { gray, w, h };
}

/** Detect blank / uniform scanner separator pages while preserving embossed covers & minimalist titles. */
export function isBlankPage(gray, w, h) {
  if (w <= 0 || h <= 0) return true;
  const minDim = Math.min(w, h);
  const m = minDim >= 120 ? Math.min(28, Math.round(0.025 * minDim)) : 0;
  const x0 = m, y0 = m, x1 = w - m, y1 = h - m;
  const n = (x1 - x0) * (y1 - y0);
  if (n <= 0) return true;

  const hist = new Uint32Array(256);
  let sum = 0;
  let sumSq = 0;
  for (let y = y0; y < y1; y++) {
    const off = y * w;
    for (let x = x0; x < x1; x++) {
      const v = gray[off + x];
      hist[v]++;
      sum += v;
      sumSq += v * v;
    }
  }
  const mean = sum / n;
  const std = Math.sqrt(Math.max(0, sumSq / n - mean * mean));
  if (std >= 4.5) return false;

  const pct = (p) => {
    const target = Math.floor((n - 1) * p);
    let acc = 0;
    for (let v = 0; v < 256; v++) {
      acc += hist[v];
      if (acc > target) return v;
    }
    return 255;
  };

  const p50 = pct(0.5);
  const maxInkPx = Math.max(24, Math.min(180, Math.round(n * 0.00003)));
  if (p50 >= 185) {
    if (pct(0.005) < p50 - 20) return false;
    const inkThr = Math.min(190, Math.max(100, p50 - 65));
    let darkPx = 0;
    for (let v = 0; v < inkThr; v++) darkPx += hist[v];
    return darkPx < maxInkPx;
  }
  if (p50 <= 40) {
    if (pct(0.995) > p50 + 20) return false;
    const inkThr = Math.max(65, Math.min(155, p50 + 65));
    let brightPx = 0;
    for (let v = inkThr + 1; v < 256; v++) brightPx += hist[v];
    return brightPx < maxInkPx;
  }
  return false;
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

/** Rotate grayscale WxH image 90 deg CW or CCW (returns { gray, w: h, h: w }); null/empty dir is a no-op copy. */
export function rotateGray90(gray, w, h, dir = "cw") {
  if (!dir) return { gray: new Uint8Array(gray), w, h };
  const nw = h;
  const nh = w;
  const out = new Uint8Array(nw * nh);
  if (dir === "cw") {
    for (let y = 0; y < h; y++) {
      const dstX = nw - 1 - y;
      const srcRow = y * w;
      for (let x = 0; x < w; x++) {
        out[x * nw + dstX] = gray[srcRow + x];
      }
    }
  } else {
    for (let y = 0; y < h; y++) {
      const srcRow = y * w;
      for (let x = 0; x < w; x++) {
        out[(nh - 1 - x) * nw + y] = gray[srcRow + x];
      }
    }
  }
  return { gray: out, w: nw, h: nh };
}

/** High-quality grayscale resize: prefers freestanding C11-WASM Lanczos-3/Bicubic, falling back to OffscreenCanvas. */
export function resizeGray(gray, sw, sh, dw, dh, { useWasm = true } = {}) {
  if (sw === dw && sh === dh) return new Uint8Array(gray);
  if (useWasm && isWasmReady()) {
    return resizeU8Wasm(gray, sw, sh, dw, dh, dw <= sw && dh <= sh);
  }
  if (typeof OffscreenCanvas === "undefined" && typeof document === "undefined") {
    // Pure-JS bilinear fallback for headless Node.js / worker parity tests
    const out = new Uint8Array(dw * dh);
    const sx = sw / Math.max(1, dw), sy = sh / Math.max(1, dh);
    for (let y = 0; y < dh; y++) {
      const fy = Math.min(sh - 1, Math.max(0, (y + 0.5) * sy - 0.5));
      const y0 = Math.floor(fy), y1 = Math.min(sh - 1, y0 + 1), wy = fy - y0;
      for (let x = 0; x < dw; x++) {
        const fx = Math.min(sw - 1, Math.max(0, (x + 0.5) * sx - 0.5));
        const x0 = Math.floor(fx), x1 = Math.min(sw - 1, x0 + 1), wx = fx - x0;
        const v00 = gray[y0 * sw + x0], v10 = gray[y0 * sw + x1];
        const v01 = gray[y1 * sw + x0], v11 = gray[y1 * sw + x1];
        out[y * dw + x] = Math.round((v00 * (1 - wx) + v10 * wx) * (1 - wy) + (v01 * (1 - wx) + v11 * wx) * wy);
      }
    }
    return out;
  }
  const srcC = makeCanvas(sw, sh);
  const sctx = srcC.getContext("2d");
  const imgData = sctx.createImageData(sw, sh);
  const d = imgData.data;
  for (let i = 0, j = 0; i < gray.length; i++, j += 4) {
    const v = gray[i];
    d[j] = v;
    d[j + 1] = v;
    d[j + 2] = v;
    d[j + 3] = 255;
  }
  sctx.putImageData(imgData, 0, 0);

  const dstC = makeCanvas(dw, dh);
  const dctx = dstC.getContext("2d", { willReadFrequently: true });
  dctx.imageSmoothingEnabled = true;
  dctx.imageSmoothingQuality = "high";
  dctx.drawImage(srcC, 0, 0, sw, sh, 0, 0, dw, dh);
  const outRgba = dctx.getImageData(0, 0, dw, dh).data;
  const out = new Uint8Array(dw * dh);
  for (let i = 0, j = 0; i < out.length; i++, j += 4) {
    out[i] = outRgba[j];
  }
  return out;
}

/** Apply polygon mask in box-local coordinates, painting pixels outside polygon to `bg`. */
export function maskGrayWithPolygon(gray, w, h, box, polygon, bg) {
  if (!polygon || polygon.length < 3) return gray;
  const maskC = makeCanvas(w, h);
  const ctx = maskC.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = "#ffffff";
  ctx.beginPath();
  ctx.moveTo(polygon[0][0] - box[0], polygon[0][1] - box[1]);
  for (let i = 1; i < polygon.length; i++) {
    ctx.lineTo(polygon[i][0] - box[0], polygon[i][1] - box[1]);
  }
  ctx.closePath();
  ctx.fill();
  const maskRgba = ctx.getImageData(0, 0, w, h).data;
  const out = new Uint8Array(gray);
  for (let i = 0, j = 0; i < out.length; i++, j += 4) {
    if (maskRgba[j] < 128) out[i] = bg;
  }
  return out;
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

/** Compute median of a small numeric sample. */
function median(vals) {
  if (!vals.length) return 255;
  const s = vals.slice().sort((a, b) => a - b);
  return s[s.length >> 1];
}

/** Estimate page border median luminance (0..255). */
export function borderMedian(gray, w, h) {
  const sample = [];
  const stepX = Math.max(1, Math.floor(w / 64));
  const stepY = Math.max(1, Math.floor(h / 64));
  for (let x = 0; x < w; x += stepX) {
    sample.push(gray[x], gray[(h - 1) * w + x]);
  }
  for (let y = 0; y < h; y += stepY) {
    sample.push(gray[y * w], gray[y * w + (w - 1)]);
  }
  return median(sample);
}

/** Infer optimal canvas background (0 for dark bleed, 255 for bright/paper), matching Python `infer_canvas_bg`. */
export function inferCanvasBg(gray, w, h) {
  if (w <= 0 || h <= 0) return 255;
  const ring1 = [];
  if (w >= 16 && h >= 16) {
    const sx = Math.max(1, Math.floor((w - 2) / 64));
    const sy = Math.max(1, Math.floor((h - 2) / 64));
    for (let x = 1; x < w - 1; x += sx) ring1.push(gray[w + x], gray[(h - 2) * w + x]);
    for (let y = 1; y < h - 1; y += sy) ring1.push(gray[y * w + 1], gray[y * w + (w - 2)]);
  } else {
    return borderMedian(gray, w, h) < 40 ? 0 : 255;
  }
  if (median(ring1) >= 40) return 255;
  if (w >= 32 && h >= 32) {
    const mIn = Math.min(28, Math.max(8, Math.floor(Math.min(w, h) / 40)));
    const ringIn = [];
    const sx = Math.max(1, Math.floor((w - 2 * mIn) / 48));
    const sy = Math.max(1, Math.floor((h - 2 * mIn) / 48));
    for (let x = mIn; x < w - mIn; x += sx) ringIn.push(gray[mIn * w + x], gray[(h - 1 - mIn) * w + x]);
    for (let y = mIn; y < h - mIn; y += sy) ringIn.push(gray[y * w + mIn], gray[y * w + (w - 1 - mIn)]);
    if (median(ringIn) >= 180) {
      let whitePx = 0, totalPx = 0;
      const step = Math.max(1, Math.floor((w * h) / 8192));
      for (let i = 0; i < w * h; i += step) {
        if (gray[i] >= 225) whitePx++;
        totalPx++;
      }
      if (whitePx / Math.max(1, totalPx) >= 0.12) {
        let blackIn = 0, totIn = 0;
        const iyStep = Math.max(1, Math.floor((h - 2 * mIn) / 64));
        const ixStep = Math.max(1, Math.floor((w - 2 * mIn) / 64));
        for (let y = mIn; y < h - mIn; y += iyStep) {
          const off = y * w;
          for (let x = mIn; x < w - mIn; x += ixStep) {
            if (gray[off + x] <= 28) blackIn++;
            totIn++;
          }
        }
        if (blackIn / Math.max(1, totIn) < 0.015) return 255;
      }
    }
  }
  return 0;
}

/** Split landscape double-page spreads at quietest center fold with 1.2% overlap on full-bleed art. */
export function splitSpreadSmart(gray, w, h, rtl = true) {
  if (w <= h * 1.12) return [{ gray, w, h }];
  const mid = w >> 1;
  const band = Math.max(8, Math.round(w * 0.045));
  const xStart = Math.max(1, mid - band);
  const xEnd = Math.min(w - 2, mid + band);
  const bMed = borderMedian(gray, w, h);
  const darkBg = bMed < 80;

  let bestX = mid;
  let bestScore = Infinity;
  let bestQuietFrac = 0;

  for (let x = xStart; x <= xEnd; x++) {
    let ink = 0;
    let grad = 0;
    for (let y = 0; y < h; y += 2) {
      const idx = y * w + x;
      const v = gray[idx];
      if (darkBg ? v > 45 : v < 215) ink++;
      grad += Math.abs(gray[idx + 1] - gray[idx - 1]);
    }
    const samples = (h + 1) >> 1;
    const inkFrac = ink / samples;
    const normGrad = grad / (samples * 255);
    const distPen = Math.abs(x - mid) / Math.max(1, band) * 0.04;
    const score = inkFrac + 0.35 * normGrad + distPen;
    if (score < bestScore) {
      bestScore = score;
      bestX = x;
      bestQuietFrac = 1.0 - inkFrac;
    }
  }

  const cleanFold = bestQuietFrac >= 0.90;
  const ov = cleanFold ? 0 : Math.max(6, Math.round(w * 0.012));
  const left = cropGray(gray, w, h, [0, 0, Math.min(w, bestX + ov), h]);
  const right = cropGray(gray, w, h, [Math.max(0, bestX - ov), 0, w, h]);
  return rtl ? [right, left] : [left, right];
}

/**
 * Clear physical-edge-contiguous detached 1..edgePx scanner/spine lines per segment in-place
 * on a 0/1 Uint8Array `ink` mask (w x h), matching Python `_strip_scanner_edge_lines`.
 */
export function stripScannerEdgeLines(ink, w, h, edgePx = null) {
  const ePx = edgePx == null ? Math.max(3, Math.min(8, Math.round(Math.min(w, h) * 0.004))) : edgePx;
  if (ePx <= 0 || h < 2 * (ePx + 3) || w < 2 * (ePx + 3)) return;

  const processSide = (N, getEdge, getMoat, clearPx) => {
    const minSeg = Math.max(24, Math.round(0.03 * N));
    const edge0 = new Uint8Array(N);
    let edgeSum = 0;
    let innerAny = false;
    for (let i = 0; i < N; i++) {
      const v = getEdge(0, i) ? 1 : 0;
      edge0[i] = v;
      edgeSum += v;
      if (!innerAny) {
        for (let k = 1; k < ePx; k++) {
          if (getEdge(k, i)) { innerAny = true; break; }
        }
      }
    }
    if (edgeSum === 0 && !innerAny) return;

    const moatAny = new Uint8Array(N);
    const moatAll = new Uint8Array(N);
    for (let i = 0; i < N; i++) {
      const m0 = getMoat(0, i) ? 1 : 0;
      const m1 = getMoat(1, i) ? 1 : 0;
      const m2 = getMoat(2, i) ? 1 : 0;
      moatAny[i] = (m0 || m1 || m2) ? 1 : 0;
      moatAll[i] = (m0 && m1 && m2) ? 1 : 0;
    }
    const moatDil = new Uint8Array(moatAny);
    for (let i = 0; i < N; i++) {
      if ((i > 0 && moatAny[i - 1]) || (i + 1 < N && moatAny[i + 1])) moatDil[i] = 1;
    }

    const cleared0 = new Uint8Array(N);
    if (edgeSum > 0) {
      // Cluster edge pixels merging all <=4px gaps cleanly (including 3px gaps!)
      const segs = [];
      let segS = -1, segE = -1;
      for (let i = 0; i < N; i++) {
        if (!edge0[i]) continue;
        if (segS < 0) {
          segS = segE = i;
        } else if (i - segE <= 5) {
          segE = i;
        } else {
          segs.push([segS, segE + 1]);
          segS = segE = i;
        }
      }
      if (segS >= 0) segs.push([segS, segE + 1]);

      for (const [s, e] of segs) {
        const segLen = e - s;
        let cnt0 = 0;
        let connCnt0 = 0;
        for (let x = s; x < e; x++) {
          if (edge0[x]) {
            cnt0++;
            if (moatDil[x]) connCnt0++;
          }
        }
        if (cnt0 === 0) continue;
        const conn0 = connCnt0 / cnt0;
        const isLong = (segLen / N) >= 0.45;
        if (conn0 === 0) {
          // Strictly detached outer speck (0px touching inward moat)
        } else if (segLen < minSeg || cnt0 < minSeg) {
          continue;
        } else if (isLong) {
          if (conn0 >= 0.40) continue;
          let cLeft = false;
          for (let x = Math.max(0, s - 2); x < Math.min(N, s + 3); x++) if (moatAll[x]) cLeft = true;
          let cRight = false;
          for (let x = Math.max(0, e - 3); x < Math.min(N, e + 2); x++) if (moatAll[x]) cRight = true;
          if (cLeft && cRight) continue;
        } else if (conn0 >= 0.15) {
          continue;
        }

        for (let x = s; x < e; x++) {
          clearPx(0, x);
          cleared0[x] = 1;
        }
        let prev = edge0.subarray(s, e);
        for (let k = 1; k < ePx; k++) {
          const cur = new Uint8Array(segLen);
          let cntK = 0;
          let connCntK = 0;
          let touchesPrev = false;
          for (let dx = 0; dx < segLen; dx++) {
            const v = getEdge(k, s + dx) ? 1 : 0;
            cur[dx] = v;
            if (v) {
              cntK++;
              if (moatDil[s + dx]) connCntK++;
              if (prev[dx] || (dx > 0 && prev[dx - 1]) || (dx + 1 < segLen && prev[dx + 1])) {
                touchesPrev = true;
              }
            }
          }
          if (cntK === 0 || !touchesPrev) break;
          const connK = connCntK / cntK;
          if (connK === 0 || (isLong && connK < 0.40) || connK < 0.15) {
            for (let x = s; x < e; x++) clearPx(k, x);
            prev = cur;
          } else {
            break;
          }
        }
      }
    }

    // Clear strictly isolated <=4px (<=6px total) dust specks inside k=1..ePx-1 with a 10px empty halo
    if (innerAny) {
      const innerMask = new Uint8Array(N);
      for (let i = 0; i < N; i++) {
        for (let k = 1; k < ePx; k++) {
          if (getEdge(k, i)) { innerMask[i] = 1; break; }
        }
      }
      let s = -1, e = -1;
      const flush = () => {
        if (s < 0) return;
        const end = e + 1;
        if (end - s <= 4) {
          let tot = 0;
          for (let k = 1; k < ePx; k++) {
            for (let x = s; x < end; x++) if (getEdge(k, x)) tot++;
          }
          if (tot > 0 && tot <= 6) {
            const h0 = Math.max(0, s - 10), h1 = Math.min(N, end + 10);
            let halo = false;
            for (let x = h0; x < h1; x++) {
              if (moatAny[x] || (edge0[x] && !cleared0[x])) { halo = true; break; }
            }
            if (!halo) {
              for (let k = 1; k < ePx; k++) for (let x = s; x < end; x++) clearPx(k, x);
            }
          }
        }
        s = e = -1;
      };
      for (let i = 0; i < N; i++) {
        if (!innerMask[i]) continue;
        if (s < 0) { s = e = i; }
        else if (i - e <= 10) { e = i; }
        else { flush(); s = e = i; }
      }
      flush();
    }
  };

  processSide(w, (k, x) => ink[k * w + x], (m, x) => ink[(ePx + m) * w + x], (k, x) => { ink[k * w + x] = 0; });
  processSide(w, (k, x) => ink[(h - 1 - k) * w + x], (m, x) => ink[(h - ePx - 3 + m) * w + x], (k, x) => { ink[(h - 1 - k) * w + x] = 0; });
  processSide(h, (k, y) => ink[y * w + k], (m, y) => ink[y * w + (ePx + m)], (k, y) => { ink[y * w + k] = 0; });
  processSide(h, (k, y) => ink[y * w + (w - 1 - k)], (m, y) => ink[y * w + (w - ePx - 3 + m)], (k, y) => { ink[y * w + (w - 1 - k)] = 0; });
}

function rectInkMean(ink, w, x0, y0, x1, y1) {
  const cnt = (x1 - x0) * (y1 - y0);
  if (cnt <= 0) return 0;
  let sum = 0;
  for (let y = y0; y < y1; y++) {
    const off = y * w;
    for (let x = x0; x < x1; x++) sum += ink[off + x];
  }
  return sum / cnt;
}

function hasBottomPanelEdge(scanInk, spec, fbox, sidePad, innerPad) {
  const {
    w, h, cx0, cy0, cx1, cw, moatH, minBorderRun, borderSearch,
    dustPx, maxGap, bSkipMax, darkBSkipMax, belowPad, darkBg,
  } = spec;
  const [fx0, fy0, fx1, fy1] = fbox;
  const bx0 = Math.max(cx0, fx0 - Math.round(0.32 * cw));
  const bx1 = Math.min(cx1, fx1 + Math.round(0.32 * cw));
  const by0 = Math.max(cy0, fy0 - borderSearch);
  const by1 = Math.max(cy0, fy0 - moatH + 1);
  if (by1 <= by0 || bx1 - bx0 < minBorderRun) return false;

  const abX0 = Math.max(0, fx0 - Math.max(3, innerPad >> 1));
  const abX1 = Math.min(w, fx1 + Math.max(3, innerPad >> 1));
  const maxAb = darkBg ? 0 : Math.max(4, dustPx >> 1);
  const lx0 = Math.max(0, fx0 - sidePad);
  const rx1 = Math.min(w, fx1 + sidePad);
  const byBelow = fy1 + belowPad;

  for (let rowY = by1 - 1; rowY >= by0; rowY--) {
    const off = rowY * w;
    let rowSum = 0;
    for (let x = bx0; x < bx1; x++) rowSum += scanInk[off + x];
    if (rowSum < minBorderRun) continue;

    let x = bx0;
    let curS = -1, curE = -1;
    const checkRun = (ax0, ax1) => {
      if (ax1 - ax0 < minBorderRun) return false;
      const gapY = fy0 - rowY;
      const bSkip = darkBg
        ? Math.min(darkBSkipMax, Math.max(1, Math.floor(gapY / 6)))
        : Math.min(bSkipMax, Math.max(1, Math.floor(gapY / 3)));
      let cyLo = rowY + bSkip;
      let cyHi = Math.min(fy0, cyLo + Math.max(3, moatH + 1));
      if (cyHi <= cyLo) { cyLo = rowY + 1; cyHi = fy0; }
      if (cyHi <= cyLo || rectInkMean(scanInk, w, ax0, cyLo, ax1, cyHi) >= 0.12) return false;
      if (fy0 > rowY + bSkip) {
        let ab = 0;
        for (let y = rowY + bSkip; y < fy0 && ab <= maxAb; y++) {
          const rOff = y * w;
          for (let ix = abX0; ix < abX1; ix++) ab += scanInk[rOff + ix];
        }
        if (ab > maxAb) return false;
      }
      if (byBelow < h) {
        if (rectInkMean(scanInk, w, lx0, byBelow, rx1, h) >= 0.025) return false;
        const nb0 = Math.max(ax0, fx0 - 2 * sidePad);
        const nb1 = Math.min(ax1, fx1 + 2 * sidePad);
        if (nb1 > nb0 && rectInkMean(scanInk, w, nb0, byBelow, nb1, h) >= 0.025) return false;
        if (rectInkMean(scanInk, w, ax0, byBelow, ax1, h) >= 0.12) return false;
        let dirtyCols = 0;
        for (let ix = ax0; ix < ax1; ix++) {
          for (let y = byBelow; y < h; y++) {
            if (scanInk[y * w + ix]) { dirtyCols++; break; }
          }
        }
        if (dirtyCols / Math.max(1, ax1 - ax0) >= 0.15) return false;
      }
      return true;
    };

    while (x < bx1) {
      if (!scanInk[off + x]) { x++; continue; }
      const s = x;
      while (x < bx1 && scanInk[off + x]) x++;
      const e = x;
      if (curS < 0) {
        curS = s; curE = e;
      } else if (s - curE <= maxGap - 1) {
        curE = e;
      } else {
        if (checkRun(curS, curE)) return true;
        curS = s; curE = e;
      }
    }
    if (curS >= 0 && checkRun(curS, curE)) return true;
  }
  return false;
}

/**
 * Strip isolated floating print page numbers (folios) in the outer bottom margin below a closed panel border
 * using C11-WASM 2D connected components (handles protruding speech bubbles beside a corner folio, scanner
 * edge lines, mixed full-bleed, and vintage paper).
 */
export function prunePageNumbers(gray, w, h) {
  if (w < 200 || h < 280 || h > w * 2.5) return gray;
  const bRing = [];
  const stepX = Math.max(1, Math.floor(w / 64));
  const stepY = Math.max(1, Math.floor(h / 64));
  for (let k = 0; k < 4; k++) {
    for (let x = 0; x < w; x += stepX) bRing.push(gray[k * w + x], gray[(h - 1 - k) * w + x]);
    for (let y = 0; y < h; y += stepY) bRing.push(gray[y * w + k], gray[y * w + (w - 1 - k)]);
  }
  const bMed = median(bRing);
  let darkBg;
  let inkThr;
  let bgFill;
  if (bMed >= 165) {
    darkBg = false;
    inkThr = Math.min(200, Math.max(110, Math.round(bMed) - 22));
    bgFill = Math.max(165, Math.min(255, Math.round(bMed)));
  } else if (bMed < 40) {
    darkBg = true;
    inkThr = Math.max(55, Math.round(bMed) + 45);
    bgFill = Math.max(0, Math.min(20, Math.round(bMed)));
  } else {
    return gray;
  }

  const scanInk = new Uint8Array(w * h);
  for (let i = 0; i < scanInk.length; i++) {
    const v = gray[i];
    scanInk[i] = darkBg ? (v > inkThr ? 1 : 0) : (v < inkThr ? 1 : 0);
  }
  stripScannerEdgeLines(scanInk, w, h);

  let cy0 = h, cy1 = -1, cx0 = w, cx1 = -1;
  let totalInk = 0;
  for (let y = 0; y < h; y++) {
    const off = y * w;
    let rowAny = false;
    for (let x = 0; x < w; x++) {
      if (scanInk[off + x]) {
        totalInk++;
        rowAny = true;
        if (x < cx0) cx0 = x;
        if (x > cx1) cx1 = x;
      }
    }
    if (rowAny) {
      if (y < cy0) cy0 = y;
      cy1 = y;
    }
  }
  if (cy1 < cy0 || cx1 < cx0) return gray;
  cy1++;
  cx1++;
  const cw = cx1 - cx0;
  const ch = cy1 - cy0;
  if (cw < 140 || ch < 200 || totalInk / (cw * ch) < 0.04) return gray;

  const dpiScale = Math.max(0.45, Math.max(w, h) / 1450.0);
  const moatH = Math.max(2, Math.round(0.0020 * ch));
  const minFh = Math.max(5, Math.round(0.0075 * ch));
  const maxFh = Math.max(12, Math.round(0.028 * ch));
  const maxFw = Math.max(24, Math.round(0.075 * cw));
  const minBorderRun = Math.max(24, Math.round(0.12 * cw));
  const borderSearch = Math.max(18, Math.round(0.06 * ch));
  const dustPx = Math.max(8, Math.min(64, Math.round(0.000012 * cw * ch)));
  const sideDust = Math.max(3, Math.round(3 * dpiScale * dpiScale));
  const vyPad = Math.max(2, Math.round(3 * dpiScale));
  const erasePad = Math.max(2, Math.round(2 * dpiScale));
  const folioSpec = {
    w, h, cx0, cy0, cx1, cw, moatH, minBorderRun, borderSearch, dustPx,
    maxGap: Math.max(3, Math.round(3 * dpiScale)),
    bSkipMax: Math.max(2, Math.round(3 * dpiScale)),
    darkBSkipMax: Math.max(2, Math.round(2 * dpiScale)),
    belowPad: Math.max(2, Math.round(4 * dpiScale)),
    darkBg,
  };

  const xZones = [
    [cx0, Math.min(cx1, cx0 + Math.round(0.26 * cw))],
    [Math.max(cx0, cx1 - Math.round(0.26 * cw)), cx1],
    [cx0 + Math.round(0.39 * cw), cx0 + Math.round(0.61 * cw)],
  ];

  const zoneH = Math.max(32, Math.round(0.13 * ch));
  const zy0 = Math.max(cy0, cy1 - zoneH);
  const zy1 = cy1;
  const eraseBoxes = [];

  if (zy1 - zy0 > moatH + minFh) {
    const sh = zy1 - zy0;
    const strip = new Uint8Array(cw * sh);
    for (let r = 0; r < sh; r++) {
      strip.set(scanInk.subarray((zy0 + r) * w + cx0, (zy0 + r) * w + cx1), r * cw);
    }
    const { bboxes, count } = ccLabelU8Wasm(strip, cw, sh, 65536);
    const edgeG = Math.max(3, Math.round(0.0025 * Math.min(w, h)));
    const glyphs = [];
    for (let k = 0; k < count; k++) {
      const gx0 = cx0 + bboxes[k * 5];
      const gy0 = zy0 + bboxes[k * 5 + 1];
      const gx1 = cx0 + bboxes[k * 5 + 2];
      const gy1 = zy0 + bboxes[k * 5 + 3];
      const area = bboxes[k * 5 + 4];
      const gw = gx1 - gx0;
      const gh = gy1 - gy0;
      if (gh > maxFh || gw > maxFw || area < 3) continue;
      const midX = 0.5 * (gx0 + gx1);
      if (xZones.some(([zx0, zx1]) => zx0 <= midX && midX <= zx1)) {
        glyphs.push([gx0, gy0, gx1, gy1, area]);
      }
    }

    if (glyphs.length > 0) {
      glyphs.sort((a, b) => a[0] - b[0]);
      const nG = glyphs.length;
      let roots;
      if (isWasmReady()) {
        const flat5 = new Int32Array(nG * 5);
        for (let i = 0; i < nG; i++) {
          const g = glyphs[i];
          flat5[i * 5] = g[0];
          flat5[i * 5 + 1] = g[1];
          flat5[i * 5 + 2] = g[2];
          flat5[i * 5 + 3] = g[3];
          flat5[i * 5 + 4] = g[4];
        }
        roots = folioClusterBboxesWasm(flat5, maxFh);
      } else {
        const parent = new Int32Array(nG);
        for (let i = 0; i < nG; i++) parent[i] = i;
        const findRoot = (i) => {
          while (parent[i] !== i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
          }
          return i;
        };
        const maxKernCap = Math.max(6, Math.round(0.60 * maxFh));
        const vLim = Math.max(3, Math.round(0.25 * maxFh));
        for (let i = 0; i < nG; i++) {
          const [, ay0, ax1, ay1] = glyphs[i];
          const ah = ay1 - ay0;
          const xLim = ax1 + maxKernCap;
          const yLoLim = ay0 - vLim;
          const yHiLim = ay1 + vLim;
          const ra = findRoot(i);
          for (let j = i + 1; j < nG; j++) {
            const [bx0, by0, , by1] = glyphs[j];
            if (bx0 > xLim) break;
            if (by0 > yHiLim || by1 < yLoLim) continue;
            const rb = findRoot(j);
            if (ra === rb) continue;
            const bh = by1 - by0;
            const mh = ah >= bh ? ah : bh;
            const vOv = (ay1 <= by1 ? ay1 : by1) - (ay0 >= by0 ? ay0 : by0);
            if (vOv < 0.40 * (ah <= bh ? ah : bh) && Math.abs(ay1 - by1) > Math.max(3, Math.round(0.25 * mh))) {
              continue;
            }
            const gapX = bx0 > ax1 ? bx0 - ax1 : 0;
            const maxKern = Math.max(6, Math.round(0.60 * mh));
            if (gapX <= maxKern) parent[rb] = ra;
          }
        }
        roots = new Int32Array(nG);
        for (let i = 0; i < nG; i++) roots[i] = findRoot(i);
      }

      const clusters = new Map();
      for (let i = 0; i < nG; i++) {
        const root = roots[i];
        if (!clusters.has(root)) clusters.set(root, []);
        clusters.get(root).push(glyphs[i]);
      }

      for (const grp of clusters.values()) {
        let fx0 = w, fy0 = h, fx1 = 0, fy1 = 0, totArea = 0;
        for (const [gx0, gy0, gx1, gy1, area] of grp) {
          if (gx0 < fx0) fx0 = gx0;
          if (gy0 < fy0) fy0 = gy0;
          if (gx1 > fx1) fx1 = gx1;
          if (gy1 > fy1) fy1 = gy1;
          totArea += area;
        }
        const fW = fx1 - fx0;
        const fH = fy1 - fy0;
        if (fH < minFh || fH > maxFh || fW < 4 || fW > maxFw || fW > 3.2 * fH) continue;
        if (totArea < dustPx && fW <= 4) continue;
        if (fx0 < edgeG || fx1 > w - edgeG) continue;

        const vy0 = Math.max(0, fy0 - Math.min(vyPad, Math.max(0, moatH - 1)));
        const vy1 = Math.min(h, fy1 + vyPad);
        const sidePad = Math.max(12, Math.round(Math.max(0.025 * cw, 1.5 * fH)));
        const innerPad = Math.min(sidePad, Math.max(5, Math.round(0.4 * fH)));
        const lx0 = Math.max(0, fx0 - sidePad);
        const rx1 = Math.min(w, fx1 + sidePad);
        const ilx0 = Math.max(0, fx0 - innerPad);
        const irx1 = Math.min(w, fx1 + innerPad);
        let leftSum = 0, rightSum = 0, innerBlocked = false;
        for (let y = vy0; y < vy1 && !innerBlocked; y++) {
          const off = y * w;
          for (let x = lx0; x < fx0; x++) {
            const v = scanInk[off + x];
            leftSum += v;
            if (v && x >= ilx0) { innerBlocked = true; break; }
          }
          if (innerBlocked) break;
          for (let x = fx1; x < rx1; x++) {
            const v = scanInk[off + x];
            rightSum += v;
            if (v && x < irx1) { innerBlocked = true; break; }
          }
        }
        if (innerBlocked || leftSum > sideDust || rightSum > sideDust) continue;

        let belowSum = 0;
        for (let y = fy1; y < h && belowSum < dustPx; y++) {
          const off = y * w;
          for (let x = lx0; x < rx1; x++) belowSum += scanInk[off + x];
        }
        if (belowSum >= dustPx) continue;
        if (fy0 < moatH) continue;
        let moatBlocked = false;
        for (let y = fy0 - moatH; y < fy0 && !moatBlocked; y++) {
          const off = y * w;
          for (let x = lx0; x < rx1; x++) if (scanInk[off + x]) { moatBlocked = true; break; }
        }
        if (moatBlocked) continue;

        let boxInk = 0;
        for (let y = fy0; y < fy1; y++) {
          const off = y * w;
          for (let x = fx0; x < fx1; x++) boxInk += scanInk[off + x];
        }
        const dens = boxInk / (fW * fH);
        if (dens < 0.08 || dens > 0.88) continue;

        if (hasBottomPanelEdge(scanInk, folioSpec, [fx0, fy0, fx1, fy1], sidePad, innerPad)) {
          eraseBoxes.push([
            Math.max(0, fx0 - erasePad),
            Math.max(0, fy0 - erasePad),
            Math.min(w, fx1 + erasePad),
            Math.min(h, fy1 + erasePad),
          ]);
        }
      }
    }
  }

  if (!eraseBoxes.length) return gray;
  const out = new Uint8Array(gray);
  for (const [x0, y0, x1, y1] of eraseBoxes) {
    for (let y = y0; y < y1; y++) {
      out.fill(bgFill, y * w + x0, y * w + x1);
    }
  }
  return out;
}

/** Reject 1D projection aliasing where scattered 2x2px margin dust across a wide page sums >= minPeak. */
function bandHasLocalizedInk(mask, w, h, axis, si, ei, otherDim, minLocalInk) {
  const maxGap = Math.max(8, Math.round(0.012 * otherDim));
  let curStart = -1, curEnd = -1, curSum = 0;
  for (let o = 0; o < otherDim; o++) {
    let s = 0;
    if (axis === 0) {
      for (let r = si; r < ei; r++) s += mask[r * w + o];
    } else {
      const off = o * w;
      for (let c = si; c < ei; c++) s += mask[off + c];
    }
    if (!s) continue;
    if (curStart < 0) {
      curStart = curEnd = o;
      curSum = s;
    } else if (o - curEnd <= maxGap) {
      curEnd = o;
      curSum += s;
    } else {
      if (curSum >= minLocalInk) return true;
      curStart = curEnd = o;
      curSum = s;
    }
  }
  return curStart >= 0 && curSum >= minLocalInk;
}

function significantSpan(counts, minPeak, otherDim, mask = null, w = 0, h = 0, axis = 0) {
  const n = counts.length;
  const dense = new Uint8Array(n);
  let anyDense = false;
  for (let i = 0; i < n; i++) {
    if (counts[i] >= 2) { dense[i] = 1; anyDense = true; }
  }
  if (!anyDense) {
    let f = -1, l = -1;
    for (let i = 0; i < n; i++) if (counts[i] >= minPeak) { if (f < 0) f = i; l = i; }
    return f < 0 ? null : [f, l];
  }
  const bridged = new Uint8Array(dense);
  for (let i = 1; i < n - 1; i++) {
    if (dense[i - 1] && dense[i + 1]) bridged[i] = 1;
  }
  const maxBandW = Math.max(36, Math.round(0.06 * n));
  const minBandInk = Math.max(24, Math.round(0.018 * otherDim));
  const highPeak = Math.max(16, Math.round(0.025 * otherDim));
  const minCoreW = Math.max(6, Math.round(0.006 * n));
  let first = -1, last = -1;
  let i = 0;
  while (i < n) {
    if (!bridged[i]) { i++; continue; }
    const si = i;
    while (i < n && bridged[i]) i++;
    const ei = i;
    const bw = ei - si;
    let tot = 0, peak = 0;
    for (let k = si; k < ei; k++) {
      tot += counts[k];
      if (counts[k] > peak) peak = counts[k];
    }
    const isCore = peak >= minPeak && (tot >= minBandInk || bw >= minCoreW);
    const isSideNote = bw <= maxBandW && tot >= minBandInk && tot / bw >= 2.2;
    if (isCore || isSideNote) {
      if (mask && peak < highPeak) {
        const reqLocal = (isSideNote && !isCore) ? minBandInk : Math.max(16, Math.round(0.016 * otherDim));
        if (!bandHasLocalizedInk(mask, w, h, axis, si, ei, otherDim, reqLocal)) continue;
      }
      if (first < 0) first = si;
      last = ei - 1;
    }
  }
  if (first < 0) {
    for (let k = 0; k < n; k++) if (counts[k] >= minPeak) { if (first < 0) first = k; last = k; }
    if (first < 0) return null;
  }
  const maxWalk = Math.max(8, Math.round(0.01 * n));
  for (let s = 0; s < maxWalk && first > 0 && counts[first - 1] > 0; s++) first--;
  for (let s = 0; s < maxWalk && last + 1 < n && counts[last + 1] > 0; s++) last++;
  return [first, last];
}

/** Independently trim clean opposite-polarity scanner margin bars (e.g. white bar on dark bleed). */
function trimOppositePolarityEdges(gray, w, x0, y0, x1, y1, mainIsDark, pad) {
  const sw = x1 - x0;
  const sh = y1 - y0;
  if (sw < 64 || sh < 64) return [x0, y0, x1, y1];

  const samp = (ax0, ay0, ax1, ay1) => {
    const vals = [];
    const sx = Math.max(1, Math.floor((ax1 - ax0) / 32));
    const sy = Math.max(1, Math.floor((ay1 - ay0) / 32));
    for (let y = ay0; y < ay1; y += sy) {
      const off = y * w;
      for (let x = ax0; x < ax1; x += sx) vals.push(gray[off + x]);
    }
    return median(vals);
  };
  const edgeMeds = [
    samp(x0, y0, x0 + 4, y1),
    samp(x1 - 4, y0, x1, y1),
    samp(x0, y0, x1, y0 + 4),
    samp(x0, y1 - 4, x1, y1),
  ];
  const trig = edgeMeds.map((m) => (mainIsDark ? m >= 200 : m < 35));
  if (!trig.some(Boolean)) return [x0, y0, x1, y1];

  let oppThr;
  if (mainIsDark) {
    const oppMed = Math.max(...edgeMeds.filter((_, idx) => trig[idx]));
    oppThr = Math.min(231, Math.max(120, Math.round(oppMed) - 18));
  } else {
    const oppMed = Math.min(...edgeMeds.filter((_, idx) => trig[idx]));
    oppThr = Math.max(24, Math.min(68, Math.round(oppMed) + 20));
  }

  const opp = new Uint8Array(sw * sh);
  for (let y = 0; y < sh; y++) {
    const srcOff = (y0 + y) * w + x0;
    const dstOff = y * sw;
    for (let x = 0; x < sw; x++) {
      const v = gray[srcOff + x];
      opp[dstOff + x] = mainIsDark ? (v < oppThr ? 1 : 0) : (v > oppThr ? 1 : 0);
    }
  }
  stripScannerEdgeLines(opp, sw, sh);

  const rowCnt = new Int32Array(sh);
  const colCnt = new Int32Array(sw);
  for (let y = 0; y < sh; y++) {
    const off = y * sw;
    let rc = 0;
    for (let x = 0; x < sw; x++) {
      if (opp[off + x]) { rc++; colCnt[x]++; }
    }
    rowCnt[y] = rc;
  }

  const isPureBar = (bx0, by0, bx1, by1) => {
    const cnt = (bx1 - bx0) * (by1 - by0);
    if (cnt <= 0) return false;
    let pure = 0;
    for (let y = by0; y < by1; y++) {
      const off = (y0 + y) * w + x0;
      for (let x = bx0; x < bx1; x++) {
        const v = gray[off + x];
        if (mainIsDark ? v >= 235 : v <= 28) pure++;
      }
    }
    return pure / cnt >= 0.985;
  };

  let nx0 = x0, ny0 = y0, nx1 = x1, ny1 = y1;
  const minBarX = Math.max(6, Math.round(0.01 * sw)), maxBarX = Math.round(0.22 * sw);
  const minBarY = Math.max(6, Math.round(0.01 * sh)), maxBarY = Math.round(0.22 * sh);

  if (trig[0] || trig[1]) {
    const xs = significantSpan(colCnt, Math.max(2, Math.floor(sh / 200)), sh, opp, sw, sh, 1);
    if (xs) {
      if (trig[0] && xs[0] >= minBarX && xs[0] <= maxBarX && isPureBar(0, 0, Math.max(1, xs[0] - pad), sh)) {
        nx0 = x0 + Math.max(0, xs[0] - pad);
      }
      const rBar = sw - (xs[1] + 1);
      if (trig[1] && rBar >= minBarX && rBar <= maxBarX && isPureBar(Math.min(sw - 1, xs[1] + 1 + pad), 0, sw, sh)) {
        nx1 = x0 + Math.min(sw, xs[1] + 1 + pad);
      }
    }
  }
  if (trig[2] || trig[3]) {
    const ys = significantSpan(rowCnt, Math.max(2, Math.floor(sw / 200)), sw, opp, sw, sh, 0);
    if (ys) {
      if (trig[2] && ys[0] >= minBarY && ys[0] <= maxBarY && isPureBar(0, 0, sw, Math.max(1, ys[0] - pad))) {
        ny0 = y0 + Math.max(0, ys[0] - pad);
      }
      const bBar = sh - (ys[1] + 1);
      if (trig[3] && bBar >= minBarY && bBar <= maxBarY && isPureBar(0, Math.min(sh - 1, ys[1] + 1 + pad), sw, sh)) {
        ny1 = y0 + Math.min(sh, ys[1] + 1 + pad);
      }
    }
  }
  return [nx0, ny0, nx1, ny1];
}

/** Trim outer scanner margins (white, yellowed, or black) while ignoring detached scanner lines and keeping thin side text. */
export function trimMargins(gray, w, h, pad = 2) {
  if (w < 16 || h < 16) return { gray, w, h };
  const bMed = borderMedian(gray, w, h);
  let darkBg;
  let thr;
  if (bMed < 40) {
    // Guard against tightly pre-cropped pages whose outer edge IS a thin black panel frame
    if (w >= 32 && h >= 32) {
      const mIn = Math.min(28, Math.max(8, Math.floor(Math.min(w, h) / 40)));
      const inSamp = [];
      const sx = Math.max(1, Math.floor((w - 2 * mIn) / 48));
      const sy = Math.max(1, Math.floor((h - 2 * mIn) / 48));
      for (let x = mIn; x < w - mIn; x += sx) {
        inSamp.push(gray[mIn * w + x], gray[(h - 1 - mIn) * w + x]);
      }
      for (let y = mIn; y < h - mIn; y += sy) {
        inSamp.push(gray[y * w + mIn], gray[y * w + (w - 1 - mIn)]);
      }
      if (median(inSamp) >= 120) {
        let darkPx = 0;
        const step = Math.max(1, Math.floor((w * h) / 8192));
        let cnt = 0;
        for (let i = 0; i < w * h; i += step) {
          if (gray[i] < 40) darkPx++;
          cnt++;
        }
        if (darkPx / Math.max(1, cnt) < 0.20) return { gray, w, h };
      }
    }
    darkBg = true;
    // Measure dark border noise floor (p98 of border pixels < 80) to cleanly strip grainy black scan margins
    const darkBorder = [];
    const rStepX = Math.max(1, Math.floor(w / 64));
    const rStepY = Math.max(1, Math.floor(h / 64));
    const rMax = (w >= 32 && h >= 32) ? 4 : 1;
    for (let k = 0; k < rMax; k++) {
      for (let x = 0; x < w; x += rStepX) {
        const vt = gray[k * w + x], vb = gray[(h - 1 - k) * w + x];
        if (vt < 80) darkBorder.push(vt);
        if (vb < 80) darkBorder.push(vb);
      }
      for (let y = 0; y < h; y += rStepY) {
        const vl = gray[y * w + k], vr = gray[y * w + (w - 1 - k)];
        if (vl < 80) darkBorder.push(vl);
        if (vr < 80) darkBorder.push(vr);
      }
    }
    darkBorder.sort((a, b) => a - b);
    const bP98 = darkBorder.length ? darkBorder[Math.min(darkBorder.length - 1, Math.floor(0.98 * (darkBorder.length - 1)))] : bMed;
    thr = Math.max(24, Math.min(68, Math.max(Math.round(bMed) + 18, Math.round(bP98) + 16)));
  } else if (bMed >= 170) {
    darkBg = false;
    thr = Math.min(231, Math.max(120, Math.round(bMed) - 18));
  } else {
    return { gray, w, h };
  }

  const mask = new Uint8Array(w * h);
  for (let i = 0; i < mask.length; i++) {
    const v = gray[i];
    mask[i] = darkBg ? (v > thr ? 1 : 0) : (v < thr ? 1 : 0);
  }
  stripScannerEdgeLines(mask, w, h);

  const rowCnt = new Int32Array(h);
  const colCnt = new Int32Array(w);
  for (let y = 0; y < h; y++) {
    const off = y * w;
    let rc = 0;
    for (let x = 0; x < w; x++) {
      if (mask[off + x]) {
        rc++;
        colCnt[x]++;
      }
    }
    rowCnt[y] = rc;
  }

  const minColPx = Math.max(2, Math.floor(h / 200));
  const minRowPx = Math.max(2, Math.floor(w / 200));
  const xSpan = significantSpan(colCnt, minColPx, h, mask, w, h, 1);
  const ySpan = significantSpan(rowCnt, minRowPx, w, mask, w, h, 0);
  if (!xSpan || !ySpan) return { gray, w, h };

  let bx0 = Math.max(0, xSpan[0] - pad);
  let bx1 = Math.min(w, xSpan[1] + 1 + pad);
  let by0 = Math.max(0, ySpan[0] - pad);
  let by1 = Math.min(h, ySpan[1] + 1 + pad);
  [bx0, by0, bx1, by1] = trimOppositePolarityEdges(gray, w, bx0, by0, bx1, by1, darkBg, pad);
  if (bx1 - bx0 < w * 0.40 || by1 - by0 < h * 0.40) return { gray, w, h };
  if (bx0 === 0 && by0 === 0 && bx1 === w && by1 === h) return { gray, w, h };
  return cropGray(gray, w, h, [bx0, by0, bx1, by1]);
}

/** O(256) histogram-LUT clamped auto-levels + lifted-black shadow-floor taper (exact Python v2.0.0 parity). */
export function normalizeLevels(gray, w, h) {
  const n = w * h;
  if (n <= 0) return gray;
  const hist = new Uint32Array(256);
  for (let i = 0; i < n; i++) hist[gray[i]]++;

  const cdf = new Uint32Array(256);
  let run = 0;
  for (let v = 0; v < 256; v++) {
    run += hist[v];
    cdf[v] = run;
  }

  const histPct = (pct) => {
    if (n <= 1) {
      for (let v = 0; v < 256; v++) if (cdf[v] >= 1) return v;
      return 0;
    }
    const idx = (pct / 100.0) * (n - 1);
    const iLo = Math.floor(idx);
    const iHi = Math.ceil(idx);
    let vLo = 0;
    while (vLo < 255 && cdf[vLo] < iLo + 1) vLo++;
    if (iLo === iHi) return vLo;
    let vHi = vLo;
    while (vHi < 255 && cdf[vHi] < iHi + 1) vHi++;
    return vLo + (idx - iLo) * (vHi - vLo);
  };

  const lo = histPct(0.5);
  const hi = histPct(97.2);
  const lutF = new Float32Array(256);
  for (let v = 0; v < 256; v++) lutF[v] = v;
  let changed = false;

  if (hi - lo >= 120.0 && lo <= 64.0 && hi >= 186.0) {
    const loC = Math.min(lo, 56.0);
    const hiC = Math.max(hi, 196.0);
    if (hiC - loC > 1.0 && (loC > 0.0 || hiC < 255.0)) {
      const scale = 255.0 / (hiC - loC);
      for (let v = 0; v < 256; v++) {
        lutF[v] = Math.max(0.0, Math.min(255.0, (lutF[v] - loC) * scale));
      }
      changed = true;
    }
  }

  // Smooth lifted-black shadow-floor taper (handles dark covers & vintage night scans without crushing bright art)
  const medIn = histPct(50.0);
  const medPost = lutF[Math.max(0, Math.min(255, Math.round(medIn)))];
  if (medPost <= 48.0) {
    const p10In = histPct(10.0);
    const p10Post = lutF[Math.max(0, Math.min(255, Math.round(p10In)))];
    if (p10Post >= 10.0 && p10Post <= 38.0) {
      const rawShift = (medPost - p10Post <= 10.0)
        ? Math.max(p10Post - 2.0, medPost - 6.0)
        : (p10Post - 2.0);
      const shift = Math.min(rawShift, 28.0);
      if (shift > 2.0) {
        for (let v = 0; v < 256; v++) {
          const taper = Math.max(0.0, Math.min(1.0, (90.0 - lutF[v]) / 40.0));
          lutF[v] = Math.max(0.0, Math.min(255.0, lutF[v] - shift * taper));
        }
        changed = true;
      }
    }
  }

  if (!changed) return gray;
  const lut = new Uint8Array(256);
  for (let v = 0; v < 256; v++) lut[v] = lutF[v] | 0;
  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) out[i] = lut[gray[i]];
  return out;
}
