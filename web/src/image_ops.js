/** Grayscale decoding, spread splitting, print folio pruning, margin trim, auto-levels, and resampling. */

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

/** Detect blank / uniform scanner separator pages while preserving sparse minimalist title pages. */
export function isBlankPage(gray, w, h) {
  const n = w * h;
  if (n === 0) return true;
  let sum = 0;
  let sumSq = 0;
  let darkPx = 0;
  let brightPx = 0;
  for (let i = 0; i < n; i++) {
    const v = gray[i];
    sum += v;
    sumSq += v * v;
    if (v < 190) darkPx++;
    if (v > 65) brightPx++;
  }
  const mean = sum / n;
  const variance = Math.max(0, sumSq / n - mean * mean);
  const std = Math.sqrt(variance);
  if (std >= 4.0) return false;
  if (mean >= 128 && darkPx >= 64) return false;
  if (mean < 128 && brightPx >= 64) return false;
  return true;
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

/** Rotate grayscale WxH image 90 deg CW or CCW (returns { gray, w: h, h: w }). */
export function rotateGray90(gray, w, h, dir = "cw") {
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

/** High-quality grayscale resize using browser bicubic/Lanczos-grade canvas resampling. */
export function resizeGray(gray, sw, sh, dw, dh) {
  if (sw === dw && sh === dh) return new Uint8Array(gray);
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
 * Strip isolated floating print page numbers (folios) in the outer bottom margin below a closed panel border,
 * matching komapress.image_ops.prune_page_numbers (scanner-edge & vintage paper safe).
 */
export function prunePageNumbers(gray, w, h) {
  if (w < 300 || h < 450) return gray;
  const bMed = borderMedian(gray, w, h);
  let darkBg;
  let inkThr;
  if (bMed >= 175) {
    darkBg = false;
    inkThr = Math.min(205, Math.max(110, Math.round(bMed - 35)));
  } else if (bMed <= 60) {
    darkBg = true;
    inkThr = Math.max(55, Math.round(bMed + 45));
  } else {
    return gray;
  }
  const bgFill = Math.max(0, Math.min(255, Math.round(bMed)));

  const yBand0 = Math.max(0, Math.floor(h * 0.87));
  const bh = h - yBand0;
  if (bh < 20) return gray;

  // Build binary ink mask in bottom 13% strip & strip only continuous 1..4px scanner spine lines
  const ink = new Uint8Array(bh * w);
  for (let r = 0; r < bh; r++) {
    const rowOff = (yBand0 + r) * w;
    for (let x = 0; x < w; x++) {
      const v = gray[rowOff + x];
      ink[r * w + x] = darkBg ? (v > inkThr ? 1 : 0) : (v < inkThr ? 1 : 0);
    }
  }
  for (let strip = 0; strip < 4; strip++) {
    let occL = 0, occR = 0;
    for (let r = 0; r < bh; r++) {
      if (ink[r * w + strip]) occL++;
      if (ink[r * w + (w - 1 - strip)]) occR++;
    }
    if (occL / bh >= 0.45) {
      for (let r = 0; r < bh; r++) ink[r * w + strip] = 0;
    }
    if (occR / bh >= 0.45) {
      for (let r = 0; r < bh; r++) ink[r * w + (w - 1 - strip)] = 0;
    }
    let occB = 0;
    const br = bh - 1 - strip;
    if (br >= 0) {
      for (let x = 0; x < w; x++) if (ink[br * w + x]) occB++;
      if (occB / w >= 0.45) {
        for (let x = 0; x < w; x++) ink[br * w + x] = 0;
      }
    }
  }

  // Row ink counts in bottom band
  const rowCnt = new Int32Array(bh);
  for (let r = 0; r < bh; r++) {
    let s = 0;
    const off = r * w;
    for (let x = 0; x < w; x++) s += ink[off + x];
    rowCnt[r] = s;
  }

  // Scan upward from bottom for compact ink run (skipping tiny stray dust <16 total px)
  let rEnd = bh - 1;
  let foundFolio = null;
  while (rEnd >= 4) {
    while (rEnd >= 0 && rowCnt[rEnd] === 0) rEnd--;
    if (rEnd < 4) break;
    let rStart = rEnd;
    let gap = 0;
    while (rStart > 0) {
      if (rowCnt[rStart - 1] > 0) {
        rStart--;
        gap = 0;
      } else if (gap < 2 && rStart >= 2 && rowCnt[rStart - 2] > 0) {
        rStart--;
        gap++;
      } else {
        break;
      }
    }
    const fH = rEnd - rStart + 1;
    let totalPx = 0;
    let xMin = w, xMax = -1;
    for (let r = rStart; r <= rEnd; r++) {
      const off = r * w;
      for (let x = 0; x < w; x++) {
        if (ink[off + x]) {
          totalPx++;
          if (x < xMin) xMin = x;
          if (x > xMax) xMax = x;
        }
      }
    }
    if (totalPx < 16 && fH <= 6) {
      // Stray scanner dust speck below folio -> keep scanning up
      rEnd = rStart - 1;
      continue;
    }
    const fW = xMax - xMin + 1;
    // Check clean whitespace separation above folio (>= 5px) & horizontal panel border above that
    let emptyAbove = 0;
    for (let r = rStart - 1; r >= 0 && rowCnt[r] === 0; r--) emptyAbove++;
    if (
      fH >= 6 &&
      fH <= Math.max(42, Math.round(h * 0.036)) &&
      fW >= 4 &&
      fW <= Math.max(115, Math.round(w * 0.13)) &&
      fW <= fH * 4.5 &&
      emptyAbove >= 5
    ) {
      // Verify compact digit kerning (no widely spaced cover credit letters!)
      const colHas = new Uint8Array(fW);
      for (let r = rStart; r <= rEnd; r++) {
        const off = r * w + xMin;
        for (let dx = 0; dx < fW; dx++) if (ink[off + dx]) colHas[dx] = 1;
      }
      let maxInternalGap = 0;
      let curGap = 0;
      let seen = false;
      for (let dx = 0; dx < fW; dx++) {
        if (colHas[dx]) {
          if (seen && curGap > maxInternalGap) maxInternalGap = curGap;
          curGap = 0;
          seen = true;
        } else if (seen) {
          curGap++;
        }
      }
      const compactKerning = maxInternalGap <= Math.max(6, Math.round(fH * 0.45));
      // Verify genuine closed horizontal panel border above the whitespace gap
      const borderSearchBot = yBand0 + rStart - emptyAbove;
      const borderSearchTop = Math.max(0, borderSearchBot - Math.max(36, Math.round(h * 0.06)));
      let hasPanelBorder = false;
      for (let y = borderSearchBot; y >= borderSearchTop; y--) {
        let run = 0;
        let maxRun = 0;
        const off = y * w;
        for (let x = 0; x < w; x++) {
          const v = gray[off + x];
          if (darkBg ? v > inkThr : v < inkThr) {
            run++;
            if (run > maxRun) maxRun = run;
          } else {
            run = 0;
          }
        }
        if (maxRun >= w * 0.25) {
          hasPanelBorder = true;
          break;
        }
      }
      if (compactKerning && hasPanelBorder) {
        foundFolio = [xMin, yBand0 + rStart, xMax + 1, yBand0 + rEnd + 1];
      }
    }
    break;
  }

  if (!foundFolio) return gray;
  const out = new Uint8Array(gray);
  const pad = 2;
  const x0 = Math.max(0, foundFolio[0] - pad);
  const y0 = Math.max(0, foundFolio[1] - pad);
  const x1 = Math.min(w, foundFolio[2] + pad);
  const y1 = Math.min(h, foundFolio[3] + pad);
  for (let y = y0; y < y1; y++) {
    out.fill(bgFill, y * w + x0, y * w + x1);
  }
  return out;
}

/** Trim outer scanner margins (white or black) while leaving `pad` px of breathing room. */
export function trimMargins(gray, w, h, pad = 6) {
  const bMed = borderMedian(gray, w, h);
  const darkBg = bMed < 80;
  const thr = darkBg ? 24 : 244;
  const minRowPx = Math.max(2, Math.round(w * 0.005));
  const minColPx = Math.max(2, Math.round(h * 0.005));

  let y0 = 0;
  while (y0 < h) {
    let cnt = 0;
    const off = y0 * w;
    for (let x = 0; x < w; x++) if (darkBg ? gray[off + x] > thr : gray[off + x] < thr) cnt++;
    if (cnt >= minRowPx) break;
    y0++;
  }
  let y1 = h - 1;
  while (y1 > y0) {
    let cnt = 0;
    const off = y1 * w;
    for (let x = 0; x < w; x++) if (darkBg ? gray[off + x] > thr : gray[off + x] < thr) cnt++;
    if (cnt >= minRowPx) break;
    y1--;
  }
  let x0 = 0;
  while (x0 < w) {
    let cnt = 0;
    for (let y = y0; y <= y1; y++) if (darkBg ? gray[y * w + x0] > thr : gray[y * w + x0] < thr) cnt++;
    if (cnt >= minColPx) break;
    x0++;
  }
  let x1 = w - 1;
  while (x1 > x0) {
    let cnt = 0;
    for (let y = y0; y <= y1; y++) if (darkBg ? gray[y * w + x1] > thr : gray[y * w + x1] < thr) cnt++;
    if (cnt >= minColPx) break;
    x1--;
  }

  if (x1 - x0 < 32 || y1 - y0 < 32) return { gray, w, h };
  const bx0 = Math.max(0, x0 - pad);
  const by0 = Math.max(0, y0 - pad);
  const bx1 = Math.min(w, x1 + 1 + pad);
  const by1 = Math.min(h, y1 + 1 + pad);
  return cropGray(gray, w, h, [bx0, by0, bx1, by1]);
}

/** O(256) histogram-LUT auto-levels with lifted-black dark-sky protection. */
export function normalizeLevels(gray, w, h) {
  const n = w * h;
  const hist = new Uint32Array(256);
  for (let i = 0; i < n; i++) hist[gray[i]]++;

  const pct = (p) => {
    const target = Math.floor((n - 1) * p);
    let acc = 0;
    for (let v = 0; v < 256; v++) {
      acc += hist[v];
      if (acc > target) return v;
    }
    return 255;
  };

  let lo = pct(0.015);
  let hi = pct(0.985);
  const p50 = pct(0.50);
  // Dark-sky floor: protect atmospheric lifted-black night pages from crushing shadows
  if (p50 < 65 && lo > 18) lo = Math.min(lo, 12);
  lo = Math.min(lo, 40);
  hi = Math.max(hi, 215);
  if (hi - lo < 40 || (lo <= 3 && hi >= 252)) return gray;

  const lut = new Uint8Array(256);
  const scale = 255.0 / (hi - lo);
  for (let v = 0; v < 256; v++) {
    lut[v] = Math.max(0, Math.min(255, Math.round((v - lo) * scale)));
  }
  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) out[i] = lut[gray[i]];
  return out;
}
