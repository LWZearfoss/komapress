/**
 * WASM-accelerated panel detection: white/black/gray gutters, 3-pass border-validated XY-cut,
 * C11-WASM 8-CC pinwheel splitter, Sparse-Radon diagonal polygon masking, wide panoramic sub-split,
 * and 4-koma / topological RTL/LTR reading order.
 */

import { borderMedian } from "./image_ops.js";
import { boxProjectU8Wasm, ccFindBboxesSubboxDsWasm } from "./wasm.js";

function findRuns(mask) {
  const runs = [];
  let inRun = false;
  let start = 0;
  for (let i = 0; i < mask.length; i++) {
    if (mask[i]) {
      if (!inRun) {
        inRun = true;
        start = i;
      }
    } else if (inRun) {
      runs.push([start, i]);
      inRun = false;
    }
  }
  if (inRun) runs.push([start, mask.length]);
  return runs;
}

/** Sutherland-Hodgman convex polygon clipping against half-plane nx*x + ny*y + c >= 0. */
function clipPolygonHalfPlane(poly, nx, ny, c) {
  if (!poly || poly.length < 3) return [];
  const out = [];
  const n = poly.length;
  for (let i = 0; i < n; i++) {
    const a = poly[i];
    const b = poly[(i + 1) % n];
    const da = nx * a[0] + ny * a[1] + c;
    const db = nx * b[0] + ny * b[1] + c;
    if (da >= 0) out.push(a);
    if ((da >= 0) !== (db >= 0)) {
      const t = da / (da - db);
      out.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
    }
  }
  return out;
}

function polyBbox(poly, imgW, imgH) {
  let x0 = imgW, y0 = imgH, x1 = 0, y1 = 0;
  for (const [x, y] of poly) {
    if (x < x0) x0 = x;
    if (y < y0) y0 = y;
    if (x > x1) x1 = x;
    if (y > y1) y1 = y;
  }
  return [
    Math.max(0, Math.floor(x0)),
    Math.max(0, Math.floor(y0)),
    Math.min(imgW, Math.ceil(x1)),
    Math.min(imgH, Math.ceil(y1)),
  ];
}

function polyArea(poly) {
  let a = 0;
  for (let i = 0; i < poly.length; i++) {
    const [x0, y0] = poly[i];
    const [x1, y1] = poly[(i + 1) % poly.length];
    a += x0 * y1 - x1 * y0;
  }
  return Math.abs(a) * 0.5;
}

/** Verify a candidate horizontal or vertical gutter has flanking dark ink and doesn't slice a speech bubble. */
function isValidGutter(gray, imgW, box, axis, cutStart, cutEnd, darkBg) {
  const [x0, y0, x1, y1] = box;
  const bw = x1 - x0;
  const bh = y1 - y0;
  const flank = 8;
  let sideA = 0, sideB = 0;

  if (axis === "h") {
    const a0 = Math.max(y0, cutStart - flank);
    const a1 = cutStart;
    const b0 = cutEnd;
    const b1 = Math.min(y1, cutEnd + flank);
    if (a1 <= a0 || b1 <= b0) return false;
    for (let x = x0; x < x1; x++) {
      let hasA = false, hasB = false;
      for (let y = a0; y < a1; y++) {
        const v = gray[y * imgW + x];
        if (darkBg ? v > 150 : v < 130) { hasA = true; break; }
      }
      for (let y = b0; y < b1; y++) {
        const v = gray[y * imgW + x];
        if (darkBg ? v > 150 : v < 130) { hasB = true; break; }
      }
      if (hasA) sideA++;
      if (hasB) sideB++;
    }
    return sideA / bw >= 0.22 && sideB / bw >= 0.22;
  } else {
    const a0 = Math.max(x0, cutStart - flank);
    const a1 = cutStart;
    const b0 = cutEnd;
    const b1 = Math.min(x1, cutEnd + flank);
    if (a1 <= a0 || b1 <= b0) return false;
    for (let y = y0; y < y1; y++) {
      let hasA = false, hasB = false;
      const off = y * imgW;
      for (let x = a0; x < a1; x++) {
        const v = gray[off + x];
        if (darkBg ? v > 150 : v < 130) { hasA = true; break; }
      }
      for (let x = b0; x < b1; x++) {
        const v = gray[off + x];
        if (darkBg ? v > 150 : v < 130) { hasB = true; break; }
      }
      if (hasA) sideA++;
      if (hasB) sideB++;
    }
    return sideA / bh >= 0.22 && sideB / bh >= 0.22;
  }
}

/** Find clean straight XY-cut splits using C11-WASM box_project_u8. */
function xySplitRecursive(gray, contentMask, darkMask, imgW, imgH, box, darkBg, depth = 0) {
  if (depth > 8) return [box];
  const proj = boxProjectU8Wasm(contentMask, darkMask, imgW, imgH, box[0], box[1], box[2], box[3]);
  if (!proj) return [];
  const tbox = proj.trim;
  const bw = tbox[2] - tbox[0];
  const bh = tbox[3] - tbox[1];
  const minW = Math.max(48, Math.round(imgW * 0.08));
  const minH = Math.max(48, Math.round(imgH * 0.06));
  if (bw < minW || bh < minH) return [tbox];

  // Re-project tightly trimmed box if trim shrank significantly
  const p = (tbox[0] !== box[0] || tbox[1] !== box[1] || tbox[2] !== box[2] || tbox[3] !== box[3])
    ? (boxProjectU8Wasm(contentMask, darkMask, imgW, imgH, tbox[0], tbox[1], tbox[2], tbox[3]) || proj)
    : proj;

  const passes = [
    { frac: 0.012, minGap: 3 },
    { frac: 0.038, minGap: 4 },
    { frac: 0.075, minGap: 5 },
  ];

  for (const pass of passes) {
    const tryAxis = (axis) => {
      const sums = axis === "h" ? p.rowSums : p.colSums;
      const dSums = axis === "h" ? p.darkRowSums : p.darkColSums;
      const cross = axis === "h" ? bw : bh;
      const span = axis === "h" ? bh : bw;
      const minChild = axis === "h" ? minH : minW;
      const quiet = new Uint8Array(span);
      const maxInk = Math.max(2, Math.round(cross * pass.frac));
      const maxDark = Math.max(1, Math.round(cross * (pass.frac * 0.65)));
      for (let i = 0; i < span; i++) {
        if (sums[i] <= maxInk && (!dSums || dSums[i] <= maxDark)) quiet[i] = 1;
      }
      const runs = findRuns(quiet).filter(([s, e]) => {
        const gapLen = e - s;
        if (gapLen < pass.minGap) return false;
        if (s < minChild || span - e < minChild) return false;
        const absS = (axis === "h" ? tbox[1] : tbox[0]) + s;
        const absE = (axis === "h" ? tbox[1] : tbox[0]) + e;
        return pass.frac <= 0.015 || isValidGutter(gray, imgW, tbox, axis, absS, absE, darkBg);
      });
      if (!runs.length) return null;
      const pieces = [];
      let prev = 0;
      for (const [s, e] of runs) {
        if (s - prev >= minChild) {
          pieces.push(
            axis === "h"
              ? [tbox[0], tbox[1] + prev, tbox[2], tbox[1] + s]
              : [tbox[0] + prev, tbox[1], tbox[0] + s, tbox[3]]
          );
        }
        prev = e;
      }
      if (span - prev >= minChild) {
        pieces.push(
          axis === "h"
            ? [tbox[0], tbox[1] + prev, tbox[2], tbox[3]]
            : [tbox[0] + prev, tbox[1], tbox[2], tbox[3]]
        );
      }
      return pieces.length >= 2 ? pieces : null;
    };

    // Prefer horizontal rows first (standard manga reading strips), then vertical columns
    const hSplit = tryAxis("h");
    if (hSplit) {
      const out = [];
      for (const sub of hSplit) {
        out.push(...xySplitRecursive(gray, contentMask, darkMask, imgW, imgH, sub, darkBg, depth + 1));
      }
      return out;
    }
    const vSplit = tryAxis("v");
    if (vSplit) {
      const out = [];
      for (const sub of vSplit) {
        out.push(...xySplitRecursive(gray, contentMask, darkMask, imgW, imgH, sub, darkBg, depth + 1));
      }
      return out;
    }
  }

  return [tbox];
}

/** Sparse-Radon slanted/diagonal-gutter detector returning polygon-masked sub-regions (or null). */
function tryDiagonalSplit(gray, imgW, imgH, box, poly, darkBg, depth = 0) {
  if (depth >= 2) return null;
  const [x0, y0, x1, y1] = box;
  const bw = x1 - x0;
  const bh = y1 - y0;
  if (bw < 160 || bh < 160 || bw * bh < imgW * imgH * 0.12) return null;

  const ds = Math.max(2, Math.floor(Math.min(bw, bh) / 160));
  const dw = Math.floor(bw / ds);
  const dh = Math.floor(bh / ds);
  if (dw < 40 || dh < 40) return null;

  const gutMask = new Uint8Array(dw * dh);
  const darkMask = new Uint8Array(dw * dh);
  const cx = dw * 0.5;
  const cy = dh * 0.5;

  for (let r = 0; r < dh; r++) {
    const sy = y0 + Math.min(bh - 1, r * ds + (ds >> 1));
    const srcOff = sy * imgW + x0;
    const dstOff = r * dw;
    for (let c = 0; c < dw; c++) {
      const v = gray[srcOff + Math.min(bw - 1, c * ds + (ds >> 1))];
      if (darkBg) {
        gutMask[dstOff + c] = v <= 30 ? 1 : 0;
        darkMask[dstOff + c] = v >= 135 ? 1 : 0;
      } else {
        gutMask[dstOff + c] = v >= 228 ? 1 : 0;
        darkMask[dstOff + c] = v <= 125 ? 1 : 0;
      }
    }
  }

  // Test slanted angles: horizontal-ish (-42..-8, +8..+42) and vertical-ish (50..82, -82..-50)
  const angles = [];
  for (let a = -42; a <= -8; a += 2) angles.push(a);
  for (let a = 8; a <= 42; a += 2) angles.push(a);
  for (let a = 50; a <= 82; a += 2) angles.push(a);
  for (let a = -82; a <= -50; a += 2) angles.push(a);

  const diag = Math.ceil(Math.hypot(dw, dh));
  const nBins = diag * 2 + 2;
  const binTot = new Int32Array(nBins);
  const binGut = new Int32Array(nBins);
  const binInk = new Int32Array(nBins);

  let best = null;

  for (const deg of angles) {
    const rad = (deg * Math.PI) / 180;
    const nx = -Math.sin(rad);
    const ny = Math.cos(rad);
    binTot.fill(0);
    binGut.fill(0);
    binInk.fill(0);

    for (let r = 0; r < dh; r++) {
      const ry = r - cy;
      const off = r * dw;
      for (let c = 0; c < dw; c++) {
        const b = Math.round((c - cx) * nx + ry * ny) + diag;
        binTot[b]++;
        if (gutMask[off + c]) binGut[b]++;
        if (darkMask[off + c]) binInk[b]++;
      }
    }

    const minChord = Math.min(dw, dh) * 0.48;
    const cand = new Uint8Array(nBins);
    for (let b = 2; b < nBins - 2; b++) {
      if (binTot[b] >= minChord && binGut[b] / binTot[b] >= 0.64 && binInk[b] / binTot[b] <= 0.10) {
        cand[b] = 1;
      }
    }
    const runs = findRuns(cand);
    for (const [gs, ge] of runs) {
      const rw = ge - gs;
      if (rw < 2 || rw > Math.max(12, Math.round(Math.min(dw, dh) * 0.10))) continue;
      // Check flanking straight ink borders on BOTH sides of corridor!
      let flankA = 0, flankB = 0;
      for (let d = 1; d <= 3; d++) {
        if (gs - d >= 0 && binTot[gs - d] >= minChord) flankA = Math.max(flankA, binInk[gs - d] / binTot[gs - d]);
        if (ge - 1 + d < nBins && binTot[ge - 1 + d] >= minChord) flankB = Math.max(flankB, binInk[ge - 1 + d] / binTot[ge - 1 + d]);
      }
      if (flankA < 0.24 || flankB < 0.24) continue;

      let gutSum = 0, totSum = 0;
      for (let b = gs; b < ge; b++) { gutSum += binGut[b]; totSum += binTot[b]; }
      const gutFrac = gutSum / Math.max(1, totSum);
      const score = gutFrac + 0.5 * Math.min(flankA, flankB) - (rw > 6 ? 0.04 * (rw - 6) : 0);
      if (!best || score > best.score) {
        best = { deg, nx, ny, bMid: (gs + ge - 1) * 0.5 - diag, rw, score };
      }
    }
  }

  if (!best) return null;

  // Convert line normal/offset back to full-page coordinates
  const pxMid = x0 + cx * ds;
  const pyMid = y0 + cy * ds;
  const cOff = -(best.nx * pxMid + best.ny * pyMid) - best.bMid * ds;
  const halfGap = Math.max(2, best.rw * ds * 0.35);

  // Left-third vs right-third parallelism check (rejects tapered diagonal swords!)
  const tx = -best.ny;
  const ty = best.nx;
  const measureWidthAt = (tFrac) => {
    const span = Math.min(bw, bh) * 0.65;
    const t = (tFrac - 0.5) * span;
    const bx = pxMid + best.nx * best.bMid * ds + tx * t;
    const by = pyMid + best.ny * best.bMid * ds + ty * t;
    let wPos = 0, wNeg = 0;
    const maxStep = Math.round(best.rw * ds * 1.8) + 8;
    for (let s = 0; s < maxStep; s++) {
      const ix = Math.round(bx + best.nx * s);
      const iy = Math.round(by + best.ny * s);
      if (ix < x0 || ix >= x1 || iy < y0 || iy >= y1) break;
      const v = gray[iy * imgW + ix];
      if (darkBg ? v <= 45 : v >= 215) wPos++; else break;
    }
    for (let s = 1; s < maxStep; s++) {
      const ix = Math.round(bx - best.nx * s);
      const iy = Math.round(by - best.ny * s);
      if (ix < x0 || ix >= x1 || iy < y0 || iy >= y1) break;
      const v = gray[iy * imgW + ix];
      if (darkBg ? v <= 45 : v >= 215) wNeg++; else break;
    }
    return wPos + wNeg;
  };
  const wl = measureWidthAt(0.25);
  const wr = measureWidthAt(0.75);
  if (Math.min(wl, wr) < 4 || Math.max(wl, wr) > Math.max(Math.min(wl, wr) * 1.45, Math.min(wl, wr) + 8)) {
    return null;
  }

  const basePoly = poly || [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
  const pPos = clipPolygonHalfPlane(basePoly, best.nx, best.ny, cOff - halfGap);
  const pNeg = clipPolygonHalfPlane(basePoly, -best.nx, -best.ny, -cOff - halfGap);
  const origArea = polyArea(basePoly);
  if (pPos.length < 3 || pNeg.length < 3) return null;
  if (polyArea(pPos) < origArea * 0.12 || polyArea(pNeg) < origArea * 0.12) return null;

  const r1 = { box: polyBbox(pNeg, imgW, imgH), polygon: pNeg };
  const r2 = { box: polyBbox(pPos, imgW, imgH), polygon: pPos };
  const out = [];
  for (const r of [r1, r2]) {
    const sub = tryDiagonalSplit(gray, imgW, imgH, r.box, r.polygon, darkBg, depth + 1);
    if (sub) out.push(...sub);
    else out.push(r);
  }
  return out;
}

/** Optional bubble-safe wide panoramic panel sub-split (2.2:1..5:1 aspect -> zoomed RTL/LTR halves). */
function maybeSplitWideRegion(gray, imgW, imgH, reg, rtl) {
  if (reg.polygon) return [reg];
  const [x0, y0, x1, y1] = reg.box;
  const bw = x1 - x0;
  const bh = y1 - y0;
  const asp = bw / Math.max(1, bh);
  if (bh < Math.max(150, imgH * 0.14) || asp < 2.2 || asp > 5.0) return [reg];

  const mid = (x0 + x1) >> 1;
  const band = Math.round(bw * 0.12);
  let bestX = mid;
  let bestInk = Infinity;
  for (let x = mid - band; x <= mid + band; x++) {
    let ink = 0;
    for (let y = y0 + 4; y < y1 - 4; y += 2) {
      if (gray[y * imgW + x] < 180) ink++;
    }
    if (ink < bestInk) {
      bestInk = ink;
      bestX = x;
    }
  }
  const left = { box: [x0, y0, bestX, y1], polygon: null };
  const right = { box: [bestX, y0, x1, y1], polygon: null };
  return rtl ? [right, left] : [left, right];
}

/** Topological RTL/LTR reading order with automatic dual-column 4-koma detection. */
function orderRegions(regions, rtl = true) {
  if (regions.length <= 1) return regions;

  // Detect dual-column 4-koma (6..10 roughly equal-width boxes split into clean left & right columns)
  if (regions.length >= 6 && regions.length <= 10) {
    const xs = regions.map((r) => (r.box[0] + r.box[2]) * 0.5);
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const midX = (minX + maxX) * 0.5;
    const left = regions.filter((r) => (r.box[0] + r.box[2]) * 0.5 < midX);
    const right = regions.filter((r) => (r.box[0] + r.box[2]) * 0.5 >= midX);
    if (left.length >= 3 && right.length >= 3 && Math.abs(left.length - right.length) <= 1) {
      const maxLeftEdge = Math.max(...left.map((r) => r.box[2]));
      const minRightEdge = Math.min(...right.map((r) => r.box[0]));
      if (minRightEdge - maxLeftEdge >= 8) {
        const sortY = (arr) => arr.slice().sort((a, b) => a.box[1] - b.box[1]);
        return rtl ? [...sortY(right), ...sortY(left)] : [...sortY(left), ...sortY(right)];
      }
    }
  }

  // Row-band topological sort: group panels sharing significant vertical overlap, then sort RTL/LTR
  const sorted = regions.slice().sort((a, b) => a.box[1] - b.box[1]);
  const rows = [];
  for (const r of sorted) {
    let placed = false;
    for (const row of rows) {
      const rTop = Math.min(...row.map((k) => k.box[1]));
      const rBot = Math.max(...row.map((k) => k.box[3]));
      const ov = Math.min(rBot, r.box[3]) - Math.max(rTop, r.box[1]);
      const minH = Math.min(rBot - rTop, r.box[3] - r.box[1]);
      if (ov > minH * 0.35) {
        row.push(r);
        placed = true;
        break;
      }
    }
    if (!placed) rows.push([r]);
  }
  const out = [];
  for (const row of rows) {
    row.sort((a, b) => {
      const ax = (a.box[0] + a.box[2]) * 0.5;
      const bx = (b.box[0] + b.box[2]) * 0.5;
      return rtl ? bx - ax : ax - bx;
    });
    out.push(...row);
  }
  return out;
}

/**
 * Detect ordered panel regions `{ box: [x0, y0, x1, y1], polygon: [[x,y],...] | null }` + canvas `bg` (255 or 0).
 */
export function detectPanelRegions(gray, w, h, opts = {}) {
  const { rtl = true, diagonalPanels = true, splitWidePanels = false } = opts;

  // Continuous ultra-tall webtoon strip -> full-width Suri strips
  if (h > w * 2.8) {
    const stripH = Math.max(300, Math.round(w * 1.35));
    const strips = [];
    for (let y = 0; y < h; y += stripH) {
      strips.push({ box: [0, y, w, Math.min(h, y + stripH)], polygon: null });
    }
    return { regions: strips, bg: borderMedian(gray, w, h) < 80 ? 0 : 255 };
  }

  const bMed = borderMedian(gray, w, h);
  const darkBg = bMed < 80;
  const bg = darkBg ? 0 : 255;

  const n = w * h;
  const contentMask = new Uint8Array(n);
  const darkMask = new Uint8Array(n);
  if (darkBg) {
    for (let i = 0; i < n; i++) {
      const v = gray[i];
      if (v > 32) contentMask[i] = 1;
      if (v > 125) darkMask[i] = 1;
    }
  } else {
    for (let i = 0; i < n; i++) {
      const v = gray[i];
      if (v < 212) contentMask[i] = 1;
      if (v < 115) darkMask[i] = 1;
    }
  }

  let boxes = xySplitRecursive(gray, contentMask, darkMask, w, h, [0, 0, w, h], darkBg, 0);

  // C11-WASM 8-CC pinwheel / staggered fallback if a large box resisted straight XY-cut
  const refined = [];
  for (const b of boxes) {
    const bw = b[2] - b[0];
    const bh = b[3] - b[1];
    if (bw * bh >= w * h * 0.35 && boxes.length <= 3) {
      const step = Math.max(2, Math.floor(Math.min(bw, bh) / 140));
      const ccs = ccFindBboxesSubboxDsWasm(
        contentMask, w, h, b[0], b[1], b[2], b[3], step,
        Math.max(12, Math.round((bw / step) * 0.14)),
        Math.max(180, Math.round((bw * bh) / (step * step) * 0.05)),
        16
      );
      if (ccs.length >= 2 && ccs.length <= 8) {
        const cov = ccs.reduce((acc, c) => acc + (c[2] - c[0]) * (c[3] - c[1]), 0);
        if (cov <= bw * bh * 1.18 && cov >= bw * bh * 0.45) {
          refined.push(...ccs);
          continue;
        }
      }
    }
    refined.push(b);
  }

  let regions = refined.map((box) => ({ box, polygon: null }));

  // Diagonal / slanted-gutter polygon masking
  if (diagonalPanels) {
    const diagOut = [];
    for (const r of regions) {
      const split = tryDiagonalSplit(gray, w, h, r.box, r.polygon, darkBg, 0);
      if (split) diagOut.push(...split);
      else diagOut.push(r);
    }
    regions = diagOut;
  }

  // Optional wide panoramic sub-split
  if (splitWidePanels) {
    const wideOut = [];
    for (const r of regions) wideOut.push(...maybeSplitWideRegion(gray, w, h, r, rtl));
    regions = wideOut;
  }

  if (!regions.length) {
    return { regions: [{ box: [0, 0, w, h], polygon: null }], bg };
  }
  return { regions: orderRegions(regions, rtl), bg };
}
