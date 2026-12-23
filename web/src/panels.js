/**
 * WASM-accelerated panel detection: white/black/gray gutters, 3-pass border-validated XY-cut,
 * C11-WASM 8-CC pinwheel splitter, discrete Jordan-curve 2D CC overlap exclusion masking,
 * Sparse-Radon diagonal polygon masking, wide panoramic sub-split, and 4-koma / topological reading order.
 */

import { inferCanvasBg, stripScannerEdgeLines } from "./image_ops.js";
import { WEBTOON_ASPECT_RATIO } from "./presets.js";
import {
  boxProjectU8Wasm,
  ccFindBboxesSubboxDsWasm,
  ccLabelU8Wasm,
  floodFillExteriorU8Wasm,
} from "./wasm.js";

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

/** Separable Chebyshev (square-kernel) binary dilation on a 0/1 Uint8Array mask. */
function dilateU8(mask, w, h, radius) {
  if (radius <= 0) return new Uint8Array(mask);
  const tmp = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const off = y * w;
    for (let x = 0; x < w; x++) {
      if (!mask[off + x]) continue;
      const x0 = Math.max(0, x - radius);
      const x1 = Math.min(w, x + radius + 1);
      tmp.fill(1, off + x0, off + x1);
    }
  }
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - radius);
    const y1 = Math.min(h, y + radius + 1);
    const dstOff = y * w;
    for (let r = y0; r < y1; r++) {
      const srcOff = r * w;
      for (let x = 0; x < w; x++) {
        if (tmp[srcOff + x]) out[dstOff + x] = 1;
      }
    }
  }
  return out;
}

/**
 * Exact discrete Jordan-curve 2D CC overlap exclusion masking (mirrors Python `_masking.py`).
 * Removes cross-panel bleed (slanted edges, stepped corners, protruding speech bubbles) from
 * overlapping non-polygon regions while preserving 100% of each panel's own ink and interior.
 */
function applyOverlapExclusionMasks(gray, imgW, imgH, regions, bgVal) {
  const n = regions.length;
  if (n < 2 || imgH > imgW * WEBTOON_ASPECT_RATIO) return regions;

  const adj = Array.from({ length: n }, () => []);
  for (let i = 0; i < n; i++) {
    if (regions[i].polygon) continue;
    const ai = regions[i].box;
    for (let j = i + 1; j < n; j++) {
      if (regions[j].polygon) continue;
      const bj = regions[j].box;
      if (Math.min(ai[2], bj[2]) > Math.max(ai[0], bj[0]) && Math.min(ai[3], bj[3]) > Math.max(ai[1], bj[1])) {
        adj[i].push(j);
        adj[j].push(i);
      }
    }
  }

  const seen = new Uint8Array(n);
  const clusters = [];
  for (let i = 0; i < n; i++) {
    if (seen[i] || !adj[i].length) continue;
    const stack = [i];
    seen[i] = 1;
    const comp = [];
    while (stack.length) {
      const u = stack.pop();
      comp.push(u);
      for (const v of adj[u]) {
        if (!seen[v]) { seen[v] = 1; stack.push(v); }
      }
    }
    comp.sort((a, b) => a - b);
    clusters.push(comp);
  }
  if (!clusters.length) return regions;

  const dpiScale = Math.max(0.45, Math.max(imgH, imgW) / 1450.0);
  const tolPx = Math.max(2, Math.round(3.0 * dpiScale));
  const dilR = Math.max(1, Math.round(2.0 * dpiScale));
  const out = regions.slice();

  for (const cluster of clusters) {
    let ux0 = imgW, uy0 = imgH, ux1 = 0, uy1 = 0;
    for (const k of cluster) {
      const b = out[k].box;
      if (b[0] < ux0) ux0 = b[0];
      if (b[1] < uy0) uy0 = b[1];
      if (b[2] > ux1) ux1 = b[2];
      if (b[3] > uy1) uy1 = b[3];
    }
    const uw = ux1 - ux0;
    const uh = uy1 - uy0;
    if (uw < 8 || uh < 8) continue;

    const inkU8 = new Uint8Array(uw * uh);
    for (let y = 0; y < uh; y++) {
      const srcOff = (uy0 + y) * imgW + ux0;
      const dstOff = y * uw;
      for (let x = 0; x < uw; x++) {
        const v = gray[srcOff + x];
        inkU8[dstOff + x] = bgVal === 255 ? (v < 212 ? 1 : 0) : (v > 32 ? 1 : 0);
      }
    }

    const { labels, bboxes, count, total } = ccLabelU8Wasm(inkU8, uw, uh, 65536);
    if (total <= 1 || count === 0) continue;

    const m = cluster.length;
    const lboxes = cluster.map((k) => {
      const b = out[k].box;
      return [b[0] - ux0, b[1] - uy0, b[2] - ux0, b[3] - uy0];
    });

    const ownerLut = new Int16Array(total + 1);
    for (let c = 0; c < count; c++) {
      const cx0 = bboxes[c * 5];
      const cy0 = bboxes[c * 5 + 1];
      const cx1 = bboxes[c * 5 + 2];
      const cy1 = bboxes[c * 5 + 3];
      let matchIdx = -1;
      let matchCount = 0;
      for (let idx = 0; idx < m; idx++) {
        const [lx0, ly0, lx1, ly1] = lboxes[idx];
        if (cx0 >= lx0 - tolPx && cy0 >= ly0 - tolPx && cx1 <= lx1 + tolPx && cy1 <= ly1 + tolPx) {
          matchIdx = idx;
          matchCount++;
          if (matchCount > 1) break;
        }
      }
      if (matchCount === 1) ownerLut[c + 1] = matchIdx + 1;
    }

    const uLen = uw * uh;
    const ownerMap = new Int16Array(uLen);
    const ownAny = new Uint8Array(m);
    for (let i = 0; i < uLen; i++) {
      const ow = ownerLut[labels[i]];
      ownerMap[i] = ow;
      if (ow > 0) ownAny[ow - 1] = 1;
    }
    let validCnt = 0;
    for (let idx = 0; idx < m; idx++) validCnt += ownAny[idx];
    if (validCnt < 2) continue;

    const filledMasks = [];
    for (let idx = 0; idx < m; idx++) {
      if (!ownAny[idx]) {
        filledMasks.push(new Uint8Array(uLen));
        continue;
      }
      const ownK = new Uint8Array(uLen);
      const otherInk = new Uint8Array(uLen);
      for (let i = 0; i < uLen; i++) {
        const ow = ownerMap[i];
        if (ow === idx + 1) ownK[i] = 1;
        else if (ow > 0) otherInk[i] = 1;
      }
      const dilOwn = dilateU8(ownK, uw, uh, 1);
      const barK = new Uint8Array(uLen);
      for (let i = 0; i < uLen; i++) barK[i] = (dilOwn[i] && !otherInk[i]) ? 1 : 0;

      const seeds = new Uint8Array(otherInk);
      const [lx0, ly0, lx1, ly1] = lboxes[idx];
      if (lx0 > 0) {
        const lim = Math.max(1, lx0 - dilR);
        for (let y = 0; y < uh; y++) seeds.fill(1, y * uw, y * uw + lim);
      }
      if (lx1 < uw) {
        const st = Math.min(uw - 1, lx1 + dilR);
        for (let y = 0; y < uh; y++) seeds.fill(1, y * uw + st, (y + 1) * uw);
      }
      if (ly0 > 0) {
        seeds.fill(1, 0, Math.max(1, ly0 - dilR) * uw);
      }
      if (ly1 < uh) {
        seeds.fill(1, Math.min(uh - 1, ly1 + dilR) * uw, uLen);
      }
      let anySeed = false;
      for (let i = 0; i < uLen; i++) if (seeds[i]) { anySeed = true; break; }
      if (!anySeed) {
        filledMasks.push(ownK);
      } else {
        const filled = floodFillExteriorU8Wasm(barK, seeds, uw, uh);
        for (let i = 0; i < uLen; i++) if (ownK[i]) filled[i] = 1;
        filledMasks.push(filled);
      }
    }

    for (let idx = 0; idx < m; idx++) {
      if (!ownAny[idx]) continue;
      const [lx0, ly0, lx1, ly1] = lboxes[idx];
      const exclU = new Uint8Array(uLen);
      let anyExcl = false;
      for (let jdx = 0; jdx < m; jdx++) {
        if (jdx === idx || !ownAny[jdx]) continue;
        const [bx0, by0, bx1, by1] = lboxes[jdx];
        if (Math.min(lx1, bx1) > Math.max(lx0, bx0) && Math.min(ly1, by1) > Math.max(ly0, by0)) {
          const fm = filledMasks[jdx];
          for (let i = 0; i < uLen; i++) {
            if (fm[i]) { exclU[i] = 1; anyExcl = true; }
          }
        }
      }
      if (!anyExcl) continue;
      const exclDil = dilateU8(exclU, uw, uh, dilR);
      const ownFill = filledMasks[idx];
      const rw = lx1 - lx0;
      const rh = ly1 - ly0;
      const keepU8 = new Uint8Array(rw * rh).fill(255);
      let inkTot = 0, inkRem = 0;
      for (let y = 0; y < rh; y++) {
        const uOff = (ly0 + y) * uw + lx0;
        const kOff = y * rw;
        for (let x = 0; x < rw; x++) {
          const excl = exclDil[uOff + x] && !ownFill[uOff + x];
          if (inkU8[uOff + x]) {
            inkTot++;
            if (excl) inkRem++;
          }
          if (excl) keepU8[kOff + x] = 0;
        }
      }
      if (inkRem === 0 || (inkTot > 0 && inkRem / inkTot > 0.35)) continue;
      const regIdx = cluster[idx];
      const prev = out[regIdx];
      let mergedMask = keepU8;
      if (prev.mask && prev.mask.length === keepU8.length) {
        mergedMask = new Uint8Array(keepU8.length);
        for (let i = 0; i < keepU8.length; i++) mergedMask[i] = Math.min(prev.mask[i], keepU8[i]);
      }
      out[regIdx] = { box: prev.box, polygon: prev.polygon, mask: mergedMask };
    }
  }
  return out;
}

/** Veto a cut that saws perpendicularly straight through a >=3px unbroken panel frame wall (both H & V). */
function vetoContinuousPerpendicularFrame(gray, imgW, imgH, box, axis, cutStart, cutEnd, darkBg) {
  if (darkBg) return false;
  const dpiScale = Math.max(0.45, Math.max(imgH, imgW) / 1450.0);
  const gapLen = cutEnd - cutStart;
  if (gapLen < Math.max(4, Math.round(4 * dpiScale))) return false;
  const [x0, y0, x1, y1] = box;
  const isH = axis === "h";
  const depthStart = isH ? y0 : x0;
  const depthEnd = isH ? y1 : x1;
  const crossStart = isH ? x0 : y0;
  const crossEnd = isH ? x1 : y1;
  const crossLen = crossEnd - crossStart;

  const frameFlank = Math.max(10, Math.round(16 * dpiScale));
  const v0 = Math.max(depthStart, cutStart - frameFlank);
  const v1 = Math.min(depthEnd, cutEnd + frameFlank);
  if (v1 - v0 < gapLen + Math.max(16, Math.round(24 * dpiScale))) return false;

  const edgeW = Math.max(8, Math.min(crossLen >> 2, Math.round(0.03 * crossLen)));
  const minWall = Math.max(3, Math.round(3 * dpiScale));
  if (edgeW < minWall) return false;
  const probe = Math.max(3, Math.round(4 * dpiScale));

  const pxAt = (d, c) => (isH ? gray[d * imgW + c] : gray[c * imgW + d]);
  const checkSide = (c0, c1, inwardDir) => {
    let run = 0;
    for (let c = c0; c <= c1; c++) {
      let unbroken = c < c1;
      for (let d = v0; unbroken && d < v1; d++) {
        if (pxAt(d, c) >= 155) unbroken = false;
      }
      if (unbroken) {
        run++;
        continue;
      }
      if (run >= minWall) {
        const w0 = c - run;
        const w1 = c;
        const in0 = inwardDir > 0 ? w1 : Math.max(crossStart, w0 - probe);
        const in1 = inwardDir > 0 ? Math.min(crossEnd, w1 + probe) : w0;
        if (in1 > in0) {
          let hasA = false, hasB = false;
          for (let d = v0; d < cutStart && !hasA; d++) {
            for (let ic = in0; ic < in1; ic++) if (pxAt(d, ic) < 212) { hasA = true; break; }
          }
          for (let d = cutEnd; d < v1 && !hasB; d++) {
            for (let ic = in0; ic < in1; ic++) if (pxAt(d, ic) < 212) { hasB = true; break; }
          }
          if (hasA && hasB) return true;
        }
      }
      run = 0;
    }
    return false;
  };
  return (
    checkSide(crossStart, Math.min(crossEnd, crossStart + edgeW), 1) ||
    checkSide(Math.max(crossStart, crossEnd - edgeW), crossEnd, -1)
  );
}

/** Verify a candidate horizontal or vertical gutter has flanking dark ink on both sides. */
function isValidGutter(gray, imgW, imgH, box, axis, cutStart, cutEnd, darkBg) {
  const [x0, y0, x1, y1] = box;
  const bw = x1 - x0;
  const bh = y1 - y0;
  const flank = Math.max(4, Math.round(8 * Math.max(0.45, Math.max(imgH, imgW) / 1450.0)));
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
        if (vetoContinuousPerpendicularFrame(gray, imgW, imgH, tbox, axis, absS, absE, darkBg)) return false;
        if (pass.frac > 0.015) {
          return isValidGutter(gray, imgW, imgH, tbox, axis, absS, absE, darkBg);
        }
        return true;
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
  const minDiagSide = Math.max(80, Math.round(160 * Math.max(0.45, Math.max(imgH, imgW) / 1450.0)));
  if (bw < minDiagSide || bh < minDiagSide || bw * bh < imgW * imgH * 0.12) return null;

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

/** Optional wide panoramic panel sub-split (2.2:1..5:1 aspect -> quietest vertical seam RTL/LTR halves). */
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

/** Check if `col` is a uniform single-column vertical stack of >= minPanels panels. */
function isPureVerticalStack(col, tol = 12, minPanels = 4) {
  if (col.length < minPanels) return { ok: false, medGap: 0 };
  const colX0 = Math.min(...col.map((r) => r.box[0]));
  const colX1 = Math.max(...col.map((r) => r.box[2]));
  const colW = Math.max(1, colX1 - colX0);
  if (col.some((r) => r.box[2] - r.box[0] < 0.70 * colW)) return { ok: false, medGap: 0 };
  const byY = col.slice().sort((a, b) => a.box[1] - b.box[1]);
  const gaps = [];
  for (let k = 1; k < byY.length; k++) {
    const gap = byY[k].box[1] - byY[k - 1].box[3];
    if (gap < -tol) return { ok: false, medGap: 0 };
    gaps.push(Math.max(0, gap));
  }
  gaps.sort((a, b) => a - b);
  const mid = gaps.length >> 1;
  const medGap = gaps.length ? (gaps.length % 2 ? gaps[mid] : 0.5 * (gaps[mid - 1] + gaps[mid])) : 0;
  return { ok: true, medGap };
}

function erodeRect(b, factor = 0.05) {
  const [x1, y1, x2, y2] = b;
  const w = Math.max(1e-6, x2 - x1);
  const h = Math.max(1e-6, y2 - y1);
  const cx = 0.5 * (x1 + x2);
  const cy = 0.5 * (y1 + y2);
  const ew = w < h ? factor * (w / h) : factor;
  const eh = w < h ? factor : factor * (h / w);
  const nw = w * (1 - ew);
  const nh = h * (1 - eh);
  return [cx - 0.5 * nw, cy - 0.5 * nh, cx + 0.5 * nw, cy + 0.5 * nh];
}

function boxIntersects(a, b) {
  return a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3];
}

function boxDistance(a, b) {
  const dx = Math.max(0, a[0] - b[2], b[0] - a[2]);
  const dy = Math.max(0, a[1] - b[3], b[1] - a[3]);
  return Math.hypot(dx, dy);
}

function mergeRanges(ranges) {
  if (!ranges.length) return [];
  const sorted = ranges.slice().sort((a, b) => a[0] - b[0]);
  const out = [[sorted[0][0], sorted[0][1]]];
  for (let i = 1; i < sorted.length; i++) {
    const [s, e] = sorted[i];
    if (s > out[out.length - 1][1]) out.push([s, e]);
    else if (e > out[out.length - 1][1]) out[out.length - 1][1] = e;
  }
  return out;
}

function resolveDiagonalByCuts(a, b, rects, rtl, maxIters = 24) {
  let cur = rects.map((r) => r.slice());
  for (let iter = 0; iter < maxIters; iter++) {
    const ub = [
      Math.min(cur[a][0], cur[b][0]),
      Math.min(cur[a][1], cur[b][1]),
      Math.max(cur[a][2], cur[b][2]),
      Math.max(cur[a][3], cur[b][3]),
    ];
    const idxs = [];
    for (let i = 0; i < cur.length; i++) if (boxIntersects(cur[i], ub)) idxs.push(i);
    const ys = mergeRanges(idxs.map((i) => [cur[i][1], cur[i][3]]));
    const yGrp = new Map();
    ys.forEach(([y1, y2], gi) => {
      for (const i of idxs) if (y1 <= cur[i][1] && cur[i][3] <= y2) yGrp.set(i, gi);
    });
    if (yGrp.has(a) && yGrp.has(b) && yGrp.get(a) !== yGrp.get(b)) {
      return yGrp.get(a) < yGrp.get(b);
    }
    const xs = mergeRanges(idxs.map((i) => [cur[i][0], cur[i][2]]));
    if (rtl) xs.reverse();
    const xGrp = new Map();
    xs.forEach(([x1, x2], gi) => {
      for (const i of idxs) if (x1 <= cur[i][0] && cur[i][2] <= x2) xGrp.set(i, gi);
    });
    if (xGrp.has(a) && xGrp.has(b) && xGrp.get(a) !== xGrp.get(b)) {
      return xGrp.get(a) < xGrp.get(b);
    }
    cur = cur.map((r) => erodeRect(r, 0.05));
  }
  return null;
}

function pairwisePrecedes(a, b, regions, rects, rtl, maxIters = 24) {
  const ba = regions[a].box;
  const bb = regions[b].box;
  const areaA = Math.max(1, (ba[2] - ba[0]) * (ba[3] - ba[1]));
  const areaB = Math.max(1, (bb[2] - bb[0]) * (bb[3] - bb[1]));
  const ix = Math.max(0, Math.min(ba[2], bb[2]) - Math.max(ba[0], bb[0]));
  const iy = Math.max(0, Math.min(ba[3], bb[3]) - Math.max(ba[1], bb[1]));
  const inter = ix * iy;
  if (inter > 0) {
    if (inter / areaB >= 0.85 && areaA >= 1.8 * areaB) return true;
    if (inter / areaA >= 0.85 && areaB >= 1.8 * areaA) return false;
  }
  const ha = Math.max(1, ba[3] - ba[1]);
  const hb = Math.max(1, bb[3] - bb[1]);
  const vOv = Math.min(ba[3], bb[3]) - Math.max(ba[1], bb[1]);
  if (vOv > 0 && vOv < 0.25 * Math.min(ha, hb)) {
    const ya = 0.5 * (ba[1] + ba[3]);
    const yb = 0.5 * (bb[1] + bb[3]);
    if (Math.abs(ya - yb) > 0.20 * Math.min(ha, hb)) return ya < yb;
  }

  let ra = rects[a].slice();
  let rb = rects[b].slice();
  const ca = [0.5 * (ra[0] + ra[2]), 0.5 * (ra[1] + ra[3])];
  const cb = [0.5 * (rb[0] + rb[2]), 0.5 * (rb[1] + rb[3])];
  if (Math.abs(ca[0] - cb[0]) < 1e-4 && Math.abs(ca[1] - cb[1]) < 1e-4) return areaA > areaB;

  for (let iter = 0; iter < maxIters; iter++) {
    const aboveAB = ra[3] < rb[1];
    const aboveBA = rb[3] < ra[1];
    const firstAB = rtl ? ra[0] > rb[2] : ra[2] < rb[0];
    const firstBA = rtl ? rb[0] > ra[2] : rb[2] < ra[0];
    if (aboveAB && !firstBA) return true;
    if (aboveBA && !firstAB) return false;
    if (firstAB && !aboveBA) return true;
    if (firstBA && !aboveAB) return false;
    if ((aboveBA && firstAB) || (aboveAB && firstBA)) {
      const cutRes = resolveDiagonalByCuts(a, b, rects, rtl, maxIters);
      if (cutRes !== null) return cutRes;
      break;
    }
    ra = erodeRect(ra, 0.05);
    rb = erodeRect(rb, 0.05);
  }
  if (Math.abs(ca[1] - cb[1]) > 1e-3) return ca[1] < cb[1];
  return rtl ? ca[0] > cb[0] : ca[0] < cb[0];
}

function findDirectedCycle(n, adj) {
  const color = new Uint8Array(n);
  for (let start = 0; start < n; start++) {
    if (color[start] !== 0) continue;
    color[start] = 1;
    const path = [start];
    const stack = [{ u: start, nbrs: Array.from(adj[start]).sort((a, b) => a - b), idx: 0 }];
    while (stack.length) {
      const top = stack[stack.length - 1];
      if (top.idx >= top.nbrs.length) {
        color[top.u] = 2;
        path.pop();
        stack.pop();
        continue;
      }
      const nxt = top.nbrs[top.idx++];
      if (color[nxt] === 1) return path.slice(path.indexOf(nxt));
      if (color[nxt] === 0) {
        color[nxt] = 1;
        path.push(nxt);
        stack.push({ u: nxt, nbrs: Array.from(adj[nxt]).sort((a, b) => a - b), idx: 0 });
      }
    }
  }
  return null;
}

function orderRegionsMagiDag(regions, rtl, tol) {
  const n = regions.length;
  if (n <= 1) return regions.slice();
  const rects = regions.map((r) => erodeRect(r.box, 0.05));
  const adj = Array.from({ length: n }, () => new Set());
  const weights = new Map();
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const [u, v] = pairwisePrecedes(i, j, regions, rects, rtl) ? [i, j] : [j, i];
      adj[u].add(v);
      weights.set(`${u},${v}`, boxDistance(rects[u], rects[v]));
    }
  }
  for (let iter = 0; iter < n * n; iter++) {
    const cyc = findDirectedCycle(n, adj);
    if (!cyc) break;
    let worst = [cyc[0], cyc[1 % cyc.length]];
    let worstW = -1;
    for (let k = 0; k < cyc.length; k++) {
      const u = cyc[k], v = cyc[(k + 1) % cyc.length];
      const w = weights.get(`${u},${v}`) ?? 0;
      if (w > worstW || (w === worstW && (u > worst[0] || (u === worst[0] && v > worst[1])))) {
        worstW = w;
        worst = [u, v];
      }
    }
    adj[worst[0]].delete(worst[1]);
  }
  const indeg = new Int32Array(n);
  for (let u = 0; u < n; u++) for (const v of adj[u]) indeg[v]++;
  const ready = [];
  for (let i = 0; i < n; i++) if (indeg[i] === 0) ready.push(i);
  const tierStep = Math.max(24, tol * 3);
  const out = [];
  while (ready.length) {
    ready.sort((a, b) => {
      const ta = Math.floor(regions[a].box[1] / tierStep);
      const tb = Math.floor(regions[b].box[1] / tierStep);
      if (ta !== tb) return ta - tb;
      const ax = regions[a].box[0] + regions[a].box[2];
      const bx = regions[b].box[0] + regions[b].box[2];
      if (ax !== bx) return rtl ? bx - ax : ax - bx;
      return regions[a].box[1] - regions[b].box[1];
    });
    const u = ready.shift();
    out.push(regions[u]);
    for (const v of adj[u]) {
      indeg[v]--;
      if (indeg[v] === 0) ready.push(v);
    }
  }
  if (out.length < n) {
    const seen = new Set(out);
    for (const r of regions) if (!seen.has(r)) out.push(r);
  }
  return out;
}

function orderRegionsRecursive(regions, rtl, tol, minCenterGap) {
  if (regions.length <= 1) return regions.slice();

  // 1) Dual-column 4-koma guard (>=8 panels: two vertical stacks separated by wide center gutter)
  if (regions.length >= 8) {
    const byX = regions.slice().sort((a, b) => a.box[0] - b.box[0]);
    let reach = byX[0].box[2];
    let bestSplit = null;
    for (let i = 1; i < byX.length; i++) {
      const gapX = byX[i].box[0] - reach;
      if (gapX >= -tol) {
        const left = byX.slice(0, i);
        const right = byX.slice(i);
        const sl = isPureVerticalStack(left, tol, 4);
        const sr = isPureVerticalStack(right, tol, 4);
        if (sl.ok && sr.ok) {
          const medH = Math.max(1, 0.5 * (sl.medGap + sr.medGap));
          if (gapX >= Math.max(minCenterGap, 2.0 * medH) && (!bestSplit || gapX > bestSplit.gapX)) {
            bestSplit = { gapX, left, right };
          }
        }
      }
      reach = Math.max(reach, byX[i].box[2]);
    }
    if (bestSplit) {
      const ol = orderRegionsRecursive(bestSplit.left, rtl, tol, minCenterGap);
      const or_ = orderRegionsRecursive(bestSplit.right, rtl, tol, minCenterGap);
      return rtl ? [...or_, ...ol] : [...ol, ...or_];
    }
  }

  // 2) Clean horizontal tier cut (never split enclosed edge slivers)
  const byY = regions.slice().sort((a, b) => (a.box[1] - b.box[1]) || (a.box[3] - b.box[3]));
  let reachY = byY[0].box[3];
  for (let i = 1; i < byY.length; i++) {
    if (byY[i].box[1] >= reachY - tol && byY[i].box[3] > reachY) {
      return [
        ...orderRegionsRecursive(byY.slice(0, i), rtl, tol, minCenterGap),
        ...orderRegionsRecursive(byY.slice(i), rtl, tol, minCenterGap),
      ];
    }
    reachY = Math.max(reachY, byY[i].box[3]);
  }

  // 3) Clean vertical column cut — mirror-symmetric leading-side peel (rightmost in RTL, leftmost in LTR)
  if (rtl) {
    const byX = regions.slice().sort((a, b) => (b.box[2] - a.box[2]) || (b.box[0] - a.box[0]));
    let reachL = byX[0].box[0];
    for (let i = 1; i < byX.length; i++) {
      if (byX[i].box[2] <= reachL + tol && byX[i].box[0] < reachL) {
        return [
          ...orderRegionsRecursive(byX.slice(0, i), rtl, tol, minCenterGap),
          ...orderRegionsRecursive(byX.slice(i), rtl, tol, minCenterGap),
        ];
      }
      reachL = Math.min(reachL, byX[i].box[0]);
    }
  } else {
    const byX = regions.slice().sort((a, b) => (a.box[0] - b.box[0]) || (a.box[2] - b.box[2]));
    let reachR = byX[0].box[2];
    for (let i = 1; i < byX.length; i++) {
      if (byX[i].box[0] >= reachR - tol && byX[i].box[2] > reachR) {
        return [
          ...orderRegionsRecursive(byX.slice(0, i), rtl, tol, minCenterGap),
          ...orderRegionsRecursive(byX.slice(i), rtl, tol, minCenterGap),
        ];
      }
      reachR = Math.max(reachR, byX[i].box[2]);
    }
  }

  // 4) Interlocking / overlapping cluster -> bounded Magi-inspired topological DAG
  return orderRegionsMagiDag(byY, rtl, tol);
}

/** Magi-inspired topological DAG + recursive-cut RTL/LTR reading order (exact Python `_ordering.py` parity). */
export function orderRegions(regions, rtl = true, tol = null) {
  if (regions.length <= 1) return regions;
  const spanX = Math.max(...regions.map((r) => r.box[2])) - Math.min(...regions.map((r) => r.box[0]));
  const spanY = Math.max(...regions.map((r) => r.box[3])) - Math.min(...regions.map((r) => r.box[1]));
  const refSpan = Math.max(1, spanX, spanY);
  const effTol = tol ?? Math.max(6, Math.round(0.010 * refSpan));
  const minCenterGap = Math.max(12, Math.round(0.020 * refSpan));
  return orderRegionsRecursive(regions, rtl, effTol, minCenterGap);
}

/**
 * Detect ordered panel regions `{ box: [x0, y0, x1, y1], polygon: [[x,y],...] | null }` + canvas `bg` (255 or 0).
 */
export function detectPanelRegions(gray, w, h, opts = {}) {
  const { rtl = true, diagonalPanels = true, splitWidePanels = false } = opts;

  // Continuous ultra-tall webtoon strip -> full-width Suri strips
  if (h > w * WEBTOON_ASPECT_RATIO) {
    const stripH = Math.max(300, Math.round(w * 1.35));
    const strips = [];
    for (let y = 0; y < h; y += stripH) {
      strips.push({ box: [0, y, w, Math.min(h, y + stripH)], polygon: null });
    }
    return { regions: strips, bg: inferCanvasBg(gray, w, h) };
  }

  let bg = inferCanvasBg(gray, w, h);
  let darkBg = bg === 0;

  const n = w * h;
  const buildMasks = (isDark) => {
    const cm = new Uint8Array(n);
    const dm = new Uint8Array(n);
    if (isDark) {
      for (let i = 0; i < n; i++) {
        const v = gray[i];
        if (v > 32) cm[i] = 1;
        if (v > 125) dm[i] = 1;
      }
    } else {
      for (let i = 0; i < n; i++) {
        const v = gray[i];
        if (v < 212) cm[i] = 1;
        if (v < 115) dm[i] = 1;
      }
    }
    return { cm, dm };
  };

  let { cm: contentMask, dm: darkMask } = buildMasks(darkBg);
  if (!darkBg) stripScannerEdgeLines(contentMask, w, h);
  let boxes = xySplitRecursive(gray, contentMask, darkMask, w, h, [0, 0, w, h], darkBg, 0);

  // Dark full-bleed outer edges with WHITE interior gutters: fall back seamlessly to white-gutter pass!
  if (darkBg && boxes.length < 2) {
    const wm = buildMasks(false);
    stripScannerEdgeLines(wm.cm, w, h);
    const wBoxes = xySplitRecursive(gray, wm.cm, wm.dm, w, h, [0, 0, w, h], false, 0);
    if (wBoxes.length >= 2) {
      contentMask = wm.cm;
      darkMask = wm.dm;
      boxes = wBoxes;
      darkBg = false;
      bg = 255;
    }
  }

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

  let regions = refined.map((box) => ({ box, polygon: null, mask: null }));

  // Diagonal / slanted-gutter polygon masking
  if (diagonalPanels) {
    const diagOut = [];
    for (const r of regions) {
      const split = tryDiagonalSplit(gray, w, h, r.box, r.polygon, darkBg, 0);
      if (split) diagOut.push(...split.map((s) => ({ ...s, mask: null })));
      else diagOut.push(r);
    }
    regions = diagOut;
  }

  // Exact discrete Jordan-curve 2D CC overlap exclusion masking (eliminates cross-panel bleed!)
  regions = applyOverlapExclusionMasks(gray, w, h, regions, bg);

  // Optional wide panoramic sub-split
  if (splitWidePanels) {
    const wideOut = [];
    for (const r of regions) wideOut.push(...maybeSplitWideRegion(gray, w, h, r, rtl));
    regions = wideOut;
  }

  if (!regions.length) {
    return { regions: [{ box: [0, 0, w, h], polygon: null, mask: null }], bg };
  }
  return { regions: orderRegions(regions, rtl), bg };
}
