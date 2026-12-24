/**
 * Upright Smart-Panel Global Dynamic Programming packer & screen compositor.
 * Mirrors komapress.packer: 1-4 panels/screen, uniform relative magnification, row-affinity hstack,
 * quadratic low-fill orphan penalty, and zero-zoom collapse.
 */

import {
  cropGray,
  inferCanvasBg,
  isBlankPage,
  maskGrayWithBinaryMask,
  maskGrayWithPolygon,
  normalizeLevels,
  prunePageNumbers,
  resizeGray,
  rotateGray90,
  splitSpreadSmart,
  trimMargins,
} from "./image_ops.js";
import { detectPanelRegions } from "./panels.js";

function solveVstackScales(dims, targetW, targetH, gap, maxZoom, baseScale) {
  const n = dims.length;
  const maxS = maxZoom * baseScale;
  const sumH = dims.reduce((a, d) => a + d[1], 0);
  const availH = Math.max(1, targetH - gap * (n - 1));
  let s = Math.min(maxS, availH / Math.max(1, sumH));
  for (const [w] of dims) s = Math.min(s, targetW / Math.max(1, w));
  const scales = dims.map(() => s);
  const usedArea = dims.reduce((acc, [w, h], i) => acc + (w * scales[i]) * (h * scales[i]), 0);
  return { scales, fill: usedArea / (targetW * targetH), avgZoom: s / Math.max(1e-6, baseScale) };
}

function solveHstackScales(dims, targetW, targetH, gap, maxZoom, baseScale) {
  const n = dims.length;
  const maxS = maxZoom * baseScale;
  const sumW = dims.reduce((a, d) => a + d[0], 0);
  const availW = Math.max(1, targetW - gap * (n - 1));
  let s = Math.min(maxS, availW / Math.max(1, sumW));
  for (const [, h] of dims) s = Math.min(s, targetH / Math.max(1, h));
  const scales = dims.map(() => s);
  const usedArea = dims.reduce((acc, [w, h], i) => acc + (w * scales[i]) * (h * scales[i]), 0);
  return { scales, fill: usedArea / (targetW * targetH), avgZoom: s / Math.max(1e-6, baseScale) };
}

function rowAligned(r1, r2) {
  const ov = Math.min(r1.box[3], r2.box[3]) - Math.max(r1.box[1], r2.box[1]);
  const minH = Math.min(r1.box[3] - r1.box[1], r2.box[3] - r2.box[1]);
  return ov > minH * 0.45;
}

export function packUprightDp(regions, pageW, pageH, config) {
  const n = regions.length;
  const targetW = config.width;
  const targetH = config.height;
  const gap = config.panelGap ?? 6;
  const targetZoom = config.targetZoom ?? 1.45;
  const maxZoom = config.maxZoom ?? 2.45;
  const baseScale = Math.min(targetW / Math.max(1, pageW), targetH / Math.max(1, pageH));

  if (n <= 1) {
    const r = regions[0];
    const bw = r.box[2] - r.box[0];
    const bh = r.box[3] - r.box[1];
    const s = Math.min(targetW / bw, targetH / bh, maxZoom * baseScale);
    return [{ regions: [r], layout: "solo", scales: [s], zoom: s / Math.max(1e-6, baseScale) }];
  }

  const dp = new Array(n + 1).fill(Infinity);
  const choice = new Array(n + 1).fill(null);
  dp[0] = 0;

  const scoreGroup = (fill, zoom, k) => {
    let cost = 1.0; // per-screen turn cost
    if (zoom < targetZoom) cost += 3.2 * (targetZoom - zoom) * (targetZoom - zoom);
    if (fill < 0.46) cost += 4.5 * (0.46 - fill) * (0.46 - fill);
    else cost -= 0.45 * fill;
    if (k === 1 && fill < 0.25) cost += 1.4;
    return cost;
  };

  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(dp[i])) continue;
    for (let k = 1; k <= Math.min(4, n - i); k++) {
      const grp = regions.slice(i, i + k);
      const dims = grp.map((r) => [Math.max(1, r.box[2] - r.box[0]), Math.max(1, r.box[3] - r.box[1])]);

      // Candidate 1: vstack (or solo for k=1)
      const vs = solveVstackScales(dims, targetW, targetH, gap, maxZoom, baseScale);
      const vc = dp[i] + scoreGroup(vs.fill, vs.avgZoom, k);
      if (vc < dp[i + k]) {
        dp[i + k] = vc;
        choice[i + k] = {
          prev: i,
          regions: grp,
          layout: k === 1 ? "solo" : "vstack",
          scales: vs.scales,
          zoom: vs.avgZoom,
        };
      }

      // Candidate 2: hstack (only when all k=2..3 panels share original-page horizontal row affinity)
      if (k === 2 || k === 3) {
        let aligned = true;
        for (let m = 1; m < k; m++) {
          if (!rowAligned(grp[0], grp[m])) { aligned = false; break; }
        }
        if (aligned) {
          const hs = solveHstackScales(dims, targetW, targetH, gap, maxZoom, baseScale);
          const hc = dp[i] + scoreGroup(hs.fill, hs.avgZoom, k) - 0.08;
          if (hc < dp[i + k]) {
            dp[i + k] = hc;
            choice[i + k] = {
              prev: i,
              regions: grp,
              layout: "hstack",
              scales: hs.scales,
              zoom: hs.avgZoom,
            };
          }
        }
      }
    }
  }

  const screens = [];
  let cur = n;
  while (cur > 0 && choice[cur]) {
    const ch = choice[cur];
    screens.push(ch);
    cur = ch.prev;
  }
  screens.reverse();

  // Zero-zoom collapse: if smart packing yields < 1.12x average zoom, keep clean whole page
  const avgZoom = screens.reduce((a, s) => a + s.zoom, 0) / Math.max(1, screens.length);
  if (screens.length > 1 && avgZoom < 1.12) {
    const whole = { box: [0, 0, pageW, pageH], polygon: null };
    return [{ regions: [whole], layout: "solo", scales: [baseScale], zoom: 1.0 }];
  }
  return screens;
}

/** Map portrait bezel insets `[top, right, bottom, left]` into logical coordinates for landscape_halves. */
export function rotateInsetsForLandscape(insets, landscapeRotation) {
  const [it, ir, ib, il] = Array.isArray(insets) && insets.length === 4 ? insets.map((v) => Math.max(0, v | 0)) : [0, 0, 0, 0];
  if (landscapeRotation === "cw") return [ir, ib, il, it];
  if (landscapeRotation === "ccw") return [il, it, ir, ib];
  return [it, ir, ib, il];
}

/** Match Python `komapress.xtc._footer_reserve_px`: side-by-side bar & page-number chip height. */
export function footerReservePx(config, screenH) {
  const barH = config.progressBar ? ((config.progressBarHeight ?? 4) + 2) : 0;
  const numH = config.pageNumbers ? 12 : 0;
  const reserve = Math.max(barH, numH);
  return reserve > 0 ? Math.min(reserve, screenH >> 3) : 0;
}

/** Compose packed panels onto a crisp targetW x targetH grayscale canvas with optional bezel safe insets. */
export function composeScreen(gray, sw, sh, screen, targetW, targetH, bg, gap, rtl, bottomReserve = 0, insets = [0, 0, 0, 0]) {
  const out = new Uint8Array(targetW * targetH);
  out.fill(bg);
  let [it, ir, ib, il] = Array.isArray(insets) && insets.length === 4 ? insets.map((v) => Math.max(0, v | 0)) : [0, 0, 0, 0];
  if (il + ir >= targetW) { il = 0; ir = 0; }
  if (it + ib >= targetH) { it = 0; ib = 0; }
  const availW = Math.max(1, targetW - il - ir);
  const visH = Math.max(1, targetH - it - ib);
  const res = Math.max(0, Math.min(bottomReserve, Math.floor(visH / 6)));
  const availH = Math.max(1, visH - res);

  const items = screen.regions.map((r, idx) => {
    const crop = cropGray(gray, sw, sh, r.box);
    let masked = r.polygon ? maskGrayWithPolygon(crop.gray, crop.w, crop.h, r.box, r.polygon, bg) : crop.gray;
    if (r.mask) masked = maskGrayWithBinaryMask(masked, r.mask, bg);
    const s = screen.scales[idx];
    const dw = Math.max(1, Math.min(availW, Math.round(crop.w * s)));
    const dh = Math.max(1, Math.min(availH, Math.round(crop.h * s)));
    return { masked, cw: crop.w, ch: crop.h, w: dw, h: dh };
  });

  const blit = (src, rw, rh, dx, dy) => {
    const minY = it;
    const maxY = it + availH;
    const minX = il;
    const maxX = il + availW;
    for (let y = 0; y < rh; y++) {
      const ty = dy + y;
      if (ty < minY || ty >= maxY) continue;
      const sx0 = Math.max(0, minX - dx);
      const sx1 = Math.min(rw, maxX - dx);
      if (sx1 <= sx0) continue;
      out.set(src.subarray(y * rw + sx0, y * rw + sx1), ty * targetW + dx + sx0);
    }
  };

  if (screen.layout === "hstack") {
    // RTL places first panel on the right, second on the left!
    const ordered = rtl ? items.slice().reverse() : items;
    let effGap = gap;
    let totalW = ordered.reduce((a, p) => a + p.w, 0) + effGap * (ordered.length - 1);
    if (totalW > availW && ordered.length > 1) {
      const over = totalW - availW;
      const red = Math.min(Math.max(0, effGap - 2), Math.ceil(over / (ordered.length - 1)));
      effGap -= red;
      totalW = ordered.reduce((a, p) => a + p.w, 0) + effGap * (ordered.length - 1);
    }
    if (totalW > availW) {
      let imax = 0;
      for (let i = 1; i < ordered.length; i++) if (ordered[i].w > ordered[imax].w) imax = i;
      const p = ordered[imax];
      const nw = Math.max(1, p.w - (totalW - availW));
      p.h = Math.max(1, Math.min(availH, Math.round(p.h * (nw / Math.max(1, p.w)))));
      p.w = nw;
      totalW = ordered.reduce((a, q) => a + q.w, 0) + effGap * (ordered.length - 1);
    }
    let cx = il + Math.max(0, Math.floor((availW - totalW) * 0.5));
    for (const p of ordered) {
      const rg = resizeGray(p.masked, p.cw, p.ch, p.w, p.h);
      const cy = it + Math.max(0, Math.floor((availH - p.h) * 0.5));
      blit(rg, p.w, p.h, cx, cy);
      cx += p.w + effGap;
    }
  } else {
    let effGap = gap;
    let totalH = items.reduce((a, p) => a + p.h, 0) + effGap * (items.length - 1);
    if (totalH > availH && items.length > 1) {
      const over = totalH - availH;
      const red = Math.min(Math.max(0, effGap - 2), Math.ceil(over / (items.length - 1)));
      effGap -= red;
      totalH = items.reduce((a, p) => a + p.h, 0) + effGap * (items.length - 1);
    }
    if (totalH > availH) {
      let imax = 0;
      for (let i = 1; i < items.length; i++) if (items[i].h > items[imax].h) imax = i;
      const p = items[imax];
      const nh = Math.max(1, p.h - (totalH - availH));
      p.w = Math.max(1, Math.min(availW, Math.round(p.w * (nh / Math.max(1, p.h)))));
      p.h = nh;
      totalH = items.reduce((a, q) => a + q.h, 0) + effGap * (items.length - 1);
    }
    let cy = it + Math.max(0, Math.floor((availH - totalH) * 0.5));
    for (const p of items) {
      const rg = resizeGray(p.masked, p.cw, p.ch, p.w, p.h);
      const cx = il + Math.max(0, Math.floor((availW - p.w) * 0.5));
      blit(rg, p.w, p.h, cx, cy);
      cy += p.h + effGap;
    }
  }

  return out;
}

/**
 * Full single-source-image processing pipeline: spread split -> blank skip -> folio prune ->
 * margin trim -> auto-levels -> panel detection -> DP packing -> composed grayscale screens.
 */
export function processSourceImageToCanvases(rawGray, rawW, rawH, config) {
  const halves = config.splitSpreads ? splitSpreadSmart(rawGray, rawW, rawH, config.rtl) : [{ gray: rawGray, w: rawW, h: rawH }];
  const screensOut = [];
  const debugPages = [];
  let blanksPruned = 0;

  for (const half of halves) {
    if (config.skipBlankPages && isBlankPage(half.gray, half.w, half.h)) {
      blanksPruned++;
      continue;
    }
    const pruned = config.prunePageNumbers ? prunePageNumbers(half.gray, half.w, half.h) : half.gray;
    const trimmed = trimMargins(pruned, half.w, half.h, config.marginPad ?? 2);
    const norm = normalizeLevels(trimmed.gray, trimmed.w, trimmed.h);
    if (config.skipBlankPages && isBlankPage(norm, trimmed.w, trimmed.h)) {
      blanksPruned++;
      continue;
    }

    const targetW = config.width;
    const targetH = config.height;
    const layout = config.layoutMode || "smart_panels";
    const insets = (config.bezelSafeArea && Array.isArray(config.bezelInsets) && config.bezelInsets.length === 4)
      ? config.bezelInsets.map((v) => Math.max(0, v | 0))
      : [0, 0, 0, 0];
    const [it, ir, ib, il] = insets;
    const visW = Math.max(1, targetW - il - ir);
    const visH = Math.max(1, targetH - it - ib);
    const footerReserve = footerReservePx(config, visH);
    const packH = Math.max(1, visH - footerReserve);

    if (layout === "whole") {
      const scale = Math.min(visW / trimmed.w, packH / trimmed.h);
      const screen = {
        regions: [{ box: [0, 0, trimmed.w, trimmed.h], polygon: null }],
        layout: "solo",
        scales: [scale],
        zoom: 1.0,
      };
      const bg = inferCanvasBg(norm, trimmed.w, trimmed.h);
      const canvas = composeScreen(norm, trimmed.w, trimmed.h, screen, targetW, targetH, bg, 0, config.rtl, footerReserve, insets);
      debugPages.push({ gray: norm, w: trimmed.w, h: trimmed.h, regions: screen.regions, bg });
      screensOut.push({ gray: canvas, w: targetW, h: targetH, zoom: 1.0, panelCount: 1, debugPageIdx: debugPages.length - 1 });
      continue;
    }

    if (layout === "landscape_halves") {
      // Split upright page into top & bottom visual landscape halves (targetH x targetW), then rotate to physical (targetW x targetH)
      const landW = targetH;
      const landH = targetW;
      const rotDir = targetW !== targetH ? (config.landscapeRotation || "cw") : null;
      const lInsets = rotateInsetsForLandscape(insets, rotDir);
      const [lIt, lIr, lIb, lIl] = lInsets;
      const landVisW = Math.max(1, landW - lIl - lIr);
      const landVisH = Math.max(1, landH - lIt - lIb);
      const bg = inferCanvasBg(norm, trimmed.w, trimmed.h);
      const overlap = Math.round(trimmed.h * 0.06);
      const midY = trimmed.h >> 1;
      const halvesBoxes = [
        [0, 0, trimmed.w, Math.min(trimmed.h, midY + overlap)],
        [0, Math.max(0, midY - overlap), trimmed.w, trimmed.h],
      ];
      debugPages.push({
        gray: norm,
        w: trimmed.w,
        h: trimmed.h,
        regions: halvesBoxes.map((box) => ({ box, polygon: null })),
        bg,
      });
      const landRes = footerReservePx(config, landVisH);
      const landAvailH = Math.max(1, landVisH - landRes);
      for (const box of halvesBoxes) {
        const bw = box[2] - box[0];
        const bh = box[3] - box[1];
        const scale = Math.min(landVisW / bw, landAvailH / bh);
        const vis = composeScreen(
          norm, trimmed.w, trimmed.h,
          { regions: [{ box, polygon: null }], layout: "solo", scales: [scale], zoom: scale / Math.min(visW / trimmed.w, visH / trimmed.h) },
          landW, landH, bg, 0, config.rtl, landRes, lInsets
        );
        const rot = rotDir ? rotateGray90(vis, landW, landH, rotDir) : { gray: vis, w: landW, h: landH };
        screensOut.push({
          gray: rot.gray,
          w: targetW,
          h: targetH,
          visualGray: vis,
          visualW: landW,
          visualH: landH,
          zoom: scale / Math.min(visW / trimmed.w, visH / trimmed.h),
          panelCount: 1,
          debugPageIdx: debugPages.length - 1,
        });
      }
      continue;
    }

    // Smart-Panel Upright DP
    const { regions, bg } = detectPanelRegions(norm, trimmed.w, trimmed.h, {
      rtl: config.rtl,
      diagonalPanels: config.diagonalPanels,
      splitWidePanels: config.splitWidePanels,
    });
    debugPages.push({ gray: norm, w: trimmed.w, h: trimmed.h, regions, bg });
    const packed = packUprightDp(regions, trimmed.w, trimmed.h, { ...config, width: visW, height: packH });
    for (const scr of packed) {
      const canvas = composeScreen(norm, trimmed.w, trimmed.h, scr, targetW, targetH, bg, config.panelGap ?? 6, config.rtl, footerReserve, insets);
      screensOut.push({
        gray: canvas,
        w: targetW,
        h: targetH,
        zoom: scr.zoom,
        panelCount: scr.regions.length,
        debugPageIdx: debugPages.length - 1,
      });
    }
  }

  return { screens: screensOut, debugPages, blanksPruned };
}
