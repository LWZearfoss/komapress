/**
 * Upright Smart-Panel Global Dynamic Programming packer & screen compositor.
 * Delegates DP optimization, screen composition, bezel rotation, footer reserve &
 * landscape-halves slicing directly to single-source C11/WASM.
 */

import {
  inferCanvasBg,
  isBlankPage,
  normalizeLevels,
  prunePageNumbers,
  rotateGray90,
  splitSpreadSmart,
  trimMargins,
} from "./image_ops.js";
import {
  composeMarginNoteScreenWasm,
  composeScreenWasm,
  extractMarginNotesU8Wasm,
  splitCleanGuttersWasm as splitCleanGutters,
  estimatePanelMinScalesWasm,
  estimateSkewAngleU8Wasm,
  flatFieldSpineU8Wasm,
  footerReservePxWasm,
  isWasmReady,
  packUprightDpWasm,
  rotateInsetsForLandscapeWasm,
  rotateSmallAngleU8Wasm,
  smartSplitLandscapeHalvesWasm,
} from "./wasm.js";

function roundHalfEven(x) {
  if (!Number.isFinite(x)) return 0;
  const f = Math.floor(x);
  const d = x - f;
  if (d < 0.5) return f;
  if (d > 0.5) return f + 1;
  return (f & 1) === 0 ? f : f + 1;
}

/** Exact parity with C11 kp_border_ring_median (4px band + linear-interpolated 50th percentile). */
function borderRingMedian(gray, w, h) {
  const hist = new Int32Array(256);
  let total = 0;
  const band = (h > 8 && w > 8) ? 4 : 1;
  for (let y = 0; y < band; y++) {
    const r0 = y * w;
    const r1 = (h - band + y) * w;
    for (let x = 0; x < w; x++) {
      hist[gray[r0 + x]]++;
      hist[gray[r1 + x]]++;
    }
    total += w * 2;
  }
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < band; x++) {
      hist[gray[row + x]]++;
      hist[gray[row + (w - band + x)]]++;
    }
    total += band * 2;
  }
  if (total <= 0) return 255;
  const pos = 0.5 * (total - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(total - 1, lo + 1);
  const frac = pos - lo;
  let acc = 0;
  let vLo = 0;
  let vHi = 255;
  let foundLo = false;
  for (let v = 0; v < 256; v++) {
    acc += hist[v];
    if (!foundLo && acc > lo) {
      vLo = v;
      foundLo = true;
    }
    if (acc > hi) {
      vHi = v;
      break;
    }
  }
  return Math.max(0, Math.min(255, roundHalfEven(vLo + frac * (vHi - vLo))));
}

/** Single-source C11-WASM Global Dynamic Programming upright panel packer. */
export function packUprightDp(regions, pageW, pageH, config, minScales = null) {
  return packUprightDpWasm(regions, pageW, pageH, config, minScales);
}

/** Map portrait bezel insets `[top, right, bottom, left]` into logical coordinates for landscape_halves via C11-WASM. */
export function rotateInsetsForLandscape(insets, landscapeRotation) {
  return rotateInsetsForLandscapeWasm(insets, landscapeRotation);
}

/** Single-source C11-WASM footer vertical clearance calculation. */
export function footerReservePx(config, screenH) {
  return footerReservePxWasm(config, screenH);
}

/** Compose packed panels onto a crisp targetW x targetH grayscale canvas via single-source C11-WASM. */
export function composeScreen(
  gray, sw, sh, screen, targetW, targetH, bg, gap, rtl,
  bottomReserve = 0, insets = [0, 0, 0, 0], descreenHalftones = false
) {
  return composeScreenWasm(gray, sw, sh, screen, targetW, targetH, bg, gap, rtl, bottomReserve, insets, descreenHalftones);
}

function resolvePackViewport(config) {
  const targetW = config.width;
  const targetH = config.height;
  const rawInsets = (config.bezelSafeArea && Array.isArray(config.bezelInsets) && config.bezelInsets.length === 4)
    ? config.bezelInsets.map((v) => (Number.isFinite(v) && v > 0 ? Math.min(Math.trunc(v), 0x7fffffff) : 0))
    : [0, 0, 0, 0];
  let [it, ir, ib, il] = rawInsets;
  if (il + ir >= targetW) { il = 0; ir = 0; }
  if (it + ib >= targetH) { it = 0; ib = 0; }
  const insets = [it, ir, ib, il];
  const visW = Math.max(1, targetW - il - ir);
  const visH = Math.max(1, targetH - it - ib);
  const footerReserve = footerReservePx(config, visH);
  const packH = Math.max(1, visH - footerReserve);
  const descreen = config.descreenHalftones !== false;
  return { targetW, targetH, insets, visW, visH, footerReserve, packH, descreen };
}

function preprocessHalf(half, config, extractNotes = false) {
  if (config.skipBlankPages && isBlankPage(half.gray, half.w, half.h)) return null;
  let pruned = config.prunePageNumbers ? prunePageNumbers(half.gray, half.w, half.h) : half.gray;
  if (config.flatFieldIllumination !== false && isWasmReady()) {
    pruned = flatFieldSpineU8Wasm(pruned, half.w, half.h).gray;
  }
  const preNoteGray = pruned;
  let notes = [];
  if (extractNotes && isWasmReady()) {
    const ext = extractMarginNotesU8Wasm(pruned, half.w, half.h, 4);
    pruned = ext.gray;
    notes = ext.notes;
  }
  const trimmed = trimMargins(pruned, half.w, half.h, config.marginPad ?? 2);
  const norm = normalizeLevels(trimmed.gray, trimmed.w, trimmed.h);
  if (config.skipBlankPages && isBlankPage(norm, trimmed.w, trimmed.h)) return null;
  return {
    gray: norm,
    w: trimmed.w,
    h: trimmed.h,
    trimY0: trimmed.box ? trimmed.box[1] : 0,
    preNoteGray,
    preNoteW: half.w,
    preNoteH: half.h,
    notes,
  };
}

function packSmartPanels(g, pw, ph, regs, vp, config) {
  let minSc = null;
  if (config.typographyAwarePack && regs.length >= 2) {
    const bsc = Math.min(vp.visW / Math.max(1, pw), vp.packH / Math.max(1, ph));
    const maxZ = Math.max(bsc * (config.maxZoom ?? 2.45), vp.visW / Math.max(1, pw));
    minSc = estimatePanelMinScalesWasm(g, pw, ph, regs, bsc, maxZ, 9.5);
  }
  return packUprightDp(regs, pw, ph, { ...config, width: vp.visW, height: vp.packH }, minSc);
}

function tryPrepareDeskewedHalf(curGray, curW, curH, bg, config) {
  const ang = estimateSkewAngleU8Wasm(curGray, curW, curH);
  if (ang === 0) return null;
  const rotFill = borderRingMedian(curGray, curW, curH);
  const rot = rotateSmallAngleU8Wasm(curGray, curW, curH, ang, rotFill);
  const rotPad = bg === 0 ? Math.max(config.marginPad ?? 2, roundHalfEven(0.025 * Math.min(rot.w, rot.h))) : (config.marginPad ?? 2);
  return trimMargins(rot.gray, rot.w, rot.h, rotPad);
}

function emitPackedScreens(curGray, curW, curH, regions, bg, packed, vp, config, debugPages, screensOut, prep = null) {
  const isWholeFallback = packed.length === 1 && packed[0].layout === "whole";
  if (isWholeFallback && prep && prep.notes && prep.notes.length > 0 && prep.preNoteGray) {
    const t0 = trimMargins(prep.preNoteGray, prep.preNoteW, prep.preNoteH, config.marginPad ?? 2);
    const n0 = normalizeLevels(t0.gray, t0.w, t0.h);
    const bg0 = inferCanvasBg(n0, t0.w, t0.h);
    const sc0 = Math.min(vp.visW / Math.max(1, t0.w), vp.packH / Math.max(1, t0.h));
    const scr0 = { regions: [{ box: [0, 0, t0.w, t0.h], polygon: null, mask: null }], layout: "whole", scales: [sc0], zoom: 1.0 };
    debugPages.push({ gray: n0, w: t0.w, h: t0.h, regions: scr0.regions, bg: bg0 });
    const canvas0 = composeScreen(n0, t0.w, t0.h, scr0, vp.targetW, vp.targetH, bg0, 0, config.rtl, vp.footerReserve, vp.insets, vp.descreen);
    screensOut.push({ gray: canvas0, w: vp.targetW, h: vp.targetH, zoom: 1.0, panelCount: 1, layout: "whole", regionIndices: [0], debugPageIdx: debugPages.length - 1 });
    return;
  }

  debugPages.push({ gray: curGray, w: curW, h: curH, regions, bg });
  const debugPageIdx = debugPages.length - 1;
  const notes = (prep && Array.isArray(prep.notes)) ? prep.notes : [];
  const trimY0 = (prep && Number.isFinite(prep.trimY0)) ? prep.trimY0 : 0;
  const noteAfter = notes.map((nt) => {
    const ny0 = nt.y0 - trimY0;
    const ny1 = nt.y1 - trimY0;
    let bestS = packed.length - 1;
    let anyOv = false;
    for (let s = 0; s < packed.length; s++) {
      for (const rg of packed[s].regions) {
        if (rg.box[3] >= ny0 && rg.box[1] <= ny1) {
          bestS = s;
          anyOv = true;
          break;
        }
      }
    }
    return anyOv ? bestS : packed.length - 1;
  });

  for (let s = 0; s < packed.length; s++) {
    const scr = packed[s];
    const canvas = composeScreen(
      curGray, curW, curH, scr, vp.targetW, vp.targetH, bg,
      config.panelGap ?? 12, config.rtl, vp.footerReserve, vp.insets, vp.descreen
    );
    const regionIndices = scr.regions
      .map((rg) => regions.indexOf(rg))
      .filter((idx) => idx >= 0);
    screensOut.push({
      gray: canvas,
      w: vp.targetW,
      h: vp.targetH,
      zoom: scr.zoom,
      panelCount: scr.regions.length,
      layout: scr.layout || "solo",
      regionIndices,
      debugPageIdx,
    });
    for (let ni = 0; ni < notes.length; ni++) {
      if (noteAfter[ni] !== s) continue;
      const noteCanvas = composeMarginNoteScreenWasm(
        prep.preNoteGray, prep.preNoteW, prep.preNoteH, notes[ni],
        vp.targetW, vp.targetH, bg, vp.footerReserve, vp.insets
      );
      screensOut.push({
        gray: noteCanvas,
        w: vp.targetW,
        h: vp.targetH,
        zoom: 1.0,
        panelCount: 1,
        layout: "note",
        regionIndices: [],
        debugPageIdx,
      });
    }
  }
}

/**
 * Full single-source-image processing pipeline: spread split -> blank skip -> folio prune ->
 * spine flat-field -> margin trim -> auto-levels -> panel detection -> C11 WASM DP packing -> composed screens.
 */
export function processSourceImageToCanvases(rawGray, rawW, rawH, config) {
  const halves = config.splitSpreads ? splitSpreadSmart(rawGray, rawW, rawH, config.rtl) : [{ gray: rawGray, w: rawW, h: rawH }];
  const screensOut = [];
  const debugPages = [];
  let blanksPruned = 0;
  const vp = resolvePackViewport(config);
  const layout = config.layoutMode || "smart_panels";

  for (const half of halves) {
    const prep = preprocessHalf(half, config, layout === "smart_panels");
    if (!prep) {
      blanksPruned++;
      continue;
    }

    if (layout === "whole") {
      const scale = Math.min(vp.visW / prep.w, vp.packH / prep.h);
      const screen = {
        regions: [{ box: [0, 0, prep.w, prep.h], polygon: null, mask: null }],
        layout: "whole",
        scales: [scale],
        zoom: 1.0,
      };
      const bg = inferCanvasBg(prep.gray, prep.w, prep.h);
      const canvas = composeScreen(prep.gray, prep.w, prep.h, screen, vp.targetW, vp.targetH, bg, 0, config.rtl, vp.footerReserve, vp.insets, vp.descreen);
      debugPages.push({ gray: prep.gray, w: prep.w, h: prep.h, regions: screen.regions, bg });
      screensOut.push({ gray: canvas, w: vp.targetW, h: vp.targetH, zoom: 1.0, panelCount: 1, layout: "whole", regionIndices: [0], debugPageIdx: debugPages.length - 1 });
      continue;
    }

    if (layout === "landscape_halves") {
      const isPortrait = vp.targetW < vp.targetH;
      const landW = isPortrait ? vp.targetH : vp.targetW;
      const landH = isPortrait ? vp.targetW : vp.targetH;
      const rotDir = isPortrait ? (config.landscapeRotation || "cw") : null;
      const lInsets = rotateInsetsForLandscape(vp.insets, rotDir);
      const [lIt, lIr, lIb, lIl] = lInsets;
      const landVisW = Math.max(1, landW - lIl - lIr);
      const landVisH = Math.max(1, landH - lIt - lIb);
      const bg = inferCanvasBg(prep.gray, prep.w, prep.h);
      const halvesBoxes = smartSplitLandscapeHalvesWasm(prep.gray, prep.w, prep.h, config.marginPad ?? 2);
      debugPages.push({
        gray: prep.gray,
        w: prep.w,
        h: prep.h,
        regions: halvesBoxes.map((box) => ({ box, polygon: null, mask: null })),
        bg,
      });
      const landRes = footerReservePx(config, landVisH);
      const landAvailH = Math.max(1, landVisH - landRes);
      const baseScale = Math.min(vp.visW / prep.w, vp.visH / prep.h);
      for (let hi = 0; hi < halvesBoxes.length; hi++) {
        const box = halvesBoxes[hi];
        const bw = Math.max(1, box[2] - box[0]);
        const bh = Math.max(1, box[3] - box[1]);
        const slice = new Uint8Array(bw * bh);
        for (let y = 0; y < bh; y++) {
          const sr = (box[1] + y) * prep.w + box[0];
          slice.set(prep.gray.subarray(sr, sr + bw), y * bw);
        }
        const sBg = inferCanvasBg(slice, bw, bh);
        const scale = Math.min(landVisW / bw, landAvailH / bh);
        const vis = composeScreen(
          prep.gray, prep.w, prep.h,
          { regions: [{ box, polygon: null, mask: null }], layout: "whole", scales: [scale], zoom: scale / baseScale },
          landW, landH, sBg, 0, config.rtl, landRes, lInsets, vp.descreen
        );
        const rot = rotDir ? rotateGray90(vis, landW, landH, rotDir) : { gray: vis, w: landW, h: landH };
        screensOut.push({
          gray: rot.gray,
          w: vp.targetW,
          h: vp.targetH,
          visualGray: vis,
          visualW: landW,
          visualH: landH,
          zoom: scale / baseScale,
          panelCount: 1,
          layout: "landscape_half",
          regionIndices: [hi],
          debugPageIdx: debugPages.length - 1,
        });
      }
      continue;
    }

    // Smart-Panel Upright DP (C11 WASM) + Auto-Deskew + Typography Floor
    let curGray = prep.gray;
    let curW = prep.w;
    let curH = prep.h;
    let { regions, bg } = splitCleanGutters(curGray, curW, curH, { rtl: config.rtl });
    let packed = packSmartPanels(curGray, curW, curH, regions, vp, config);
    if (config.autoDeskew !== false && packed.length === 1 && packed[0].layout === "whole") {
      const rTrim = tryPrepareDeskewedHalf(curGray, curW, curH, bg, config);
      if (rTrim) {
        const rDet = splitCleanGutters(rTrim.gray, rTrim.w, rTrim.h, { rtl: config.rtl });
        if (rDet.regions.length >= Math.max(3, regions.length + 2)) {
          const rPacked = packSmartPanels(rTrim.gray, rTrim.w, rTrim.h, rDet.regions, vp, config);
          if (rPacked.length >= 2) {
            curGray = rTrim.gray; curW = rTrim.w; curH = rTrim.h;
            regions = rDet.regions; bg = rDet.bg; packed = rPacked;
          }
        }
      }
    }
    emitPackedScreens(curGray, curW, curH, regions, bg, packed, vp, config, debugPages, screensOut, prep);
  }

  return { screens: screensOut, debugPages, blanksPruned };
}

/**
 * Async variant of `processSourceImageToCanvases` supporting hardware-accelerated neural detection
 * (WebNN NPU / WebGPU / ORT WASM) + C11 WASM Variational TV-L1 Segmentation in `smart_panels` mode.
 */
export async function processSourceImageToCanvasesAsync(rawGray, rawW, rawH, config, detectRegionsAsync) {
  if (!detectRegionsAsync || (config.layoutMode || "smart_panels") !== "smart_panels") {
    return processSourceImageToCanvases(rawGray, rawW, rawH, config);
  }
  const halves = config.splitSpreads ? splitSpreadSmart(rawGray, rawW, rawH, config.rtl) : [{ gray: rawGray, w: rawW, h: rawH }];
  const screensOut = [];
  const debugPages = [];
  let blanksPruned = 0;
  const vp = resolvePackViewport(config);
  const detOpts = { rtl: config.rtl, targetW: vp.visW, targetH: vp.packH };

  for (const half of halves) {
    const prep = preprocessHalf(half, config, true);
    if (!prep) {
      blanksPruned++;
      continue;
    }

    let curGray = prep.gray;
    let curW = prep.w;
    let curH = prep.h;
    let { regions, bg } = await detectRegionsAsync(curGray, curW, curH, detOpts);
    let packed = packSmartPanels(curGray, curW, curH, regions, vp, config);
    if (config.autoDeskew !== false && packed.length === 1 && packed[0].layout === "whole") {
      const rTrim = tryPrepareDeskewedHalf(curGray, curW, curH, bg, config);
      if (rTrim) {
        const rDet = await detectRegionsAsync(rTrim.gray, rTrim.w, rTrim.h, detOpts);
        if (rDet.regions.length >= Math.max(3, regions.length + 2)) {
          const rPacked = packSmartPanels(rTrim.gray, rTrim.w, rTrim.h, rDet.regions, vp, config);
          if (rPacked.length >= 2) {
            curGray = rTrim.gray; curW = rTrim.w; curH = rTrim.h;
            regions = rDet.regions; bg = rDet.bg; packed = rPacked;
          }
        }
      }
    }
    emitPackedScreens(curGray, curW, curH, regions, bg, packed, vp, config, debugPages, screensOut, prep);
  }

  return { screens: screensOut, debugPages, blanksPruned };
}
