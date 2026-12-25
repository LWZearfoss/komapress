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
  composeScreenWasm,
  detectPanelRegionsWasm as detectPanelRegions,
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

/**
 * Full single-source-image processing pipeline: spread split -> blank skip -> folio prune ->
 * spine flat-field -> margin trim -> auto-levels -> panel detection -> C11 WASM DP packing -> composed screens.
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
    let pruned = config.prunePageNumbers ? prunePageNumbers(half.gray, half.w, half.h) : half.gray;
    if (config.flatFieldIllumination !== false && isWasmReady()) {
      pruned = flatFieldSpineU8Wasm(pruned, half.w, half.h).gray;
    }
    const trimmed = trimMargins(pruned, half.w, half.h, config.marginPad ?? 2);
    const norm = normalizeLevels(trimmed.gray, trimmed.w, trimmed.h);
    const descreen = config.descreenHalftones !== false;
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
        regions: [{ box: [0, 0, trimmed.w, trimmed.h], polygon: null, mask: null }],
        layout: "whole",
        scales: [scale],
        zoom: 1.0,
      };
      const bg = inferCanvasBg(norm, trimmed.w, trimmed.h);
      const canvas = composeScreen(norm, trimmed.w, trimmed.h, screen, targetW, targetH, bg, 0, config.rtl, footerReserve, insets, descreen);
      debugPages.push({ gray: norm, w: trimmed.w, h: trimmed.h, regions: screen.regions, bg });
      screensOut.push({ gray: canvas, w: targetW, h: targetH, zoom: 1.0, panelCount: 1, debugPageIdx: debugPages.length - 1 });
      continue;
    }

    if (layout === "landscape_halves") {
      const isPortrait = targetW < targetH;
      const landW = isPortrait ? targetH : targetW;
      const landH = isPortrait ? targetW : targetH;
      const rotDir = isPortrait ? (config.landscapeRotation || "cw") : null;
      const lInsets = rotateInsetsForLandscape(insets, rotDir);
      const [lIt, lIr, lIb, lIl] = lInsets;
      const landVisW = Math.max(1, landW - lIl - lIr);
      const landVisH = Math.max(1, landH - lIt - lIb);
      const bg = inferCanvasBg(norm, trimmed.w, trimmed.h);
      const halvesBoxes = smartSplitLandscapeHalvesWasm(norm, trimmed.w, trimmed.h, config.marginPad ?? 2);
      debugPages.push({
        gray: norm,
        w: trimmed.w,
        h: trimmed.h,
        regions: halvesBoxes.map((box) => ({ box, polygon: null, mask: null })),
        bg,
      });
      const landRes = footerReservePx(config, landVisH);
      const landAvailH = Math.max(1, landVisH - landRes);
      const baseScale = Math.min(visW / trimmed.w, visH / trimmed.h);
      for (const box of halvesBoxes) {
        const bw = Math.max(1, box[2] - box[0]);
        const bh = Math.max(1, box[3] - box[1]);
        const scale = Math.min(landVisW / bw, landAvailH / bh);
        const vis = composeScreen(
          norm, trimmed.w, trimmed.h,
          { regions: [{ box, polygon: null, mask: null }], layout: "whole", scales: [scale], zoom: scale / baseScale },
          landW, landH, bg, 0, config.rtl, landRes, lInsets, descreen
        );
        const rot = rotDir ? rotateGray90(vis, landW, landH, rotDir) : { gray: vis, w: landW, h: landH };
        screensOut.push({
          gray: rot.gray,
          w: targetW,
          h: targetH,
          visualGray: vis,
          visualW: landW,
          visualH: landH,
          zoom: scale / baseScale,
          panelCount: 1,
          debugPageIdx: debugPages.length - 1,
        });
      }
      continue;
    }

    // Smart-Panel Upright DP (C11 WASM) + Auto-Deskew + Typography Floor parity with Python/C11
    let curGray = norm;
    let curW = trimmed.w;
    let curH = trimmed.h;
    let { regions, bg } = detectPanelRegions(curGray, curW, curH, {
      rtl: config.rtl,
      diagonalPanels: config.diagonalPanels,
      splitWidePanels: config.splitWidePanels,
      targetW: visW,
      targetH: packH,
    });
    const packFor = (g, pw, ph, regs) => {
      let minSc = null;
      if (config.typographyAwarePack && regs.length >= 2) {
        const bsc = Math.min(visW / Math.max(1, pw), packH / Math.max(1, ph));
        const maxZ = Math.max(bsc * (config.maxZoom ?? 2.45), visW / Math.max(1, pw));
        minSc = estimatePanelMinScalesWasm(g, pw, ph, regs, bsc, maxZ, 9.5);
      }
      return packUprightDp(regs, pw, ph, { ...config, width: visW, height: packH }, minSc);
    };
    let packed = packFor(curGray, curW, curH, regions);
    if (config.autoDeskew !== false && packed.length === 1 && packed[0].layout === "whole") {
      const ang = estimateSkewAngleU8Wasm(curGray, curW, curH);
      if (ang !== 0) {
        const rotFill = inferCanvasBg(curGray, curW, curH);
        const rot = rotateSmallAngleU8Wasm(curGray, curW, curH, ang, rotFill);
        const rotPad = bg === 0 ? Math.max(config.marginPad ?? 2, Math.round(0.025 * Math.min(rot.w, rot.h))) : (config.marginPad ?? 2);
        const rTrim = trimMargins(rot.gray, rot.w, rot.h, rotPad);
        const rDet = detectPanelRegions(rTrim.gray, rTrim.w, rTrim.h, {
          rtl: config.rtl,
          diagonalPanels: config.diagonalPanels,
          splitWidePanels: config.splitWidePanels,
          targetW: visW,
          targetH: packH,
        });
        if (rDet.regions.length >= Math.max(3, regions.length + 2)) {
          const rPacked = packFor(rTrim.gray, rTrim.w, rTrim.h, rDet.regions);
          if (rPacked.length >= 2) {
            curGray = rTrim.gray;
            curW = rTrim.w;
            curH = rTrim.h;
            regions = rDet.regions;
            bg = rDet.bg;
            packed = rPacked;
          }
        }
      }
    }
    debugPages.push({ gray: curGray, w: curW, h: curH, regions, bg });
    for (const scr of packed) {
      const canvas = composeScreen(curGray, curW, curH, scr, targetW, targetH, bg, config.panelGap ?? 12, config.rtl, footerReserve, insets, descreen);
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
