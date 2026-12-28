/** Bit-exact XTG/XTH reading progress bar and 5x7 synthetic page-number overlay stamper via C11-WASM. */

import { MAX_WASM_DIM, XTG_HEADER_SIZE, renderPageNumberChipWasm, stampOverlayWasm } from "./wasm.js";

export function renderPageNumberChip(pageIdx, totalPages) {
  return renderPageNumberChipWasm(pageIdx, totalPages);
}

/**
 * Stamp progress bar and/or 5x7 synthetic page numbers onto a grayscale WxH image via C11-WASM.
 */
export function stampOverlayOnGray(gray, w, h, pageIdx, totalPages, chapterStarts, opts) {
  if (!(gray instanceof Uint8Array) || !Number.isInteger(w) || !Number.isInteger(h) || w < 1 || h < 1 || w > MAX_WASM_DIM || h > MAX_WASM_DIM || gray.length < w * h) {
    throw new RangeError(`Invalid grayscale image for overlay: ${w}x${h}, len=${gray ? gray.length : 0}`);
  }
  const { showProgressBar = false, showPageNumbers = false, bitDepth = 1, skipCover = true } = opts;
  if (!showProgressBar && !showPageNumbers) return gray;
  if (skipCover && pageIdx === 0 && totalPages > 1) return gray;
  const stamped = stampOverlayWasm(gray, w, h, 0, bitDepth === 2 ? 2 : 1, pageIdx, totalPages, chapterStarts, opts);
  return stamped || gray;
}

/**
 * Patch progress bar & 5x7 page numbers directly onto an XTG (1-bit) or XTH (2-bit) blob via C11-WASM,
 * handling both upright portrait and rotated landscape_halves ("cw" / "ccw").
 */
export function stampOverlayOnBlob(blob, pageIdx, totalPages, chapterStarts, opts) {
  if (!(blob instanceof Uint8Array) || blob.length < XTG_HEADER_SIZE) {
    throw new Error("Truncated XTG/XTH page blob header");
  }
  const isXtg = blob[0] === 0x58 && blob[1] === 0x54 && blob[2] === 0x47 && blob[3] === 0x00;
  const isXth = blob[0] === 0x58 && blob[1] === 0x54 && blob[2] === 0x48 && blob[3] === 0x00;
  if (!isXtg && !isXth) {
    throw new Error("Invalid XTG/XTH page blob magic");
  }
  const dv = new DataView(blob.buffer, blob.byteOffset, XTG_HEADER_SIZE);
  const w = dv.getUint16(4, true);
  const h = dv.getUint16(6, true);
  const declaredSize = dv.getUint32(10, true);
  if (w < 1 || h < 1 || w > MAX_WASM_DIM || h > MAX_WASM_DIM || blob[8] !== 0 || blob[9] !== 0) {
    throw new Error(`Invalid XTG/XTH blob header: ${w}x${h}, cm=${blob[8]}, comp=${blob[9]}`);
  }
  const bitDepth = isXth ? 2 : 1;
  const expected = isXth ? w * ((h + 7) >> 3) * 2 : ((w + 7) >> 3) * h;
  if (declaredSize !== expected || blob.length !== XTG_HEADER_SIZE + expected) {
    throw new Error(`XTG/XTH blob size mismatch: declared=${declaredSize}, expected=${expected}, len=${blob.length}`);
  }

  const { showProgressBar = false, showPageNumbers = false, skipCover = true } = opts;
  if (!showProgressBar && !showPageNumbers) return blob;
  if (skipCover && pageIdx === 0 && totalPages > 1) return blob;

  const stampedPayload = stampOverlayWasm(
    blob.subarray(XTG_HEADER_SIZE), w, h, bitDepth, bitDepth, pageIdx, totalPages, chapterStarts, opts
  );
  if (!stampedPayload) return blob;
  const out = new Uint8Array(blob.length);
  out.set(blob.subarray(0, XTG_HEADER_SIZE), 0);
  out.set(stampedPayload, XTG_HEADER_SIZE);
  return out;
}

function resolveRegionMask(r) {
  if (!r || !(r.mask instanceof Uint8Array)) return null;
  const [bx0, by0, bx1, by1] = r.box;
  const bw = (bx1 | 0) - (bx0 | 0);
  const bh = (by1 | 0) - (by0 | 0);
  if (bw > 0 && bh > 0 && r.mask.length === bw * bh) {
    return { data: r.mask, w: bw, h: bh };
  }
  return null;
}

/**
 * Downscale variational pixel masks into a compact `dbgW * dbgH` label map (0=bg, 1..N=panel),
 * compute genuine overlap/non-rectangular mask flags, and anchor reading-order badges inside masks.
 */
export function buildPreviewRegionOverlay(dp, dbgW, dbgH) {
  const sxScale = dbgW / Math.max(1, dp.w);
  const syScale = dbgH / Math.max(1, dp.h);
  const regions = Array.isArray(dp.regions) ? dp.regions : [];
  const nRegs = regions.length;
  const resolvedMasks = regions.map(resolveRegionMask);
  const hasAnyMask = resolvedMasks.some(Boolean);
  const srcLabels = hasAnyMask && dbgW > 0 && dbgH > 0 ? new Uint8Array(dbgW * dbgH) : null;
  const rad = Math.max(13, Math.round(dbgW / 44));

  const regionInfos = regions.map((r, ri) => {
    const [bx0, by0, bx1, by1] = r.box;
    let overlapsSibling = false;
    for (let oi = 0; oi < nRegs; oi++) {
      if (oi === ri) continue;
      const ob = regions[oi].box;
      if (Math.min(bx1, ob[2]) - Math.max(bx0, ob[0]) >= 4 && Math.min(by1, ob[3]) - Math.max(by0, ob[1]) >= 4) {
        overlapsSibling = true;
        break;
      }
    }

    const maskObj = resolvedMasks[ri];
    let hasNonRectMask = false;
    let badgeX = bx0 * sxScale;
    let badgeY = by0 * syScale;

    if (srcLabels && maskObj) {
      const { data: mdata, w: mw, h: mh } = maskObj;
      let nz = 0;
      for (let i = 0; i < mdata.length; i++) if (mdata[i]) nz++;
      hasNonRectMask = overlapsSibling || nz < Math.floor(0.985 * mw * mh);

      const dx0 = Math.max(0, Math.min(dbgW, Math.floor(bx0 * sxScale)));
      const dy0 = Math.max(0, Math.min(dbgH, Math.floor(by0 * syScale)));
      const dx1 = Math.max(dx0, Math.min(dbgW, Math.ceil(bx1 * sxScale)));
      const dy1 = Math.max(dy0, Math.min(dbgH, Math.ceil(by1 * syScale)));
      const lbl = Math.min(255, ri + 1);

      if (dx1 > dx0 && dy1 > dy0) {
        for (let dy = dy0; dy < dy1; dy++) {
          const sy = Math.floor((dy + 0.5) * dp.h / dbgH) - (by0 | 0);
          if (sy < 0 || sy >= mh) continue;
          const mrow = sy * mw;
          const lrow = dy * dbgW;
          for (let dx = dx0; dx < dx1; dx++) {
            const sx = Math.floor((dx + 0.5) * dp.w / dbgW) - (bx0 | 0);
            if (sx < 0 || sx >= mw) continue;
            if (mdata[mrow + sx]) srcLabels[lrow + dx] = lbl;
          }
        }
        // Anchor badge cleanly inside the top-left of the actual mask (skipping overlapping diagonal corners)
        const probeX = Math.max(dx0, Math.min(dx1 - 1, dx0 + rad + 5));
        let foundAnchor = false;
        for (let dy = dy0; dy < dy1; dy++) {
          if (srcLabels[dy * dbgW + probeX] === lbl) {
            badgeX = dx0;
            badgeY = dy;
            foundAnchor = true;
            break;
          }
        }
        if (!foundAnchor) {
          for (let dy = dy0; dy < dy1 && !foundAnchor; dy++) {
            const lrow = dy * dbgW;
            for (let dx = dx0; dx < dx1; dx++) {
              if (srcLabels[lrow + dx] === lbl) {
                badgeX = dx;
                badgeY = dy;
                foundAnchor = true;
                break;
              }
            }
          }
        }
      }
    }

    return {
      box: [bx0 * sxScale, by0 * syScale, bx1 * sxScale, by1 * syScale],
      badgeAnchor: [badgeX, badgeY],
      polygon: r.polygon ? r.polygon.map(([px, py]) => [px * sxScale, py * syScale]) : null,
      hasMask: !!maskObj,
      isOverlapMasked: hasNonRectMask,
    };
  });

  return { srcLabels, regions: regionInfos };
}
