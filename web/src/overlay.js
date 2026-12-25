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
