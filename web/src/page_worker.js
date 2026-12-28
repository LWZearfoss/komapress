/** Lightweight Web Worker pool helper running C11 WASM Smart-Panel + dithering per page in parallel. */

import { processSourceImageToCanvases } from "./packer.js";
import { initWasm, renderCanvasToPageWasm } from "./wasm.js";

let _readyPromise = null;

function ensureReady() {
  if (!_readyPromise) {
    _readyPromise = initWasm().catch((err) => {
      _readyPromise = null;
      throw err;
    });
  }
  return _readyPromise;
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  if (!msg || msg.type !== "render_page") return;
  try {
    await ensureReady();
    const { jobId, flatIdx, chapterIdx, name, gray, w, h, config } = msg;
    const { screens, debugPages, blanksPruned } = processSourceImageToCanvases(gray, w, h, config);
    const blobs = [];
    let wasmMs = 0;
    const transfers = [];
    const landRot = (config.layoutMode === "landscape_halves" && config.width < config.height)
      ? (config.landscapeRotation || "cw")
      : null;
    const keepScreenGray = config.format === "cbz" || config.format === "epub";
    for (const scr of screens) {
      const usePostDitherRot = Boolean(landRot && scr.visualGray && scr.visualW && scr.visualH);
      const { blob, elapsedMs } = usePostDitherRot
        ? renderCanvasToPageWasm(scr.visualGray, scr.visualW, scr.visualH, config, scr.w, scr.h, landRot)
        : renderCanvasToPageWasm(scr.gray, scr.w, scr.h, config);
      wasmMs += elapsedMs;
      blobs.push(blob);
      transfers.push(blob.buffer);
      if (keepScreenGray) {
        if (scr.gray) transfers.push(scr.gray.buffer);
        if (scr.visualGray && scr.visualGray.buffer !== scr.gray?.buffer) {
          transfers.push(scr.visualGray.buffer);
        }
      } else {
        scr.gray = null;
        scr.visualGray = null;
      }
    }
    for (const dp of debugPages) {
      if (dp.gray && dp.gray.buffer !== gray.buffer) {
        transfers.push(dp.gray.buffer);
      }
    }
    const uniqueTransfers = Array.from(new Set(transfers));
    self.postMessage(
      {
        type: "page_done",
        jobId,
        flatIdx,
        chapterIdx,
        name,
        blanksPruned: blanksPruned || 0,
        screens,
        blobs,
        debugPages,
        wasmMs,
      },
      uniqueTransfers
    );
  } catch (err) {
    self.postMessage({
      type: "page_error",
      jobId: msg.jobId,
      flatIdx: msg.flatIdx,
      message: err?.message || String(err),
    });
  }
};
