/** Bridge to komapress's standalone C11 WebAssembly SIMD128 kernel. */

export const XTG_HEADER_SIZE = 22;
export const XTG_MAGIC = [0x58, 0x54, 0x47, 0x00]; // "XTG\0"
export const XTH_MAGIC = [0x58, 0x54, 0x48, 0x00]; // "XTH\0"
export const WASM_CACHE_VER = "3.0.0";
export const MAX_WASM_DIM = 32768;
const MAX_WASM_ALLOC = 0x30000000;

function safeWasmAlloc(ex, bytes) {
  if (!Number.isSafeInteger(bytes) || bytes <= 0 || bytes > MAX_WASM_ALLOC) {
    throw new RangeError(`Invalid WASM allocation size: ${bytes}`);
  }
  return ex.wasm_alloc(bytes);
}

/**
 * Exception-safe LIFO arena over the WASM heap. Every allocation is validated via
 * `safeWasmAlloc` and guaranteed freed on normal return or exception (0 leaked bytes).
 */
function withWasmArena(ex, fn) {
  const ptrs = [];
  const alloc = (bytes) => {
    const p = safeWasmAlloc(ex, bytes);
    if (!p) throw new Error(`WASM out of memory allocating ${bytes} bytes`);
    ptrs.push(p);
    return p;
  };
  try {
    return fn(alloc);
  } finally {
    for (let i = ptrs.length - 1; i >= 0; i--) ex.wasm_free(ptrs[i]);
  }
}

let _wasmExports = null;
let _initPromise = null;
let _wasmByteLength = 0;
const _gammaCache = new Map();

export function getWasmInfo() {
  return { simd: true, byteLength: _wasmByteLength };
}

/** Reset cached WASM instance (for test harnesses). */
export function _resetWasmForTest() {
  _wasmExports = null;
  _initPromise = null;
  _wasmByteLength = 0;
}

export async function initWasm(wasmUrl) {
  if (_wasmExports) return _wasmExports;
  if (_initPromise) return _initPromise;
  _initPromise = (async () => {
    const url = wasmUrl || new URL(`../wasm/eink_fast.wasm?v=${WASM_CACHE_VER}`, import.meta.url);
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${url}`);
    const bytes = await resp.arrayBuffer();
    try {
      const { instance } = await WebAssembly.instantiate(bytes);
      _wasmExports = instance.exports;
      _wasmByteLength = bytes.byteLength;
      return _wasmExports;
    } catch (err) {
      throw new Error(
        `WebAssembly SIMD128 is required (Chrome 91+, Firefox 89+, Safari 16.4+): ${err?.message || err}`
      );
    }
  })().catch((err) => {
    _initPromise = null;
    throw err;
  });
  return _initPromise;
}

export function isWasmReady() {
  return _wasmExports !== null;
}

function _roundHalfEven(x) {
  const f = Math.floor(x);
  const d = x - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return (f & 1) === 0 ? f : f + 1;
}

export function gammaLut(gamma) {
  const key = Math.round(gamma * 1000);
  if (_gammaCache.has(key)) return _gammaCache.get(key);
  if (_wasmExports && typeof _wasmExports.kp_gamma_lut_u8 === "function") {
    const ex = _wasmExports;
    const lut = withWasmArena(ex, (alloc) => {
      const pLut = alloc(256);
      const rc = ex.kp_gamma_lut_u8(Number(gamma), pLut);
      if (rc !== 0) throw new Error(`kp_gamma_lut_u8 failed (rc=${rc})`);
      return new Uint8Array(new Uint8Array(ex.memory.buffer, pLut, 256));
    });
    _gammaCache.set(key, lut);
    return lut;
  }
  const lut = new Uint8Array(256);
  for (let i = 0; i < 256; i++) {
    lut[i] = Math.max(0, Math.min(255, _roundHalfEven(Math.pow(i / 255, gamma) * 255)));
  }
  _gammaCache.set(key, lut);
  return lut;
}

const _DITHER_MODE_IDS = {
  floyd: 0,
  ostromoukhov: 1,
  atkinson: 2,
  hybrid: 3,
  hybrid_ostro: 4,
};

/**
 * Dither a grayscale WxH canvas into an XTG (1-bit) or XTH (2-bit) page blob using single-source C11 WASM.
 * Supports all 5 modes + optional calibrated `config.xthLevels` 4-float centroids for 2-bit XTCH.
 */
export function renderCanvasToPageWasm(rawGray, w, h, config) {
  if (!_wasmExports) throw new Error("WASM module not initialized");
  if (!Number.isInteger(w) || !Number.isInteger(h) || w < 1 || h < 1 || w > MAX_WASM_DIM || h > MAX_WASM_DIM) {
    throw new RangeError(`Invalid canvas dimensions: ${w}x${h}`);
  }
  const nPx = w * h;
  if (!rawGray || typeof rawGray.length !== "number" || rawGray.length < nPx) {
    throw new RangeError(`Truncated grayscale buffer: got ${rawGray ? rawGray.length : 0}, need ${nPx}`);
  }
  const ex = _wasmExports;
  const bitDepth = config.bitDepth === 2 ? 2 : 1;
  const mode = config.ditherMode || "hybrid_ostro";
  const modeId = _DITHER_MODE_IDS[mode] ?? 0;
  const strength = Math.fround(config.ditherStrength ?? 0.94);
  const thr = Math.fround(config.ditherThreshold ?? 128.0);
  const gamma = Number(config.gamma ?? 1.06);

  const dataSize = bitDepth === 2 ? w * ((h + 7) >> 3) * 2 : ((w + 7) >> 3) * h;
  const totalSize = XTG_HEADER_SIZE + dataSize;
  const hasLevels = bitDepth === 2 && Array.isArray(config.xthLevels) && config.xthLevels.length === 4;

  const t0 = performance.now();
  const blob = withWasmArena(ex, (alloc) => {
    const pRaw = alloc(nPx);
    const pOut = alloc(totalSize);
    const pLevels = hasLevels ? alloc(16) : 0;
    new Uint8Array(ex.memory.buffer, pRaw, nPx).set(rawGray.subarray(0, nPx));
    if (hasLevels) new Float32Array(ex.memory.buffer, pLevels, 4).set(config.xthLevels);
    const nWritten = ex.kp_render_canvas_to_page_u8(
      pRaw, w | 0, h | 0, w | 0, h | 0, bitDepth, modeId, gamma, strength, thr, pLevels, 1, pOut, totalSize | 0
    );
    if (nWritten !== totalSize) {
      throw new Error(`C11 WASM kernel failed (rc=${nWritten}) for ${w}x${h} mode=${mode}`);
    }
    return new Uint8Array(new Uint8Array(ex.memory.buffer, pOut, totalSize));
  });
  return { blob, elapsedMs: performance.now() - t0 };
}

/** C11-WASM single-pass projection & tight bbox trim over sub-box [x0, y0, x1, y1). */
export function boxProjectU8Wasm(contentMask, darkMask, imgW, imgH, x0, y0, x1, y1) {
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const ex = _wasmExports;
  const bw = x1 - x0;
  const bh = y1 - y0;
  if (bw <= 0 || bh <= 0) return null;

  return withWasmArena(ex, (alloc) => {
    const pCm = alloc(contentMask.length);
    const pDm = darkMask ? alloc(darkMask.length) : 0;
    const pRow = alloc(bh * 4);
    const pCol = alloc(bw * 4);
    const pDRow = darkMask ? alloc(bh * 4) : 0;
    const pDCol = darkMask ? alloc(bw * 4) : 0;
    const pTrim = alloc(16);

    new Uint8Array(ex.memory.buffer, pCm, contentMask.length).set(contentMask);
    if (darkMask) new Uint8Array(ex.memory.buffer, pDm, darkMask.length).set(darkMask);
    const rc = ex.box_project_u8(
      pCm, pDm, imgW, imgH, x0, y0, x1, y1, pRow, pCol, pDRow, pDCol, pTrim
    );
    if (rc <= 0) return null;
    const trim = Array.from(new Int32Array(ex.memory.buffer, pTrim, 4));
    const rowSums = new Int32Array(new Int32Array(ex.memory.buffer, pRow, bh));
    const colSums = new Int32Array(new Int32Array(ex.memory.buffer, pCol, bw));
    const darkRowSums = darkMask ? new Int32Array(new Int32Array(ex.memory.buffer, pDRow, bh)) : null;
    const darkColSums = darkMask ? new Int32Array(new Int32Array(ex.memory.buffer, pDCol, bw)) : null;
    return { trim, rowSums, colSums, darkRowSums, darkColSums };
  });
}

/** C11-WASM block-OR downsampled 8-connected component bounding-box extractor. */
export function ccFindBboxesSubboxDsWasm(
  mask, imgW, imgH, x0, y0, x1, y1, step, minSideDs, minAreaDs, maxBoxes = 64
) {
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const ex = _wasmExports;
  return withWasmArena(ex, (alloc) => {
    const pMask = alloc(mask.length);
    const pOut = alloc(maxBoxes * 16);
    new Uint8Array(ex.memory.buffer, pMask, mask.length).set(mask);
    const n = ex.cc_find_bboxes_subbox_ds(
      pMask, imgW, imgH, x0, y0, x1, y1, step, minSideDs, minAreaDs, pOut, maxBoxes
    );
    if (n <= 0) return [];
    const view = new Int32Array(ex.memory.buffer, pOut, n * 4);
    const boxes = [];
    for (let i = 0; i < n; i++) {
      boxes.push([view[i * 4], view[i * 4 + 1], view[i * 4 + 2], view[i * 4 + 3]]);
    }
    return boxes;
  });
}

/** Full-resolution C11-WASM 8-connected component labeling with per-component [x0, y0, x1, y1, area]. */
export function ccLabelU8Wasm(mask, w, h, maxBboxes = 16384) {
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const ex = _wasmExports;
  const n = w * h;
  if (n <= 0 || maxBboxes < 0) {
    return { labels: new Int32Array(Math.max(0, n)), bboxes: new Int32Array(0), count: 0, total: 0 };
  }
  return withWasmArena(ex, (alloc) => {
    const pMask = alloc(n);
    const pLabels = alloc(n * 4);
    const pBboxes = maxBboxes > 0 ? alloc(maxBboxes * 20) : 0;
    new Uint8Array(ex.memory.buffer, pMask, n).set(mask.subarray(0, n));
    const total = ex.cc_label_u8(pMask, w, h, pLabels, pBboxes, maxBboxes);
    if (total < 0) throw new Error(`cc_label_u8 failed (rc=${total})`);
    const count = Math.min(total, maxBboxes);
    const labels = new Int32Array(new Int32Array(ex.memory.buffer, pLabels, n));
    const bboxes = count > 0
      ? new Int32Array(new Int32Array(ex.memory.buffer, pBboxes, count * 5))
      : new Int32Array(0);
    return { labels, bboxes, count, total };
  });
}

/** Exact C11-WASM 4-connected exterior flood-fill (discrete Jordan-curve interior/hole fill). */
export function floodFillExteriorU8Wasm(barrier, seeds, w, h) {
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const ex = _wasmExports;
  const n = w * h;
  if (n <= 0) return new Uint8Array(0);
  return withWasmArena(ex, (alloc) => {
    const pBar = alloc(n);
    const pSeeds = seeds ? alloc(n) : 0;
    const pOut = alloc(n);
    new Uint8Array(ex.memory.buffer, pBar, n).set(barrier.subarray(0, n));
    if (seeds) new Uint8Array(ex.memory.buffer, pSeeds, n).set(seeds.subarray(0, n));
    const rc = ex.flood_fill_exterior_u8(pBar, pSeeds, pOut, w, h);
    if (rc !== 0) throw new Error(`flood_fill_exterior_u8 failed (rc=${rc})`);
    return new Uint8Array(new Uint8Array(ex.memory.buffer, pOut, n));
  });
}

/** Freestanding C11-WASM separable Lanczos-3 / Keys-Bicubic u8 resizer (SIMD128 accelerated). */
export function resizeU8Wasm(src, sw, sh, dw, dh, isLanczos = true) {
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const ex = _wasmExports;
  const srcLen = sw * sh;
  const dstLen = dw * dh;
  if (srcLen <= 0 || dstLen <= 0) return new Uint8Array(0);
  return withWasmArena(ex, (alloc) => {
    const pSrc = alloc(srcLen);
    const pDst = alloc(dstLen);
    new Uint8Array(ex.memory.buffer, pSrc, srcLen).set(src.subarray(0, srcLen));
    const rc = ex.resize_u8_separable(pSrc, sw, sw, sh, pDst, dw, dw, dh, isLanczos ? 1 : 0);
    if (rc !== 0) throw new Error(`resize_u8_separable failed (rc=${rc})`);
    return new Uint8Array(new Uint8Array(ex.memory.buffer, pDst, dstLen));
  });
}

/** Exact O(N log N) sweep-line union-find folio clustering in C11-WASM. */
export function folioClusterBboxesWasm(bboxes5, maxFh) {
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const ex = _wasmExports;
  const n = Math.floor(bboxes5.length / 5);
  if (n <= 0) return new Int32Array(0);
  return withWasmArena(ex, (alloc) => {
    const pBoxes = alloc(n * 20);
    const pOut = alloc(n * 4);
    new Int32Array(ex.memory.buffer, pBoxes, n * 5).set(bboxes5.subarray(0, n * 5));
    const rc = ex.folio_cluster_bboxes(pBoxes, n, maxFh | 0, pOut);
    if (rc !== 0) throw new Error(`folio_cluster_bboxes failed (rc=${rc})`);
    return new Int32Array(new Int32Array(ex.memory.buffer, pOut, n));
  });
}

/** Periodicity-gated structure-preserving screentone pre-descreener in C11-WASM. */
export function descreenHalftoneU8Wasm(src, w, h, strengthQ8 = 256) {
  if (!_wasmExports || typeof _wasmExports.descreen_halftone_u8 !== "function") return src;
  const ex = _wasmExports;
  const n = w * h;
  if (n <= 0 || w < 32 || h < 32 || strengthQ8 <= 0) return src;
  return withWasmArena(ex, (alloc) => {
    const pSrc = alloc(n);
    const pDst = alloc(n);
    new Uint8Array(ex.memory.buffer, pSrc, n).set(src.subarray(0, n));
    const rc = ex.descreen_halftone_u8(pSrc, pDst, w, h, strengthQ8 | 0);
    return rc === 1 ? new Uint8Array(new Uint8Array(ex.memory.buffer, pDst, n)) : src;
  });
}

/** Margin-gated 1D paper-white spine-shadow illumination flattener in C11-WASM. */
export function flatFieldSpineU8Wasm(src, w, h) {
  if (!_wasmExports || typeof _wasmExports.flat_field_spine_u8 !== "function") return { gray: src, applied: false };
  const ex = _wasmExports;
  const n = w * h;
  if (n <= 0 || w < 64 || h < 64) return { gray: src, applied: false };
  return withWasmArena(ex, (alloc) => {
    const pSrc = alloc(n);
    const pDst = alloc(n);
    new Uint8Array(ex.memory.buffer, pSrc, n).set(src.subarray(0, n));
    const rc = ex.flat_field_spine_u8(pSrc, pDst, w, h);
    if (rc === 1) return { gray: new Uint8Array(new Uint8Array(ex.memory.buffer, pDst, n)), applied: true };
    return { gray: src, applied: false };
  });
}

/** Fast fixed-point Q16 small-angle CCW deskew rotation in C11-WASM. */
export function rotateSmallAngleU8Wasm(src, sw, sh, angleDeg, fillBg = 255) {
  if (!_wasmExports || typeof _wasmExports.rotate_small_angle_u8 !== "function") return { gray: src, w: sw, h: sh };
  const ex = _wasmExports;
  const rad = (angleDeg * Math.PI) / 180;
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  const dw = Math.max(1, Math.ceil(Math.abs(sw * c) + Math.abs(sh * s)));
  const dh = Math.max(1, Math.ceil(Math.abs(sw * s) + Math.abs(sh * c)));
  return withWasmArena(ex, (alloc) => {
    const pSrc = alloc(sw * sh);
    const pDst = alloc(dw * dh);
    new Uint8Array(ex.memory.buffer, pSrc, sw * sh).set(src.subarray(0, sw * sh));
    const rc = ex.rotate_small_angle_u8(pSrc, sw, sh, pDst, dw, dh, Math.fround(c), Math.fround(s), fillBg | 0);
    if (rc !== 0) return { gray: src, w: sw, h: sh };
    return { gray: new Uint8Array(new Uint8Array(ex.memory.buffer, pDst, dw * dh)), w: dw, h: dh };
  });
}

/** Single-source C11-WASM Magi-inspired topological DAG & recursive-cut panel reading-order engine. */
export function orderPanelBoxesWasm(boxes, rtl = true, tol = 12) {
  const n = boxes.length;
  if (n <= 1) return Array.from({ length: n }, (_, i) => i);
  if (!_wasmExports || typeof _wasmExports.order_panel_boxes_c !== "function") {
    throw new Error("WASM order_panel_boxes_c not initialized");
  }
  const ex = _wasmExports;
  return withWasmArena(ex, (alloc) => {
    const pBoxes = alloc(n * 16);
    const pOut = alloc(n * 4);
    const flat = new Int32Array(ex.memory.buffer, pBoxes, n * 4);
    for (let i = 0; i < n; i++) {
      const b = boxes[i];
      flat[i * 4] = b[0] | 0;
      flat[i * 4 + 1] = b[1] | 0;
      flat[i * 4 + 2] = b[2] | 0;
      flat[i * 4 + 3] = b[3] | 0;
    }
    const rc = ex.order_panel_boxes_c(pBoxes, n, rtl ? 1 : 0, tol | 0, pOut);
    if (rc !== 0) throw new Error(`order_panel_boxes_c failed (rc=${rc})`);
    return Array.from(new Int32Array(ex.memory.buffer, pOut, n));
  });
}

/** Single-source C11-WASM enclosed speech-bubble typography minimum-scale estimator. */
export function estimatePanelMinScalesWasm(gray, w, h, regions, baseScale, maxZ, minGlyphPx = 9.5) {
  const n = regions.length;
  if (n <= 0 || !_wasmExports || typeof _wasmExports.estimate_panel_min_scales_c !== "function") return null;
  const ex = _wasmExports;
  const nPx = w * h;
  if (nPx <= 0) return null;
  return withWasmArena(ex, (alloc) => {
    const pG = alloc(nPx);
    const pBoxes = alloc(n * 16);
    const pOut = alloc(n * 4);
    new Uint8Array(ex.memory.buffer, pG, nPx).set(gray.subarray(0, nPx));
    const flat = new Int32Array(ex.memory.buffer, pBoxes, n * 4);
    for (let i = 0; i < n; i++) {
      const b = regions[i].box;
      flat[i * 4] = b[0] | 0;
      flat[i * 4 + 1] = b[1] | 0;
      flat[i * 4 + 2] = b[2] | 0;
      flat[i * 4 + 3] = b[3] | 0;
    }
    const rc = ex.estimate_panel_min_scales_c(
      pG, w | 0, h | 0, pBoxes, n | 0, Math.fround(baseScale), Math.fround(maxZ), Math.fround(minGlyphPx), pOut
    );
    if (rc !== 0) return null;
    return Array.from(new Float32Array(ex.memory.buffer, pOut, n));
  });
}

const _LAYOUT_NAMES = ["whole", "solo", "vstack", "hstack"];

/** Single-source C11-WASM Global Dynamic Programming upright panel packer. */
export function packUprightDpWasm(regions, pageW, pageH, config, minScales = null) {
  const n = regions.length;
  const targetW = config.width;
  const targetH = config.height;
  const rtl = config.rtl !== false;
  const gap = config.panelGap ?? 12;
  const targetZoom = config.targetZoom ?? 1.48;
  const maxZoom = config.maxZoom ?? 2.45;
  const minSoloRatio = config.minSoloRatio ?? 0.61;
  const baseScale = Math.min(targetW / Math.max(1, pageW), targetH / Math.max(1, pageH));

  const wholeScreen = () => [{
    regions: [{ box: [0, 0, pageW, pageH], polygon: null, mask: null }],
    layout: "whole",
    scales: [baseScale],
    zoom: 1.0,
  }];
  if (n <= 1) return wholeScreen();
  if (!_wasmExports || typeof _wasmExports.pack_upright_dp_c !== "function") {
    throw new Error("WASM pack_upright_dp_c not initialized");
  }
  const ex = _wasmExports;
  const hasMin = Array.isArray(minScales) && minScales.length >= n;

  return withWasmArena(ex, (alloc) => {
    const pBoxes = alloc(n * 16);
    const pMin = hasMin ? alloc(n * 4) : 0;
    const pStart = alloc(n * 4);
    const pCnt = alloc(n * 4);
    const pLay = alloc(n * 4);
    const pScales = alloc(n * 4);

    const flat = new Int32Array(ex.memory.buffer, pBoxes, n * 4);
    for (let i = 0; i < n; i++) {
      const b = regions[i].box;
      flat[i * 4] = b[0] | 0;
      flat[i * 4 + 1] = b[1] | 0;
      flat[i * 4 + 2] = b[2] | 0;
      flat[i * 4 + 3] = b[3] | 0;
    }
    if (hasMin) new Float32Array(ex.memory.buffer, pMin, n).set(minScales.slice(0, n));
    const nScr = ex.pack_upright_dp_c(
      pBoxes, n, pageW | 0, pageH | 0, rtl ? 1 : 0,
      targetW | 0, targetH | 0,
      Math.fround(targetZoom), Math.fround(maxZoom), Math.fround(minSoloRatio),
      gap | 0, pMin, pStart, pCnt, pLay, pScales
    );
    if (nScr <= 0) return wholeScreen();
    const starts = new Int32Array(ex.memory.buffer, pStart, nScr);
    const cnts = new Int32Array(ex.memory.buffer, pCnt, nScr);
    const lays = new Int32Array(ex.memory.buffer, pLay, nScr);
    const scales = new Float32Array(ex.memory.buffer, pScales, n);
    const screens = [];
    for (let s = 0; s < nScr; s++) {
      const st = starts[s];
      const cnt = cnts[s];
      const grp = regions.slice(st, st + cnt);
      const scs = [];
      let sumSc = 0;
      for (let m = 0; m < cnt; m++) {
        const sc = scales[st + m];
        scs.push(sc);
        sumSc += sc;
      }
      screens.push({
        regions: grp,
        layout: _LAYOUT_NAMES[lays[s]] || "solo",
        scales: scs,
        zoom: (sumSc / Math.max(1, cnt)) / Math.max(1e-6, baseScale),
      });
    }
    return screens;
  });
}

/** Decode XTG (1-bit) or XTH (2-bit) page blob to grayscale Uint8Array via C11-WASM. */
export function decodePageBlobToGrayWasm(blob) {
  if (!_wasmExports) throw new Error("WASM module not initialized");
  if (!(blob instanceof Uint8Array) || blob.length < XTG_HEADER_SIZE) {
    throw new Error("Truncated XTG/XTH page blob header");
  }
  const isXtg = blob[0] === 0x58 && blob[1] === 0x54 && blob[2] === 0x47 && blob[3] === 0x00;
  const isXth = blob[0] === 0x58 && blob[1] === 0x54 && blob[2] === 0x48 && blob[3] === 0x00;
  if (!isXtg && !isXth) throw new Error("Invalid XTG/XTH page blob magic");
  const ex = _wasmExports;
  const dv = new DataView(blob.buffer, blob.byteOffset, XTG_HEADER_SIZE);
  const w = dv.getUint16(4, true);
  const h = dv.getUint16(6, true);
  const cm = blob[8];
  const comp = blob[9];
  const declaredSize = dv.getUint32(10, true);
  if (w < 1 || h < 1 || w > MAX_WASM_DIM || h > MAX_WASM_DIM) {
    throw new Error(`Invalid XTG/XTH page dimensions: ${w}x${h}`);
  }
  if (cm !== 0 || comp !== 0) {
    throw new Error(`Unsupported XTG/XTH colorMode=${cm} or compression=${comp}`);
  }
  const expectedPayload = isXth ? w * ((h + 7) >> 3) * 2 : ((w + 7) >> 3) * h;
  if (declaredSize !== expectedPayload || blob.length !== XTG_HEADER_SIZE + expectedPayload) {
    throw new Error(`XTG/XTH payload size mismatch: declared=${declaredSize}, expected=${expectedPayload}, len=${blob.length}`);
  }
  const payload = blob.subarray(XTG_HEADER_SIZE, XTG_HEADER_SIZE + expectedPayload);
  return withWasmArena(ex, (alloc) => {
    const pIn = alloc(payload.length);
    const pOut = alloc(w * h);
    new Uint8Array(ex.memory.buffer, pIn, payload.length).set(payload);
    const rc = isXth ? ex.decode_xth_to_u8(pIn, pOut, w, h) : ex.decode_xtg_to_u8(pIn, pOut, w, h);
    if (rc !== 0) throw new Error(`decode_${isXth ? "xth" : "xtg"}_to_u8 failed (rc=${rc})`);
    return { gray: new Uint8Array(new Uint8Array(ex.memory.buffer, pOut, w * h)), w, h };
  });
}

/** Render crisp 11px-tall 5x7 N/Total page-number chip via C11-WASM. */
export function renderPageNumberChipWasm(pageIdx, totalPages) {
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const ex = _wasmExports;
  const maxBytes = 40 * 6 * 11;
  return withWasmArena(ex, (alloc) => {
    const pDim = alloc(8);
    const pChip = alloc(maxBytes);
    const rc = ex.render_page_number_chip_u8(pageIdx | 0, Math.max(1, totalPages | 0), pChip, pDim, pDim + 4, maxBytes);
    if (rc !== 0) throw new Error(`render_page_number_chip_u8 failed (rc=${rc})`);
    const dims = new Int32Array(ex.memory.buffer, pDim, 2);
    const w = dims[0], h = dims[1];
    return { chip: new Uint8Array(new Uint8Array(ex.memory.buffer, pChip, w * h)), w, h };
  });
}

/** Stamp progress bar and/or 5x7 page number in-place onto raw gray (fmt=0), XTG payload (fmt=1), or XTH payload (fmt=2). */
export function stampOverlayWasm(buf, w, h, targetFmt, bitDepth, pageIdx, totalPages, chapterStarts, opts) {
  if (!_wasmExports) throw new Error("WASM module not initialized");
  if (!Number.isInteger(w) || !Number.isInteger(h) || w < 1 || h < 1 || w > MAX_WASM_DIM || h > MAX_WASM_DIM) {
    throw new RangeError(`Invalid overlay dimensions: ${w}x${h}`);
  }
  const expected =
    targetFmt === 0 ? w * h : targetFmt === 2 ? w * ((h + 7) >> 3) * 2 : targetFmt === 1 ? ((w + 7) >> 3) * h : -1;
  if (expected <= 0) throw new RangeError(`Unsupported overlay target format: ${targetFmt}`);
  if (!buf || typeof buf.length !== "number" || buf.length < expected || (targetFmt !== 0 && buf.length !== expected)) {
    throw new RangeError(`Overlay buffer length mismatch: got ${buf ? buf.length : 0}, expected ${expected}`);
  }
  const ex = _wasmExports;
  const {
    showProgressBar = false, showPageNumbers = false, barHeight = 4, skipCover = true,
    landscapeRotation = null, insets = [0, 0, 0, 0], cornerPad = 0,
  } = opts;
  const rotMode = landscapeRotation === "cw" ? 1 : landscapeRotation === "ccw" ? 2 : 0;
  const ins = Array.isArray(insets) && insets.length === 4 ? insets : [0, 0, 0, 0];
  const chaps = Array.isArray(chapterStarts) ? chapterStarts : [];

  return withWasmArena(ex, (alloc) => {
    const pBuf = alloc(expected);
    const pCh = chaps.length ? alloc(chaps.length * 4) : 0;
    new Uint8Array(ex.memory.buffer, pBuf, expected).set(buf.subarray(0, expected));
    if (chaps.length) new Int32Array(ex.memory.buffer, pCh, chaps.length).set(chaps);
    const rc = ex.stamp_overlay_c(
      pBuf, w | 0, h | 0, targetFmt | 0, bitDepth | 0, pageIdx | 0, totalPages | 0,
      pCh, chaps.length | 0, barHeight | 0, skipCover ? 1 : 0, rotMode,
      showProgressBar ? 1 : 0, showPageNumbers ? 1 : 0,
      ins[0] | 0, ins[1] | 0, ins[2] | 0, ins[3] | 0, cornerPad | 0
    );
    if (rc < 0) throw new Error(`stamp_overlay_c failed (rc=${rc})`);
    return rc === 1 ? new Uint8Array(new Uint8Array(ex.memory.buffer, pBuf, expected)) : null;
  });
}

/** O(W*H) C11-WASM separable binary square dilation. */
export function dilateU8Wasm(mask, w, h, radius) {
  if (radius <= 0) return new Uint8Array(mask);
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const ex = _wasmExports;
  const n = w * h;
  return withWasmArena(ex, (alloc) => {
    const pSrc = alloc(n);
    const pDst = alloc(n);
    new Uint8Array(ex.memory.buffer, pSrc, n).set(mask.subarray(0, n));
    const rc = ex.dilate_u8_c(pSrc, pDst, w | 0, h | 0, radius | 0);
    if (rc !== 0) throw new Error(`dilate_u8_c failed (rc=${rc})`);
    return new Uint8Array(new Uint8Array(ex.memory.buffer, pDst, n));
  });
}

/** C11-WASM contrast-preserving RGB/RGBA -> grayscale conversion (rescues isoluminant color typography). */
export function decolorizeRgbaToGrayWasm(rgba, w, h) {
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const ex = _wasmExports;
  const n = w * h;
  return withWasmArena(ex, (alloc) => {
    const pIn = alloc(n * 4);
    const pOut = alloc(n);
    new Uint8Array(ex.memory.buffer, pIn, n * 4).set(rgba.subarray(0, n * 4));
    const rc = ex.decolorize_contrast_preserving_u8(pIn, w | 0, h | 0, 4, 1, pOut);
    if (rc < 0) throw new Error(`decolorize_contrast_preserving_u8 failed (rc=${rc})`);
    return new Uint8Array(new Uint8Array(ex.memory.buffer, pOut, n));
  });
}

/** C11-WASM O(256) histogram-LUT clamped auto-levels + lifted-black shadow-floor taper. */
export function normalizeLevelsU8Wasm(gray, w, h) {
  const n = w * h;
  if (n <= 0) return gray;
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const ex = _wasmExports;
  return withWasmArena(ex, (alloc) => {
    const pSrc = alloc(n);
    const pDst = alloc(n);
    new Uint8Array(ex.memory.buffer, pSrc, n).set(gray.subarray(0, n));
    const rc = ex.normalize_levels_u8(pSrc, pDst, w | 0, h | 0);
    if (rc < 0) throw new Error(`normalize_levels_u8 failed (rc=${rc})`);
    return rc === 1 ? new Uint8Array(new Uint8Array(ex.memory.buffer, pDst, n)) : gray;
  });
}

/** C11-WASM blank / uniform scanner separator page detector. */
export function isBlankPageU8Wasm(gray, w, h) {
  if (w <= 0 || h <= 0) return true;
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const ex = _wasmExports;
  const n = w * h;
  return withWasmArena(ex, (alloc) => {
    const pG = alloc(n);
    new Uint8Array(ex.memory.buffer, pG, n).set(gray.subarray(0, n));
    return ex.is_blank_page_u8(pG, w | 0, h | 0) === 1;
  });
}

/** C11-WASM optimal canvas background (0 or 255) inference with thin-black-frame guard. */
export function inferCanvasBgU8Wasm(gray, w, h) {
  if (w <= 0 || h <= 0) return 255;
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const ex = _wasmExports;
  const n = w * h;
  return withWasmArena(ex, (alloc) => {
    const pG = alloc(n);
    new Uint8Array(ex.memory.buffer, pG, n).set(gray.subarray(0, n));
    return ex.infer_canvas_bg_u8(pG, w | 0, h | 0) === 0 ? 0 : 255;
  });
}

/** C11-WASM in-place detached scanner edge-line and speck stripper. */
export function stripScannerEdgeLinesU8Wasm(ink, w, h, edgePx = 0) {
  if (w <= 0 || h <= 0) return;
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const ex = _wasmExports;
  const n = w * h;
  withWasmArena(ex, (alloc) => {
    const pInk = alloc(n);
    new Uint8Array(ex.memory.buffer, pInk, n).set(ink.subarray(0, n));
    const rc = ex.strip_scanner_edge_lines_u8(pInk, w | 0, h | 0, edgePx | 0);
    if (rc !== 0) throw new Error(`strip_scanner_edge_lines_u8 failed (rc=${rc})`);
    ink.set(new Uint8Array(ex.memory.buffer, pInk, n));
  });
}

/** C11-WASM adaptive margin trim crop box solver -> [x0, y0, x1, y1] or null when untouched. */
export function trimMarginsBoxU8Wasm(gray, w, h, power = 1.5, pad = 2) {
  if (w < 16 || h < 16) return null;
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const ex = _wasmExports;
  const n = w * h;
  return withWasmArena(ex, (alloc) => {
    const pG = alloc(n);
    const pBox = alloc(16);
    new Uint8Array(ex.memory.buffer, pG, n).set(gray.subarray(0, n));
    const rc = ex.trim_margins_box_u8(pG, w | 0, h | 0, Math.fround(power), pad | 0, pBox);
    if (rc < 0) throw new Error(`trim_margins_box_u8 failed (rc=${rc})`);
    if (rc === 0) return null;
    return Array.from(new Int32Array(ex.memory.buffer, pBox, 4));
  });
}

/** C11-WASM exact scanline polygon rasterizer (255 inside, 0 outside) in box-local [x0..x0+bw) x [y0..y0+bh). */
export function rasterizePolyU8Wasm(polygon, x0, y0, bw, bh) {
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const n = polygon.length;
  const ex = _wasmExports;
  return withWasmArena(ex, (alloc) => {
    const pPoly = alloc(n * 2 * 8);
    const pMask = alloc(bw * bh);
    const f64 = new Float64Array(ex.memory.buffer, pPoly, n * 2);
    for (let i = 0; i < n; i++) {
      f64[i * 2] = polygon[i][0];
      f64[i * 2 + 1] = polygon[i][1];
    }
    const rc = ex.kp_rasterize_poly_u8(pPoly, n | 0, x0 | 0, y0 | 0, bw | 0, bh | 0, pMask);
    if (rc !== 0) throw new Error(`kp_rasterize_poly_u8 failed (rc=${rc})`);
    return new Uint8Array(new Uint8Array(ex.memory.buffer, pMask, bw * bh));
  });
}

/** C11-WASM 90-degree rotation (dir: 0=none, 1=cw, 2=ccw). */
export function rotateU890Wasm(gray, w, h, dir) {
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const ex = _wasmExports;
  const n = w * h;
  return withWasmArena(ex, (alloc) => {
    const pSrc = alloc(n);
    const pDst = alloc(n);
    new Uint8Array(ex.memory.buffer, pSrc, n).set(gray.subarray(0, n));
    const rc = ex.rotate_u8_90(pSrc, w | 0, h | 0, dir | 0, pDst);
    if (rc !== 0) throw new Error(`rotate_u8_90 failed (rc=${rc})`);
    return new Uint8Array(new Uint8Array(ex.memory.buffer, pDst, n));
  });
}

/** C11-WASM small-angle scan skew estimator (±0.6..±3.8 deg). */
export function estimateSkewAngleU8Wasm(gray, w, h) {
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const ex = _wasmExports;
  const n = w * h;
  return withWasmArena(ex, (alloc) => {
    const pG = alloc(n);
    const pAng = alloc(8);
    new Uint8Array(ex.memory.buffer, pG, n).set(gray.subarray(0, n));
    const rc = ex.estimate_skew_angle_u8(pG, w | 0, h | 0, pAng);
    if (rc !== 0) throw new Error(`estimate_skew_angle_u8 failed (rc=${rc})`);
    return new Float64Array(ex.memory.buffer, pAng, 1)[0];
  });
}

/** C11-WASM vertical fold speech-bubble slicer detector. */
export function colSlicesBubbleU8Wasm(gray, w, h, x) {
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const ex = _wasmExports;
  const n = w * h;
  return withWasmArena(ex, (alloc) => {
    const pG = alloc(n);
    new Uint8Array(ex.memory.buffer, pG, n).set(gray.subarray(0, n));
    return ex.col_slices_bubble_u8(pG, w | 0, h | 0, x | 0) === 1;
  });
}

/** C11-WASM smart spread splitter returning crop boxes [[x0, y0, x1, y1], ...] in reading order. */
export function splitSpreadBoxesU8Wasm(gray, w, h, rtl = true, autoRotate = false) {
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const ex = _wasmExports;
  const n = w * h;
  return withWasmArena(ex, (alloc) => {
    const pG = alloc(n);
    const pBoxes = alloc(48);
    new Uint8Array(ex.memory.buffer, pG, n).set(gray.subarray(0, n));
    const cnt = ex.split_spread_boxes_u8(pG, w | 0, h | 0, rtl ? 1 : 0, autoRotate ? 1 : 0, pBoxes);
    if (cnt < 0) throw new Error(`split_spread_boxes_u8 failed (rc=${cnt})`);
    const raw = new Int32Array(ex.memory.buffer, pBoxes, cnt * 4);
    const out = [];
    for (let i = 0; i < cnt; i++) {
      out.push([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]]);
    }
    return out;
  });
}

/** C11-WASM 2D-CC print folio / page-number pruner. */
export function prunePageNumbersU8Wasm(gray, w, h) {
  if (w < 200 || h < 280 || h > w * 2.5) return gray;
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const ex = _wasmExports;
  const n = w * h;
  return withWasmArena(ex, (alloc) => {
    const pSrc = alloc(n);
    const pDst = alloc(n);
    new Uint8Array(ex.memory.buffer, pSrc, n).set(gray.subarray(0, n));
    const rc = ex.prune_page_numbers_u8(pSrc, pDst, w | 0, h | 0);
    if (rc < 0) throw new Error(`prune_page_numbers_u8 failed (rc=${rc})`);
    return rc === 1 ? new Uint8Array(new Uint8Array(ex.memory.buffer, pDst, n)) : gray;
  });
}

/** Order region objects in natural manga/comic reading order via single-source C11-WASM. */
export function orderRegionsWasm(regions, rtl = true) {
  if (!regions || regions.length <= 1) return regions ? regions.slice() : [];
  let maxDim = 1;
  for (const r of regions) {
    maxDim = Math.max(maxDim, r.box[2], r.box[3]);
  }
  const tol = Math.max(6, Math.round(0.012 * maxDim));
  const idx = orderPanelBoxesWasm(regions.map((r) => r.box), rtl, tol);
  return idx.map((i) => regions[i]);
}

/** Single-source C11-WASM unified panel detection, 8-CC, diagonal polygon masking, 2D exclusion masking & wide sub-split. */
export function detectPanelRegionsWasm(gray, w, h, opts = {}) {
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const rtl = opts.rtl !== undefined ? Boolean(opts.rtl) : true;
  const diagonalPanels = opts.diagonalPanels !== undefined ? Boolean(opts.diagonalPanels) : true;
  const splitWidePanels = Boolean(opts.splitWidePanels);
  const targetW = (opts.targetW ?? 480) | 0;
  const targetH = (opts.targetH ?? 800) | 0;
  const n = w * h;
  if (n <= 0) return { regions: [{ box: [0, 0, Math.max(0, w), Math.max(0, h)], polygon: null, mask: null }], bg: 255 };

  const ex = _wasmExports;
  return withWasmArena(ex, (alloc) => {
    const pG = alloc(n);
    const pList = alloc(ex.kp_region_list_size());
    const pBg = alloc(4);
    let listPopulated = false;
    try {
      new Uint8Array(ex.memory.buffer, pG, n).set(gray.subarray(0, n));
      const rc = ex.kp_detect_panel_regions_u8(
        pG, w | 0, h | 0, rtl ? 1 : 0, targetW, targetH,
        diagonalPanels ? 1 : 0, splitWidePanels ? 1 : 0, pList, pBg
      );
      if (rc !== 0) throw new Error(`kp_detect_panel_regions_u8 failed (rc=${rc})`);
      listPopulated = true;

      const bg = new Int32Array(ex.memory.buffer, pBg, 1)[0];
      const count = ex.kp_region_list_count(pList);
      if (count <= 0) {
        return { regions: [{ box: [0, 0, w, h], polygon: null, mask: null }], bg };
      }

      const pRegs = alloc(count * 9 * 4);
      if (ex.kp_region_list_copy_regions_i32(pList, pRegs) < 0) {
        throw new Error("kp_region_list_copy_regions_i32 failed");
      }
      const regView = new Int32Array(new Int32Array(ex.memory.buffer, pRegs, count * 9));

      const polyLen = ex.kp_region_list_poly_len(pList);
      let polyView = null;
      if (polyLen > 0) {
        const pPolys = alloc(polyLen * 8);
        if (ex.kp_region_list_copy_poly_f64(pList, pPolys) < 0) {
          throw new Error("kp_region_list_copy_poly_f64 failed");
        }
        polyView = new Float64Array(new Float64Array(ex.memory.buffer, pPolys, polyLen));
      }

      const masksLen = ex.kp_region_list_masks_len(pList);
      let masksView = null;
      if (masksLen > 0) {
        const pMasks = alloc(masksLen);
        if (ex.kp_region_list_copy_masks_u8(pList, pMasks) < 0) {
          throw new Error("kp_region_list_copy_masks_u8 failed");
        }
        masksView = new Uint8Array(new Uint8Array(ex.memory.buffer, pMasks, masksLen));
      }

      const regions = [];
      for (let i = 0; i < count; i++) {
        const o = i * 9;
        const box = [regView[o], regView[o + 1], regView[o + 2], regView[o + 3]];
        const pOff = regView[o + 4];
        const pCnt = regView[o + 5];
        const mOff = regView[o + 6];
        const mW = regView[o + 7];
        const mH = regView[o + 8];
        let polygon = null;
        if (pCnt > 0 && polyView) {
          polygon = [];
          const base = pOff * 2;
          for (let k = 0; k < pCnt; k++) {
            polygon.push([Math.round(polyView[base + k * 2]), Math.round(polyView[base + k * 2 + 1])]);
          }
        }
        let mask = null;
        if (mOff >= 0 && masksView && mW > 0 && mH > 0) {
          mask = masksView.slice(mOff, mOff + mW * mH);
        }
        regions.push({ box, polygon, mask });
      }
      return { regions, bg };
    } finally {
      if (listPopulated) ex.kp_region_list_free(pList);
    }
  });
}

/** Map portrait bezel insets `[top, right, bottom, left]` into logical landscape coordinates via C11-WASM. */
export function rotateInsetsForLandscapeWasm(insets, landscapeRotation) {
  const ins = Array.isArray(insets) && insets.length === 4 ? insets.map((v) => Math.max(0, v | 0)) : [0, 0, 0, 0];
  const rotMode = landscapeRotation === "cw" ? 1 : landscapeRotation === "ccw" ? 2 : 0;
  if (!_wasmExports || typeof _wasmExports.kp_rotate_insets_for_landscape !== "function") {
    if (rotMode === 1) return [ins[1], ins[2], ins[3], ins[0]];
    if (rotMode === 2) return [ins[3], ins[0], ins[1], ins[2]];
    return ins;
  }
  const ex = _wasmExports;
  return withWasmArena(ex, (alloc) => {
    const pIn = alloc(16);
    const pOut = alloc(16);
    new Int32Array(ex.memory.buffer, pIn, 4).set(ins);
    const rc = ex.kp_rotate_insets_for_landscape(pIn, rotMode, pOut);
    if (rc !== 0) throw new Error(`kp_rotate_insets_for_landscape failed (rc=${rc})`);
    return Array.from(new Int32Array(ex.memory.buffer, pOut, 4));
  });
}

/** Single-source C11-WASM footer vertical clearance calculation. */
export function footerReservePxWasm(config, screenH) {
  const pb = config.progressBar ? 1 : 0;
  const bh = (config.progressBarHeight ?? 4) | 0;
  const pn = config.pageNumbers ? 1 : 0;
  const sh = screenH | 0;
  if (_wasmExports && typeof _wasmExports.kp_footer_reserve_px === "function") {
    return _wasmExports.kp_footer_reserve_px(pb, bh, pn, sh);
  }
  const barH = pb ? bh + 2 : 0;
  const numH = pn ? 12 : 0;
  const reserve = Math.max(barH, numH);
  return reserve > 0 ? Math.min(reserve, sh >> 2) : 0;
}

const _LAYOUT_IDS = { whole: 0, solo: 1, vstack: 2, hstack: 3 };

/** Single-source C11-WASM screen compositor (polygon/binary masks, descreening, Lanczos-3/Bicubic, bezel insets). */
export function composeScreenWasm(
  gray, sw, sh, screen, targetW, targetH, bg, gap, rtl,
  bottomReserve = 0, insets = [0, 0, 0, 0], descreenHalftones = false
) {
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const ex = _wasmExports;
  const regions = screen.regions || [];
  const count = regions.length;
  const scales = screen.scales || [];
  const ins = Array.isArray(insets) && insets.length === 4 ? insets.map((v) => Math.max(0, v | 0)) : [0, 0, 0, 0];

  const regsFlat = new Int32Array(Math.max(1, count) * 9);
  const polyVals = [];
  const maskChunks = [];
  let polyVertOff = 0;
  let maskByteOff = 0;
  for (let i = 0; i < count; i++) {
    const r = regions[i];
    const b = r.box;
    const bw = (b[2] | 0) - (b[0] | 0);
    const bh = (b[3] | 0) - (b[1] | 0);
    const o = i * 9;
    regsFlat[o] = b[0] | 0;
    regsFlat[o + 1] = b[1] | 0;
    regsFlat[o + 2] = b[2] | 0;
    regsFlat[o + 3] = b[3] | 0;
    if (Array.isArray(r.polygon) && r.polygon.length >= 3) {
      regsFlat[o + 4] = polyVertOff;
      regsFlat[o + 5] = r.polygon.length;
      for (const pt of r.polygon) polyVals.push(Number(pt[0]), Number(pt[1]));
      polyVertOff += r.polygon.length;
    } else {
      regsFlat[o + 4] = 0;
      regsFlat[o + 5] = 0;
    }
    if (r.mask && r.mask.length === bw * bh && bw > 0 && bh > 0) {
      regsFlat[o + 6] = maskByteOff;
      regsFlat[o + 7] = bw;
      regsFlat[o + 8] = bh;
      maskChunks.push(r.mask);
      maskByteOff += r.mask.length;
    } else {
      regsFlat[o + 6] = -1;
      regsFlat[o + 7] = 0;
      regsFlat[o + 8] = 0;
    }
  }

  return withWasmArena(ex, (alloc) => {
    const pGray = alloc(sw * sh);
    const pOut = alloc(targetW * targetH);
    const pIns = alloc(16);
    const pList = count > 0 ? alloc(ex.kp_region_list_size()) : 0;
    const pRegs = count > 0 ? alloc(count * 9 * 4) : 0;
    const pPolys = polyVals.length > 0 ? alloc(polyVals.length * 8) : 0;
    const pMasks = maskByteOff > 0 ? alloc(maskByteOff) : 0;
    const pScales = count > 0 ? alloc(count * 4) : 0;
    let listBuilt = false;
    try {
      new Uint8Array(ex.memory.buffer, pGray, sw * sh).set(gray.subarray(0, sw * sh));
      new Int32Array(ex.memory.buffer, pIns, 4).set(ins);
      if (count > 0) {
        new Int32Array(ex.memory.buffer, pRegs, count * 9).set(regsFlat.subarray(0, count * 9));
        new Float32Array(ex.memory.buffer, pScales, count).set(scales.slice(0, count));
        if (polyVals.length > 0) new Float64Array(ex.memory.buffer, pPolys, polyVals.length).set(polyVals);
        if (maskByteOff > 0) {
          const mv = new Uint8Array(ex.memory.buffer, pMasks, maskByteOff);
          let mo = 0;
          for (const chunk of maskChunks) { mv.set(chunk, mo); mo += chunk.length; }
        }
        const brc = ex.kp_region_list_build(pList, pRegs, count, pPolys, polyVals.length, pMasks, maskByteOff);
        if (brc !== 0) throw new Error(`kp_region_list_build failed (rc=${brc})`);
        listBuilt = true;
      }
      const layoutId = _LAYOUT_IDS[screen.layout] ?? 2;
      const rc = ex.kp_compose_screen_u8(
        pGray, sw | 0, sh | 0, pList, 0, count | 0, pScales, layoutId,
        rtl ? 1 : 0, targetW | 0, targetH | 0, gap | 0, bg | 0,
        bottomReserve | 0, pIns, descreenHalftones ? 1 : 0, pOut
      );
      if (rc !== 0) throw new Error(`kp_compose_screen_u8 failed (rc=${rc})`);
      return new Uint8Array(new Uint8Array(ex.memory.buffer, pOut, targetW * targetH));
    } finally {
      if (listBuilt) ex.kp_region_list_free(pList);
    }
  });
}

/** Single-source C11-WASM bubble-safe landscape-halves / webtoon strip slicer. */
export function smartSplitLandscapeHalvesWasm(gray, w, h, pad = 2) {
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const ex = _wasmExports;
  const n = w * h;
  return withWasmArena(ex, (alloc) => {
    const pG = alloc(n);
    const pBoxes = alloc(24 * 16);
    new Uint8Array(ex.memory.buffer, pG, n).set(gray.subarray(0, n));
    const cnt = ex.kp_smart_split_landscape_halves_u8(pG, w | 0, h | 0, pad | 0, pBoxes, 24);
    if (cnt < 0) throw new Error(`kp_smart_split_landscape_halves_u8 failed (rc=${cnt})`);
    const raw = new Int32Array(ex.memory.buffer, pBoxes, Math.min(cnt, 24) * 4);
    const out = [];
    for (let i = 0; i < Math.min(cnt, 24); i++) {
      out.push([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]]);
    }
    return out;
  });
}

/** Single-source C11-WASM upright 1-bit XTG cover thumbnail builder. */
export function buildCoverThumbnailXtgWasm(page0Blob, maxSide = 200, landscapeRotation = null) {
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const ex = _wasmExports;
  const ms = Math.max(8, maxSide | 0);
  const rotMode = landscapeRotation === "cw" ? 1 : landscapeRotation === "ccw" ? 2 : 0;
  const outCap = XTG_HEADER_SIZE + ((ms + 7) >> 3) * ms + 64;
  return withWasmArena(ex, (alloc) => {
    const pIn = alloc(page0Blob.length);
    const pOut = alloc(outCap);
    const pDims = alloc(8);
    new Uint8Array(ex.memory.buffer, pIn, page0Blob.length).set(page0Blob);
    const nWritten = ex.kp_xtc_build_thumbnail_u8(pIn, page0Blob.length | 0, ms, rotMode, pOut, outCap | 0, pDims, pDims + 4);
    if (nWritten <= 0) throw new Error(`kp_xtc_build_thumbnail_u8 failed (rc=${nWritten})`);
    const dims = new Int32Array(ex.memory.buffer, pDims, 2);
    const blob = new Uint8Array(new Uint8Array(ex.memory.buffer, pOut, nWritten));
    return { blob, w: dims[0], h: dims[1] };
  });
}

/** Single-source C11-WASM CrossPoint v2.1.0 XTC/XTCH binary container serializer. */
export function buildXtcVolumeWasm({
  bitDepth, width, height, rtl, title, author, publisher, language, createdTs,
  chapters, pageBlobs, pageRots, showProgressBar, barHeight, skipCover,
  showPageNumbers, insets, cornerPad, embedThumbnail,
}) {
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const ex = _wasmExports;
  const te = new TextEncoder();
  const encCstr = (s) => {
    const clean = String(s || "").split("\0", 1)[0];
    const b = te.encode(clean);
    const out = new Uint8Array(b.length + 1);
    out.set(b, 0);
    return out;
  };

  const bTitle = encCstr(title);
  const bAuthor = encCstr(author);
  const bPub = encCstr(publisher);
  const bLang = encCstr(language);
  const chNameBytes = chapters.map((c) => encCstr(c.name));
  const nCh = chapters.length;
  const nPg = pageBlobs.length;

  return withWasmArena(ex, (alloc) => {
    let outBufPtr = 0;
    try {
      const pTitle = alloc(bTitle.length);
      const pAuthor = alloc(bAuthor.length);
      const pPub = alloc(bPub.length);
      const pLang = alloc(bLang.length);
      const pChNamePtrs = nCh > 0 ? alloc(nCh * 4) : 0;
      const pChNames = chNameBytes.map((b) => alloc(b.length));
      const pChStarts = nCh > 0 ? alloc(nCh * 4) : 0;
      const pChEnds = nCh > 0 ? alloc(nCh * 4) : 0;

      const pPgPtrs = alloc(nPg * 4);
      const pPgBlobs = pageBlobs.map((b) => alloc(b.length));
      const pPgSizes = alloc(nPg * 4);
      const pPgRots = alloc(nPg * 4);
      const pIns = alloc(16);
      const pOutBufPtr = alloc(4);
      const pOutSize = alloc(8);

      // Populate all buffers AFTER all allocations so memory.grow cannot detach views
      new Uint8Array(ex.memory.buffer, pTitle, bTitle.length).set(bTitle);
      new Uint8Array(ex.memory.buffer, pAuthor, bAuthor.length).set(bAuthor);
      new Uint8Array(ex.memory.buffer, pPub, bPub.length).set(bPub);
      new Uint8Array(ex.memory.buffer, pLang, bLang.length).set(bLang);
      if (nCh > 0) {
        const chPtrView = new Uint32Array(ex.memory.buffer, pChNamePtrs, nCh);
        const chS = new Int32Array(ex.memory.buffer, pChStarts, nCh);
        const chE = new Int32Array(ex.memory.buffer, pChEnds, nCh);
        for (let i = 0; i < nCh; i++) {
          new Uint8Array(ex.memory.buffer, pChNames[i], chNameBytes[i].length).set(chNameBytes[i]);
          chPtrView[i] = pChNames[i];
          chS[i] = chapters[i].start | 0;
          chE[i] = chapters[i].end | 0;
        }
      }
      const pgPtrView = new Uint32Array(ex.memory.buffer, pPgPtrs, nPg);
      const pgSzView = new Int32Array(ex.memory.buffer, pPgSizes, nPg);
      const pgRotView = new Int32Array(ex.memory.buffer, pPgRots, nPg);
      for (let i = 0; i < nPg; i++) {
        new Uint8Array(ex.memory.buffer, pPgBlobs[i], pageBlobs[i].length).set(pageBlobs[i]);
        pgPtrView[i] = pPgBlobs[i];
        pgSzView[i] = pageBlobs[i].length | 0;
        pgRotView[i] = (pageRots ? pageRots[i] : 0) | 0;
      }
      new Int32Array(ex.memory.buffer, pIns, 4).set(insets);
      new Uint32Array(ex.memory.buffer, pOutBufPtr, 1)[0] = 0;
      new DataView(ex.memory.buffer, pOutSize, 8).setBigUint64(0, 0n, true);

      const rc = ex.kp_xtc_build_mem(
        bitDepth | 0, width | 0, height | 0, rtl ? 1 : 0,
        pTitle, pAuthor, pPub, pLang, (createdTs >>> 0),
        pChNamePtrs, pChStarts, pChEnds, nCh | 0,
        pPgPtrs, pPgSizes, pPgRots, nPg | 0,
        showProgressBar ? 1 : 0, barHeight | 0, skipCover ? 1 : 0,
        showPageNumbers ? 1 : 0, pIns, cornerPad | 0, embedThumbnail ? 1 : 0,
        pOutBufPtr, pOutSize
      );
      if (rc !== 0) {
        throw new Error(`kp_xtc_build_mem failed (rc=${rc})`);
      }
      const dvPtr = new DataView(ex.memory.buffer, pOutBufPtr, 4);
      const dvSz = new DataView(ex.memory.buffer, pOutSize, 8);
      outBufPtr = dvPtr.getUint32(0, true);
      const outSz = Number(dvSz.getBigUint64(0, true));
      if (!outBufPtr || outSz <= 0) {
        throw new Error(`kp_xtc_build_mem returned empty output (rc=${rc})`);
      }
      return new Uint8Array(new Uint8Array(ex.memory.buffer, outBufPtr, outSz));
    } finally {
      if (outBufPtr) ex.kp_free_buf(outBufPtr);
    }
  });
}
