/** Bridge to komapress's standalone C11 WebAssembly kernel (eink_fast.wasm). */

export const XTG_HEADER_SIZE = 22;
export const XTG_MAGIC = [0x58, 0x54, 0x47, 0x00]; // "XTG\0"
export const XTH_MAGIC = [0x58, 0x54, 0x48, 0x00]; // "XTH\0"

let _wasmExports = null;
let _initPromise = null;
const _gammaCache = new Map();

export async function initWasm(wasmUrl) {
  if (_wasmExports) return _wasmExports;
  if (_initPromise) return _initPromise;
  const url = wasmUrl || new URL("../wasm/eink_fast.wasm?v=2.3.0", import.meta.url);
  _initPromise = (async () => {
    let instance;
    if (typeof WebAssembly.instantiateStreaming === "function") {
      try {
        const resp = await fetch(url);
        if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${url}`);
        ({ instance } = await WebAssembly.instantiateStreaming(resp));
      } catch {
        const resp = await fetch(url);
        if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${url}`);
        const bytes = await resp.arrayBuffer();
        ({ instance } = await WebAssembly.instantiate(bytes));
      }
    } else {
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${url}`);
      const bytes = await resp.arrayBuffer();
      ({ instance } = await WebAssembly.instantiate(bytes));
    }
    _wasmExports = instance.exports;
    return _wasmExports;
  })().catch((err) => {
    _initPromise = null;
    throw err;
  });
  return _initPromise;
}

export function isWasmReady() {
  return _wasmExports !== null;
}

export function gammaLut(gamma) {
  const key = Math.round(gamma * 1000);
  if (_gammaCache.has(key)) return _gammaCache.get(key);
  const lut = new Uint8Array(256);
  for (let i = 0; i < 256; i++) {
    lut[i] = Math.max(0, Math.min(255, Math.round(Math.pow(i / 255, gamma) * 255)));
  }
  _gammaCache.set(key, lut);
  return lut;
}

function writePageHeader(buf, magic, w, h, dataSize) {
  buf[0] = magic[0];
  buf[1] = magic[1];
  buf[2] = magic[2];
  buf[3] = magic[3];
  const dv = new DataView(buf.buffer, buf.byteOffset, XTG_HEADER_SIZE);
  dv.setUint16(4, w, true);
  dv.setUint16(6, h, true);
  buf[8] = 0; // colorMode
  buf[9] = 0; // compression
  dv.setUint32(10, dataSize, true);
  // bytes 14..21 reserved md5 = 0
}

/**
 * Dither a grayscale WxH canvas into an XTG (1-bit) or XTH (2-bit) page blob using C11 WASM.
 * Uses fused gamma-LUT C11 kernels (zero JS gamma allocation/copy for 1-bit modes).
 * Returns { blob: Uint8Array, elapsedMs: number }.
 */
export function renderCanvasToPageWasm(rawGray, w, h, config) {
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const ex = _wasmExports;
  const bitDepth = config.bitDepth === 2 ? 2 : 1;
  const mode = config.ditherMode || "hybrid_ostro";
  const strength = Math.fround(config.ditherStrength ?? 0.94);
  const thr = Math.fround(config.ditherThreshold ?? 128.0);
  const gamma = config.gamma ?? 1.06;
  const lut = gammaLut(gamma);

  const dataSize = bitDepth === 2 ? w * ((h + 7) >> 3) * 2 : ((w + 7) >> 3) * h;
  const blob = new Uint8Array(XTG_HEADER_SIZE + dataSize);
  writePageHeader(blob, bitDepth === 2 ? XTH_MAGIC : XTG_MAGIC, w, h, dataSize);

  const pRaw = ex.wasm_alloc(rawGray.length);
  const pLut = ex.wasm_alloc(256);
  const pOut = ex.wasm_alloc(dataSize);

  if (!pRaw || !pLut || !pOut) {
    if (pRaw) ex.wasm_free(pRaw);
    if (pLut) ex.wasm_free(pLut);
    if (pOut) ex.wasm_free(pOut);
    throw new Error("WASM out of memory");
  }

  const t0 = performance.now();
  try {
    new Uint8Array(ex.memory.buffer, pRaw, rawGray.length).set(rawGray);
    new Uint8Array(ex.memory.buffer, pLut, 256).set(lut);

    let rc;
    if (bitDepth === 2) {
      if (Math.abs(gamma - 1.0) >= 1e-4) {
        rc = ex.lut_apply_u8(pRaw, pLut, pRaw, rawGray.length);
        if (rc !== 0) throw new Error(`lut_apply_u8 failed (rc=${rc})`);
      }
      rc = ex.floyd_serp_to_xth(pRaw, pOut, w, h, strength);
    } else if (mode === "hybrid_ostro") {
      rc = ex.hybrid_ostro_lut_to_xtg(pRaw, pLut, pOut, w, h, strength, thr);
    } else if (mode === "hybrid") {
      rc = ex.hybrid_floyd_lut_to_xtg(pRaw, pLut, pOut, w, h, strength, thr);
    } else if (mode === "ostromoukhov") {
      rc = ex.ostromoukhov_lut_to_xtg(pRaw, pLut, pOut, w, h, strength, thr);
    } else if (mode === "atkinson") {
      rc = ex.atkinson_lut_to_xtg(pRaw, pLut, pOut, w, h, strength, thr);
    } else {
      rc = ex.floyd_lut_to_xtg(pRaw, pLut, pOut, w, h, strength, thr);
    }

    if (rc !== 0) throw new Error(`C11 WASM kernel failed (rc=${rc}) for ${w}x${h} mode=${mode}`);
    blob.set(new Uint8Array(ex.memory.buffer, pOut, dataSize), XTG_HEADER_SIZE);
  } finally {
    ex.wasm_free(pRaw);
    ex.wasm_free(pLut);
    ex.wasm_free(pOut);
  }

  return { blob, elapsedMs: performance.now() - t0 };
}

/**
 * C11-WASM single-pass projection & tight bbox trim over sub-box [x0, y0, x1, y1).
 */
export function boxProjectU8Wasm(contentMask, darkMask, imgW, imgH, x0, y0, x1, y1) {
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const ex = _wasmExports;
  const bw = x1 - x0;
  const bh = y1 - y0;
  if (bw <= 0 || bh <= 0) return null;

  const pCm = ex.wasm_alloc(contentMask.length);
  const pDm = darkMask ? ex.wasm_alloc(darkMask.length) : 0;
  const pRow = ex.wasm_alloc(bh * 4);
  const pCol = ex.wasm_alloc(bw * 4);
  const pDRow = darkMask ? ex.wasm_alloc(bh * 4) : 0;
  const pDCol = darkMask ? ex.wasm_alloc(bw * 4) : 0;
  const pTrim = ex.wasm_alloc(16);

  if (!pCm || !pRow || !pCol || !pTrim || (darkMask && (!pDm || !pDRow || !pDCol))) {
    if (pCm) ex.wasm_free(pCm);
    if (pDm) ex.wasm_free(pDm);
    if (pRow) ex.wasm_free(pRow);
    if (pCol) ex.wasm_free(pCol);
    if (pDRow) ex.wasm_free(pDRow);
    if (pDCol) ex.wasm_free(pDCol);
    if (pTrim) ex.wasm_free(pTrim);
    throw new Error("WASM out of memory in boxProjectU8Wasm");
  }

  try {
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
  } finally {
    ex.wasm_free(pCm);
    if (pDm) ex.wasm_free(pDm);
    ex.wasm_free(pRow);
    ex.wasm_free(pCol);
    if (pDRow) ex.wasm_free(pDRow);
    if (pDCol) ex.wasm_free(pDCol);
    ex.wasm_free(pTrim);
  }
}

/**
 * C11-WASM block-OR downsampled 8-connected component bounding-box extractor.
 */
export function ccFindBboxesSubboxDsWasm(
  mask, imgW, imgH, x0, y0, x1, y1, step, minSideDs, minAreaDs, maxBoxes = 64
) {
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const ex = _wasmExports;
  const pMask = ex.wasm_alloc(mask.length);
  const pOut = ex.wasm_alloc(maxBoxes * 16);
  if (!pMask || !pOut) {
    if (pMask) ex.wasm_free(pMask);
    if (pOut) ex.wasm_free(pOut);
    throw new Error("WASM out of memory in ccFindBboxesSubboxDsWasm");
  }
  try {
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
  } finally {
    ex.wasm_free(pMask);
    ex.wasm_free(pOut);
  }
}

/**
 * Full-resolution C11-WASM 8-connected component labeling with per-component [x0, y0, x1, y1, area].
 */
export function ccLabelU8Wasm(mask, w, h, maxBboxes = 16384) {
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const ex = _wasmExports;
  const n = w * h;
  if (n <= 0 || maxBboxes < 0) {
    return { labels: new Int32Array(Math.max(0, n)), bboxes: new Int32Array(0), count: 0, total: 0 };
  }
  const pMask = ex.wasm_alloc(n);
  const pLabels = ex.wasm_alloc(n * 4);
  const pBboxes = maxBboxes > 0 ? ex.wasm_alloc(maxBboxes * 20) : 0;
  if (!pMask || !pLabels || (maxBboxes > 0 && !pBboxes)) {
    if (pMask) ex.wasm_free(pMask);
    if (pLabels) ex.wasm_free(pLabels);
    if (pBboxes) ex.wasm_free(pBboxes);
    throw new Error("WASM out of memory in ccLabelU8Wasm");
  }
  try {
    new Uint8Array(ex.memory.buffer, pMask, n).set(mask.subarray(0, n));
    const total = ex.cc_label_u8(pMask, w, h, pLabels, pBboxes, maxBboxes);
    if (total < 0) throw new Error(`cc_label_u8 failed (rc=${total})`);
    const count = Math.min(total, maxBboxes);
    const labels = new Int32Array(new Int32Array(ex.memory.buffer, pLabels, n));
    const bboxes = count > 0
      ? new Int32Array(new Int32Array(ex.memory.buffer, pBboxes, count * 5))
      : new Int32Array(0);
    return { labels, bboxes, count, total };
  } finally {
    ex.wasm_free(pMask);
    ex.wasm_free(pLabels);
    if (pBboxes) ex.wasm_free(pBboxes);
  }
}

/**
 * Exact C11-WASM 4-connected exterior flood-fill (discrete Jordan-curve interior/hole fill).
 * Pass `seeds = null` to seed all 4 outer image borders.
 */
export function floodFillExteriorU8Wasm(barrier, seeds, w, h) {
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const ex = _wasmExports;
  const n = w * h;
  if (n <= 0) return new Uint8Array(0);
  const pBar = ex.wasm_alloc(n);
  const pSeeds = seeds ? ex.wasm_alloc(n) : 0;
  const pOut = ex.wasm_alloc(n);
  if (!pBar || !pOut || (seeds && !pSeeds)) {
    if (pBar) ex.wasm_free(pBar);
    if (pSeeds) ex.wasm_free(pSeeds);
    if (pOut) ex.wasm_free(pOut);
    throw new Error("WASM out of memory in floodFillExteriorU8Wasm");
  }
  try {
    new Uint8Array(ex.memory.buffer, pBar, n).set(barrier.subarray(0, n));
    if (seeds) new Uint8Array(ex.memory.buffer, pSeeds, n).set(seeds.subarray(0, n));
    const rc = ex.flood_fill_exterior_u8(pBar, pSeeds, pOut, w, h);
    if (rc !== 0) throw new Error(`flood_fill_exterior_u8 failed (rc=${rc})`);
    return new Uint8Array(new Uint8Array(ex.memory.buffer, pOut, n));
  } finally {
    ex.wasm_free(pBar);
    if (pSeeds) ex.wasm_free(pSeeds);
    ex.wasm_free(pOut);
  }
}

/**
 * Freestanding C11-WASM separable Lanczos-3 (isLanczos=true) / Keys-Bicubic (isLanczos=false) u8 resizer.
 * Eliminates browser OffscreenCanvas RGBA expansion & GPU readback stalls while matching Python quality 1:1.
 */
export function resizeU8Wasm(src, sw, sh, dw, dh, isLanczos = true) {
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const ex = _wasmExports;
  const srcLen = sw * sh;
  const dstLen = dw * dh;
  if (srcLen <= 0 || dstLen <= 0) return new Uint8Array(0);
  const pSrc = ex.wasm_alloc(srcLen);
  const pDst = ex.wasm_alloc(dstLen);
  if (!pSrc || !pDst) {
    if (pSrc) ex.wasm_free(pSrc);
    if (pDst) ex.wasm_free(pDst);
    throw new Error("WASM out of memory in resizeU8Wasm");
  }
  try {
    new Uint8Array(ex.memory.buffer, pSrc, srcLen).set(src.subarray(0, srcLen));
    const rc = ex.resize_u8_separable(pSrc, sw, sw, sh, pDst, dw, dw, dh, isLanczos ? 1 : 0);
    if (rc !== 0) throw new Error(`resize_u8_separable failed (rc=${rc})`);
    return new Uint8Array(new Uint8Array(ex.memory.buffer, pDst, dstLen));
  } finally {
    ex.wasm_free(pSrc);
    ex.wasm_free(pDst);
  }
}

/**
 * Exact O(N log N) sweep-line union-find folio clustering in C11-WASM.
 * `bboxes5` is an Int32Array of length `5 * n` sorted by `x0`. Returns Int32Array root indices.
 */
export function folioClusterBboxesWasm(bboxes5, maxFh) {
  if (!_wasmExports) throw new Error("WASM module not initialized");
  const ex = _wasmExports;
  const n = Math.floor(bboxes5.length / 5);
  if (n <= 0) return new Int32Array(0);
  const pBoxes = ex.wasm_alloc(n * 20);
  const pOut = ex.wasm_alloc(n * 4);
  if (!pBoxes || !pOut) {
    if (pBoxes) ex.wasm_free(pBoxes);
    if (pOut) ex.wasm_free(pOut);
    throw new Error("WASM out of memory in folioClusterBboxesWasm");
  }
  try {
    new Int32Array(ex.memory.buffer, pBoxes, n * 5).set(bboxes5.subarray(0, n * 5));
    const rc = ex.folio_cluster_bboxes(pBoxes, n, maxFh | 0, pOut);
    if (rc !== 0) throw new Error(`folio_cluster_bboxes failed (rc=${rc})`);
    return new Int32Array(new Int32Array(ex.memory.buffer, pOut, n));
  } finally {
    ex.wasm_free(pBoxes);
    ex.wasm_free(pOut);
  }
}
