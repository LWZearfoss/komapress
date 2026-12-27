/**
 * Browser Neuro-Symbolic Panel Detector: RTMDet-Ins-960 (Apache-2.0) + C11 WASM Variational TV-L1 Engine.
 *
 * Hardware acceleration priority (100% local in browser; zero server uploads):
 *   1. WebNN (NPU)  -> Intel AI Boost / Apple Neural Engine / Snapdragon Hexagon
 *   2. WebNN (GPU)  -> OS-native GPU ML graph backend
 *   3. WebGPU       -> Cross-platform hardware iGPU/dGPU compute shaders
 *   4. ORT WASM     -> Universal SIMD128 CPU backend
 *
 * Model weights (41.2 MB Apache-2.0) are SHA-256 verified on download and persisted
 * permanently in browser CacheStorage (`komapress-ml-v4`). Every inference output is
 * refined by komapress's freestanding C11 `kp_segment_ml_masks_u8` variational solver
 * and verified by the 10-axis C11 `kp_hybrid_arbitrate_u8` safety gate.
 */

import {
  hybridArbitrateWasm,
  inferCanvasBgU8Wasm,
  resizeU8Wasm,
  segmentMlMasksWasm,
} from "./wasm.js";

export const ML_MODEL_URL =
  "https://huggingface.co/fumetodev/rtmdet-manga-layout-onnx/resolve/main/rtmdet-manga-layout-960.onnx";
export const ML_MODEL_SHA256 =
  "5b3135c6b038926d7291629e4dca6fbeeec68e4710537f2a65b20d695942d60e";
export const ML_CACHE_NAME = "komapress-ml-v4";
const ORT_VERSION = "1.21.0";
const ORT_CDN_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
const ORT_MODULE_URL = `${ORT_CDN_BASE}ort.all.min.mjs`;

const INPUT_SIZE = 960;
const RTM_MEAN = [103.53, 116.28, 123.675];
const RTM_INV_STD = [1.0 / 57.375, 1.0 / 57.12, 1.0 / 58.395];

let _ortModule = null;
let _sessionState = null; // { session, providerLabel, inputName, outputNames }
let _sessionPromise = null;

/** Probe available browser hardware ML accelerators without downloading anything. */
export function probeBrowserAccelerators() {
  const hasNav = typeof navigator !== "undefined";
  const webnn = hasNav && "ml" in navigator && typeof navigator.ml?.createContext === "function";
  const webgpu = hasNav && "gpu" in navigator && typeof navigator.gpu?.requestAdapter === "function";
  return { webnn, webgpu, wasmSimd: true };
}

/** Return active ML accelerator label (or null if Neural Pro has not been initialized yet). */
export function getActiveMlProvider() {
  return _sessionState ? _sessionState.providerLabel : null;
}

function roundHalfEven(v) {
  const f = Math.floor(v);
  const diff = v - f;
  if (diff > 0.5) return f + 1;
  if (diff < 0.5) return f;
  return (f & 1) === 0 ? f : f + 1;
}

/** Reset cached ORT session cleanly (e.g. after WebGPU device loss or WebNN runtime error). */
export function resetMlSession() {
  const prev = _sessionState;
  _sessionState = null;
  _sessionPromise = null;
  if (prev?.session && typeof prev.session.release === "function") {
    try {
      prev.session.release();
    } catch {
      // Ignore already-disposed session errors
    }
  }
}

const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

/** Pure-JS FIPS-180-4 SHA-256 fallback for plain HTTP LAN origins without WebCrypto subtle. */
export function sha256PureJsHex(u8) {
  let h0 = 0x6a09e667, h1 = 0xbb67ae85, h2 = 0x3c6ef372, h3 = 0xa54ff53a;
  let h4 = 0x510e527f, h5 = 0x9b05688c, h6 = 0x1f83d9ab, h7 = 0x5be0cd19;
  const w = new Uint32Array(64);
  const len = u8.byteLength;
  const bitHi = Math.floor((len * 8) / 0x100000000) >>> 0;
  const bitLo = (len * 8) >>> 0;
  const compress = (blk, off) => {
    for (let i = 0; i < 16; i++) {
      const o = off + i * 4;
      w[i] = ((blk[o] << 24) | (blk[o + 1] << 16) | (blk[o + 2] << 8) | blk[o + 3]) >>> 0;
    }
    for (let i = 16; i < 64; i++) {
      const x = w[i - 15], y = w[i - 2];
      const s0 = ((x >>> 7) | (x << 25)) ^ ((x >>> 18) | (x << 14)) ^ (x >>> 3);
      const s1 = ((y >>> 17) | (y << 15)) ^ ((y >>> 19) | (y << 13)) ^ (y >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }
    let a = h0, b = h1, c = h2, d = h3, e = h4, f = h5, g = h6, h = h7;
    for (let i = 0; i < 64; i++) {
      const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
      const ch = (e & f) ^ ((~e) & g);
      const t1 = (h + S1 + ch + SHA256_K[i] + w[i]) >>> 0;
      const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const t2 = (S0 + maj) >>> 0;
      h = g; g = f; f = e; e = (d + t1) >>> 0;
      d = c; c = b; b = a; a = (t1 + t2) >>> 0;
    }
    h0 = (h0 + a) >>> 0; h1 = (h1 + b) >>> 0; h2 = (h2 + c) >>> 0; h3 = (h3 + d) >>> 0;
    h4 = (h4 + e) >>> 0; h5 = (h5 + f) >>> 0; h6 = (h6 + g) >>> 0; h7 = (h7 + h) >>> 0;
  };
  let pos = 0;
  for (; pos + 64 <= len; pos += 64) compress(u8, pos);
  const rem = len - pos;
  const tail = new Uint8Array(rem > 55 ? 128 : 64);
  tail.set(u8.subarray(pos), 0);
  tail[rem] = 0x80;
  const tdv = new DataView(tail.buffer);
  tdv.setUint32(tail.length - 8, bitHi, false);
  tdv.setUint32(tail.length - 4, bitLo, false);
  compress(tail, 0);
  if (tail.length === 128) compress(tail, 64);
  return [h0, h1, h2, h3, h4, h5, h6, h7].map((v) => v.toString(16).padStart(8, "0")).join("");
}

async function sha256Hex(buffer) {
  if (typeof crypto !== "undefined" && crypto.subtle) {
    const digest = await crypto.subtle.digest("SHA-256", buffer);
    const bytes = new Uint8Array(digest);
    let hex = "";
    for (let i = 0; i < bytes.length; i++) hex += bytes[i].toString(16).padStart(2, "0");
    return hex;
  }
  return sha256PureJsHex(buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer));
}

async function loadVerifiedModelBytes(onProgress, modelUrl = ML_MODEL_URL, expectedSha256 = ML_MODEL_SHA256) {
  const hasCaches = typeof caches !== "undefined";
  if (hasCaches) {
    try {
      const cache = await caches.open(ML_CACHE_NAME);
      const hit = await cache.match(modelUrl);
      if (hit && hit.ok) {
        onProgress?.("Loading cached RTMDet-Ins weights…", 25, 100);
        const buf = await hit.arrayBuffer();
        const hex = await sha256Hex(buf);
        if (!expectedSha256 || hex === expectedSha256) {
          return { bytes: new Uint8Array(buf), fromCache: true };
        }
        await cache.delete(modelUrl);
      }
    } catch {
      // CacheStorage may be disabled in private browsing — stream directly
    }
  }

  onProgress?.("Downloading RTMDet-Ins-960 (Apache-2.0, 41 MB once)…", 5, 100);
  const resp = await fetch(modelUrl, { mode: "cors", credentials: "omit" });
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} downloading RTMDet-Ins weights`);
  }
  const contentLen = Number(resp.headers.get("content-length")) || 43206748;
  let bytes;
  if (resp.body && typeof resp.body.getReader === "function") {
    const reader = resp.body.getReader();
    const chunks = [];
    let loaded = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.byteLength;
      const mb = (loaded / (1024 * 1024)).toFixed(1);
      const totMb = (contentLen / (1024 * 1024)).toFixed(1);
      const pct = Math.min(88, Math.max(8, Math.round((loaded / Math.max(1, contentLen)) * 85)));
      onProgress?.(`Downloading RTMDet-Ins (${mb} / ${totMb} MB)…`, pct, 100);
    }
    bytes = new Uint8Array(loaded);
    let off = 0;
    for (const ch of chunks) {
      bytes.set(ch, off);
      off += ch.byteLength;
    }
  } else {
    bytes = new Uint8Array(await resp.arrayBuffer());
  }

  onProgress?.("Verifying SHA-256 checksum…", 90, 100);
  const hex = await sha256Hex(bytes);
  if (expectedSha256 && hex !== expectedSha256) {
    throw new Error(`RTMDet-Ins SHA-256 mismatch: got ${hex.slice(0, 12)}, expected ${expectedSha256.slice(0, 12)}`);
  }

  if (hasCaches) {
    try {
      const cache = await caches.open(ML_CACHE_NAME);
      await cache.put(
        modelUrl,
        new Response(bytes, {
          headers: {
            "Content-Type": "application/octet-stream",
            "Content-Length": String(bytes.byteLength),
          },
        })
      );
    } catch {
      // Ignore storage quota errors cleanly
    }
  }
  return { bytes, fromCache: false };
}

async function loadOrtRuntime() {
  if (_ortModule) return _ortModule;
  const mod = await import(/* webpackIgnore: true */ ORT_MODULE_URL);
  const ort = mod.default || mod;
  if (ort?.env?.wasm) {
    ort.env.wasm.wasmPaths = ORT_CDN_BASE;
    ort.env.wasm.numThreads = 1; // Single-thread safe without COOP/COEP SharedArrayBuffer requirement
    ort.env.wasm.simd = true;
  }
  _ortModule = ort;
  return ort;
}

/**
 * Lazily download/verify RTMDet-Ins-960 and initialize the fastest hardware-accelerated ORT session:
 * WebNN (NPU) -> WebNN (GPU) -> WebGPU -> ORT WASM SIMD.
 */
export async function ensureMlSession({ onProgress, modelUrl = ML_MODEL_URL, expectedSha256 = ML_MODEL_SHA256 } = {}) {
  if (_sessionState) return _sessionState;
  if (_sessionPromise) return _sessionPromise;

  _sessionPromise = (async () => {
    const { bytes, fromCache } = await loadVerifiedModelBytes(onProgress, modelUrl, expectedSha256);
    onProgress?.("Loading ONNX Runtime (WebNN / WebGPU)…", 92, 100);
    const ort = await loadOrtRuntime();
    const caps = probeBrowserAccelerators();

    const candidates = [];
    if (caps.webnn) {
      candidates.push({
        label: "WebNN · NPU",
        ep: { name: "webnn", deviceType: "npu", powerPreference: "default" },
      });
      candidates.push({
        label: "WebNN · GPU",
        ep: { name: "webnn", deviceType: "gpu", powerPreference: "high-performance" },
      });
    }
    if (caps.webgpu) {
      candidates.push({ label: "WebGPU", ep: "webgpu" });
    }
    candidates.push({ label: "ORT WASM", ep: "wasm" });

    let lastErr = null;
    for (const cand of candidates) {
      try {
        onProgress?.(`Compiling RTMDet-Ins on ${cand.label}…`, 95, 100);
        const session = await ort.InferenceSession.create(bytes, {
          executionProviders: [cand.ep],
          graphOptimizationLevel: "all",
        });
        _sessionState = {
          ort,
          session,
          providerLabel: cand.label,
          fromCache,
          inputName: session.inputNames[0],
          outputNames: session.outputNames.slice(),
        };
        return _sessionState;
      } catch (err) {
        lastErr = err;
      }
    }
    throw lastErr || new Error("No compatible ONNX Runtime execution provider available");
  })().catch((err) => {
    _sessionPromise = null;
    throw err;
  });
  return _sessionPromise;
}

/**
 * Exact 16px-aligned centered D1 letterbox + BGR ImageNet normalization into Float32Array(3 * 960 * 960).
 * Matches native C11 `kp_rtmdet_letterbox_d1_f32` to exact pixel coordinates.
 */
export function letterboxRtmdetD1(gray, w, h) {
  const sz = INPUT_SIZE;
  const sc = Math.min(sz / Math.max(1, w), sz / Math.max(1, h));
  const align16 = (v) => {
    const rw = Math.max(16, roundHalfEven(v));
    const al = Math.floor(rw / 16) * 16;
    return Math.max(16, Math.min(sz, al));
  };
  const nw = align16(w * sc);
  const nh = align16(h * sc);
  const px = (sz - nw) >> 1;
  const py = (sz - nh) >> 1;

  const resized = (nw === w && nh === h) ? gray : resizeU8Wasm(gray, w, h, nw, nh, false);
  const plane = sz * sz;
  const tensor = new Float32Array(3 * plane);
  const f32 = Math.fround;
  const m0 = f32(RTM_MEAN[0]), s0 = f32(RTM_INV_STD[0]);
  const m1 = f32(RTM_MEAN[1]), s1 = f32(RTM_INV_STD[1]);
  const m2 = f32(RTM_MEAN[2]), s2 = f32(RTM_INV_STD[2]);
  const fill0 = f32(f32(114.0 - m0) * s0);
  const fill1 = f32(f32(114.0 - m1) * s1);
  const fill2 = f32(f32(114.0 - m2) * s2);
  tensor.fill(fill0, 0, plane);
  tensor.fill(fill1, plane, 2 * plane);
  tensor.fill(fill2, 2 * plane, 3 * plane);

  for (let y = 0; y < nh; y++) {
    const srcOff = y * nw;
    const dstOff = (py + y) * sz + px;
    for (let x = 0; x < nw; x++) {
      const v = f32(resized[srcOff + x]);
      tensor[dstOff + x] = f32(f32(v - m0) * s0);
      tensor[plane + dstOff + x] = f32(f32(v - m1) * s1);
      tensor[2 * plane + dstOff + x] = f32(f32(v - m2) * s2);
    }
  }
  return { tensor, nw, nh, px, py };
}

function upsampleLogitsSigmoid(logits, srcBase, maskDim, nw, nh, px, py, stride) {
  const f32 = Math.fround;
  const out = new Float32Array(nw * nh);
  const x0a = new Int32Array(nw);
  const x1a = new Int32Array(nw);
  const wxa = new Float32Array(nw);
  const tmpRow = new Float32Array(maskDim);
  const st = f32(stride);
  const maxC = f32(maskDim - 1);
  for (let x = 0; x < nw; x++) {
    let fx = f32(f32(f32(px + x + 0.5) / st) - 0.5);
    if (fx < 0) fx = 0;
    if (fx > maxC) fx = maxC;
    const ix0 = Math.floor(fx);
    x0a[x] = ix0;
    x1a[x] = ix0 + 1 < maskDim ? ix0 + 1 : maskDim - 1;
    wxa[x] = f32(fx - ix0);
  }
  for (let y = 0; y < nh; y++) {
    let fy = f32(f32(f32(py + y + 0.5) / st) - 0.5);
    if (fy < 0) fy = 0;
    if (fy > maxC) fy = maxC;
    const iy0 = Math.floor(fy);
    const iy1 = iy0 + 1 < maskDim ? iy0 + 1 : maskDim - 1;
    const wy = f32(fy - iy0);
    const iwy = f32(1.0 - wy);
    const r0 = srcBase + iy0 * maskDim;
    const r1 = srcBase + iy1 * maskDim;
    for (let sx = 0; sx < maskDim; sx++) {
      tmpRow[sx] = f32(f32(iwy * f32(logits[r0 + sx])) + f32(wy * f32(logits[r1 + sx])));
    }
    const dst = y * nw;
    for (let x = 0; x < nw; x++) {
      const wx = wxa[x];
      let u = f32(f32(f32(1.0 - wx) * tmpRow[x0a[x]]) + f32(wx * tmpRow[x1a[x]]));
      if (u < -30) u = -30;
      if (u > 30) u = 30;
      out[dst + x] = f32(1.0 / f32(1.0 + f32(Math.exp(f32(-u)))));
    }
  }
  return out;
}

function parseRawOutputs(outputs, outputNames, nw, nh, px, py, thrs) {
  const detsT = outputs[outputNames[0]];
  const labelsT = outputs[outputNames[1]];
  const masksT = outputs[outputNames[2]];
  const detsData = detsT.data;
  const labelsData = labelsT.data;
  const masksData = masksT.data;
  const nDet = labelsT.dims[1] ?? labelsData.length;
  const maskDim = masksT.dims[masksT.dims.length - 1] || INPUT_SIZE;
  const maskStride = Math.max(1, Math.round(INPUT_SIZE / maskDim));
  const mPlaneSrc = maskDim * maskDim;
  const byCls = [[], [], [], []];

  for (let i = 0; i < nDet; i++) {
    const c = Number(labelsData[i]);
    if (c < 0 || c > 3) continue;
    const sc = detsData[i * 5 + 4];
    if (!Number.isFinite(sc) || !(sc >= thrs[c])) continue;
    const rx0 = detsData[i * 5 + 0];
    const ry0 = detsData[i * 5 + 1];
    const rx1 = detsData[i * 5 + 2];
    const ry1 = detsData[i * 5 + 3];
    if (!Number.isFinite(rx0) || !Number.isFinite(ry0) || !Number.isFinite(rx1) || !Number.isFinite(ry1)) continue;
    const x0 = Math.max(0, Math.min(nw, rx0 - px));
    const y0 = Math.max(0, Math.min(nh, ry0 - py));
    const x1 = Math.max(0, Math.min(nw, rx1 - px));
    const y1 = Math.max(0, Math.min(nh, ry1 - py));
    if (!(x1 - x0 >= 1e-3) || !(y1 - y0 >= 1e-3)) continue;

    let mask = null;
    if (c === 0 || c === 1) {
      const srcBase = i * mPlaneSrc;
      if (maskStride <= 1) {
        if (px + nw > maskDim || py + nh > maskDim) continue;
        mask = new Float32Array(nw * nh);
        for (let y = 0; y < nh; y++) {
          const sr = srcBase + (py + y) * maskDim + px;
          mask.set(masksData.subarray(sr, sr + nw), y * nw);
        }
      } else {
        mask = upsampleLogitsSigmoid(masksData, srcBase, maskDim, nw, nh, px, py, maskStride);
      }
    }
    byCls[c].push({ x0, y0, x1, y1, score: sc, mask });
  }
  return byCls;
}

function boxIou(a, b) {
  const ix0 = Math.max(a.x0, b.x0);
  const iy0 = Math.max(a.y0, b.y0);
  const ix1 = Math.min(a.x1, b.x1);
  const iy1 = Math.min(a.y1, b.y1);
  if (ix1 <= ix0 || iy1 <= iy0) return 0;
  const inter = (ix1 - ix0) * (iy1 - iy0);
  const aa = Math.max(1, (a.x1 - a.x0) * (a.y1 - a.y0));
  const ab = Math.max(1, (b.x1 - b.x0) * (b.y1 - b.y0));
  return inter / (aa + ab - inter);
}

function fuseD1Instances(orig, mir, nw, nh, rtl, minUnmatched) {
  const unmir = mir.map((b) => {
    let um = null;
    if (b.mask) {
      um = new Float32Array(nw * nh);
      for (let y = 0; y < nh; y++) {
        const ro = y * nw;
        for (let x = 0; x < nw; x++) um[ro + (nw - 1 - x)] = b.mask[ro + x];
      }
    }
    return { x0: nw - b.x1, y0: b.y0, x1: nw - b.x0, y1: b.y1, score: b.score, mask: um };
  });

  const pairs = [];
  for (let i = 0; i < orig.length; i++) {
    for (let j = 0; j < unmir.length; j++) {
      const u = boxIou(orig[i], unmir[j]);
      if (u >= 0.45) {
        const a = orig[i], b = unmir[j];
        const mx = Math.min(0.5 * (a.x0 + b.x0), nw - 0.5 * (a.x1 + b.x1));
        const mw = 0.5 * ((a.x1 - a.x0) + (b.x1 - b.x0));
        pairs.push({
          iouQ: Math.round(u * 1e6),
          scQ: Math.round((a.score + b.score) * 1e6),
          my0Q: Math.round(0.5 * (a.y0 + b.y0) * 1e4),
          my1Q: Math.round(0.5 * (a.y1 + b.y1) * 1e4),
          mxQ: Math.round(mx * 1e4),
          mwQ: Math.round(mw * 1e4),
          i,
          j,
        });
      }
    }
  }
  pairs.sort((a, b) =>
    (b.iouQ - a.iouQ) || (b.scQ - a.scQ) || (a.my0Q - b.my0Q) || (a.my1Q - b.my1Q) || (a.mxQ - b.mxQ) || (a.mwQ - b.mwQ) || (a.i - b.i) || (a.j - b.j)
  );

  const usedO = new Uint8Array(orig.length);
  const usedM = new Uint8Array(unmir.length);
  const out = [];
  for (const p of pairs) {
    if (usedO[p.i] || usedM[p.j]) continue;
    usedO[p.i] = 1;
    usedM[p.j] = 1;
    const a = orig[p.i], b = unmir[p.j];
    let fm = null;
    if (a.mask && b.mask) {
      fm = new Float32Array(nw * nh);
      for (let k = 0; k < fm.length; k++) fm[k] = 0.5 * (a.mask[k] + b.mask[k]);
    }
    out.push({
      x0: 0.5 * (a.x0 + b.x0), y0: 0.5 * (a.y0 + b.y0),
      x1: 0.5 * (a.x1 + b.x1), y1: 0.5 * (a.y1 + b.y1),
      score: 0.5 * (a.score + b.score), mask: fm,
    });
  }
  for (let pass = 0; pass < 2; pass++) {
    const src = pass === 0 ? orig : unmir;
    const used = pass === 0 ? usedO : usedM;
    for (let i = 0; i < src.length; i++) {
      if (used[i] || !(src[i].score >= minUnmatched)) continue;
      out.push(src[i]);
    }
  }
  out.sort((a, b) => {
    const ds = Math.round(b.score * 1e6) - Math.round(a.score * 1e6);
    if (ds) return ds;
    const dy0 = Math.round(a.y0 * 1e4) - Math.round(b.y0 * 1e4);
    if (dy0) return dy0;
    const dy1 = Math.round(a.y1 * 1e4) - Math.round(b.y1 * 1e4);
    if (dy1) return dy1;
    const am = Math.round(Math.min(a.x0, nw - a.x1) * 1e4);
    const bm = Math.round(Math.min(b.x0, nw - b.x1) * 1e4);
    if (am !== bm) return am - bm;
    const acx = Math.round((a.x0 + a.x1) * 1e4);
    const bcx = Math.round((b.x0 + b.x1) * 1e4);
    return rtl ? (bcx - acx) : (acx - bcx);
  });
  return out;
}

/**
 * Run RTMDet-Ins-960 (WebNN NPU / WebGPU / ORT WASM) with exact 2-pass D1 horizontal-flip TTA +
 * C11 WASM Variational Quotient-Graph TV-L1 + 10-axis `kp_hybrid_arbitrate_u8` safety gate.
 */
export async function detectPanelRegionsHybrid(gray, w, h, opts = {}) {
  const rtl = opts.rtl !== undefined ? Boolean(opts.rtl) : true;
  const panelConf = opts.panelConf ?? 0.38;
  const balloonConf = opts.balloonConf ?? 0.35;
  const textConf = opts.textConf ?? 0.32;
  const d1Tta = opts.d1Tta !== false;
  const bg = inferCanvasBgU8Wasm(gray, w, h);

  if (w < 64 || h < 64) {
    return { regions: [{ box: [0, 0, w, h], polygon: null, mask: null }], bg };
  }

  const state = await ensureMlSession({ onProgress: opts.onProgress });
  const { tensor, nw, nh, px, py } = letterboxRtmdetD1(gray, w, h);
  const inputTensor = new state.ort.Tensor("float32", tensor, [1, 3, INPUT_SIZE, INPUT_SIZE]);
  let mirInputTensor = null;
  let outputs1 = null;
  let outputs2 = null;

  try {
    outputs1 = await state.session.run({ [state.inputName]: inputTensor });
    const thrs = [balloonConf, panelConf, textConf, textConf];
    const cls1 = parseRawOutputs(outputs1, state.outputNames, nw, nh, px, py, thrs);

    let pFinal, bFinal, tFinal;
    if (d1Tta) {
      const mirGray = new Uint8Array(w * h);
      for (let y = 0; y < h; y++) {
        const ro = y * w;
        for (let x = 0; x < w; x++) mirGray[ro + (w - 1 - x)] = gray[ro + x];
      }
      const mirLb = letterboxRtmdetD1(mirGray, w, h);
      mirInputTensor = new state.ort.Tensor("float32", mirLb.tensor, [1, 3, INPUT_SIZE, INPUT_SIZE]);
      outputs2 = await state.session.run({ [state.inputName]: mirInputTensor });
      const cls2 = parseRawOutputs(outputs2, state.outputNames, nw, nh, px, py, thrs);
      pFinal = fuseD1Instances(cls1[1], cls2[1], nw, nh, rtl, 0.55);
      bFinal = fuseD1Instances(cls1[0], cls2[0], nw, nh, rtl, 0.48);
      tFinal = [
        ...fuseD1Instances(cls1[2], cls2[2], nw, nh, rtl, 0.45),
        ...fuseD1Instances(cls1[3], cls2[3], nw, nh, rtl, 0.45),
      ];
    } else {
      pFinal = cls1[1];
      bFinal = cls1[0];
      tFinal = [...cls1[2], ...cls1[3]];
    }

    const quantize = (items) => {
      if (!items.length) return { masks: null, confs: new Float32Array(0) };
      const plane = nw * nh;
      const masks = new Uint8Array(items.length * plane);
      const confs = new Float32Array(items.length);
      for (let k = 0; k < items.length; k++) {
        confs[k] = items[k].score;
        const m = items[k].mask;
        const dstBase = k * plane;
        for (let i = 0; i < plane; i++) {
          const p = m[i];
          masks[dstBase + i] = p <= 0 ? 0 : (p >= 1 ? 255 : roundHalfEven(Math.fround(p * 255.0)));
        }
      }
      return { masks, confs };
    };

    const pQ = quantize(pFinal);
    const bQ = quantize(bFinal);
    const sx = w / nw;
    const sy = h / nh;
    const tBoxes = new Int32Array(tFinal.length * 4);
    for (let i = 0; i < tFinal.length; i++) {
      const it = tFinal[i];
      let tx0 = Math.max(0, Math.min(w - 1, roundHalfEven(it.x0 * sx)));
      let tx1 = Math.max(1, Math.min(w, w - roundHalfEven(w - it.x1 * sx)));
      if (tx1 <= tx0) {
        if (tx0 + 1 <= w) tx1 = tx0 + 1;
        else { tx0 = w - 1; tx1 = w; }
      }
      let ty0 = Math.max(0, Math.min(h - 1, roundHalfEven(it.y0 * sy)));
      let ty1 = Math.max(1, Math.min(h, h - roundHalfEven(h - it.y1 * sy)));
      if (ty1 <= ty0) {
        if (ty0 + 1 <= h) ty1 = ty0 + 1;
        else { ty0 = h - 1; ty1 = h; }
      }
      tBoxes[i * 4 + 0] = tx0;
      tBoxes[i * 4 + 1] = ty0;
      tBoxes[i * 4 + 2] = tx1;
      tBoxes[i * 4 + 3] = ty1;
    }

    let mlRegions = [];
    if (pQ.confs.length >= 2) {
      mlRegions = segmentMlMasksWasm(gray, w, h, {
        panelMasks: pQ.masks,
        panelConfs: pQ.confs,
        balloonMasks: bQ.masks,
        balloonConfs: bQ.confs,
        textBoxes: tBoxes,
        maskW: nw,
        maskH: nh,
        bgVal: bg,
        rtl,
      });
    }

    return hybridArbitrateWasm(gray, w, h, mlRegions, bg, opts);
  } catch (err) {
    resetMlSession();
    throw err;
  } finally {
    inputTensor.dispose?.();
    mirInputTensor?.dispose?.();
    if (outputs1) for (const k of Object.keys(outputs1)) outputs1[k]?.dispose?.();
    if (outputs2) for (const k of Object.keys(outputs2)) outputs2[k]?.dispose?.();
  }
}
