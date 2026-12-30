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
export const ML_CACHE_NAME = "komapress-ml-v4-f120";
export const ORT_CACHE_NAME = "komapress-ort-v1-21-0";
const ORT_VERSION = "1.21.0";
export const ORT_CDN_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
export const ORT_ASSETS = Object.freeze({
  all: Object.freeze({
    module: Object.freeze({
      file: "ort.all.min.mjs",
      mime: "text/javascript",
      sha256: "a690327d00ea77c7b4292c7f2bf453e4f8c1779363013bdddd827d1d27c26d18",
    }),
    glue: Object.freeze({
      file: "ort-wasm-simd-threaded.jsep.mjs",
      mime: "text/javascript",
      sha256: "b69c8812bf2d8356dd248fef0abb35e22d1f05f9c593ca34d4b942f35ea93592",
    }),
    wasm: Object.freeze({
      file: "ort-wasm-simd-threaded.jsep.wasm",
      mime: "application/wasm",
      sha256: "0663b902fb3937883a34375926bdfe3e1c86cd4c99cbc04c06a7cdf46c78bdde",
    }),
  }),
  wasm: Object.freeze({
    module: Object.freeze({
      file: "ort.wasm.min.mjs",
      mime: "text/javascript",
      sha256: "5118f6b62b123b74a7af80dccd6dc96d3651a39d02b37edfc0d9831982f1f898",
    }),
    glue: Object.freeze({
      file: "ort-wasm-simd-threaded.mjs",
      mime: "text/javascript",
      sha256: "e9ba2350c370278fc90108f1514fb9ce6a4051341ab977b5b0dca7eca9e78dfa",
    }),
    wasm: Object.freeze({
      file: "ort-wasm-simd-threaded.wasm",
      mime: "application/wasm",
      sha256: "06b3f98e5aa2fffec1e3ac57a48bf1073828c6624e14d210750bc596c2e35d65",
    }),
  }),
});

const INPUT_SIZE = 960;
const RTM_MEAN = [103.53, 116.28, 123.675];
const RTM_INV_STD = [1.0 / 57.375, 1.0 / 57.12, 1.0 / 58.395];

let _ortModule = null;
let _ortVariant = null;
let _ortBlobUrls = [];
let _sessionState = null; // { session, providerLabel, inputName, outputNames }
let _sessionPromise = null;
let _mobileHint = false;
const _blockedProviders = new Set();

/** Allow main thread to forward touch-based iPadOS/iOS detection into Web Workers. */
export function setMobileHint(isMobile) {
  _mobileHint = Boolean(isMobile);
}

/** Detect iOS / iPadOS WebKit (all browsers on iOS use WebKit with strict memory/WebGPU limits). */
export function isMobileWebKit() {
  if (_mobileHint) return true;
  if (typeof navigator === "undefined") return false;
  const ua = navigator.userAgent || "";
  if (/iPhone|iPad|iPod/i.test(ua)) return true;
  if (/Macintosh/i.test(ua) && typeof navigator.maxTouchPoints === "number" && navigator.maxTouchPoints > 1) {
    return true;
  }
  return false;
}

/** Detect mobile browsers (iOS WebKit or Android mobile) for memory-conscious inference defaults. */
export function isMobileBrowser() {
  if (isMobileWebKit()) return true;
  if (typeof navigator === "undefined") return false;
  return /Android|Mobile|iPhone|iPad|iPod/i.test(navigator.userAgent || "");
}

/** Probe available browser hardware ML accelerators without downloading anything. */
export function probeBrowserAccelerators() {
  const hasNav = typeof navigator !== "undefined";
  const mobileWk = isMobileWebKit();
  // On iOS/iPadOS WebKit, onnxruntime-web's WebGPU/JSEP backend triggers WebContent process crashes;
  // route mobile WebKit cleanly to the lean pure-WASM SIMD runtime instead.
  const webnn = !mobileWk && hasNav && "ml" in navigator && typeof navigator.ml?.createContext === "function";
  const webgpu = !mobileWk && hasNav && "gpu" in navigator && typeof navigator.gpu?.requestAdapter === "function";
  return { webnn, webgpu, wasmSimd: true, mobileSafe: mobileWk };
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

/** Reset cached ORT session cleanly (optionally blocklisting a runtime-failing accelerator EP). */
export function resetMlSession(opts = {}) {
  const prev = _sessionState;
  if (opts?.blockCurrentProvider && prev?.providerLabel && prev.providerLabel !== "ORT WASM") {
    _blockedProviders.add(prev.providerLabel);
  }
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

const _pbTd = new TextDecoder();
const _pbTe = new TextEncoder();

function _pbReadVarint(buf, pos) {
  let val = 0;
  let shift = 0;
  while (pos < buf.byteLength) {
    const b = buf[pos++];
    val += (b & 0x7f) * (2 ** shift);
    if ((b & 0x80) === 0) return [val, pos];
    shift += 7;
    if (shift > 56) throw new Error("ONNX varint overflow");
  }
  throw new Error("Truncated ONNX varint");
}

function _pbWriteVarint(val) {
  const out = [];
  let v = val;
  while (v >= 0x80) {
    out.push((v & 0x7f) | 0x80);
    v = Math.floor(v / 128);
  }
  out.push(v & 0x7f);
  return new Uint8Array(out);
}

function _pbConcat(parts) {
  let total = 0;
  for (const p of parts) total += p.byteLength;
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.byteLength;
  }
  return out;
}

function _pbWrap(fieldNum, body) {
  return _pbConcat([_pbWriteVarint(fieldNum * 8 + 2), _pbWriteVarint(body.byteLength), body]);
}

function _pbParseFields(buf, start = 0, end = buf.byteLength) {
  const fields = [];
  let pos = start;
  while (pos < end) {
    const fstart = pos;
    const [tag, p1] = _pbReadVarint(buf, pos);
    pos = p1;
    const fn = Math.floor(tag / 8);
    const wt = tag & 7;
    if (wt === 0) {
      const [v, p2] = _pbReadVarint(buf, pos);
      pos = p2;
      fields.push({ fn, wt, val: v, fstart, fend: pos });
    } else if (wt === 1) {
      if (pos + 8 > end) throw new Error("Truncated ONNX fixed64");
      fields.push({ fn, wt, val: [pos, pos + 8], fstart, fend: pos + 8 });
      pos += 8;
    } else if (wt === 2) {
      const [ln, p2] = _pbReadVarint(buf, pos);
      pos = p2;
      if (pos + ln > end) throw new Error("Truncated ONNX length-delimited field");
      fields.push({ fn, wt, val: [pos, pos + ln], fstart, fend: pos + ln });
      pos += ln;
    } else if (wt === 5) {
      if (pos + 4 > end) throw new Error("Truncated ONNX fixed32");
      fields.push({ fn, wt, val: [pos, pos + 4], fstart, fend: pos + 4 });
      pos += 4;
    } else {
      throw new Error(`Unsupported ONNX protobuf wire type ${wt}`);
    }
  }
  return fields;
}

/**
 * Fast-120 ONNX graph trimmer: rewires RTMDet-Ins's `masks` output directly from
 * `/Reshape_33` (120x120 raw logits) and drops the full-resolution 960x960 `/Resize` + `/Sigmoid`
 * tail. Shrinks per-pass mask output memory by 64x (e.g. 368 MB -> 5.7 MB), matching native
 * `kp_ov_backend.cpp` and preventing iOS Safari / mobile WebKit OOM crashes.
 * Returns the original buffer untouched if the graph does not match the expected tail.
 */
export function rewriteRtmdetFast120Onnx(bytes) {
  try {
    const topFields = _pbParseFields(bytes);
    const graphField = topFields.find((f) => f.fn === 7 && f.wt === 2);
    if (!graphField) return bytes;

    const [gs, ge] = graphField.val;
    const gFields = _pbParseFields(bytes, gs, ge);

    const nodeMeta = gFields.map((gf, idx) => {
      if (gf.fn !== 1 || gf.wt !== 2) return null;
      const nf = _pbParseFields(bytes, gf.val[0], gf.val[1]);
      const ins = [];
      const outs = [];
      let op = "";
      for (const f of nf) {
        if (f.wt !== 2) continue;
        const s = _pbTd.decode(bytes.subarray(f.val[0], f.val[1]));
        if (f.fn === 1) ins.push(s);
        else if (f.fn === 2) outs.push(s);
        else if (f.fn === 4) op = s;
      }
      return { idx, op, ins, outs, nf };
    });

    let sigIdx = -1;
    let resIdx = -1;
    let reshapeIdx = -1;
    let constIdx = -1;
    let resOut = null;
    let reshapeOut = null;
    let resConstOut = null;

    for (const m of nodeMeta) {
      if (m && m.op === "Sigmoid" && m.outs.includes("masks")) {
        sigIdx = m.idx;
        resOut = m.ins[0] || null;
      }
    }
    if (sigIdx < 0 || !resOut) return bytes;

    for (const m of nodeMeta) {
      if (m && m.op === "Resize" && m.outs.includes(resOut)) {
        resIdx = m.idx;
        reshapeOut = m.ins[0] || null;
        resConstOut = m.ins.find((s) => s && s !== reshapeOut) || null;
      }
    }
    if (resIdx < 0 || !reshapeOut) return bytes;

    for (const m of nodeMeta) {
      if (m && m.op === "Reshape" && m.outs.includes(reshapeOut)) reshapeIdx = m.idx;
      if (m && resConstOut && m.op === "Constant" && m.outs.includes(resConstOut)) constIdx = m.idx;
    }
    if (reshapeIdx < 0) return bytes;

    // Ensure `reshapeOut` and `resConstOut` have no other consumers before removing tail nodes
    for (const m of nodeMeta) {
      if (!m || m.idx === resIdx || m.idx === sigIdx) continue;
      if (m.ins.includes(reshapeOut)) return bytes;
      if (resConstOut && m.ins.includes(resConstOut)) constIdx = -1;
    }

    const reshapeMeta = nodeMeta[reshapeIdx];
    const newReshapeParts = [];
    for (const f of reshapeMeta.nf) {
      if (f.fn === 2 && f.wt === 2 && _pbTd.decode(bytes.subarray(f.val[0], f.val[1])) === reshapeOut) {
        newReshapeParts.push(_pbWrap(2, _pbTe.encode("masks")));
      } else {
        newReshapeParts.push(bytes.subarray(f.fstart, f.fend));
      }
    }
    const newReshapeField = _pbWrap(1, _pbConcat(newReshapeParts));

    const rewriteMasksOutput = (viBytes) => {
      const vf = _pbParseFields(viBytes);
      const nameF = vf.find((f) => f.fn === 1 && f.wt === 2);
      if (!nameF || _pbTd.decode(viBytes.subarray(nameF.val[0], nameF.val[1])) !== "masks") return null;
      const outParts = [];
      for (const f of vf) {
        if (f.fn === 2 && f.wt === 2) {
          const tp = _pbParseFields(viBytes, f.val[0], f.val[1]);
          const tpParts = [];
          for (const tf of tp) {
            if (tf.fn === 1 && tf.wt === 2) {
              const ttp = _pbParseFields(viBytes, tf.val[0], tf.val[1]);
              const ttpParts = [];
              for (const ttf of ttp) {
                if (ttf.fn === 2 && ttf.wt === 2) {
                  const shp = _pbParseFields(viBytes, ttf.val[0], ttf.val[1]);
                  const shpParts = [];
                  for (const df of shp) {
                    if (df.fn === 1 && df.wt === 2) {
                      const dimF = _pbParseFields(viBytes, df.val[0], df.val[1]);
                      const dv = dimF.find((x) => x.fn === 1 && x.wt === 0);
                      if (dv && dv.val === INPUT_SIZE) {
                        shpParts.push(_pbWrap(1, _pbConcat([new Uint8Array([0x08]), _pbWriteVarint(INPUT_SIZE / 8)])));
                        continue;
                      }
                    }
                    shpParts.push(viBytes.subarray(df.fstart, df.fend));
                  }
                  ttpParts.push(_pbWrap(2, _pbConcat(shpParts)));
                } else {
                  ttpParts.push(viBytes.subarray(ttf.fstart, ttf.fend));
                }
              }
              tpParts.push(_pbWrap(1, _pbConcat(ttpParts)));
            } else {
              tpParts.push(viBytes.subarray(tf.fstart, tf.fend));
            }
          }
          outParts.push(_pbWrap(2, _pbConcat(tpParts)));
        } else {
          outParts.push(viBytes.subarray(f.fstart, f.fend));
        }
      }
      return _pbWrap(12, _pbConcat(outParts));
    };

    const newGraphParts = [];
    for (let i = 0; i < gFields.length; i++) {
      if (i === sigIdx || i === resIdx || i === constIdx) continue;
      if (i === reshapeIdx) {
        newGraphParts.push(newReshapeField);
      } else if (gFields[i].fn === 12 && gFields[i].wt === 2) {
        const rw = rewriteMasksOutput(bytes.subarray(gFields[i].val[0], gFields[i].val[1]));
        newGraphParts.push(rw || bytes.subarray(gFields[i].fstart, gFields[i].fend));
      } else {
        newGraphParts.push(bytes.subarray(gFields[i].fstart, gFields[i].fend));
      }
    }
    const newGraphField = _pbWrap(7, _pbConcat(newGraphParts));

    const newTopParts = [];
    for (const tf of topFields) {
      newTopParts.push(tf === graphField ? newGraphField : bytes.subarray(tf.fstart, tf.fend));
    }
    return _pbConcat(newTopParts);
  } catch {
    return bytes;
  }
}

async function loadVerifiedModelBytes(onProgress, modelUrl = ML_MODEL_URL, expectedSha256 = ML_MODEL_SHA256) {
  const hasCaches = typeof caches !== "undefined";
  const cacheKey = expectedSha256 ? `${modelUrl}#f120-${expectedSha256.slice(0, 16)}` : `${modelUrl}#f120`;
  if (hasCaches) {
    try {
      const cache = await caches.open(ML_CACHE_NAME);
      const hit = await cache.match(cacheKey);
      if (hit && hit.ok) {
        onProgress?.("Loading cached RTMDet-Ins weights…", 25, 100);
        const buf = await hit.arrayBuffer();
        if (buf.byteLength > 1024 * 1024) {
          return { bytes: new Uint8Array(buf), fromCache: true };
        }
        await cache.delete(cacheKey);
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
  let rawBytes;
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
      const pct = Math.min(86, Math.max(8, Math.round((loaded / Math.max(1, contentLen)) * 84)));
      onProgress?.(`Downloading RTMDet-Ins (${mb} / ${totMb} MB)…`, pct, 100);
    }
    rawBytes = new Uint8Array(loaded);
    let off = 0;
    for (const ch of chunks) {
      rawBytes.set(ch, off);
      off += ch.byteLength;
    }
    chunks.length = 0;
  } else {
    rawBytes = new Uint8Array(await resp.arrayBuffer());
  }

  onProgress?.("Verifying SHA-256 checksum…", 88, 100);
  const hex = await sha256Hex(rawBytes);
  if (expectedSha256 && hex !== expectedSha256) {
    throw new Error(`RTMDet-Ins SHA-256 mismatch: got ${hex.slice(0, 12)}, expected ${expectedSha256.slice(0, 12)}`);
  }

  onProgress?.("Optimizing model graph (Fast-120)…", 90, 100);
  const bytes = rewriteRtmdetFast120Onnx(rawBytes);
  rawBytes = null;

  if (hasCaches) {
    try {
      const cache = await caches.open(ML_CACHE_NAME);
      await cache.put(
        cacheKey,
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

/**
 * Fetch an ONNX Runtime Web asset (preferring an explicit self-hosted base URL when configured,
 * otherwise pinned jsDelivr CDN), enforce exact SHA-256 integrity BEFORE execution, and persist
 * verified bytes in CacheStorage (`komapress-ort-v1-21-0`) for offline reuse.
 */
export async function loadVerifiedOrtAsset(asset, { baseUrl = null, fetchFn = null, cachesObj = null } = {}) {
  const resolvedBase = baseUrl || (typeof globalThis !== "undefined" && globalThis.__KOMAPRESS_ORT_BASE__) || ORT_CDN_BASE;
  const normalizedBase = resolvedBase.endsWith("/") ? resolvedBase : `${resolvedBase}/`;
  const url = `${normalizedBase}${asset.file}`;
  const cacheKey = `https://komapress.local/ort/${ORT_VERSION}/${asset.file}#sha256-${asset.sha256.slice(0, 16)}`;
  const activeCaches = cachesObj !== null ? cachesObj : (typeof caches !== "undefined" ? caches : null);
  const activeFetch = fetchFn || fetch;

  if (activeCaches) {
    try {
      const cache = await activeCaches.open(ORT_CACHE_NAME);
      const hit = await cache.match(cacheKey);
      if (hit && hit.ok) {
        const bytes = new Uint8Array(await hit.arrayBuffer());
        const hex = await sha256Hex(bytes);
        if (hex === asset.sha256) {
          return { bytes, fromCache: true, url };
        }
        await cache.delete(cacheKey);
      }
    } catch {
      // CacheStorage may be disabled in private browsing — fall through to verified fetch
    }
  }

  const resp = await activeFetch(url, { mode: "cors", credentials: "omit" });
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} loading ONNX Runtime asset ${asset.file}`);
  }
  const bytes = new Uint8Array(await resp.arrayBuffer());
  const hex = await sha256Hex(bytes);
  if (hex !== asset.sha256) {
    throw new Error(
      `ONNX Runtime SHA-256 mismatch for ${asset.file}: got ${hex.slice(0, 12)}, expected ${asset.sha256.slice(0, 12)}`
    );
  }

  if (activeCaches) {
    try {
      const cache = await activeCaches.open(ORT_CACHE_NAME);
      await cache.put(
        cacheKey,
        new Response(bytes, {
          headers: {
            "Content-Type": asset.mime,
            "Content-Length": String(bytes.byteLength),
          },
        })
      );
    } catch {
      // Ignore storage quota errors cleanly
    }
  }
  return { bytes, fromCache: false, url };
}

function revokeOrtBlobUrls() {
  for (const oldUrl of _ortBlobUrls) {
    try { URL.revokeObjectURL(oldUrl); } catch { /* ignore */ }
  }
  _ortBlobUrls = [];
}

async function loadOrtRuntime(preferLeanWasm = false, ortBaseUrl = null) {
  const variant = preferLeanWasm ? "wasm" : "all";
  if (_ortModule && _ortVariant === variant) return _ortModule;
  const spec = ORT_ASSETS[variant];
  let [modRes, glueRes, wasmRes] = await Promise.all([
    loadVerifiedOrtAsset(spec.module, { baseUrl: ortBaseUrl }),
    loadVerifiedOrtAsset(spec.glue, { baseUrl: ortBaseUrl }),
    loadVerifiedOrtAsset(spec.wasm, { baseUrl: ortBaseUrl }),
  ]);

  const modBlobUrl = URL.createObjectURL(new Blob([modRes.bytes], { type: spec.module.mime }));
  modRes = null;
  const glueBlobUrl = URL.createObjectURL(new Blob([glueRes.bytes], { type: spec.glue.mime }));
  glueRes = null;
  const wasmBlobUrl = URL.createObjectURL(new Blob([wasmRes.bytes], { type: spec.wasm.mime }));
  wasmRes = null;

  let mod;
  try {
    mod = await import(/* webpackIgnore: true */ modBlobUrl);
  } catch (err) {
    URL.revokeObjectURL(modBlobUrl);
    URL.revokeObjectURL(glueBlobUrl);
    URL.revokeObjectURL(wasmBlobUrl);
    throw err;
  }
  URL.revokeObjectURL(modBlobUrl);
  revokeOrtBlobUrls();
  _ortBlobUrls = [glueBlobUrl, wasmBlobUrl];

  const ort = mod.default || mod;
  if (ort?.env?.wasm) {
    // Pass verified Blob URLs via wasmPaths ONLY (never set wasmBinary alongside a blob: mjs URL:
    // ORT 1.21 skips locateFile when wasmBinary is set, causing Emscripten's glue to call
    // `new URL("*.wasm", import.meta.url)` on the blob: URL and deadlock initializeWebAssembly).
    ort.env.wasm.wasmPaths = { mjs: glueBlobUrl, wasm: wasmBlobUrl };
    ort.env.wasm.wasmBinary = undefined;
    ort.env.wasm.proxy = false;
    ort.env.wasm.numThreads = 1; // Single-thread safe without COOP/COEP SharedArrayBuffer requirement
    ort.env.wasm.simd = true;
    ort.env.wasm.initTimeout = 30000;
  }
  _ortModule = ort;
  _ortVariant = variant;
  return ort;
}

/**
 * Lazily download/verify RTMDet-Ins-960 (patched to Fast-120) and initialize the fastest safe
 * ORT session: WebNN (NPU) -> WebNN (GPU) -> WebGPU -> ORT WASM SIMD (pure lean WASM on iOS WebKit).
 */
export async function ensureMlSession({
  onProgress,
  modelUrl = ML_MODEL_URL,
  expectedSha256 = ML_MODEL_SHA256,
  ortBaseUrl = null,
} = {}) {
  if (_sessionState) return _sessionState;
  if (_sessionPromise) return _sessionPromise;

  _sessionPromise = (async () => {
    const mobileWk = isMobileWebKit();
    let { bytes, fromCache } = await loadVerifiedModelBytes(onProgress, modelUrl, expectedSha256);
    onProgress?.(mobileWk ? "Loading verified ONNX Runtime (WASM SIMD)…" : "Loading verified ONNX Runtime (WebNN / WebGPU)…", 92, 100);
    const ort = await loadOrtRuntime(mobileWk, ortBaseUrl);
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
      if (_blockedProviders.has(cand.label)) continue;
      try {
        onProgress?.(`Compiling RTMDet-Ins on ${cand.label}…`, 95, 100);
        const sessionOpts = mobileWk
          ? {
              executionProviders: [cand.ep],
              graphOptimizationLevel: "basic",
              enableCpuMemArena: false,
              enableMemPattern: false,
            }
          : {
              executionProviders: [cand.ep],
              graphOptimizationLevel: "all",
            };
        const session = await ort.InferenceSession.create(bytes, sessionOpts);
        bytes = null;
        revokeOrtBlobUrls();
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
    bytes = null;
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
  const d1Tta = opts.d1Tta !== undefined ? Boolean(opts.d1Tta) : !isMobileBrowser();
  const bg = inferCanvasBgU8Wasm(gray, w, h);

  if (w < 64 || h < 64) {
    return { regions: [{ box: [0, 0, w, h], polygon: null, mask: null }], bg };
  }

  const disposeOutputMap = (outMap) => {
    if (!outMap) return;
    for (const k of Object.keys(outMap)) outMap[k]?.dispose?.();
  };

  const state = await ensureMlSession({ onProgress: opts.onProgress });
  const { tensor, nw, nh, px, py } = letterboxRtmdetD1(gray, w, h);
  let inputTensor = new state.ort.Tensor("float32", tensor, [1, 3, INPUT_SIZE, INPUT_SIZE]);
  let mirInputTensor = null;
  let outputs1 = null;
  let outputs2 = null;

  try {
    outputs1 = await state.session.run({ [state.inputName]: inputTensor });
    inputTensor.dispose?.();
    inputTensor = null;
    const thrs = [balloonConf, panelConf, textConf, textConf];
    const cls1 = parseRawOutputs(outputs1, state.outputNames, nw, nh, px, py, thrs);
    disposeOutputMap(outputs1);
    outputs1 = null;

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
      mirInputTensor.dispose?.();
      mirInputTensor = null;
      const cls2 = parseRawOutputs(outputs2, state.outputNames, nw, nh, px, py, thrs);
      disposeOutputMap(outputs2);
      outputs2 = null;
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
      const valid = items.filter((it) => it && it.mask && it.mask.length >= nw * nh);
      if (!valid.length) return { masks: null, confs: new Float32Array(0) };
      const plane = nw * nh;
      const masks = new Uint8Array(valid.length * plane);
      const confs = new Float32Array(valid.length);
      for (let k = 0; k < valid.length; k++) {
        confs[k] = valid[k].score;
        const m = valid[k].mask;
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
    resetMlSession({ blockCurrentProvider: true });
    throw err;
  } finally {
    inputTensor?.dispose?.();
    mirInputTensor?.dispose?.();
    disposeOutputMap(outputs1);
    disposeOutputMap(outputs2);
  }
}
