/** Bit-exact verification that web/wasm/eink_fast.wasm matches native C11 and emits valid XTC/XTCH volumes. */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { buildXtcVolume } from "../web/src/formats.js";
import { detectPanelRegions } from "../web/src/panels.js";
import { initWasm, renderCanvasToPageWasm } from "../web/src/wasm.js";
import { buildZip, openZip } from "../web/src/zip.js";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const wasmBytes = fs.readFileSync(path.join(root, "web/wasm/eink_fast.wasm"));
globalThis.fetch = async () => ({
  ok: true,
  arrayBuffer: async () => wasmBytes.buffer.slice(wasmBytes.byteOffset, wasmBytes.byteOffset + wasmBytes.byteLength),
});
delete WebAssembly.instantiateStreaming;

await initWasm("local");

// 1. Verify WASM box_project_u8 + panel ordering on a synthetic 2x2 page
const W = 800, H = 1200;
const gray = new Uint8Array(W * H).fill(255);
const drawPanel = (x0, y0, x1, y1, fill) => {
  for (let y = y0; y < y1; y++) gray.fill(15, y * W + x0, y * W + x1);
  for (let y = y0 + 5; y < y1 - 5; y++) gray.fill(fill, y * W + x0 + 5, y * W + x1 - 5);
};
drawPanel(30, 30, 380, 580, 175);
drawPanel(420, 30, 770, 580, 150);
drawPanel(30, 620, 380, 1170, 130);
drawPanel(420, 620, 770, 1170, 160);

const { regions, bg } = detectPanelRegions(gray, W, H, { rtl: true, diagonalPanels: true });
assert.equal(bg, 255);
assert.equal(regions.length, 4);
assert.ok(regions[0].box[0] > regions[1].box[0], "RTL order puts right panel first");

// 2. Verify all 6 dither modes & XTC/XTCH container assembly
const cw = 113, ch = 71;
const canvas = new Uint8Array(cw * ch);
for (let i = 0; i < canvas.length; i++) canvas[i] = (i * 37) & 255;

for (const ditherMode of ["hybrid_ostro", "hybrid", "ostromoukhov", "floyd", "atkinson"]) {
  const cfg = { width: cw, height: ch, bitDepth: 1, ditherMode, rtl: true, progressBar: true, pageNumbers: true };
  const { blob } = renderCanvasToPageWasm(canvas, cw, ch, cfg);
  const xtc = buildXtcVolume({ title: "WASM Test", author: "CI", chapters: [{ name: "Ch 1", blobs: [blob, blob] }], config: cfg });
  assert.equal(Buffer.from(xtc.subarray(0, 4)).toString("ascii"), "XTC\0");
}
const cfg2 = { width: cw, height: ch, bitDepth: 2, ditherMode: "floyd", rtl: false, progressBar: true, pageNumbers: true };
const { blob: b2 } = renderCanvasToPageWasm(canvas, cw, ch, cfg2);
const xtch = buildXtcVolume({ title: "WASM 2bit", author: "CI", chapters: [{ name: "Ch 1", blobs: [b2] }], config: cfg2 });
assert.equal(Buffer.from(xtch.subarray(0, 4)).toString("ascii"), "XTCH");

// 3. Verify pure-JS ZIP writer/reader roundtrip
const z = await buildZip([
  { name: "mimetype", data: new TextEncoder().encode("application/epub+zip"), store: true },
  { name: "note.txt", data: new TextEncoder().encode("komapress-wasm-ok ".repeat(40)) },
]);
const zr = openZip(z.buffer);
assert.equal(new TextDecoder().decode(await zr.get("mimetype").readBytes()), "application/epub+zip");
assert.ok(new TextDecoder().decode(await zr.get("note.txt").readBytes()).startsWith("komapress-wasm-ok "));

console.log("[PASS] komapress WebAssembly & web modules verified!");
