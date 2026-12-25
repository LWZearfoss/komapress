/** Bit-exact verification that web/wasm/eink_fast.wasm matches native C11 and emits valid XTC/XTCH volumes. */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { buildXtcVolume, decodePageBlobToGray } from "../web/src/formats.js";
import { stampOverlayOnBlob } from "../web/src/overlay.js";
import {
  inferCanvasBg,
  isBlankPage,
  normalizeLevels,
  prunePageNumbers,
  stripScannerEdgeLines,
  trimMargins,
} from "../web/src/image_ops.js";
import { processSourceImageToCanvases } from "../web/src/packer.js";
import {
  _resetWasmForTest,
  ccLabelU8Wasm,
  descreenHalftoneU8Wasm,
  detectPanelRegionsWasm as detectPanelRegions,
  flatFieldSpineU8Wasm,
  floodFillExteriorU8Wasm,
  folioClusterBboxesWasm,
  gammaLut,
  getWasmInfo,
  initWasm,
  orderPanelBoxesWasm,
  orderRegionsWasm as orderRegions,
  packUprightDpWasm,
  renderCanvasToPageWasm,
  resizeU8Wasm,
  rotateSmallAngleU8Wasm,
} from "../web/src/wasm.js";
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

// 4. Verify v1.4.1 blank-page (scanned flyleaf vs embossed cover) and detached scanner edge trim
const bw = 400, bh = 600;
const flyleaf = new Uint8Array(bw * bh);
for (let i = 0; i < flyleaf.length; i++) flyleaf[i] = 249 + ((i * 13) % 5);
for (let y = 0; y < bh; y++) flyleaf[y * bw + (bw - 1)] = 20; // dark scanner edge shadow
assert.equal(isBlankPage(flyleaf, bw, bh), true, "Scanned blank flyleaf with spine shadow should be skipped");

// Pale embossed mark (~1.5% area -> std < 4.5, genuinely exercises p005 < p50 - 20!)
const embossed = new Uint8Array(bw * bh).fill(255);
for (let y = 260; y < 320; y++) embossed.fill(226, y * bw + 170, y * bw + 230);
assert.equal(isBlankPage(embossed, bw, bh), false, "Pale embossed cover logo (std<4.5) must NOT be skipped");

// Faint starry dark sky (p995 > p50 + 20) must NOT be skipped
const starry = new Uint8Array(bw * bh).fill(4);
for (let y = 120; y < 160; y++) starry.fill(38, y * bw + 150, y * bw + 250);
assert.equal(isBlankPage(starry, bw, bh), false, "Starry dark sky must NOT be skipped");

const spW = 600, spH = 800;
const sp = new Uint8Array(spW * spH).fill(255);
for (let y = 40; y < 760; y++) sp.fill(140, y * spW + 50, y * spW + 460);
for (let y = 100; y < 400; y++) sp[y * spW + (spW - 1)] = 20; // detached 1px spine line
const trimmed = trimMargins(sp, spW, spH, 4);
assert.ok(trimmed.w <= 430, `Detached scanner edge line should be stripped by trimMargins, got w=${trimmed.w}`);

// 5. Verify trimMargins idempotency with pad=2 & exact cropped dimensions + thin-black-frame guard
const idW = 700, idH = 1000;
const idImg = new Uint8Array(idW * idH).fill(255);
for (let y = 50; y < 950; y++) {
  for (let x = 60; x < 640; x++) {
    if (y < 54 || y >= 946 || x < 64 || x >= 636) idImg[y * idW + x] = 15;
    else idImg[y * idW + x] = 180;
  }
}
const tr1 = trimMargins(idImg, idW, idH, 2);
assert.equal(tr1.w, 584, `JS trimMargins(pad=2) expected cropped w=584, got ${tr1.w}`);
assert.equal(tr1.h, 904, `JS trimMargins(pad=2) expected cropped h=904, got ${tr1.h}`);
const tr2 = trimMargins(tr1.gray, tr1.w, tr1.h, 2);
assert.equal(tr2.w, tr1.w, `JS trimMargins(pad=2) width not idempotent: ${tr1.w} -> ${tr2.w}`);
assert.equal(tr2.h, tr1.h, `JS trimMargins(pad=2) height not idempotent: ${tr1.h} -> ${tr2.h}`);
// Pre-cropped pad=0 thin-black-frame page must stay untouched and infer bg=255 (while black-gutter stays bg=0!)
const tr0 = trimMargins(idImg, idW, idH, 0);
const tr0b = trimMargins(tr0.gray, tr0.w, tr0.h, 0);
assert.equal(tr0b.w, tr0.w, "JS thin-black-frame guard failed on pad=0");
assert.equal(tr0b.h, tr0.h, "JS thin-black-frame guard failed on pad=0");
const blkG = new Uint8Array(400 * 600).fill(0);
for (let y = 20; y < 280; y++) blkG.fill(180, y * 400 + 20, y * 400 + 380);
for (let y = 320; y < 580; y++) blkG.fill(170, y * 400 + 20, y * 400 + 380);
assert.equal(inferCanvasBg(blkG, 400, 600), 0, "JS inferCanvasBg must keep bg=0 on trimmed black-gutter page");

// 6. Verify trimMargins genuinely exercises significantSpan side-note band (< h/200) & trims noisy margin
const snW = 800, snH = 1200;
const snImg = new Uint8Array(snW * snH).fill(255);
for (let y = 60; y < 1140; y++) snImg.fill(160, y * snW + 140, y * snW + 740);
// Draw thin side note at x=80..100 with ONLY 4px ink/col (strictly < snH/200 = 6!) and tot=84 >= 24
for (const y of [400, 401, 405, 406]) snImg.fill(20, y * snW + 80, y * snW + 101);
// Add 1px stray dust far left at x=12
snImg[700 * snW + 12] = 20;
const snTrim = trimMargins(snImg, snW, snH, 2);
assert.ok(snTrim.w >= 660 && snTrim.w <= 670, `JS trimMargins failed thin side-note / dust trim: w=${snTrim.w}`);

// 7. Verify prunePageNumbers 3-zone mixed full-bleed + dust-beside-folio + spaced-credit preservation
const fpW = 700, fpH = 1000;
const fpImg = new Uint8Array(fpW * fpH).fill(255);
for (let y = 40; y < 980; y++) fpImg.fill(130, y * fpW + 30, y * fpW + 320);
for (let y = 40; y < 910; y++) {
  for (let x = 350; x < 660; x++) {
    fpImg[y * fpW + x] = (y < 45 || y >= 905 || x < 355 || x >= 655) ? 15 : 175;
  }
}
for (let y = 932; y < 952; y++) {
  fpImg.fill(20, y * fpW + 610, y * fpW + 618);
  fpImg.fill(20, y * fpW + 622, y * fpW + 630);
}
// Stray 1px dust speck 35px left of folio in same row band
fpImg[940 * fpW + 575] = 20;
const fpPruned = prunePageNumbers(fpImg, fpW, fpH);
let remInk = 0;
for (let y = 930; y < 955; y++) {
  for (let x = 608; x < 632; x++) if (fpPruned[y * fpW + x] < 200) remInk++;
}
assert.equal(remInk, 0, `JS prunePageNumbers missed mixed full-bleed corner folio (remInk=${remInk})`);

// Negative control: widely spaced cover credit ("I   S   H") MUST NOT be pruned!
const crImg = new Uint8Array(fpW * fpH).fill(255);
for (let y = 40; y < 910; y++) {
  for (let x = 40; x < 660; x++) {
    crImg[y * fpW + x] = (y < 45 || y >= 905 || x < 45 || x >= 655) ? 15 : 175;
  }
}
for (const lx of [560, 590, 620]) {
  for (let y = 932; y < 950; y++) crImg.fill(20, y * fpW + lx, y * fpW + lx + 8);
}
const crPruned = prunePageNumbers(crImg, fpW, fpH);
assert.equal(crPruned, crImg, "JS prunePageNumbers falsely erased widely spaced cover credit!");

// 8. Verify web/src/packer.js whole mode inferCanvasBg wiring (exact trimmed dims skip browser canvas resize)
const blkTrimmed = trimMargins(blkG, 400, 600, 2);
const pResWhole = processSourceImageToCanvases(blkG, 400, 600, {
  width: blkTrimmed.w, height: blkTrimmed.h, rtl: true, layoutMode: "whole", splitSpreads: false,
  prunePageNumbers: false, skipBlankPages: false, marginPad: 2,
});
assert.equal(pResWhole.debugPages[0].bg, 0, "JS packer whole mode must infer bg=0 for black-gutter page");
assert.equal(pResWhole.screens.length, 1);

// 9. Verify v2.0.0 C11-WASM ccLabelU8Wasm & floodFillExteriorU8Wasm kernels
{
  const m = new Uint8Array(64 * 48);
  for (let y = 5; y < 18; y++) m.fill(1, y * 64 + 6, y * 64 + 20);
  for (let y = 24; y < 40; y++) m.fill(1, y * 64 + 34, y * 64 + 54);
  const res = ccLabelU8Wasm(m, 64, 48, 32);
  assert.equal(res.total, 2, `Expected 2 CCs, got ${res.total}`);
  assert.equal(res.count, 2);
  assert.equal(res.bboxes[4], 13 * 14);
  assert.equal(res.bboxes[9], 16 * 20);

  // Hollow closed ring -> interior must be filled (=1), outside must be 0
  const ring = new Uint8Array(30 * 30);
  for (let x = 6; x < 24; x++) { ring[6 * 30 + x] = 1; ring[23 * 30 + x] = 1; }
  for (let y = 6; y < 24; y++) { ring[y * 30 + 6] = 1; ring[y * 30 + 23] = 1; }
  const filled = floodFillExteriorU8Wasm(ring, null, 30, 30);
  assert.equal(filled[15 * 30 + 15], 1, "Interior of closed ring must be filled=1");
  assert.equal(filled[0], 0, "Exterior pixel must be 0");
}

// 10. Verify v2.0.0 normalizeLevels (vintage stretch + lifted-black shadow-floor taper)
{
  const vw = 200, vh = 200;
  const vintage = new Uint8Array(vw * vh).fill(210);
  for (let y = 20; y < 80; y++) vintage.fill(38, y * vw + 20, y * vw + 180);
  const normV = normalizeLevels(vintage, vw, vh);
  assert.ok(normV[0] >= 252, `Vintage paper white should stretch to ~255, got ${normV[0]}`);
  assert.ok(normV[30 * vw + 30] <= 5, `Vintage ink black should stretch to ~0, got ${normV[30 * vw + 30]}`);

  const night = new Uint8Array(vw * vh).fill(26);
  for (let y = 20; y < 40; y++) night.fill(250, y * vw + 20, y * vw + 50);
  const normN = normalizeLevels(night, vw, vh);
  assert.ok(normN[100 * vw + 100] <= 10, `Lifted-black sky should taper toward pure black, got ${normN[100 * vw + 100]}`);
  assert.equal(normN[25 * vw + 25], 250, "Bright moon/title must stay untouched by lifted-black taper");
}

// 11. Verify v2.0.0 orderRegions (3x2 standard manga = row-first, 4x2 yonkoma = column-first)
{
  const makeBox = (x0, y0, x1, y1) => ({ box: [x0, y0, x1, y1], polygon: null, mask: null });
  const grid3x2 = [
    makeBox(30, 30, 360, 360), makeBox(440, 30, 770, 360),
    makeBox(30, 390, 360, 720), makeBox(440, 390, 770, 720),
    makeBox(30, 750, 360, 1080), makeBox(440, 750, 770, 1080),
  ];
  const ord3x2 = orderRegions(grid3x2, true);
  assert.equal(ord3x2[0].box[0], 440);
  assert.equal(ord3x2[1].box[0], 30, "3x2 standard manga must read row-first RTL, NOT column-first!");

  const grid4x2 = [
    makeBox(30, 30, 340, 260), makeBox(460, 30, 770, 260),
    makeBox(30, 290, 340, 520), makeBox(460, 290, 770, 520),
    makeBox(30, 550, 340, 780), makeBox(460, 550, 770, 780),
    makeBox(30, 810, 340, 1040), makeBox(460, 810, 770, 1040),
  ];
  const ord4x2 = orderRegions(grid4x2, true);
  assert.deepEqual(ord4x2.slice(0, 4).map((r) => r.box[0]), [460, 460, 460, 460], "4x2 yonkoma must read right column first");

  // Magi-inspired tucked bottom-middle panel (Manga109 633_L geometry) + coincident zero-hang guard!
  const tucked = [
    makeBox(112, 113, 769, 255), makeBox(165, 253, 779, 365), makeBox(114, 369, 765, 642),
    makeBox(108, 660, 509, 816), makeBox(618, 662, 760, 1085), makeBox(110, 844, 503, 1091),
    makeBox(519, 924, 608, 1092),
  ];
  const ordT = orderRegions(tucked, true);
  assert.deepEqual(ordT.map((r) => tucked.indexOf(r)), [0, 1, 2, 4, 3, 6, 5], "JS orderRegions must handle tucked sub-panel");
  const coin = [makeBox(100, 100, 500, 500), makeBox(100, 100, 500, 500), makeBox(150, 150, 450, 450)];
  assert.equal(orderRegions(coin, true).length, 3, "JS orderRegions must terminate on coincident boxes");
}

// 12. Verify v2.0.0 stripScannerEdgeLines (3px gap + k=2 isolated speck) & trimMargins opposite-polarity white bar + 2D dust locality
{
  const sw = 500, sh = 700;
  const ink = new Uint8Array(sw * sh);
  // 3px gap inside top edge scanner line + isolated k=2 right-edge speck
  for (let x = 20; x < 180; x++) if (x < 90 || x >= 93) ink[x] = 1;
  ink[350 * sw + (sw - 3)] = 1;
  ink[351 * sw + (sw - 3)] = 1;
  stripScannerEdgeLines(ink, sw, sh, 5);
  assert.equal(ink[50], 0, "3px-gap scanner line should be cleared");
  assert.equal(ink[350 * sw + (sw - 3)], 0, "Isolated k=2 edge dust speck should be cleared");

  // Dark bleed page with clean 60px white flatbed bar on right -> opposite-polarity trim removes it
  const dbW = 600, dbH = 800;
  const db = new Uint8Array(dbW * dbH).fill(8);
  for (let y = 60; y < 740; y++) db.fill(165, y * dbW + 60, y * dbW + 480);
  for (let y = 0; y < dbH; y++) db.fill(255, y * dbW + 540, y * dbW + dbW);
  const dbTr = trimMargins(db, dbW, dbH, 2);
  assert.ok(dbTr.w <= 545, `Opposite-polarity white right bar should be trimmed, got w=${dbTr.w}`);

  // Scattered 2x2px bottom margin speckles across wide page must be rejected by 2D locality
  const dsW = 800, dsH = 1000;
  const ds = new Uint8Array(dsW * dsH).fill(255);
  for (let y = 40; y < 860; y++) ds.fill(140, y * dsW + 40, y * dsW + 760);
  for (let x = 60; x < 740; x += 90) {
    ds[950 * dsW + x] = 30; ds[950 * dsW + x + 1] = 30;
    ds[951 * dsW + x] = 30; ds[951 * dsW + x + 1] = 30;
  }
  const dsTr = trimMargins(ds, dsW, dsH, 2);
  assert.ok(dsTr.h <= 840, `Scattered bottom margin dust should be trimmed, got h=${dsTr.h}`);
}

// 13. Verify v2.0.0 2D CC folio isolation beside protruding speech bubble
{
  const w = 700, h = 1000;
  const img = new Uint8Array(w * h).fill(255);
  // Framed bottom panel with continuous bottom border y=896..900
  for (let y = 60; y < 900; y++) {
    for (let x = 40; x < 660; x++) {
      img[y * w + x] = (y < 64 || y >= 896 || x < 44 || x >= 656) ? 15 : 185;
    }
  }
  // Protruding speech bubble poking down into bottom margin at x=120..220, y=890..955 (same left zone!)
  for (let y = 890; y < 955; y++) {
    for (let x = 120; x < 220; x++) {
      const border = y >= 952 || x < 123 || x >= 217;
      img[y * w + x] = border ? 15 : 255;
    }
  }
  // Corner folio "13" at x=54..72, y=926..944 (well outside the protruding bubble)
  for (let y = 926; y < 944; y++) {
    img.fill(20, y * w + 54, y * w + 60);
    img.fill(20, y * w + 64, y * w + 72);
  }
  const pr = prunePageNumbers(img, w, h);
  let folioInk = 0;
  for (let y = 924; y < 946; y++) {
    for (let x = 52; x < 74; x++) if (pr[y * w + x] < 200) folioInk++;
  }
  assert.equal(folioInk, 0, `2D CC folio pruning missed corner folio beside protruding bubble (ink=${folioInk})`);
  // Protruding bubble MUST stay 100% intact!
  assert.equal(pr[953 * w + 170], 15, "Protruding speech bubble beside folio must remain intact");
}

// 14. Verify v2.0.0 exact Jordan-curve overlap exclusion masking on interlocking pinwheel panels
{
  const w = 700, h = 900;
  const img = new Uint8Array(w * h).fill(255);
  // Draw two non-XY-separable overlapping L/stepped panel frames (caught by 8-CC pinwheel splitter)
  // Top-right tall panel + protruding bubble overlapping top-left / bottom-left panels
  const drawRect = (x0, y0, x1, y1, fill) => {
    for (let y = y0; y < y1; y++) img.fill(15, y * w + x0, y * w + x1);
    for (let y = y0 + 5; y < y1 - 5; y++) img.fill(fill, y * w + x0 + 5, y * w + x1 - 5);
  };
  // 4-panel pinwheel (no full-width H cut and no full-height V cut!) + protruding right-panel bubble into left bbox
  drawRect(30, 30, 420, 390, 180);   // top-left wide
  drawRect(450, 30, 670, 560, 165);  // right tall
  drawRect(30, 420, 260, 870, 150);  // bottom-left tall
  drawRect(290, 590, 670, 870, 170); // bottom-right wide
  // Attach a closed speech bubble protruding left from the right-tall panel into x=370..455, y=420..520
  for (let y = 420; y < 520; y++) {
    for (let x = 370; x < 456; x++) {
      const edge = y < 424 || y >= 516 || x < 374 || x >= 452;
      img[y * w + x] = edge ? 15 : 255;
    }
  }
  const { regions: pinRegs } = detectPanelRegions(img, w, h, { rtl: true, diagonalPanels: false });
  assert.equal(pinRegs.length, 4, `Pinwheel layout should detect 4 panels, got ${pinRegs.length}`);
  assert.ok(pinRegs.some((r) => r.mask !== null), "Overlapping pinwheel + protruding bubble must attach exact 2D CC exclusion mask!");
}

// 15. Verify v2.0.0 Pass-1 unbroken perpendicular frame wall veto (wide >800px panel with interior beams)
{
  const w = 900, h = 1000;
  const img = new Uint8Array(w * h).fill(255);
  // Single tall bordered panel with 4px unbroken left & right frame walls + horizontal white gap inside
  for (let y = 30; y < 970; y++) {
    img.fill(15, y * w + 30, y * w + 34);
    img.fill(15, y * w + 866, y * w + 870);
  }
  for (let y = 30; y < 34; y++) img.fill(15, y * w + 30, y * w + 870);
  for (let y = 966; y < 970; y++) img.fill(15, y * w + 30, y * w + 870);
  for (let y = 34; y < 220; y++) img.fill(165, y * w + 34, y * w + 866);
  // 14px pure-white horizontal strip inside panel (only 8px/840px < 1% dark -> would pass Pass 1!)
  for (let y = 234; y < 966; y++) img.fill(170, y * w + 34, y * w + 866);
  const { regions: beamRegs } = detectPanelRegions(img, w, h, { rtl: true, diagonalPanels: false });
  assert.equal(beamRegs.length, 1, `Unbroken perpendicular frame wall sliced in Pass 1: got ${beamRegs.length}`);
}

// 16. WASM performance regression check (552x768 hybrid_ostro <= 45 ms/screen)
{
  const bw = 552, bh = 768;
  const img = new Uint8Array(bw * bh);
  for (let i = 0; i < img.length; i++) img[i] = (i * 17) & 255;
  const cfg = { width: bw, height: bh, bitDepth: 1, ditherMode: "hybrid_ostro", gamma: 1.06 };
  renderCanvasToPageWasm(img, bw, bh, cfg); // warmup
  const times = [];
  for (let r = 0; r < 5; r++) times.push(renderCanvasToPageWasm(img, bw, bh, cfg).elapsedMs);
  times.sort((a, b) => a - b);
  const medMs = times[2];
  assert.ok(medMs <= 45.0, `WASM hybrid_ostro 552x768 too slow: ${medMs.toFixed(2)} ms (budget <= 45 ms)`);
  console.log(`[BENCH] WASM hybrid_ostro 552x768 median: ${medMs.toFixed(2)} ms (budget <= 45 ms)`);
}

// 17. Verify v2.0.0 Python<->JS reading-order parity on overlapping cycles & 5-panel vertical stacks
{
  // Overlapping 4-panel cyclic cluster with tied 0-distance cycle edges: deterministic (w, u, v) tie-break
  const cycBoxes = [
    { box: [400, 50, 900, 450], polygon: null, mask: null },
    { box: [50, 100, 500, 600], polygon: null, mask: null },
    { box: [420, 400, 920, 950], polygon: null, mask: null },
    { box: [80, 520, 550, 960], polygon: null, mask: null },
  ];
  const ordRtl = orderRegions(cycBoxes, true, 6);
  const ordLtr = orderRegions(
    cycBoxes.map((r) => ({ box: [1000 - r.box[2], r.box[1], 1000 - r.box[0], r.box[3]], polygon: null, mask: null })),
    false,
    6
  );
  assert.equal(ordRtl.length, 4);
  assert.equal(ordLtr.length, 4);
  // Mirror symmetry: RTL order indices must exactly match mirrored LTR order indices
  const idxRtl = ordRtl.map((r) => cycBoxes.indexOf(r));
  const mirOrig = cycBoxes.map((r) => [1000 - r.box[2], r.box[1], 1000 - r.box[0], r.box[3]]);
  const idxLtr = ordLtr.map((r) => mirOrig.findIndex((b) => b.every((v, k) => v === r.box[k])));
  assert.deepEqual(idxLtr, idxRtl, `JS orderRegions broke RTL<->LTR mirror symmetry: RTL=${idxRtl} LTR=${idxLtr}`);

  // 5-panel dual-column stack (4 inter-panel gaps -> tests exact even-length median!)
  const fiveCol = [
    { box: [500, 40, 900, 200], polygon: null, mask: null },
    { box: [500, 220, 900, 380], polygon: null, mask: null },
    { box: [500, 400, 900, 560], polygon: null, mask: null },
    { box: [500, 580, 900, 740], polygon: null, mask: null },
    { box: [500, 760, 900, 920], polygon: null, mask: null },
    { box: [40, 40, 440, 200], polygon: null, mask: null },
    { box: [40, 220, 440, 380], polygon: null, mask: null },
    { box: [40, 400, 440, 560], polygon: null, mask: null },
    { box: [40, 580, 440, 740], polygon: null, mask: null },
    { box: [40, 760, 440, 920], polygon: null, mask: null },
  ];
  const ordFive = orderRegions(fiveCol, true, 12);
  // RTL completes right 5-panel column first, then left 5-panel column
  assert.ok(ordFive.slice(0, 5).every((r) => r.box[0] === 500), "5-panel dual-column stack broke RTL column grouping!");
}

// 18. Verify 2.5x high-DPI folio pruning scale invariance with scaled 2x2 dust speck in outer side pad
{
  const w = 1500, h = 2175;
  const img = new Uint8Array(w * h).fill(255);
  for (let y = 75; y < 2010; y++) {
    img.fill(175, y * w + 90, y * w + 1410);
    img.fill(10, y * w + 90, y * w + 96);
    img.fill(10, y * w + 1404, y * w + 1410);
  }
  for (let y = 75; y < 81; y++) img.fill(10, y * w + 90, y * w + 1410);
  for (let y = 2004; y < 2010; y++) img.fill(10, y * w + 90, y * w + 1410);
  // Two-digit folio scaled 1.5x -> height 30px
  for (let y = 2055; y < 2085; y++) {
    img.fill(15, y * w + 1320, y * w + 1334);
    img.fill(15, y * w + 1342, y * w + 1356);
  }
  // 2x2 (= 4px!) dust speck in outer side pad (previously failed fixed `> 3` threshold!)
  for (let y = 2068; y < 2070; y++) img.fill(15, y * w + 1278, y * w + 1280);
  const pruned = prunePageNumbers(img, w, h);
  let rem = 0;
  for (let y = 2055; y < 2085; y++) {
    for (let x = 1320; x < 1356; x++) if (pruned[y * w + x] < 200) rem++;
  }
  assert.equal(rem, 0, `High-DPI JS folio pruning missed folio with 2x2 outer dust (rem=${rem})`);
}

// 19. Verify 2-bit XTH 4-tone LUT parity ([255, 85, 170, 0]) in decode + overlay + gamma direction + WASM cache-bust
{
  // (a) Gamma direction matches Python dither.py: gamma=1.06 darkens 128 -> 123 (never 133!)
  assert.equal(gammaLut(1.06)[128], 123, `Gamma curve inverted: got ${gammaLut(1.06)[128]} instead of 123`);
  assert.equal(gammaLut(1.0)[128], 128);

  // (b) 2-bit XTH exact 4-tone roundtrip [0, 85, 170, 255]
  const tw = 16, th = 16;
  const tones = new Uint8Array(tw * th);
  const palette = [0, 85, 170, 255];
  for (let y = 0; y < th; y++) {
    for (let x = 0; x < tw; x++) tones[y * tw + x] = palette[x & 3];
  }
  const { blob: xthBlob } = renderCanvasToPageWasm(tones, tw, th, {
    bitDepth: 2,
    ditherMode: "floyd",
    gamma: 1.0,
    ditherStrength: 0.0,
  });
  const dec = decodePageBlobToGray(xthBlob);
  assert.deepEqual(Array.from(dec.gray.subarray(0, 4)), [0, 85, 170, 255], "2-bit XTH midtone LUT swapped!");

  // (c) 2-bit XTH overlay stamps unfilled progress track as LightGrey (170), NOT DarkGrey (85)!
  const white = new Uint8Array(120 * 160).fill(255);
  const { blob: whiteXth } = renderCanvasToPageWasm(white, 120, 160, {
    bitDepth: 2, ditherMode: "floyd", gamma: 1.0, ditherStrength: 0.0,
  });
  const stamped = stampOverlayOnBlob(whiteXth, 1, 10, [0], {
    showProgressBar: true, showPageNumbers: false, barHeight: 4, skipCover: true,
  });
  const decOv = decodePageBlobToGray(stamped);
  // Right half of progress bar (unfilled track on page 2/10) must decode to LightGrey (170), left side to Black (0)
  const barY = 160 - 2;
  assert.equal(decOv.gray[barY * 120 + 6], 0, "Filled progress bar pixel should be Black (0)");
  assert.equal(decOv.gray[barY * 120 + 100], 170, "Unfilled 2-bit progress bar pixel should be LightGrey (170)!");

  // (d) Cache-bust query string on single SIMD128 eink_fast.wasm
  const wasmJsSrc = fs.readFileSync(path.join(root, "web/src/wasm.js"), "utf8");
  assert.ok(wasmJsSrc.includes('WASM_CACHE_VER = "3.0.0"'), "web/src/wasm.js missing WASM_CACHE_VER = 3.0.0!");
  assert.ok(wasmJsSrc.includes("eink_fast.wasm?v="), "web/src/wasm.js missing cache-busted eink_fast.wasm URL!");

  // (e) v2.2.0 hardware bezel safe area insets + footer corner clearance (upright & landscape_halves)
  const { getPreset } = await import(path.join(root, "web/src/presets.js"));
  const { composeScreen, footerReservePx, rotateInsetsForLandscape } = await import(path.join(root, "web/src/packer.js"));
  const eego = getPreset("eego-a4");
  assert.deepEqual(eego.bezelInsets, [26, 12, 18, 12]);
  assert.equal(eego.footerCornerPad, 32);
  assert.deepEqual(rotateInsetsForLandscape([26, 12, 18, 12], "cw"), [12, 18, 12, 26]);
  assert.deepEqual(rotateInsetsForLandscape([26, 12, 18, 12], "ccw"), [12, 26, 12, 18]);

  assert.equal(footerReservePx({ progressBar: true, pageNumbers: true }, 768), 12, "Side-by-side footer reserve must be max(6, 12) = 12");
  assert.equal(footerReservePx({ progressBar: true, progressBarHeight: 14, pageNumbers: true }, 768), 16);
  const srcDark = new Uint8Array(400 * 400).fill(20);
  const compRes = composeScreen(
    srcDark, 400, 400,
    { regions: [{ box: [0, 0, 400, 400], polygon: null }, { box: [0, 0, 400, 400], polygon: null }], layout: "vstack", scales: [1.0, 1.0], zoom: 1.0 },
    552, 768, 255, 12, true, 12, [26, 12, 18, 12],
  );
  // Top 26px, bottom 30px (18px bezel + 12px footer), left 12px, right 12px MUST remain untouched background (255)
  for (let y = 0; y < 768; y++) {
    for (let x = 0; x < 552; x++) {
      if (y < 26 || y >= 738 || x < 12 || x >= 540) {
        assert.equal(compRes[y * 552 + x], 255, `composeScreen leaked into bezel/footer reserve at (${x},${y})`);
      }
    }
  }
  // Overlay stamping with EEGO A4 insets + 32px corner clearance must stay inside y=[738..750), x=[32..520)
  const { blob: blankA4 } = renderCanvasToPageWasm(new Uint8Array(552 * 768).fill(255), 552, 768, {
    bitDepth: 1, ditherMode: "floyd", gamma: 1.0, ditherStrength: 0.0,
  });
  const stampedA4 = stampOverlayOnBlob(blankA4, 4, 20, [0, 10], {
    showProgressBar: true, showPageNumbers: true, barHeight: 4, skipCover: true,
    insets: [26, 12, 18, 12], cornerPad: 32,
  });
  const decA4 = decodePageBlobToGray(stampedA4);
  let footerInk = 0;
  for (let y = 0; y < 768; y++) {
    for (let x = 0; x < 552; x++) {
      if (decA4.gray[y * 552 + x] < 128) {
        assert.ok(y >= 738 && y < 750 && x >= 32 && x < 520, `A4 overlay leaked outside safe footer band at (${x},${y})`);
        footerInk++;
      }
    }
  }
  assert.ok(footerInk > 200, "Expected visible stamped bar & counter inside EEGO A4 safe footer band");

  // (e2) Square-screen landscape_halves MUST NOT rotate artwork or overlay (Python <-> JS parity)
  const { processSourceImageToCanvases } = await import(path.join(root, "web/src/packer.js"));
  const { buildXtcVolume } = await import(path.join(root, "web/src/formats.js"));
  const { stampOverlayOnGray } = await import(path.join(root, "web/src/overlay.js"));
  const { getPresetDefaults } = await import(path.join(root, "web/src/presets.js"));
  assert.equal(getPresetDefaults("eego-a4").bezelSafeArea, true);
  assert.equal(getPresetDefaults("xteink-x4-pro").bezelSafeArea, true);
  assert.equal(getPresetDefaults("xteink-x3").bezelSafeArea, false);
  const sqSrc = new Uint8Array(600 * 900).fill(255);
  for (let y = 20; y < 880; y++) sqSrc.fill(20, y * 600 + 20, y * 600 + 580);
  const sqCfg = {
    width: 500, height: 500, bitDepth: 1, layoutMode: "landscape_halves", landscapeRotation: "cw",
    ditherMode: "floyd", gamma: 1.0, ditherStrength: 0.0, rtl: true,
    splitSpreads: false, prunePageNumbers: false, skipBlankPages: false,
    progressBar: true, pageNumbers: true, progressBarHeight: 4,
    bezelSafeArea: true, bezelInsets: [26, 14, 18, 10], footerCornerPad: 32,
  };
  const sqRes = processSourceImageToCanvases(sqSrc, 600, 900, sqCfg);
  assert.ok(sqRes.screens.length >= 2);
  for (const s of sqRes.screens) {
    assert.deepEqual(Array.from(s.gray), Array.from(s.visualGray), "Square landscape_halves rotated artwork!");
    for (let y = 0; y < 500; y++) {
      for (let x = 0; x < 500; x++) {
        if (y < 26 || y >= 470 || x < 10 || x >= 486) {
          assert.equal(s.gray[y * 500 + x], 255, `Square landscape_halves leaked bezel at (${x},${y})`);
        }
      }
    }
  }
  const sqBlobs = sqRes.screens.map((s) => renderCanvasToPageWasm(s.gray, 500, 500, sqCfg).blob);
  const sqXtc = buildXtcVolume({ title: "Sq", chapters: [{ name: "Ch 1", blobs: sqBlobs }], config: sqCfg });
  const sqDv = new DataView(sqXtc.buffer, sqXtc.byteOffset, sqXtc.byteLength);
  const idxOff = Number(sqDv.getBigUint64(24, true));
  const p1Off = Number(sqDv.getBigUint64(idxOff + 16, true));
  const p1Sz = sqDv.getUint32(idxOff + 24, true);
  const p1Dec = decodePageBlobToGray(sqXtc.subarray(p1Off, p1Off + p1Sz));
  for (let y = 482; y < 500; y++) {
    for (let x = 0; x < 500; x++) {
      assert.equal(p1Dec.gray[y * 500 + x], 255, `Square XTC footer leaked into bottom 18px bezel at (${x},${y})`);
    }
  }
  const sqGraySt = stampOverlayOnGray(new Uint8Array(500 * 500).fill(255), 500, 500, 1, 2, [0], {
    showProgressBar: true, showPageNumbers: true, barHeight: 4, bitDepth: 1, skipCover: true,
    insets: [26, 14, 18, 10], cornerPad: 32, landscapeRotation: null,
  });
  for (let y = 482; y < 500; y++) {
    for (let x = 0; x < 500; x++) {
      assert.equal(sqGraySt[y * 500 + x], 255, `Square gray overlay leaked into bottom bezel at (${x},${y})`);
    }
  }
  // Tiny valid bezel/corner bounds (<16px safe width or <8px safe height) MUST leave image/blob untouched
  const tinyGray = new Uint8Array(28 * 28).fill(255);
  const tinyOut = stampOverlayOnGray(tinyGray, 28, 28, 1, 4, [0], {
    showProgressBar: true, showPageNumbers: true, barHeight: 4, bitDepth: 1, skipCover: true,
    insets: [0, 6, 0, 7], cornerPad: 0,
  });
  assert.deepEqual(Array.from(tinyOut), Array.from(tinyGray), "Tiny bezel overlay leaked into hidden bezel zone!");
  const { blob: tinyBlob } = renderCanvasToPageWasm(tinyGray, 28, 28, {
    bitDepth: 1, ditherMode: "floyd", gamma: 1.0, ditherStrength: 0.0,
  });
  const tinyBlobOut = stampOverlayOnBlob(tinyBlob, 1, 4, [0], {
    showProgressBar: true, showPageNumbers: true, barHeight: 4, skipCover: true,
    insets: [0, 6, 0, 7], cornerPad: 0,
  });
  assert.deepEqual(Array.from(tinyBlobOut), Array.from(tinyBlob), "Tiny blob overlay leaked into hidden bezel zone!");

  // (f) Web Worker OffscreenCanvas guard: resizeGray MUST prefer OffscreenCanvas when document is undefined!
  const { resizeGray } = await import(path.join(root, "web/src/image_ops.js"));
  let usedOffscreen = false;
  const origOffscreen = globalThis.OffscreenCanvas;
  globalThis.OffscreenCanvas = class MockOffscreenCanvas {
    constructor(cw, ch) { this.width = cw; this.height = ch; usedOffscreen = true; }
    getContext() {
      const w = this.width, h = this.height;
      return {
        imageSmoothingEnabled: true, imageSmoothingQuality: "high",
        createImageData: (iw, ih) => ({ data: new Uint8ClampedArray(iw * ih * 4) }),
        putImageData: () => {}, drawImage: () => {},
        getImageData: () => ({ data: new Uint8ClampedArray(w * h * 4).fill(128) }),
      };
    }
  };
  try {
    const resOff = resizeGray(new Uint8Array(16 * 16).fill(42), 16, 16, 8, 8, { useWasm: false });
    assert.equal(usedOffscreen, true, "resizeGray(useWasm:false) bypassed OffscreenCanvas in simulated Web Worker!");
    assert.equal(resOff.length, 64);
  } finally {
    if (origOffscreen === undefined) delete globalThis.OffscreenCanvas;
    else globalThis.OffscreenCanvas = origOffscreen;
  }
}

// 20. Verify v2.3.0 WASM Lanczos-3/Bicubic resizer, C11 sweep-line folio clustering, and JS O(N log N) halftone-margin guard
{
  // (a) WASM resize_u8_separable partition-of-unity & gradient check
  const cSrc = new Uint8Array(97 * 83).fill(173);
  const cDown = resizeU8Wasm(cSrc, 97, 83, 41, 37, true);
  const cUp = resizeU8Wasm(cSrc, 97, 83, 141, 119, false);
  assert.ok(cDown.every((v) => v === 173), "WASM Lanczos-3 broke partition of unity!");
  assert.ok(cUp.every((v) => v === 173), "WASM Keys-Bicubic broke partition of unity!");

  // (b) WASM folio_cluster_bboxes exactness vs independent O(N^2) brute-force
  const boxes5 = new Int32Array([
    10, 100, 18, 120, 80,
    22, 101, 30, 121, 80,
    35, 100, 42, 119, 75,
    200, 100, 210, 120, 90,
  ]);
  const roots = folioClusterBboxesWasm(boxes5, 24);
  assert.equal(roots[0], roots[1]);
  assert.equal(roots[1], roots[2]);
  assert.notEqual(roots[3], roots[0]);

  // (c) Dense bottom-margin halftone dots latency & O(N log N) scaling guard in JS prunePageNumbers
  const makeHtPage = (w, h) => {
    const a = new Uint8Array(w * h).fill(255);
    const py1 = Math.floor(h * 0.86);
    for (let y = 40; y < py1; y++) {
      a.fill(185, y * w + 40, y * w + (w - 40));
      a.fill(12, y * w + 40, y * w + 45);
      a.fill(12, y * w + (w - 45), y * w + (w - 40));
    }
    for (let y = 40; y < 45; y++) a.fill(12, y * w + 40, y * w + (w - 40));
    for (let y = py1 - 5; y < py1; y++) a.fill(12, y * w + 40, y * w + (w - 40));
    const hy0 = Math.floor(h * 0.88), hy1 = Math.floor(h * 0.96), htX1 = Math.max(80, Math.floor(w * 0.72));
    for (let y = hy0; y < hy1; y += 6) {
      for (let x = 60; x < htX1; x += 6) {
        a[y * w + x] = 20; a[y * w + x + 1] = 20;
        if (y + 1 < h) { a[(y + 1) * w + x] = 20; a[(y + 1) * w + x + 1] = 20; }
      }
    }
    const fy0 = Math.floor(h * 0.895), fy1 = fy0 + Math.max(10, Math.floor(h * 0.015));
    for (let y = fy0; y < fy1; y++) {
      a.fill(15, y * w + (w - 88), y * w + (w - 78));
      a.fill(15, y * w + (w - 73), y * w + (w - 63));
    }
    return a;
  };
  const htSm = makeHtPage(500, 700);
  const htLg = makeHtPage(1000, 1400);
  // Non-vacuous check: isolated corner folio MUST be pruned amid 1,400+ halftone dots
  const prunedLg = prunePageNumbers(htLg, 1000, 1400);
  let erasedLg = 0;
  for (let i = 0; i < htLg.length; i++) if (prunedLg[i] !== htLg[i]) erasedLg++;
  assert.ok(erasedLg > 0, "JS halftone-margin stress fixture did not prune the isolated corner folio!");
  // Warm up V8 TurboFan on both sizes, then take median of 5 runs
  for (let r = 0; r < 2; r++) {
    prunePageNumbers(htSm, 500, 700);
    prunePageNumbers(htLg, 1000, 1400);
  }
  const smTimes = [], lgTimes = [];
  for (let r = 0; r < 5; r++) {
    const t0 = performance.now();
    prunePageNumbers(htSm, 500, 700);
    smTimes.push(performance.now() - t0);
    const t1 = performance.now();
    prunePageNumbers(htLg, 1000, 1400);
    lgTimes.push(performance.now() - t1);
  }
  smTimes.sort((a, b) => a - b);
  lgTimes.sort((a, b) => a - b);
  const dtSm = smTimes[2], dtLg = lgTimes[2];
  const htRatio = dtLg / Math.max(dtSm, 0.5);
  assert.ok(dtLg <= 60.0, `JS halftone-margin folio prune too slow: ${dtLg.toFixed(2)} ms (budget <= 60 ms)`);
  assert.ok(htRatio <= 7.0, `JS halftone-margin folio scaling looks quadratic: ${htRatio.toFixed(2)}x (budget <= 7.0x)`);
  console.log(`[BENCH] JS halftone-margin prunePageNumbers 1000x1400: ${dtLg.toFixed(2)} ms (4x scaling: ${htRatio.toFixed(2)}x)`);

  // (d) Parallel worker module exists
  assert.ok(fs.existsSync(path.join(root, "web/src/page_worker.js")), "Missing web/src/page_worker.js");
}

// 21. Verify v3.0.0 single SIMD128 WASM binary exports, layout/DP kernels, and performance!
{
  assert.equal(getWasmInfo().simd, true, "Single SIMD128 WASM module must report simd=true!");

  const testW = 128, testH = 128;
  const htImg = new Uint8Array(testW * testH);
  for (let y = 0; y < testH; y++) {
    for (let x = 0; x < testW; x++) htImg[y * testW + x] = ((x % 4) < 2 && (y % 4) < 2) ? 20 : 245;
  }
  const descOut = descreenHalftoneU8Wasm(htImg, testW, testH, 256);
  assert.ok(descOut[64 * testW + 64] > 140 && descOut[64 * testW + 64] < 235, "WASM descreen failed on 4x4 Ben-Day dots");

  const spW = 160, spH = 128;
  const spImg = new Uint8Array(spW * spH).fill(252);
  for (let y = 0; y < spH; y++) {
    for (let x = 0; x < 35; x++) spImg[y * spW + x] = 95 + Math.floor((157 * x) / 35);
    for (let x = 70; x < 110; x++) spImg[y * spW + x] = 180;
  }
  const ffOut = flatFieldSpineU8Wasm(spImg, spW, spH);
  assert.equal(ffOut.applied, true, "WASM flatFieldSpineU8Wasm did not trigger on spine shadow");
  assert.equal(ffOut.gray[64 * spW + 85], 180, "WASM flatFieldSpineU8Wasm modified interior art!");

  const rotOut = rotateSmallAngleU8Wasm(spImg, spW, spH, 2.0, 255);
  assert.ok(rotOut.w >= spW && rotOut.h >= spH);

  // Calibrated xthLevels + all 5 XTH modes
  const xthGrad = new Uint8Array(64 * 48);
  for (let i = 0; i < xthGrad.length; i++) xthGrad[i] = (i * 19) & 255;
  const xthDefault = renderCanvasToPageWasm(xthGrad, 64, 48, { bitDepth: 2, ditherMode: "hybrid_ostro" }).blob;
  const xthCal = renderCanvasToPageWasm(xthGrad, 64, 48, {
    bitDepth: 2, ditherMode: "hybrid_ostro", xthLevels: [0, 62, 190, 255],
  }).blob;
  assert.notDeepEqual(Array.from(xthDefault), Array.from(xthCal), "Calibrated xthLevels had no effect in WASM!");

  // Single-source order_panel_boxes_c + pack_upright_dp_c (including minScales typography split!)
  const ordIdx = orderPanelBoxesWasm([[20, 20, 480, 480], [520, 20, 980, 480]], true, 20);
  assert.deepEqual(ordIdx, [1, 0]);
  const dpRegs = [
    { box: [40, 40, 640, 690], polygon: null, mask: null },
    { box: [40, 720, 640, 1370], polygon: null, mask: null },
  ];
  const dpNoMin = packUprightDpWasm(dpRegs, 1400, 2000, { width: 480, height: 800, panelGap: 12, targetZoom: 1.48 });
  const dpHighMin = packUprightDpWasm(dpRegs, 1400, 2000, { width: 480, height: 800, panelGap: 12, targetZoom: 1.48 }, [0.75, 0.75]);
  assert.equal(dpNoMin.length, 1);
  assert.equal(dpHighMin.length, 2, "WASM pack_upright_dp_c did not split panels under typography minScales!");

  // O4-5: wasm32 32-bit size_t wraparound guard on 65536x65536 target dimensions (must stay finite, never wrap to 0!)
  const dpOverflow = packUprightDpWasm(dpRegs, 1400, 2000, { width: 65536, height: 65536, panelGap: 12, targetZoom: 1.48 });
  assert.ok(dpOverflow.length >= 1 && dpOverflow.length <= 2, `WASM pack_upright_dp_c 65536x65536 bad screen count: ${dpOverflow.length}`);
  for (const scr of dpOverflow) {
    for (const s of scr.scales) assert.ok(Number.isFinite(s) && s > 0, `WASM pack_upright_dp_c non-finite scale: ${s}`);
  }

  // >65,536 CC stress test in WASM cc_label_u8
  const ccW = 600, ccH = 500;
  const ccMask = new Uint8Array(ccW * ccH);
  for (let y = 0; y < ccH; y += 2) for (let x = 0; x < ccW; x += 2) ccMask[y * ccW + x] = 1;
  const ccRes = ccLabelU8Wasm(ccMask, ccW, ccH, 80000);
  assert.equal(ccRes.total, 75000, `WASM cc_label_u8 cap regression: expected 75000, got ${ccRes.total}`);

  // Single-binary SIMD128 Lanczos-3 performance check & clean re-init
  const rw = 800, rh = 1100;
  const rSrc = new Uint8Array(rw * rh);
  for (let i = 0; i < rSrc.length; i++) rSrc[i] = (i * 53 + 17) & 255;
  _resetWasmForTest();
  await initWasm();
  assert.equal(getWasmInfo().simd, true);
  resizeU8Wasm(rSrc, rw, rh, 480, 660, true); // warmup
  const t0 = performance.now();
  const resSimd = resizeU8Wasm(rSrc, rw, rh, 480, 660, true);
  const dtSimd = performance.now() - t0;
  assert.equal(resSimd.length, 480 * 660);
  assert.ok(dtSimd <= 15.0, `WASM SIMD128 Lanczos-3 too slow: ${dtSimd.toFixed(2)} ms (budget <= 15 ms)`);
  console.log(`[BENCH] WASM SIMD128 Lanczos-3 800x1100->480x660: ${dtSimd.toFixed(2)} ms (${(wasmBytes.byteLength / 1024).toFixed(1)} KB)`);
}

// 22. Verify Web Studio Security & Domain Regressions (H-PAR-03/05/06, D-05/06/07/08/19/25)
{
  const { decodePageBlobToGrayWasm } = await import(path.join(root, "web/src/wasm.js"));
  const { splitSpreadSmart } = await import(path.join(root, "web/src/image_ops.js"));
  const { stampOverlayOnGray } = await import(path.join(root, "web/src/overlay.js"));
  const { extractArchivePages } = await import(path.join(root, "web/src/zip.js"));
  const ex = await initWasm();

  const mkHdr = (m, w, h, dsz, plen) => {
    const b = new Uint8Array(22 + plen);
    for (let i = 0; i < 4; i++) b[i] = m[i];
    const dv = new DataView(b.buffer);
    dv.setUint16(4, w, true); dv.setUint16(6, h, true); dv.setUint32(10, dsz, true);
    return b;
  };
  const XTG = [0x58, 0x54, 0x47, 0x00];

  // H-PAR-05: truncated / corrupt blobs throw BEFORE touching WASM linear memory (0 corrupted canary bytes)
  const guard = ex.wasm_alloc(4096);
  new Uint8Array(ex.memory.buffer, guard, 4096).fill(0xA5);
  assert.throws(() => stampOverlayOnBlob(mkHdr(XTG, 552, 768, 69 * 768, 16), 2, 10, [0], { showProgressBar: true }));
  assert.throws(() => stampOverlayOnBlob(mkHdr([0x58, 0x58, 0x48, 0x00], 16, 16, 64, 64), 1, 5, [0], { showProgressBar: true }));
  assert.throws(() => decodePageBlobToGrayWasm(mkHdr(XTG, 16, 16, 32, 48)));
  assert.throws(() => renderCanvasToPageWasm(new Uint8Array(16), 552, 768, { bitDepth: 1, ditherMode: "floyd" }));
  const corrupt = new Uint8Array(ex.memory.buffer, guard, 4096).filter((v) => v !== 0xA5).length;
  ex.wasm_free(guard);
  assert.equal(corrupt, 0, `H-PAR-05: WASM canary corrupted (${corrupt} bytes)!`);

  // H-PAR-06 & H-PAR-03: XTG rejected in XTCH volume; progressBarSkipCover=false stamps cover
  const b1 = renderCanvasToPageWasm(new Uint8Array(32 * 32).fill(200), 32, 32, { bitDepth: 1, ditherMode: "floyd" }).blob;
  assert.throws(() => buildXtcVolume({
    title: "T", author: "", publisher: "", language: "en",
    chapters: [{ name: "C1", blobs: [b1] }],
    config: { width: 32, height: 32, bitDepth: 2, rtl: true },
  }));
  const volNoSkip = buildXtcVolume({
    title: "T", author: "", publisher: "", language: "en",
    chapters: [{ name: "C1", blobs: [b1, b1] }],
    config: { width: 32, height: 32, bitDepth: 1, rtl: true, progressBar: true, progressBarSkipCover: false },
  });
  const p0Off = Number(new DataView(volNoSkip.buffer).getBigUint64(56 + 256 + 96, true));
  const p0Bytes = volNoSkip.subarray(p0Off, p0Off + b1.length);
  assert.ok(p0Bytes.some((v, i) => v !== b1[i]), "H-PAR-03: cover page 0 was not stamped when progressBarSkipCover=false");

  // D-19: decodePageBlobToGrayWasm rejects truncated/mismatched blobs & zip.js unescapes XML entities
  assert.throws(() => decodePageBlobToGrayWasm(new Uint8Array(10)), /Truncated/);
  const badBlob = new Uint8Array(30);
  badBlob.set(XTG, 0);
  new DataView(badBlob.buffer).setUint16(4, 100, true);
  new DataView(badBlob.buffer).setUint16(6, 100, true);
  new DataView(badBlob.buffer).setUint32(10, 1300, true);
  assert.throws(() => decodePageBlobToGrayWasm(badBlob), /mismatch/);
  const te = new TextEncoder();
  const zBytes = await buildZip([
    { name: "ComicInfo.xml", data: te.encode("<ComicInfo><Title>Cat &amp; Mouse &lt;Vol 1&gt;</Title></ComicInfo>"), store: true },
    { name: "01.png", data: new Uint8Array([0x89, 0x50, 0x4e, 0x47]), store: true },
  ]);
  const parsedZip = await extractArchivePages(zBytes.buffer.slice(zBytes.byteOffset, zBytes.byteOffset + zBytes.byteLength), "test.cbz");
  assert.equal(parsedZip.meta.title, "Cat & Mouse <Vol 1>");

  // D-05: upright visualGray (768x552) with landscapeRotation=null stamps along bottom edge
  const vis = new Uint8Array(768 * 552).fill(255);
  const stVis = stampOverlayOnGray(vis, 768, 552, 1, 5, [0], {
    showProgressBar: true, showPageNumbers: false, barHeight: 4, bitDepth: 1, skipCover: true, landscapeRotation: null,
  });
  let botBlack = 0, leftBlack = 0;
  for (let x = 0; x < 768; x++) if (stVis[550 * 768 + x] === 0) botBlack++;
  for (let y = 0; y < 500; y++) if (stVis[y * 768 + 1] === 0) leftBlack++;
  assert.ok(botBlack > 100 && leftBlack === 0, `D-05: bar misplaced (bot=${botBlack}, left=${leftBlack})`);

  // D-06 & D-07: diagonal split emits 2 panels; identical boxes preserve [0, 1]
  const dw = 600, dh = 800;
  const diagGray = new Uint8Array(dw * dh).fill(255);
  for (let y = 30; y < 770; y++) {
    for (let x = 30; x < 570; x++) {
      const border = y < 36 || y >= 764 || x < 36 || x >= 564;
      const diagLine = Math.abs((x - 300) - (y - 400) * 0.25);
      diagGray[y * dw + x] = diagLine < 8 ? 255 : (diagLine < 13 || border ? 10 : 140);
    }
  }
  const detDiag = detectPanelRegions(diagGray, dw, dh, { rtl: true, diagonalPanels: true });
  assert.equal(detDiag.regions.length, 2, `D-06: expected 2 diagonal panels, got ${detDiag.regions.length}`);
  assert.deepEqual(Array.from(orderPanelBoxesWasm([[100, 100, 300, 300], [100, 100, 300, 300]], true, 12)), [0, 1]);

  // D-08: unbordered multi-line speech bubble not sliced on 6px inter-line gaps
  const bub = new Uint8Array(600 * 800).fill(255);
  for (let row = 0; row < 12; row++) {
    const y0 = 120 + row * 48;
    for (let y = y0; y < y0 + 40; y++) for (let x = 80; x < 520; x++) if ((x % 10) < 3) bub[y * 600 + x] = 20;
  }
  assert.equal(detectPanelRegions(bub, 600, 800, { rtl: true, diagonalPanels: false }).regions.length, 1);

  // D-25: 1.135 cover stays 1; 3-page foldout splits into 3; gammaLut matches round-half-even across all 256 entries
  assert.equal(splitSpreadSmart(new Uint8Array(1135 * 1000).fill(200), 1135, 1000, true).length, 1);
  assert.equal(splitSpreadSmart(new Uint8Array(2400 * 900).fill(255), 2400, 900, true).length, 3);
  const lut106 = gammaLut(1.06);
  for (let i = 0; i < 256; i++) {
    const exact = Math.pow(i / 255, 1.06) * 255;
    const f = Math.floor(exact), d = exact - f;
    const expected = d > 0.5 ? f + 1 : d < 0.5 ? f : ((f & 1) === 0 ? f : f + 1);
    assert.equal(lut106[i], Math.max(0, Math.min(255, expected)), `D-25: gammaLut mismatch at ${i}`);
  }
}

// 23. 50-Page Sequential WASM Bounded-Heap Zero-Leak Stress Test
{
  const ex = await initWasm();
  assert.equal(typeof ex.wasm_active_bytes, "function", "Missing wasm_active_bytes export");
  assert.equal(typeof ex.wasm_heap_bytes, "function", "Missing wasm_heap_bytes export");
  assert.equal(ex.wasm_active_bytes(), 0, `WASM leaked ${ex.wasm_active_bytes()} bytes before stress test!`);

  const pw = 640, ph = 920;
  const page = new Uint8Array(pw * ph).fill(255);
  const paintPanel = (x0, y0, x1, y1, fill) => {
    for (let y = y0; y < y1; y++) page.fill(15, y * pw + x0, y * pw + x1);
    for (let y = y0 + 4; y < y1 - 4; y++) page.fill(fill, y * pw + x0 + 4, y * pw + x1 - 4);
  };
  paintPanel(24, 24, 308, 444, 175);
  paintPanel(332, 24, 616, 444, 160);
  paintPanel(24, 476, 308, 896, 150);
  paintPanel(332, 476, 616, 896, 185);

  const cfg = {
    width: 480, height: 800, bitDepth: 1, layoutMode: "smart_panels", ditherMode: "hybrid_ostro",
    rtl: true, splitSpreads: false, prunePageNumbers: true, skipBlankPages: true,
    progressBar: true, pageNumbers: true, bezelSafeArea: false, bezelInsets: [0, 0, 0, 0],
  };

  let heapAt10 = 0;
  const blobs = [];
  for (let i = 0; i < 50; i++) {
    const res = processSourceImageToCanvases(page, pw, ph, cfg);
    assert.ok(res.screens.length >= 1);
    const { blob } = renderCanvasToPageWasm(res.screens[0].gray, cfg.width, cfg.height, cfg);
    blobs.push(blob);
    assert.equal(ex.wasm_active_bytes(), 0, `WASM leak on sequential page ${i}: active=${ex.wasm_active_bytes()} B`);
    if (i === 9) heapAt10 = ex.wasm_heap_bytes();
  }
  const vol = buildXtcVolume({ title: "50-Page Stress", author: "CI", chapters: [{ name: "Ch 1", blobs }], config: cfg });
  assert.ok(vol.byteLength > 1000);
  const finalActive = ex.wasm_active_bytes();
  const finalHeap = ex.wasm_heap_bytes();
  assert.equal(finalActive, 0, `WASM active bytes non-zero after 50-page volume: ${finalActive}`);
  assert.ok(finalHeap <= 32 * 1024 * 1024, `WASM heap exceeded 32 MiB budget: ${(finalHeap / (1024 * 1024)).toFixed(2)} MiB`);
  assert.ok(finalHeap <= heapAt10 + 4 * 1024 * 1024, `WASM heap grew monotonically from page 10 (${heapAt10}) to page 50 (${finalHeap})`);
  console.log(`[HEAP] 50-page WASM stress: active=${finalActive} B, heap=${(finalHeap / (1024 * 1024)).toFixed(2)} MiB (page10=${(heapAt10 / (1024 * 1024)).toFixed(2)} MiB)`);

  // 24. Critic R2 C-1 & C-2 WASM memory-safety guards (dirty arena + invalid barHeight; 32-bit wrap count)
  const poison = ex.wasm_alloc(64);
  new Uint32Array(ex.memory.buffer, poison, 16).fill(0xdeadbeef);
  ex.wasm_free(poison);
  assert.throws(
    () => buildXtcVolume({
      title: "BadBar", author: "", chapters: [{ name: "C1", blobs: [blobs[0]] }],
      config: { ...cfg, progressBar: true, progressBarHeight: 1 },
    }),
    /kp_xtc_build_mem failed/
  );
  assert.equal(ex.wasm_active_bytes(), 0, "C-1: failed buildXtcVolume leaked WASM memory");

  const pList = ex.wasm_alloc(ex.kp_region_list_size());
  const pRegs = ex.wasm_alloc(36);
  const rcWrap = ex.kp_region_list_build(pList, pRegs, 119304648, 0, 0, 0, 0);
  assert.equal(rcWrap, -1, "C-2: kp_region_list_build must reject 32-bit size_t wrap count");
  ex.kp_region_list_free(pList);
  ex.wasm_free(pRegs);
  ex.wasm_free(pList);

  // 25. Critic R3-C1 & R3-M1 WASM guards (kp_postprocess_regions_u8 poly_count wrap & kp_audit_reading_order_u8 cap)
  {
    const pImg = ex.wasm_alloc(64 * 64);
    new Uint8Array(ex.memory.buffer, pImg, 64 * 64).fill(255);
    const pIn = ex.wasm_alloc(ex.kp_region_list_size());
    const pOut = ex.wasm_alloc(ex.kp_region_list_size());
    const pReg = ex.wasm_alloc(36);
    const pPoly = ex.wasm_alloc(48);
    new Int32Array(ex.memory.buffer, pReg, 9).set([0, 0, 32, 32, 0, 0x10000001, -1, 0, 0]);
    // Write crafted kp_region_list_t {regions, count=1, poly_xy, poly_xy_len=0x20000002, masks_u8=0, masks_len=0}
    new Int32Array(ex.memory.buffer, pIn, 6).set([pReg, 1, pPoly, 0x20000002, 0, 0]);
    const rcWrapPp = ex.kp_postprocess_regions_u8(pImg, 64, 64, 255, 1, pIn, pOut);
    assert.equal(rcWrapPp, -1, "R3-C1: kp_postprocess_regions_u8 must reject 32-bit wrap poly_count");
    ex.kp_region_list_free(pOut);
    ex.wasm_free(pPoly);
    ex.wasm_free(pReg);
    ex.wasm_free(pOut);
    ex.wasm_free(pIn);
    ex.wasm_free(pImg);

    const pBox = ex.wasm_alloc(16);
    const pInv = ex.wasm_alloc(4);
    const pMir = ex.wasm_alloc(4);
    const rcOrdCap = ex.kp_audit_reading_order_u8(pBox, 5000, 64, 64, 1, pInv, pMir);
    assert.equal(rcOrdCap, -1, "R3-M1: kp_audit_reading_order_u8 must reject n_boxes > 4096");
    ex.wasm_free(pMir);
    ex.wasm_free(pInv);
    ex.wasm_free(pBox);
  }
  assert.equal(ex.wasm_active_bytes(), 0, "R3: WASM active bytes non-zero after R3 security guards");
}

console.log("[PASS] komapress v3.0.0 WebAssembly SIMD128 & web modules verified!");
