/** Bit-exact verification that web/wasm/komapress.wasm matches native C11 and emits valid XTC/XTCH volumes. */

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { buildXtcVolume, decodePageBlobToGray } from "../web/src/formats.js";
import { buildPreviewRegionOverlay, stampOverlayOnBlob } from "../web/src/overlay.js";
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
  boxProjectU8Wasm,
  ccFindBboxesSubboxDsWasm,
  ccLabelU8Wasm,
  composeMarginNoteScreenWasm,
  composeScreenWasm,
  descreenHalftoneU8Wasm,
  estimatePanelMinScalesWasm,
  extractMarginNotesU8Wasm,
  flatFieldSpineU8Wasm,
  floodFillExteriorU8Wasm,
  folioClusterBboxesWasm,
  gammaLut,
  getWasmInfo,
  hybridArbitrateWasm,
  initWasm,
  orderPanelBoxesWasm,
  orderRegionsWasm as orderRegions,
  packUprightDpWasm,
  rasterizePolyU8Wasm,
  renderCanvasToPageWasm,
  resizeU8Wasm,
  rotateInsetsForLandscapeWasm,
  rotateSmallAngleU8Wasm,
  segmentMlMasksWasm,
  splitCleanGuttersWasm,
} from "../web/src/wasm.js";
import {
  getActiveMlProvider,
  letterboxRtmdetD1,
  probeBrowserAccelerators,
  resetMlSession,
  sha256PureJsHex,
} from "../web/src/hybrid_detector.js";
import { buildZip, openZip } from "../web/src/zip.js";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const wasmBytes = fs.readFileSync(path.join(root, "web/wasm/komapress.wasm"));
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

const { regions, bg } = splitCleanGuttersWasm(gray, W, H, { rtl: true });
assert.equal(bg, 255);
assert.equal(regions.length, 4);
assert.ok(regions[0].box[0] > regions[1].box[0], "RTL order puts right panel first");

// 2. Verify all 5 dither modes & XTC/XTCH container assembly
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

// 4. Verify blank-page detection (scanned flyleaf vs embossed cover) and detached scanner edge trim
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

// 9. Verify C11-WASM ccLabelU8Wasm & floodFillExteriorU8Wasm kernels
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

// 10. Verify normalizeLevels (vintage stretch + lifted-black shadow-floor taper)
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

// 11. Verify orderRegions (3x2 standard manga = row-first, 4x2 yonkoma = column-first)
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

// 12. Verify stripScannerEdgeLines (3px gap + k=2 isolated speck) & trimMargins opposite-polarity white bar + 2D dust locality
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

// 13. Verify 2D CC folio isolation beside protruding speech bubble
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

// 14. Verify variational quotient-graph overlap exclusion masking on interlocking pinwheel panels + protruding balloon
{
  const w = 420, h = 540;
  const img = new Uint8Array(w * h).fill(255);
  const drawRect = (x0, y0, x1, y1, fill) => {
    for (let y = y0; y < y1; y++) img.fill(15, y * w + x0, y * w + x1);
    for (let y = y0 + 4; y < y1 - 4; y++) img.fill(fill, y * w + x0 + 4, y * w + x1 - 4);
  };
  const fillM = (buf, x0, y0, x1, y1, val) => {
    for (let y = y0; y < y1; y++) buf.fill(val, y * w + x0, y * w + x1);
  };
  drawRect(20, 20, 250, 234, 180);   // top-left wide
  drawRect(270, 20, 400, 336, 165);  // right tall
  drawRect(20, 254, 156, 520, 150);  // bottom-left tall
  drawRect(176, 356, 400, 520, 170); // bottom-right wide
  // Closed speech balloon protruding left from the right-tall panel into x=220..274, y=254..314
  for (let y = 254; y < 314; y++) {
    for (let x = 220; x < 274; x++) {
      const edge = y < 258 || y >= 310 || x < 224 || x >= 270;
      img[y * w + x] = edge ? 15 : 255;
    }
  }
  const np = w * h;
  const pm = new Uint8Array(4 * np);
  fillM(pm.subarray(0 * np, 1 * np), 20, 20, 250, 234, 240);
  fillM(pm.subarray(1 * np, 2 * np), 270, 20, 400, 336, 240);
  fillM(pm.subarray(2 * np, 3 * np), 20, 254, 156, 520, 240);
  fillM(pm.subarray(3 * np, 4 * np), 176, 356, 400, 520, 240);
  const bm = new Uint8Array(np);
  fillM(bm, 220, 254, 274, 314, 240);
  const pinRegs = segmentMlMasksWasm(img, w, h, {
    panelMasks: pm, panelConfs: new Float32Array([0.94, 0.95, 0.93, 0.92]),
    balloonMasks: bm, balloonConfs: new Float32Array([0.93]),
    maskW: w, maskH: h, bgVal: 255, rtl: true,
  });
  assert.equal(pinRegs.length, 4, `Pinwheel layout should detect 4 panels, got ${pinRegs.length}`);
  assert.ok(pinRegs.some((r) => r.mask !== null), "Overlapping pinwheel + protruding balloon must attach exact variational mask!");
}

// 15. Verify clean-gutter structural prior preserves unbroken perpendicular frame walls
{
  const w = 900, h = 1000;
  const img = new Uint8Array(w * h).fill(255);
  for (let y = 30; y < 970; y++) {
    img.fill(15, y * w + 30, y * w + 34);
    img.fill(15, y * w + 866, y * w + 870);
  }
  for (let y = 30; y < 34; y++) img.fill(15, y * w + 30, y * w + 870);
  for (let y = 966; y < 970; y++) img.fill(15, y * w + 30, y * w + 870);
  for (let y = 34; y < 220; y++) img.fill(165, y * w + 34, y * w + 866);
  for (let y = 234; y < 966; y++) img.fill(170, y * w + 34, y * w + 866);
  const { regions: beamRegs } = splitCleanGuttersWasm(img, w, h, { rtl: true });
  assert.equal(beamRegs.length, 1, `Unbroken perpendicular frame wall sliced by clean-gutter split: got ${beamRegs.length}`);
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

// 17. Verify reading-order symmetry on overlapping cycles & 5-panel vertical stacks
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
  // 2x2 (= 4px) dust speck in outer side pad must not suppress high-DPI folio pruning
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
  // (a) Gamma direction matches C11 dither kernel: gamma=1.06 darkens 128 -> 123 (never 133!)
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

  // (d) Cache-bust query string on single SIMD128 komapress.wasm (synced with include/komapress.h)
  const hdrSrc = fs.readFileSync(path.join(root, "include/komapress.h"), "utf8");
  const verMatch = hdrSrc.match(/KOMAPRESS_VERSION_STRING\s+"([^"]+)"/);
  assert.ok(verMatch, "Missing KOMAPRESS_VERSION_STRING in include/komapress.h");
  const wasmJsSrc = fs.readFileSync(path.join(root, "web/src/wasm.js"), "utf8");
  assert.ok(
    wasmJsSrc.includes(`WASM_CACHE_VER = "${verMatch[1]}"`),
    `web/src/wasm.js missing WASM_CACHE_VER = "${verMatch[1]}"!`
  );
  assert.ok(wasmJsSrc.includes("komapress.wasm?v="), "web/src/wasm.js missing cache-busted komapress.wasm URL!");

  // (e) Hardware bezel safe area insets + footer corner clearance (upright & landscape_halves)
  const { DEVICE_PRESETS, getPreset } = await import(path.join(root, "web/src/presets.js"));
  const { composeScreen, footerReservePx, rotateInsetsForLandscape } = await import(path.join(root, "web/src/packer.js"));
  const eego = getPreset("eego-a4");
  assert.deepEqual(eego.bezelInsets, [24, 8, 16, 8]);
  assert.equal(eego.footerCornerPad, 40);
  assert.deepEqual(getPreset("xteink-x4").bezelInsets, [9, 3, 3, 3]);
  assert.deepEqual(getPreset("xteink-x4-pro").bezelInsets, [9, 7, 3, 7]);
  assert.deepEqual(getPreset("xteink-x3").bezelInsets, [9, 3, 3, 3]);
  assert.deepEqual(getPreset("metalio-eink4-plus").bezelInsets, [2, 2, 12, 2]);
  assert.deepEqual(getPreset("lilygo-t5s3").bezelInsets, [9, 8, 3, 8]);
  assert.deepEqual(getPreset("onepage").bezelInsets, [0, 0, 0, 0]);
  assert.deepEqual(rotateInsetsForLandscape([24, 8, 16, 8], "cw"), [8, 16, 8, 24]);
  assert.deepEqual(rotateInsetsForLandscape([24, 8, 16, 8], "ccw"), [8, 24, 8, 16]);

  // Verify 1-to-1 parity between JS DEVICE_PRESETS (excluding custom) and C11 WASM kp_get_device_preset_by_index
  {
    const ex = await initWasm();
    const builtInJs = DEVICE_PRESETS.filter((p) => p.id !== "custom");
    assert.equal(ex.kp_device_preset_count(), builtInJs.length, "C11 vs JS device preset count mismatch!");
    const pStruct = ex.wasm_alloc(128);
    try {
      const td = new TextDecoder();
      for (let i = 0; i < builtInJs.length; i++) {
        assert.equal(ex.kp_get_device_preset_by_index(i, pStruct), 0);
        const dv = new DataView(ex.memory.buffer, pStruct, 64);
        const slugPtr = dv.getUint32(0, true);
        const mem = new Uint8Array(ex.memory.buffer);
        let slugEnd = slugPtr;
        while (mem[slugEnd] !== 0) slugEnd++;
        const slug = td.decode(mem.subarray(slugPtr, slugEnd));
        const cw = dv.getInt32(8, true);
        const ch = dv.getInt32(12, true);
        const cppi = dv.getInt32(16, true);
        const cins = [dv.getInt32(20, true), dv.getInt32(24, true), dv.getInt32(28, true), dv.getInt32(32, true)];
        const cpad = dv.getInt32(36, true);
        const jp = builtInJs[i];
        assert.equal(slug, jp.id, `Preset #${i} slug mismatch`);
        assert.equal(cw, jp.width, `${slug} width mismatch`);
        assert.equal(ch, jp.height, `${slug} height mismatch`);
        assert.equal(cppi, jp.ppi, `${slug} ppi mismatch`);
        assert.deepEqual(cins, jp.bezelInsets, `${slug} bezelInsets mismatch`);
        assert.equal(cpad, jp.footerCornerPad, `${slug} footerCornerPad mismatch`);
      }
    } finally {
      ex.wasm_free(pStruct);
    }
  }

  assert.equal(footerReservePx({ progressBar: true, pageNumbers: true }, 768), 12, "Side-by-side footer reserve must be max(6, 12) = 12");
  assert.equal(footerReservePx({ progressBar: true, progressBarHeight: 14, pageNumbers: true }, 768), 16);
  const srcDark = new Uint8Array(400 * 400).fill(20);
  const compRes = composeScreen(
    srcDark, 400, 400,
    { regions: [{ box: [0, 0, 400, 400], polygon: null }, { box: [0, 0, 400, 400], polygon: null }], layout: "vstack", scales: [1.0, 1.0], zoom: 1.0 },
    552, 768, 255, 12, true, 12, [24, 8, 16, 8],
  );
  // Top 24px, bottom 28px (16px bezel + 12px footer), left 8px, right 8px MUST remain untouched background (255)
  for (let y = 0; y < 768; y++) {
    for (let x = 0; x < 552; x++) {
      if (y < 24 || y >= 740 || x < 8 || x >= 544) {
        assert.equal(compRes[y * 552 + x], 255, `composeScreen leaked into bezel/footer reserve at (${x},${y})`);
      }
    }
  }
  // Overlay stamping with EEGO A4 insets + 40px corner clearance must stay inside y=[740..752), x=[40..512)
  const { blob: blankA4 } = renderCanvasToPageWasm(new Uint8Array(552 * 768).fill(255), 552, 768, {
    bitDepth: 1, ditherMode: "floyd", gamma: 1.0, ditherStrength: 0.0,
  });
  const stampedA4 = stampOverlayOnBlob(blankA4, 4, 20, [0, 10], {
    showProgressBar: true, showPageNumbers: true, barHeight: 4, skipCover: true,
    insets: [24, 8, 16, 8], cornerPad: 40,
  });
  const decA4 = decodePageBlobToGray(stampedA4);
  let footerInk = 0;
  for (let y = 0; y < 768; y++) {
    for (let x = 0; x < 552; x++) {
      if (decA4.gray[y * 552 + x] < 128) {
        assert.ok(y >= 740 && y < 752 && x >= 40 && x < 512, `A4 overlay leaked outside safe footer band at (${x},${y})`);
        footerInk++;
      }
    }
  }
  assert.ok(footerInk > 200, "Expected visible stamped bar & counter inside EEGO A4 safe footer band");

  // (e2) Square-screen landscape_halves MUST NOT rotate artwork or overlay
  const { processSourceImageToCanvases } = await import(path.join(root, "web/src/packer.js"));
  const { buildXtcVolume } = await import(path.join(root, "web/src/formats.js"));
  const { stampOverlayOnGray } = await import(path.join(root, "web/src/overlay.js"));
  const { getPresetDefaults } = await import(path.join(root, "web/src/presets.js"));
  assert.equal(getPresetDefaults("eego-a4").bezelSafeArea, true);
  assert.equal(getPresetDefaults("xteink-x4").bezelSafeArea, true);
  assert.equal(getPresetDefaults("xteink-x4-pro").bezelSafeArea, true);
  assert.equal(getPresetDefaults("xteink-x3").bezelSafeArea, true);
  assert.equal(getPresetDefaults("onepage").bezelSafeArea, false);
  assert.equal(getPresetDefaults("kindle-paperwhite").bezelSafeArea, false);

  // (e3) Fast-120 ONNX protobuf rewriter cuts 960x960 Resize+Sigmoid tail cleanly & preserves non-matching models
  const { rewriteRtmdetFast120Onnx } = await import(path.join(root, "web/src/hybrid_detector.js"));
  {
    const te = new TextEncoder();
    const vi = (v) => {
      const a = [];
      while (v >= 0x80) { a.push((v & 0x7f) | 0x80); v = Math.floor(v / 128); }
      a.push(v & 0x7f);
      return new Uint8Array(a);
    };
    const cat = (parts) => {
      const out = new Uint8Array(parts.reduce((s, p) => s + p.byteLength, 0));
      let o = 0;
      for (const p of parts) { out.set(p, o); o += p.byteLength; }
      return out;
    };
    const ld = (fn, body) => cat([vi(fn * 8 + 2), vi(body.byteLength), body]);
    const mkNode = (op, name, ins, outs) => ld(1, cat([
      ...ins.map((s) => ld(1, te.encode(s))),
      ...outs.map((s) => ld(2, te.encode(s))),
      ld(3, te.encode(name)),
      ld(4, te.encode(op)),
    ]));
    const mkDim = (v) => ld(1, cat([new Uint8Array([0x08]), vi(v)]));
    const masksOut = ld(12, cat([
      ld(1, te.encode("masks")),
      ld(2, ld(1, cat([new Uint8Array([0x08, 0x01]), ld(2, cat([mkDim(1), mkDim(10), mkDim(960), mkDim(960)]))]))),
    ]));
    const graph = ld(7, cat([
      mkNode("Reshape", "/Reshape_33", ["a", "b"], ["/Reshape_33_output_0"]),
      mkNode("Constant", "/Constant_156", [], ["/Constant_156_output_0"]),
      mkNode("Resize", "/Resize", ["/Reshape_33_output_0", "", "/Constant_156_output_0"], ["/Resize_output_0"]),
      mkNode("Sigmoid", "/Sigmoid_1", ["/Resize_output_0"], ["masks"]),
      masksOut,
    ]));
    const patched = rewriteRtmdetFast120Onnx(graph);
    assert.ok(patched.byteLength < graph.byteLength, "Fast-120 rewrite should remove Resize+Sigmoid+Constant tail");
    const txt = new TextDecoder("latin1").decode(patched);
    assert.ok(!txt.includes("/Resize") && !txt.includes("/Sigmoid_1"), "Patched graph must drop Resize & Sigmoid tail");
    assert.ok(txt.includes("masks") && txt.includes("/Reshape_33"), "Patched graph must retarget Reshape_33 to masks");
    // Non-matching bytes pass through untouched
    const rawDummy = new Uint8Array([1, 2, 3, 4, 5]);
    assert.equal(rewriteRtmdetFast120Onnx(rawDummy), rawDummy);
  }
  const sqSrc = new Uint8Array(600 * 900).fill(255);
  for (let y = 20; y < 880; y++) {
    sqSrc.fill(20, y * 600 + 20, y * 600 + 24);
    sqSrc.fill(20, y * 600 + 576, y * 600 + 580);
  }
  for (let y = 20; y < 24; y++) sqSrc.fill(20, y * 600 + 20, y * 600 + 580);
  for (let y = 876; y < 880; y++) sqSrc.fill(20, y * 600 + 20, y * 600 + 580);
  for (let y = 60; y < 840; y++) sqSrc.fill(20, y * 600 + 60, y * 600 + 540);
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

// 20. Verify WASM Lanczos-3/Bicubic resizer, C11 sweep-line folio clustering, and O(N log N) halftone-margin guard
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

// 21. Verify single SIMD128 WASM binary exports, layout/DP kernels, and performance!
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

  // wasm32 32-bit size_t wraparound guard on 65536x65536 target dimensions (must stay finite, never wrap to 0!)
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

// 22. Verify Web Studio Security & Domain Boundary Guards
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

  // Truncated / corrupt blobs throw BEFORE touching WASM linear memory (0 corrupted canary bytes)
  const guard = ex.wasm_alloc(4096);
  new Uint8Array(ex.memory.buffer, guard, 4096).fill(0xA5);
  assert.throws(() => stampOverlayOnBlob(mkHdr(XTG, 552, 768, 69 * 768, 16), 2, 10, [0], { showProgressBar: true }));
  assert.throws(() => stampOverlayOnBlob(mkHdr([0x58, 0x58, 0x48, 0x00], 16, 16, 64, 64), 1, 5, [0], { showProgressBar: true }));
  assert.throws(() => decodePageBlobToGrayWasm(mkHdr(XTG, 16, 16, 32, 48)));
  assert.throws(() => renderCanvasToPageWasm(new Uint8Array(16), 552, 768, { bitDepth: 1, ditherMode: "floyd" }));
  const corrupt = new Uint8Array(ex.memory.buffer, guard, 4096).filter((v) => v !== 0xA5).length;
  ex.wasm_free(guard);
  assert.equal(corrupt, 0, `WASM canary corrupted (${corrupt} bytes)!`);

  // XTG rejected in XTCH volume; progressBarSkipCover=false stamps cover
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
  assert.ok(p0Bytes.some((v, i) => v !== b1[i]), "cover page 0 was not stamped when progressBarSkipCover=false");

  // decodePageBlobToGrayWasm rejects truncated/mismatched blobs & zip.js unescapes XML entities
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

  // Upright visualGray (768x552) with landscapeRotation=null stamps along bottom edge
  const vis = new Uint8Array(768 * 552).fill(255);
  const stVis = stampOverlayOnGray(vis, 768, 552, 1, 5, [0], {
    showProgressBar: true, showPageNumbers: false, barHeight: 4, bitDepth: 1, skipCover: true, landscapeRotation: null,
  });
  let botBlack = 0, leftBlack = 0;
  for (let x = 0; x < 768; x++) if (stVis[550 * 768 + x] === 0) botBlack++;
  for (let y = 0; y < 500; y++) if (stVis[y * 768 + 1] === 0) leftBlack++;
  assert.ok(botBlack > 100 && leftBlack === 0, `overlay bar misplaced (bot=${botBlack}, left=${leftBlack})`);

  // Diagonal neural masks emit 2 cleanly separated masked panels; identical boxes preserve [0, 1]
  const dw = 360, dh = 480;
  const diagGray = new Uint8Array(dw * dh).fill(255);
  const diagPm = new Uint8Array(2 * dw * dh);
  for (let y = 20; y < 460; y++) {
    for (let x = 20; x < 340; x++) {
      const border = y < 24 || y >= 456 || x < 24 || x >= 336;
      const signed = (x - 180) - (y - 240) * 0.25;
      const diagLine = Math.abs(signed);
      diagGray[y * dw + x] = diagLine < 6 ? 255 : (diagLine < 10 || border ? 10 : 150);
      if (signed <= -6) diagPm[y * dw + x] = 240;
      else if (signed >= 6) diagPm[dw * dh + y * dw + x] = 240;
    }
  }
  const detDiag = segmentMlMasksWasm(diagGray, dw, dh, {
    panelMasks: diagPm, panelConfs: new Float32Array([0.94, 0.94]),
    maskW: dw, maskH: dh, bgVal: 255, rtl: true,
  });
  assert.equal(detDiag.length, 2, `expected 2 diagonal panels, got ${detDiag.length}`);
  assert.ok(detDiag.some((r) => r.mask !== null), "diagonal panels must carry pixel-exact variational masks");
  assert.deepEqual(Array.from(orderPanelBoxesWasm([[100, 100, 300, 300], [100, 100, 300, 300]], true, 12)), [0, 1]);

  // Unbordered multi-line speech bubble not sliced on 6px inter-line gaps
  const bub = new Uint8Array(600 * 800).fill(255);
  for (let row = 0; row < 12; row++) {
    const y0 = 120 + row * 48;
    for (let y = y0; y < y0 + 40; y++) for (let x = 80; x < 520; x++) if ((x % 10) < 3) bub[y * 600 + x] = 20;
  }
  assert.equal(splitCleanGuttersWasm(bub, 600, 800, { rtl: true }).regions.length, 1);

  // 1.135 cover stays 1; 3-page foldout splits into 3; gammaLut matches round-half-even across all 256 entries
  assert.equal(splitSpreadSmart(new Uint8Array(1135 * 1000).fill(200), 1135, 1000, true).length, 1);
  assert.equal(splitSpreadSmart(new Uint8Array(2400 * 900).fill(255), 2400, 900, true).length, 3);
  const lut106 = gammaLut(1.06);
  for (let i = 0; i < 256; i++) {
    const exact = Math.pow(i / 255, 1.06) * 255;
    const f = Math.floor(exact), d = exact - f;
    const expected = d > 0.5 ? f + 1 : d < 0.5 ? f : ((f & 1) === 0 ? f : f + 1);
    assert.equal(lut106[i], Math.max(0, Math.min(255, expected)), `gammaLut mismatch at ${i}`);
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

  // 24. WASM memory-safety guards (dirty arena + invalid barHeight; 32-bit wrap count)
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

  // 25. WASM poly_xy_len cap & kp_audit_reading_order_u8 cap guards
  {
    const pList2 = ex.wasm_alloc(ex.kp_region_list_size());
    const pReg = ex.wasm_alloc(36);
    const pPoly = ex.wasm_alloc(48);
    new Int32Array(ex.memory.buffer, pReg, 9).set([0, 0, 32, 32, 0, 0x10000001, -1, 0, 0]);
    const rcWrapPoly = ex.kp_region_list_build(pList2, pReg, 1, pPoly, 0x20000002, 0, 0);
    assert.equal(rcWrapPoly, -1, "kp_region_list_build must reject 32-bit wrap poly_xy_len");
    ex.kp_region_list_free(pList2);
    ex.wasm_free(pPoly);
    ex.wasm_free(pReg);
    ex.wasm_free(pList2);

    const pBox = ex.wasm_alloc(16);
    const pInv = ex.wasm_alloc(4);
    const pMir = ex.wasm_alloc(4);
    const rcOrdCap = ex.kp_audit_reading_order_u8(pBox, 5000, 64, 64, 1, pInv, pMir);
    assert.equal(rcOrdCap, -1, "kp_audit_reading_order_u8 must reject n_boxes > 4096");
    ex.wasm_free(pMir);
    ex.wasm_free(pInv);
    ex.wasm_free(pBox);
  }
  assert.equal(ex.wasm_active_bytes(), 0, "WASM active bytes non-zero after security guards");

  // 26. WebNN/WebGPU/WASM Variational Neuro-Symbolic Engine (`segmentMlMasksWasm`, `hybridArbitrateWasm`, `letterboxRtmdetD1`)
  {
    const caps = probeBrowserAccelerators();
    assert.equal(typeof caps.webnn, "boolean");
    assert.equal(typeof caps.webgpu, "boolean");
    assert.equal(caps.wasmSimd, true);

    const mw = 400, mh = 600;
    const img = new Uint8Array(mw * mh).fill(255);
    const fillRect = (buf, bw, x0, y0, x1, y1, val) => {
      for (let y = y0; y < y1; y++) buf.fill(val, y * bw + x0, y * bw + x1);
    };
    const drawFrame = (x0, y0, x1, y1, fill) => {
      fillRect(img, mw, x0, y0, x1, y1, 15);
      fillRect(img, mw, x0 + 4, y0 + 4, x1 - 4, y1 - 4, fill);
    };
    drawFrame(24, 24, 376, 280, 175);
    drawFrame(24, 320, 376, 576, 165);
    // Protruding speech balloon owned by top panel overlapping bottom panel
    fillRect(img, mw, 70, 240, 160, 345, 12);
    fillRect(img, mw, 73, 243, 157, 342, 255);
    fillRect(img, mw, 92, 265, 138, 318, 18);
    // Wide gutter caption bar between the two rows
    fillRect(img, mw, 48, 290, 340, 306, 20);

    // Mirror image horizontally for bit-exact D1 verification
    const imgM = new Uint8Array(mw * mh);
    for (let y = 0; y < mh; y++) {
      for (let x = 0; x < mw; x++) imgM[y * mw + (mw - 1 - x)] = img[y * mw + x];
    }

    // 26a. Exact D1 symmetry of letterboxRtmdetD1 across all 3 BGR channels
    const lb1 = letterboxRtmdetD1(img, mw, mh);
    const lb2 = letterboxRtmdetD1(imgM, mw, mh);
    assert.equal(lb1.nw, lb2.nw);
    assert.equal(lb1.nh, lb2.nh);
    assert.equal(lb1.px, lb2.px);
    assert.equal(lb1.py, lb2.py);
    const plane = 960 * 960;
    for (let c = 0; c < 3; c++) {
      const off = c * plane;
      for (let y = lb1.py; y < lb1.py + lb1.nh; y += 7) {
        for (let x = lb1.px; x < lb1.px + lb1.nw; x += 5) {
          const mx = 959 - x;
          assert.equal(lb1.tensor[off + y * 960 + x], lb2.tensor[off + y * 960 + mx], `letterboxRtmdetD1 D1 mismatch c=${c} (${x},${y})`);
        }
      }
    }

    // 26b. segmentMlMasksWasm + hybridArbitrateWasm exact D1 & 0-defect arbitration
    const pm = new Uint8Array(2 * mw * mh);
    fillRect(pm.subarray(0, mw * mh), mw, 24, 24, 376, 282, 240);
    fillRect(pm.subarray(mw * mh, 2 * mw * mh), mw, 24, 318, 376, 576, 240);
    const bm = new Uint8Array(mw * mh);
    fillRect(bm, mw, 70, 240, 160, 345, 240);
    const tb = new Int32Array([48, 290, 340, 306]);

    const pmM = new Uint8Array(2 * mw * mh);
    fillRect(pmM.subarray(0, mw * mh), mw, mw - 376, 24, mw - 24, 282, 240);
    fillRect(pmM.subarray(mw * mh, 2 * mw * mh), mw, mw - 376, 318, mw - 24, 576, 240);
    const bmM = new Uint8Array(mw * mh);
    fillRect(bmM, mw, mw - 160, 240, mw - 70, 345, 240);
    const tbM = new Int32Array([mw - 340, 290, mw - 48, 306]);

    const r1 = segmentMlMasksWasm(img, mw, mh, {
      panelMasks: pm, panelConfs: new Float32Array([0.94, 0.92]),
      balloonMasks: bm, balloonConfs: new Float32Array([0.91]),
      textBoxes: tb, maskW: mw, maskH: mh, bgVal: 255, rtl: true,
    });
    const r2 = segmentMlMasksWasm(imgM, mw, mh, {
      panelMasks: pmM, panelConfs: new Float32Array([0.94, 0.92]),
      balloonMasks: bmM, balloonConfs: new Float32Array([0.91]),
      textBoxes: tbM, maskW: mw, maskH: mh, bgVal: 255, rtl: false,
    });
    assert.equal(r1.length, 2, `segmentMlMasksWasm expected 2 panels, got ${r1.length}`);
    assert.equal(r2.length, 2);
    for (let i = 0; i < 2; i++) {
      assert.equal(r2[i].box[0], mw - r1[i].box[2], `D1 x0 mismatch panel ${i}`);
      assert.equal(r2[i].box[2], mw - r1[i].box[0], `D1 x1 mismatch panel ${i}`);
      assert.equal(r2[i].box[1], r1[i].box[1], `D1 y0 mismatch panel ${i}`);
      assert.equal(r2[i].box[3], r1[i].box[3], `D1 y1 mismatch panel ${i}`);
      assert.equal(Boolean(r1[i].mask), Boolean(r2[i].mask));
      if (r1[i].mask && r2[i].mask) {
        const bw = r1[i].box[2] - r1[i].box[0], bh = r1[i].box[3] - r1[i].box[1];
        for (let y = 0; y < bh; y++) {
          for (let x = 0; x < bw; x++) {
            assert.equal(r1[i].mask[y * bw + x], r2[i].mask[y * bw + (bw - 1 - x)], `D1 mask mismatch p=${i} (${x},${y})`);
          }
        }
      }
    }
    const arbClean = hybridArbitrateWasm(img, mw, mh, r1, 255, { rtl: true, targetW: 552, targetH: 768 });
    assert.equal(arbClean.regions.length, 2, `hybridArbitrateWasm should keep clean 2-panel ML output, got ${arbClean.regions.length}`);
    // On balloon+caption-blocked gutter without ML masks, clean-gutter prior safely abstains (1 whole region, 0 bubble bisection!)
    const arbBlocked = hybridArbitrateWasm(img, mw, mh, [], 255, { rtl: true, targetW: 552, targetH: 768 });
    assert.equal(arbBlocked.regions.length, 1, `hybridArbitrateWasm must abstain safely on balloon-blocked gutter without ML masks, got ${arbBlocked.regions.length}`);
    // On an unobstructed clean-gutter 2-panel page without ML masks, clean-gutter prior rescues BOTH panels!
    const clean2 = new Uint8Array(mw * mh).fill(255);
    fillRect(clean2, mw, 24, 24, 376, 280, 15);
    fillRect(clean2, mw, 28, 28, 372, 276, 175);
    fillRect(clean2, mw, 24, 320, 376, 576, 15);
    fillRect(clean2, mw, 28, 324, 372, 572, 165);
    const arbRescue = hybridArbitrateWasm(clean2, mw, mh, [], 255, { rtl: true, targetW: 552, targetH: 768 });
    assert.equal(arbRescue.regions.length, 2, `hybridArbitrateWasm should rescue clean-gutter 2-panel page, got ${arbRescue.regions.length}`);
    assert.equal(ex.wasm_active_bytes(), 0, "Hybrid WASM wrappers leaked memory!");
  }

  // 27. Non-dyadic letterbox exact C11/JS parity, pure-JS SHA-256 NIST vector, resetMlSession,
  //     truncated WASM buffer RangeError guards, and ZIP64 archive round-trip safety
  {
    const dims = [
      [800, 1150],
      [1000, 1400],
      [600, 900],
      [400, 600],
      [1200, 800],
    ];
    for (const [dw, dh] of dims) {
      const g = new Uint8Array(dw * dh);
      const gm = new Uint8Array(dw * dh);
      for (let y = 0; y < dh; y++) {
        for (let x = 0; x < dw; x++) {
          const v = ((x * 7 + y * 13) ^ (x >> 2)) & 255;
          g[y * dw + x] = v;
          gm[y * dw + (dw - 1 - x)] = v;
        }
      }
      const a = letterboxRtmdetD1(g, dw, dh);
      const b = letterboxRtmdetD1(gm, dw, dh);
      // Native C11 parity: 16-px floor after round-half-to-even scaling
      const scale = Math.min(960 / dw, 960 / dh);
      const roundEven = (v) => {
        const f = Math.floor(v), d = v - f;
        if (d > 0.5) return f + 1;
        if (d < 0.5) return f;
        return (f & 1) ? f + 1 : f;
      };
      const expNw = Math.max(16, Math.floor(roundEven(dw * scale) / 16) * 16);
      const expNh = Math.max(16, Math.floor(roundEven(dh * scale) / 16) * 16);
      assert.equal(a.nw, expNw, `letterbox nw mismatch on ${dw}x${dh}: got ${a.nw} exp ${expNw}`);
      assert.equal(a.nh, expNh, `letterbox nh mismatch on ${dw}x${dh}: got ${a.nh} exp ${expNh}`);
      assert.equal(a.nw % 16, 0);
      assert.equal(a.nh % 16, 0);
      assert.equal(a.px, Math.floor((960 - expNw) / 2));
      assert.equal(a.py, Math.floor((960 - expNh) / 2));
      // Bit-exact D1 horizontal mirror symmetry on every non-dyadic size!
      for (let y = a.py; y < a.py + a.nh; y += 11) {
        for (let x = a.px; x < a.px + a.nw; x += 9) {
          assert.equal(a.tensor[y * 960 + x], b.tensor[y * 960 + (959 - x)], `non-dyadic D1 drift ${dw}x${dh} (${x},${y})`);
        }
      }
    }

    // Pure-JS FIPS-180-4 SHA-256 NIST vector ("abc")
    assert.equal(
      sha256PureJsHex(new TextEncoder().encode("abc")),
      "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    );
    resetMlSession();
    assert.equal(getActiveMlProvider(), null);

    // Truncated TypedArray must throw RangeError across wasm.js wrappers (never OOB read/leak!)
    const tiny = new Uint8Array(10);
    assert.throws(() => splitCleanGuttersWasm(tiny, 64, 64), RangeError);
    assert.throws(() => resizeU8Wasm(tiny, 64, 64, 32, 32), RangeError);
    assert.throws(() => ccLabelU8Wasm(tiny, 64, 64, 16), RangeError);
    assert.throws(() => descreenHalftoneU8Wasm(tiny, 64, 64), RangeError);
    assert.throws(() => flatFieldSpineU8Wasm(tiny, 64, 64), RangeError);
    assert.throws(() => rotateSmallAngleU8Wasm(tiny, 64, 64, 1.0, 255), RangeError);
    assert.throws(() => renderCanvasToPageWasm(tiny, 64, 64, { width: 64, height: 64, bitDepth: 1 }), RangeError);
    assert.throws(() => boxProjectU8Wasm(tiny, tiny, 64, 64, 0, 0, 64, 64), RangeError);
    assert.throws(() => ccFindBboxesSubboxDsWasm(tiny, 64, 64, 0, 0, 64, 64, 1, 2, 4, 8), RangeError);
    assert.throws(() => estimatePanelMinScalesWasm(tiny, 64, 64, [[0, 0, 64, 64]], 1.0, 2.0, 9.5), RangeError);
    assert.throws(() => composeScreenWasm(tiny, 64, 64, [{ box: [0, 0, 64, 64], poly: null, mask: null }], 0, 1, [1.0], 1, true, 64, 64, 4, 255, 0, [0, 0, 0, 0], false), RangeError);
    assert.equal(ex.wasm_active_bytes(), 0, "Truncated buffer RangeError leaked WASM memory!");

    // 28. Per-slice background inference in landscape_halves (matching native C11) & page_worker rotation parity
    {
      const lw = 600, lh = 1200;
      const dual = new Uint8Array(lw * lh).fill(255);
      // Top half bright white with dark frame; bottom half dark-bg flashback with dark outer surround
      for (let y = 30; y < 520; y++) {
        for (let x = 30; x < 570; x++) {
          if (x < 34 || x >= 566 || y < 34 || y >= 516) dual[y * lw + x] = 15;
          else if (x > 120 && x < 480 && y > 120 && y < 440) dual[y * lw + x] = 180;
        }
      }
      for (let y = 560; y < 1200; y++) dual.fill(10, y * lw, (y + 1) * lw);
      // Corner pins inside the dark half keep the dark outer surround inside the trimmed bottom slice
      for (let y = 575; y < 595; y++) dual.fill(230, y * lw + 16, y * lw + 36);
      for (let y = 1165; y < 1185; y++) dual.fill(230, y * lw + 564, y * lw + 584);
      for (let y = 640; y < 860; y++) dual.fill(160, y * lw + 80, y * lw + 520);
      for (let y = 900; y < 1120; y++) dual.fill(160, y * lw + 80, y * lw + 520);
      const lres = processSourceImageToCanvases(dual, lw, lh, {
        width: 480, height: 800, bitDepth: 1, layoutMode: "landscape_halves",
        rtl: true, splitSpreads: false, prunePageNumbers: false, skipBlankPages: false,
        marginPad: 4, bezelInsets: [0, 0, 0, 0], progressBar: false, pageNumbers: false,
      });
      assert.ok(lres.screens.length >= 2, `landscape_halves expected >=2 screens, got ${lres.screens.length}`);
      // Top half corner filled with white (255), bottom half corner filled with black (0)
      assert.equal(lres.screens[0].gray[0], 255, "top half canvas corner should use white slice bg");
      assert.equal(lres.screens[lres.screens.length - 1].gray[0], 0, "bottom half canvas corner should use dark slice bg");

      // Verify page_worker.js mirrors worker.js post-dither landscape rotation contract
      const pwSrc = fs.readFileSync(path.join(root, "web/src/page_worker.js"), "utf8");
      assert.ok(pwSrc.includes("scr.visualGray") && pwSrc.includes("landRot"), "page_worker.js must mirror worker.js post-dither landscape rotation");
    }

    // ZIP64 archive parsing: synthesize valid stored entry with ZIP64 extra field (tag 0x0001) + real CRC-32
    const calcCrc32 = (u8) => {
      let c = 0xffffffff;
      for (let i = 0; i < u8.length; i++) {
        c ^= u8[i];
        for (let b = 0; b < 8; b++) c = (c >>> 1) ^ (0xedb88320 & -(c & 1));
      }
      return (c ^ 0xffffffff) >>> 0;
    };
    const payload = new TextEncoder().encode("zip64-hello-komapress");
    const payloadCrc = calcCrc32(payload);
    const nameBytes = new TextEncoder().encode("001.txt");
    const lfhLen = 30 + nameBytes.length;
    const z64Extra = new Uint8Array(4 + 24);
    const z64dv = new DataView(z64Extra.buffer);
    z64dv.setUint16(0, 0x0001, true);
    z64dv.setUint16(2, 24, true);
    z64dv.setBigUint64(4, BigInt(payload.length), true);
    z64dv.setBigUint64(12, BigInt(payload.length), true);
    z64dv.setBigUint64(20, 0n, true);
    const cdOff = lfhLen + payload.length;
    const cdLen = 46 + nameBytes.length + z64Extra.length;
    const z64EocdOff = cdOff + cdLen;
    const z64LocOff = z64EocdOff + 56;
    const eocdOff = z64LocOff + 20;
    const z64Buf = new Uint8Array(eocdOff + 22);
    const dv = new DataView(z64Buf.buffer);
    // LFH
    dv.setUint32(0, 0x04034b50, true);
    dv.setUint16(4, 45, true);
    dv.setUint32(14, payloadCrc, true);
    dv.setUint32(18, payload.length, true);
    dv.setUint32(22, payload.length, true);
    dv.setUint16(26, nameBytes.length, true);
    z64Buf.set(nameBytes, 30);
    z64Buf.set(payload, lfhLen);
    // CDH with 0xFFFFFFFF sentinels resolved via ZIP64 extra field
    dv.setUint32(cdOff + 0, 0x02014b50, true);
    dv.setUint16(cdOff + 4, 45, true);
    dv.setUint16(cdOff + 6, 45, true);
    dv.setUint32(cdOff + 16, payloadCrc, true);
    dv.setUint32(cdOff + 20, 0xFFFFFFFF, true);
    dv.setUint32(cdOff + 24, 0xFFFFFFFF, true);
    dv.setUint16(cdOff + 28, nameBytes.length, true);
    dv.setUint16(cdOff + 30, z64Extra.length, true);
    dv.setUint32(cdOff + 42, 0xFFFFFFFF, true);
    z64Buf.set(nameBytes, cdOff + 46);
    z64Buf.set(z64Extra, cdOff + 46 + nameBytes.length);
    // ZIP64 EOCD
    dv.setUint32(z64EocdOff + 0, 0x06064b50, true);
    dv.setBigUint64(z64EocdOff + 4, 44n, true);
    dv.setBigUint64(z64EocdOff + 24, 1n, true);
    dv.setBigUint64(z64EocdOff + 32, 1n, true);
    dv.setBigUint64(z64EocdOff + 40, BigInt(cdLen), true);
    dv.setBigUint64(z64EocdOff + 48, BigInt(cdOff), true);
    // ZIP64 EOCD Locator
    dv.setUint32(z64LocOff + 0, 0x07064b50, true);
    dv.setBigUint64(z64LocOff + 8, BigInt(z64EocdOff), true);
    dv.setUint32(z64LocOff + 16, 1, true);
    // Standard EOCD with 0xFFFF / 0xFFFFFFFF sentinels
    dv.setUint32(eocdOff + 0, 0x06054b50, true);
    dv.setUint16(eocdOff + 8, 0xFFFF, true);
    dv.setUint16(eocdOff + 10, 0xFFFF, true);
    dv.setUint32(eocdOff + 12, 0xFFFFFFFF, true);
    dv.setUint32(eocdOff + 16, 0xFFFFFFFF, true);
    const z64Read = openZip(z64Buf.buffer);
    assert.equal(new TextDecoder().decode(await z64Read.get("001.txt").readBytes()), "zip64-hello-komapress");

    // ZIP CRC-32 mismatch rejection + encrypted entry skipping + method-0 size mismatch guard
    const zBadCrc = z64Buf.slice();
    new DataView(zBadCrc.buffer).setUint32(cdOff + 16, (payloadCrc ^ 0xdeadbeef) >>> 0, true);
    await assert.rejects(() => openZip(zBadCrc.buffer).get("001.txt").readBytes(), /CRC-32/i);
    const zEnc = z64Buf.slice();
    new DataView(zEnc.buffer).setUint16(cdOff + 8, 1, true); // bit 0 = encrypted
    assert.equal(openZip(zEnc.buffer).size, 0, "Encrypted ZIP entries must be skipped safely");

    // 29. rasterizePolyU8Wasm integer/vertex validation, 4px borderRingMedian parity,
    //     exact double polygon vertex preservation, & orderRegionsWasm roundHalfEven parity
    {
      assert.throws(() => rasterizePolyU8Wasm([[0, 0], [10, 0], [10, 10]], 0, 0, 1.5, 10), RangeError);
      assert.throws(() => rasterizePolyU8Wasm([[0, 0], [10, 0]], 0, 0, 10, 10), RangeError);
      assert.throws(() => rasterizePolyU8Wasm([[0, 0], [10, 0], [10, 10]], 0, 0, 0, 10), RangeError);

      // 1px black scanner rim on a 400x600 white page -> 4px borderRingMedian MUST infer white (255), matching C11!
      const rw = 400, rh = 600;
      const rim = new Uint8Array(rw * rh).fill(255);
      for (let x = 0; x < rw; x++) { rim[x] = 0; rim[(rh - 1) * rw + x] = 0; }
      for (let y = 0; y < rh; y++) { rim[y * rw] = 0; rim[y * rw + rw - 1] = 0; }
      for (let y = 40; y < 560; y++) {
        for (let x = 40; x < 360; x++) {
          if (x < 44 || x >= 356 || y < 44 || y >= 556) rim[y * rw + x] = 15;
          else rim[y * rw + x] = 175;
        }
      }
      const rimRes = processSourceImageToCanvases(rim, rw, rh, {
        width: 480, height: 800, bitDepth: 1, layoutMode: "whole",
        rtl: true, splitSpreads: false, prunePageNumbers: false, skipBlankPages: false,
        marginPad: 4, bezelInsets: [0, 0, 0, 0], progressBar: false, pageNumbers: false,
      });
      assert.equal(rimRes.screens[0].gray[0], 255, "borderRingMedian 4px ring must classify 1px black rim page as white");

      // Fractional double polygon coordinates rasterize deterministically without truncation
      const fracPoly = [[2.25, 2.5], [29.75, 2.5], [25.5, 29.25], [6.25, 29.25]];
      const fracMask = rasterizePolyU8Wasm(fracPoly, 0, 0, 32, 32);
      assert.equal(fracMask[16 * 32 + 16], 255, "Interior of fractional polygon must be rasterized=255");
      assert.equal(fracMask[0], 0, "Exterior of fractional polygon must be rasterized=0");

      // Top-seam straddling inset precedes bottom full-bleed panel in WASM orderRegions parity with C11
      const ordSeam = orderRegions([
        { box: [0, 850, 998, 1600] },
        { box: [254, 846, 466, 1086] },
      ], true);
      assert.equal(ordSeam[0].box[1], 846, "WASM orderRegions must put top-seam inset before bottom full-bleed");

      // 30. Exact numeric gammaLut keying, orderRegions page-dim tolerance, bezel overflow reset & Float32 letterbox parity
      const lutA = gammaLut(1.1001);
      const lutB = gammaLut(1.1004);
      assert.notStrictEqual(lutA, lutB, "gammaLut must key exact numeric gamma without rounding collision");
      const ordCol = orderRegions([
        { box: [800, 0, 2000, 1500] },
        { box: [0, 0, 824, 1000] },
        { box: [800, 1300, 865, 1900] },
      ], true, 2000, 2000);
      assert.deepEqual(ordCol.map((r) => r.box[0]), [800, 0, 800], "orderRegions(pageW, pageH) must preserve tolerance overlap guard");

      // Overflowing bezel inset pair resets to full target width (no 1px horizontal smudge)
      const bzSrc = new Uint8Array(600 * 800).fill(255);
      for (let y = 40; y < 760; y++) bzSrc.fill(100, y * 600 + 40, y * 600 + 560);
      const bzRes = processSourceImageToCanvases(bzSrc, 600, 800, {
        width: 480, height: 800, bitDepth: 1, layoutMode: "whole",
        rtl: true, splitSpreads: false, prunePageNumbers: false, skipBlankPages: false,
        marginPad: 4, bezelSafeArea: true, bezelInsets: [0, 300, 0, 300],
        progressBar: false, pageNumbers: false,
      });
      let bzDarkCols = 0;
      for (let x = 80; x < 400; x++) {
        let cd = 0;
        for (let y = 40; y < 760; y++) if (bzRes.screens[0].gray[y * 480 + x] < 200) cd++;
        if (cd >= 20) bzDarkCols++;
      }
      assert.ok(bzDarkCols >= 200, `Overflowing bezel inset pair collapsed horizontal layout (${bzDarkCols} dark cols)`);

      // Float32 RTMDet letterbox tensor parity against exact IEEE-754 float32 formula
      const lbGray = new Uint8Array(120 * 160);
      for (let i = 0; i < lbGray.length; i++) lbGray[i] = (i * 37 + 13) & 255;
      const lb = letterboxRtmdetD1(lbGray, 120, 160);
      const mean0 = Math.fround(103.53), inv0 = Math.fround(1.0 / 57.375);
      const padExpected = Math.fround((Math.fround(114.0) - mean0) * inv0);
      assert.equal(lb.tensor[0], padExpected, "letterboxRtmdetD1 padding value must match exact C11 Float32");

      // 31. D1 mirror-invariant default orderRegions, strict gammaLut validation + cache reset,
      //     non-wrapping 32-bit bezel insets, and post-folio-prune blank page skip parity
      const asymW = 1000;
      const asymBoxes = [
        { box: [40, 20, 260, 420] },
        { box: [280, 20, 500, 420] },
        { box: [40, 440, 500, 820] },
      ];
      const asymMirror = asymBoxes.map((r) => ({ box: [asymW - r.box[2], r.box[1], asymW - r.box[0], r.box[3]] }));
      const oRtl = orderRegions(asymBoxes, true);
      const oLtr = orderRegions(asymMirror, false);
      assert.deepEqual(
        oRtl.map((r) => [asymW - r.box[2], r.box[1], asymW - r.box[0], r.box[3]]),
        oLtr.map((r) => r.box),
        "orderRegions with default pageW=0,pageH=0 must be exact D1 mirror-invariant"
      );

      for (const badG of [0, -0, -1.5, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
        assert.throws(() => gammaLut(badG), RangeError, `gammaLut(${badG}) must throw RangeError`);
      }
      const rotHuge = rotateInsetsForLandscapeWasm([0x100000064, 0, 0, 0], "cw");
      assert.equal(rotHuge[3], 0x7fffffff, "Huge bezel inset must saturate instead of wrapping 32-bit bitwise");
      const wrapRes = processSourceImageToCanvases(bzSrc, 600, 800, {
        width: 480, height: 800, bitDepth: 1, layoutMode: "whole",
        rtl: true, splitSpreads: false, prunePageNumbers: false, skipBlankPages: false,
        marginPad: 4, bezelSafeArea: true, bezelInsets: [0, 0x100000064, 0, 0],
        progressBar: false, pageNumbers: false,
      });
      let wrapDarkCols = 0;
      for (let x = 80; x < 400; x++) {
        let cd = 0;
        for (let y = 40; y < 760; y++) if (wrapRes.screens[0].gray[y * 480 + x] < 200) cd++;
        if (cd >= 20) wrapDarkCols++;
      }
      assert.ok(wrapDarkCols >= 200, "Huge bezel inset > 2^31 must reset safely rather than wrapping to 100px");

      // Post-folio-prune blank page skip parity with C11 kp_pipeline.c
      const folioOnly = new Uint8Array(600 * 800).fill(255);
      for (let y = 770; y < 786; y++) {
        folioOnly.fill(15, y * 600 + 290, y * 600 + 295);
        folioOnly.fill(15, y * 600 + 302, y * 600 + 310);
      }
      const folioRes = processSourceImageToCanvases(folioOnly, 600, 800, {
        width: 480, height: 800, bitDepth: 1, layoutMode: "whole",
        rtl: true, splitSpreads: false, prunePageNumbers: true, skipBlankPages: true,
        flatFieldIllumination: false, marginPad: 4, progressBar: false, pageNumbers: false,
      });
      assert.equal(folioRes.blanksPruned, 1, "Page made blank by folio pruning must be skipped");
      assert.equal(folioRes.screens.length, 0, "Blank page must emit 0 screens");

      // 32. Outer-margin 90-degree rotated footnote extraction, orientation, word reflow & card composition
      {
        const mnW = 1200, mnH = 1700;
        const mnImg = new Uint8Array(mnW * mnH).fill(255);
        const drawPanel = (x0, y0, x1, y1) => {
          for (let y = y0; y < y1; y++) mnImg.fill(15, y * mnW + x0, y * mnW + x1);
          for (let y = y0 + 4; y < y1 - 4; y++) mnImg.fill(210, y * mnW + x0 + 4, y * mnW + x1 - 4);
        };
        drawPanel(130, 60, 610, 800);
        drawPanel(640, 60, 1120, 800);
        drawPanel(130, 840, 610, 1620);
        drawPanel(640, 840, 1120, 1620);
        // Build crisp upright uppercase text ("ERFLBDP EFRBLDP ...") and rotate 90 CCW into left outer margin
        const txt = "ERFLBDP EFRBLDP ERFLBDP EFRBLDP ERFLBDP EFRBLDP";
        const hw = txt.length * 13 + 8, hh = 20;
        const hb = new Uint8Array(hw * hh).fill(255);
        for (let i = 0; i < txt.length; i++) {
          const ch = txt[i];
          if (ch === " ") continue;
          const gx = 4 + i * 13, gy = 2;
          for (let y = 0; y < 16; y++) hb.fill(15, (gy + y) * hw + gx, (gy + y) * hw + gx + 2);
          if ("EFPRBD".includes(ch)) for (let y = 0; y < 2; y++) hb.fill(15, (gy + y) * hw + gx, (gy + y) * hw + gx + 9);
          if ("EFPRB".includes(ch)) for (let y = 7; y < 9; y++) hb.fill(15, (gy + y) * hw + gx, (gy + y) * hw + gx + 8);
          if ("ELBD".includes(ch)) for (let y = 14; y < 16; y++) hb.fill(15, (gy + y) * hw + gx, (gy + y) * hw + gx + 9);
          if ("PRB".includes(ch)) for (let y = 0; y < 9; y++) hb.fill(15, (gy + y) * hw + gx + 8, (gy + y) * hw + gx + 10);
          if ("BD".includes(ch)) for (let y = ch === "B" ? 7 : 2; y < 15; y++) hb.fill(15, (gy + y) * hw + gx + 8, (gy + y) * hw + gx + 10);
        }
        // Rotate 90 CCW: (x, y) -> (y, hw - 1 - x) into dst (hh x hw) at (80, 480)
        for (let y = 0; y < hh; y++) {
          for (let x = 0; x < hw; x++) {
            const v = hb[y * hw + x];
            if (v < 250) mnImg[(480 + (hw - 1 - x)) * mnW + (80 + y)] = v;
          }
        }
        const ext = extractMarginNotesU8Wasm(mnImg, mnW, mnH, 4);
        assert.equal(ext.notes.length, 1, `WASM must extract 1 left-margin 90-CCW footnote, got ${ext.notes.length}`);
        assert.equal(ext.notes[0].side, 0, "Expected left margin (side=0)");
        assert.equal(ext.notes[0].rotDir, 1, "Expected CW restoration (rotDir=1) for 90-CCW footnote");
        const card = composeMarginNoteScreenWasm(mnImg, mnW, mnH, ext.notes[0], 552, 768, 255, 20, [24, 8, 16, 8]);
        let cardInk = 0;
        for (let i = 0; i < card.length; i++) if (card[i] < 180) cardInk++;
        assert.ok(cardInk > 1000 && cardInk < 120000, `Unexpected margin-note card ink: ${cardInk}`);
        const e2eNote = processSourceImageToCanvases(mnImg, mnW, mnH, {
          width: 552, height: 768, bitDepth: 1, layoutMode: "smart_panels",
          rtl: true, splitSpreads: false, prunePageNumbers: false, skipBlankPages: false,
          flatFieldIllumination: false, marginPad: 2, bezelSafeArea: true, bezelInsets: [24, 8, 16, 8],
          progressBar: true, pageNumbers: true,
        });
        assert.ok(e2eNote.screens.length >= 2, `Expected panel screen(s) + note card, got ${e2eNote.screens.length}`);

        // Tiny-viewport margin-note composition must never trap / OOB inside WASM linear memory
        const tinySrc = new Uint8Array(200 * 200).fill(255);
        for (let y = 20; y < 180; y++) tinySrc.fill(20, y * 200 + 20, y * 200 + 180);
        const tinyCard = composeMarginNoteScreenWasm(tinySrc, 200, 200, { x0: 20, y0: 20, x1: 180, y1: 180, rotDir: 0 }, 20, 20, 255, 0, [0, 0, 0, 0]);
        assert.equal(tinyCard.length, 400);
        const insetCard = composeMarginNoteScreenWasm(tinySrc, 200, 200, { x0: 20, y0: 20, x1: 180, y1: 180, rotDir: 1 }, 40, 40, 255, 0, [12, 12, 12, 12]);
        assert.equal(insetCard.length, 1600);
        assert.equal(insetCard[0], 255);
      }

      // 33. Bit-exact Native C11 CLI vs WebAssembly SIMD128 page-rendering parity check (when ./build/komapress exists)
      const cliBin = path.join(root, "build/komapress");
      if (fs.existsSync(cliBin)) {
        const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "kp_wasm_cli_parity_"));
        try {
          const pw = 600, ph = 840;
          const pGray = new Uint8Array(pw * ph).fill(255);
          for (let y = 40; y < 380; y++) {
            for (let x = 40; x < 560; x++) {
              pGray[y * pw + x] = (x < 44 || x >= 556 || y < 44 || y >= 376) ? 15 : ((x + y) & 127) + 80;
            }
          }
          for (let y = 440; y < 800; y++) {
            for (let x = 40; x < 560; x++) {
              pGray[y * pw + x] = (x < 44 || x >= 556 || y < 444 || y >= 796) ? 15 : 165;
            }
          }
          const pgmPath = path.join(tmpDir, "001.pgm");
          const outXtc = path.join(tmpDir, "native.xtc");
          const hdr = Buffer.from(`P5\n${pw} ${ph}\n255\n`, "ascii");
          fs.writeFileSync(pgmPath, Buffer.concat([hdr, Buffer.from(pGray)]));
          execFileSync(cliBin, [
            "encode", tmpDir, "-o", outXtc,
            "--width", "480", "--height", "800",
            "--bit-depth", "1", "--dither", "hybrid_ostro", "--layout", "whole",
            "--no-descreen", "--no-flat-field", "--no-contrast-color",
            "--workers", "1",
          ], { stdio: "ignore" });
          const xtcBytes = fs.readFileSync(outXtc);
          const xdv = new DataView(xtcBytes.buffer, xtcBytes.byteOffset, xtcBytes.byteLength);
          const idxOff = Number(xdv.getBigUint64(24, true));
          const pageOff = Number(xdv.getBigUint64(idxOff, true));
          const pageSz = xdv.getUint32(idxOff + 8, true);
          const nativeBlob = new Uint8Array(xtcBytes.buffer, xtcBytes.byteOffset + pageOff, pageSz);

          const wasmRes = processSourceImageToCanvases(pGray, pw, ph, {
            width: 480, height: 800, bitDepth: 1, ditherMode: "hybrid_ostro", layoutMode: "whole",
            rtl: true, splitSpreads: true, spreadMode: "split",
            prunePageNumbers: true, skipBlankPages: false, deskew: true,
            descreenHalftones: false, flatFieldIllumination: false, contrastPreservingColor: false,
            marginPad: 2, bezelSafeArea: false, bezelInsets: [0, 0, 0, 0],
            progressBar: false, pageNumbers: false,
          });
          assert.equal(wasmRes.screens.length, 1);
          const { blob: wasmBlob } = renderCanvasToPageWasm(wasmRes.screens[0].gray, 480, 800, {
            width: 480, height: 800, bitDepth: 1, ditherMode: "hybrid_ostro", gamma: 1.06, ditherStrength: 0.94,
          });
          assert.equal(Buffer.compare(Buffer.from(nativeBlob), Buffer.from(wasmBlob)), 0,
            "Native C11 CLI and WebAssembly SIMD128 MUST emit bit-for-bit identical XTG page blobs!");
        } finally {
          fs.rmSync(tmpDir, { recursive: true, force: true });
        }
      }

      // 34. Universal 2D composite (layout=4) & grid_top2/grid_bot2 (layout=5/6) WASM packing + composition parity
      {
        const diagRegs = [
          { box: [540, 520, 1000, 1380], polygon: null, mask: null },
          { box: [0, 520, 520, 910], polygon: null, mask: null },
          { box: [0, 825, 520, 1380], polygon: null, mask: null },
        ];
        const packedDiag = packUprightDpWasm(diagRegs, 1000, 1400, {
          width: 552, height: 768, rtl: true, panelGap: 12, targetZoom: 1.48, maxZoom: 2.45, minSoloRatio: 0.61,
        });
        assert.equal(packedDiag.length, 2);
        assert.equal(packedDiag[1].layout, "composite");
        assert.equal(packedDiag[1].regions.length, 2);

        const row3Regs = [
          { box: [680, 20, 980, 470], polygon: null, mask: null },
          { box: [350, 20, 650, 470], polygon: null, mask: null },
          { box: [20, 20, 320, 470], polygon: null, mask: null },
          { box: [20, 520, 980, 1380], polygon: null, mask: null },
        ];
        const packedPw = packUprightDpWasm(row3Regs, 1000, 1400, {
          width: 1236, height: 1648, rtl: true, panelGap: 10, targetZoom: 1.32, maxZoom: 2.15, minSoloRatio: 0.56,
        });
        assert.equal(packedPw.length, 2);
        assert.equal(packedPw[0].layout, "grid_top2");
        assert.equal(packedPw[0].regions.length, 3);

        const gSrc = new Uint8Array(1000 * 500).fill(255);
        for (let y = 20; y < 470; y++) {
          gSrc.fill(30, y * 1000 + 680, y * 1000 + 980);
          gSrc.fill(110, y * 1000 + 350, y * 1000 + 650);
          gSrc.fill(190, y * 1000 + 20, y * 1000 + 320);
        }
        const gScreen = {
          regions: row3Regs.slice(0, 3),
          layout: "grid_top2",
          scales: [0.8, 0.8, 0.8],
        };
        const gCv = composeScreenWasm(gSrc, 1000, 500, gScreen, 552, 768, 255, 12, true, 0, [24, 8, 16, 8], false);
        assert.ok(gCv[160 * 552 + 150] >= 100 && gCv[160 * 552 + 150] <= 120, "WASM grid_top2 RTL top-left must be P1");
        assert.ok(gCv[160 * 552 + 400] <= 40, "WASM grid_top2 RTL top-right must be P0");
        assert.ok(gCv[550 * 552 + 276] >= 180 && gCv[550 * 552 + 276] <= 200, "WASM grid_top2 RTL bottom must be P2");
      }

      // 35. trimMargins().box + vertical footnote placement with large top margin (C11 <-> WASM parity)
      {
        const tmW = 840, tmH = 2000;
        const tmImg = new Uint8Array(tmW * tmH).fill(255);
        // Large 460px blank top margin (trimY0 ~ 458):
        //   Panel 0 [240..780, 460..1160] (540x700, trimmed y=[2..702], dark fill 85)
        //   Panel 1 [240..780, 1240..1940] (540x700, trimmed y=[782..1482], light fill 175)
        // Without subtracting trimY0, a footnote at raw y=[800..1080] (strictly beside Panel 0!)
        // falsely overlaps Panel 1 [782..1482] and is misplaced at Screen 2 instead of Screen 1!
        for (let y = 460; y < 1160; y++) {
          for (let x = 240; x < 780; x++) {
            tmImg[y * tmW + x] = (x < 246 || x >= 774 || y < 466 || y >= 1154) ? 15 : 85;
          }
        }
        for (let y = 1240; y < 1940; y++) {
          for (let x = 240; x < 780; x++) {
            tmImg[y * tmW + x] = (x < 246 || x >= 774 || y < 1246 || y >= 1934) ? 15 : 175;
          }
        }
        // Place a 90-CCW rotated vertical footnote (>=16 glyphs, >=280px tall, >=65% vertical occupancy)
        // strictly inside outer_w (0..118) and strictly beside Panel 0 (raw y in [700..1060], x in [40..66])
        const hw = 360, hh = 26;
        const hb = new Uint8Array(hw * hh).fill(255);
        for (let ci = 0; ci < 24; ci++) {
          const gx = 8 + ci * 14, gy = 5;
          for (let y = 0; y < 16; y++) hb.fill(15, (gy + y) * hw + gx, (gy + y) * hw + gx + 2);
          for (let y = 0; y < 2; y++) hb.fill(15, (gy + y) * hw + gx, (gy + y) * hw + gx + 11);
          for (let y = 7; y < 9; y++) hb.fill(15, (gy + y) * hw + gx, (gy + y) * hw + gx + 10);
          for (let y = 14; y < 16; y++) hb.fill(15, (gy + y) * hw + gx, (gy + y) * hw + gx + 11);
        }
        for (let y = 0; y < hh; y++) {
          for (let x = 0; x < hw; x++) {
            const v = hb[y * hw + x];
            if (v < 250) tmImg[(700 + (hw - 1 - x)) * tmW + (40 + y)] = v;
          }
        }
        const tr = trimMargins(tmImg, tmW, tmH, 2);
        assert.ok(Array.isArray(tr.box) && tr.box.length === 4, "trimMargins MUST return .box!");
        assert.ok(tr.box[1] >= 450, `Expected trimY0 >= 450, got ${tr.box[1]}`);
        const tmRes = processSourceImageToCanvases(tmImg, tmW, tmH, {
          width: 480, height: 800, bitDepth: 1, layoutMode: "smart_panels",
          rtl: true, splitSpreads: false, prunePageNumbers: false, skipBlankPages: false,
          flatFieldIllumination: false, marginPad: 2, bezelSafeArea: false, bezelInsets: [0, 0, 0, 0],
          progressBar: false, pageNumbers: false, targetZoom: 1.55, maxZoom: 2.5,
        });
        assert.equal(tmRes.screens.length, 3, `Expected 2 panel screens + 1 footnote card, got ${tmRes.screens.length}`);
        // Screen 0 = Panel 0 (dark fill ~85), Screen 1 = Footnote card (mostly bright white > 220!), Screen 2 = Panel 1 (fill ~175)
        const mean = (arr) => arr.reduce((a, b) => a + b, 0) / arr.length;
        const m0 = mean(tmRes.screens[0].gray);
        const m1 = mean(tmRes.screens[1].gray);
        const m2 = mean(tmRes.screens[2].gray);
        assert.ok(m1 > m2 + 20 && m1 > 220,
          `Footnote card MUST follow Panel 0 at index 1 (not index 2): means=[${m0.toFixed(1)}, ${m1.toFixed(1)}, ${m2.toFixed(1)}]`);
      }

      // 36. buildPreviewRegionOverlay with real flat Uint8Array variational masks from segmentMlMasksWasm
      {
        const ovW = 400, ovH = 400;
        const ovGray = new Uint8Array(ovW * ovH).fill(255);
        const ovMasks = new Uint8Array(2 * ovW * ovH);
        // Slanted diagonal 2-panel page: Panel 0 above y_div(x) = 260 - 0.35 * (x - 20), Panel 1 below
        for (let y = 20; y < 380; y++) {
          for (let x = 20; x < 380; x++) {
            const onOuter = (x < 24 || x >= 376 || y < 24 || y >= 376);
            const yDiv = Math.round(260 - 0.35 * (x - 20));
            const onDiag = Math.abs(y - yDiv) <= 2;
            ovGray[y * ovW + x] = (onOuter || onDiag) ? 15 : 185;
            if (y < yDiv) ovMasks[y * ovW + x] = 240;
            else ovMasks[ovW * ovH + y * ovW + x] = 240;
          }
        }
        const segRegs = segmentMlMasksWasm(ovGray, ovW, ovH, {
          panelMasks: ovMasks,
          panelConfs: new Float32Array([0.95, 0.95]),
          maskW: ovW,
          maskH: ovH,
          bgVal: 255,
          rtl: true,
        });
        assert.equal(segRegs.length, 2, `Expected 2 diagonal variational regions, got ${segRegs.length}`);
        assert.ok(segRegs[0].mask instanceof Uint8Array && segRegs[1].mask instanceof Uint8Array,
          "segmentMlMasksWasm must return flat Uint8Array masks");

        const ovRes = buildPreviewRegionOverlay({ w: ovW, h: ovH, regions: segRegs }, 300, 300);
        assert.ok(ovRes.srcLabels instanceof Uint8Array && ovRes.srcLabels.length === 300 * 300,
          "buildPreviewRegionOverlay must populate srcLabels for flat Uint8Array masks!");
        let c1 = 0, c2 = 0;
        for (let i = 0; i < ovRes.srcLabels.length; i++) {
          if (ovRes.srcLabels[i] === 1) c1++;
          else if (ovRes.srcLabels[i] === 2) c2++;
        }
        assert.ok(c1 > 10000 && c2 > 10000, `Both diagonal panels must populate srcLabels (c1=${c1}, c2=${c2})`);
        assert.equal(ovRes.regions[0].hasMask, true, "Region 0 hasMask must be true");
        assert.equal(ovRes.regions[1].hasMask, true, "Region 1 hasMask must be true");
        assert.equal(ovRes.regions[0].isOverlapMasked, true, "Slanted overlapping Region 0 must be overlap-masked");
        assert.equal(ovRes.regions[1].isOverlapMasked, true, "Slanted overlapping Region 1 must be overlap-masked");
        // Bottom panel's badgeAnchor Y must drop down below top-left diagonal corner into Panel 2's actual mask!
        const b1BoxY0 = ovRes.regions[1].box[1];
        const b1AncY = ovRes.regions[1].badgeAnchor[1];
        assert.ok(b1AncY > b1BoxY0 + 30,
          `Bottom diagonal badgeAnchor Y (${b1AncY}) must shift below Panel 1 corner (${b1BoxY0.toFixed(1)})!`);

        // Negative control: degenerate 0-width box must never throw or index negatively
        const deg = buildPreviewRegionOverlay(
          { w: 100, h: 100, regions: [{ box: [10, 10, 10, 10], polygon: null, mask: new Uint8Array(0) }] },
          100, 100
        );
        assert.equal(deg.srcLabels, null);
        assert.equal(deg.regions[0].hasMask, false);
      }

      // 37. ONNX Runtime Web asset SHA-256 integrity verification, CacheStorage offline reuse & local-first baseUrl
      {
        const {
          ORT_ASSETS,
          loadVerifiedOrtAsset,
          sha256PureJsHex,
        } = await import(path.join(root, "web/src/hybrid_detector.js"));
        for (const variant of ["all", "wasm"]) {
          for (const key of ["module", "glue", "wasm"]) {
            const a = ORT_ASSETS[variant][key];
            assert.match(a.sha256, /^[0-9a-f]{64}$/, `Invalid SHA-256 pin for ${variant}.${key}`);
          }
        }
        const payload = new TextEncoder().encode("export default { ok: true };");
        const goodSha = sha256PureJsHex(payload);
        const testAsset = { file: "ort.test.min.mjs", mime: "text/javascript", sha256: goodSha };

        const store = new Map();
        const mockCaches = {
          async open() {
            return {
              async match(k) {
                const v = store.get(k);
                return v ? new Response(v) : undefined;
              },
              async put(k, resp) {
                store.set(k, new Uint8Array(await resp.arrayBuffer()));
              },
              async delete(k) {
                store.delete(k);
              },
            };
          },
        };

        // (a) Tampered CDN response MUST be hard-rejected and never cached
        await assert.rejects(
          () => loadVerifiedOrtAsset(testAsset, {
            baseUrl: "https://example.invalid/ort/",
            cachesObj: mockCaches,
            fetchFn: async () => new Response(new Uint8Array([1, 2, 3, 4]), { status: 200 }),
          }),
          /SHA-256 mismatch/
        );
        assert.equal(store.size, 0, "Tampered ORT asset must not be persisted in CacheStorage!");

        // (b) Self-hosted baseUrl loads verified bytes and caches for offline reuse
        let fetchCount = 0;
        let lastUrl = "";
        const r1 = await loadVerifiedOrtAsset(testAsset, {
          baseUrl: "https://komapress.local/vendor/ort",
          cachesObj: mockCaches,
          fetchFn: async (u) => {
            fetchCount++;
            lastUrl = u;
            return new Response(payload, { status: 200 });
          },
        });
        assert.equal(r1.fromCache, false);
        assert.equal(lastUrl, "https://komapress.local/vendor/ort/ort.test.min.mjs");
        assert.equal(fetchCount, 1);

        // (c) Second call boots 100% offline from CacheStorage with zero fetches
        const r2 = await loadVerifiedOrtAsset(testAsset, {
          baseUrl: "https://komapress.local/vendor/ort",
          cachesObj: mockCaches,
          fetchFn: async () => { throw new Error("Should not hit network on verified cache hit"); },
        });
        assert.equal(r2.fromCache, true);
        assert.deepEqual(Array.from(r2.bytes), Array.from(payload));

        // (d) Corrupted CacheStorage entry is evicted and re-fetched cleanly
        const cacheKey = Array.from(store.keys())[0];
        store.set(cacheKey, new Uint8Array([9, 9, 9]));
        const r3 = await loadVerifiedOrtAsset(testAsset, {
          baseUrl: "https://komapress.local/vendor/ort/",
          cachesObj: mockCaches,
          fetchFn: async () => {
            fetchCount++;
            return new Response(payload, { status: 200 });
          },
        });
        assert.equal(r3.fromCache, false);
        assert.equal(fetchCount, 2);

        // (e) Regression guard: never set ort.env.wasm.wasmBinary alongside blob: wasmPaths.mjs
        // (ORT 1.21 skips locateFile when wasmBinary is set, deadlocking Emscripten `new URL(..., blob:)`).
        const hdSrc = fs.readFileSync(path.join(root, "web/src/hybrid_detector.js"), "utf8");
        assert.match(hdSrc, /ort\.env\.wasm\.wasmPaths\s*=\s*\{\s*mjs:\s*glueBlobUrl,\s*wasm:\s*wasmBlobUrl\s*\}/);
        assert.match(hdSrc, /ort\.env\.wasm\.wasmBinary\s*=\s*undefined/);
        assert.match(hdSrc, /ort\.env\.wasm\.proxy\s*=\s*false/);
        assert.match(hdSrc, /ort\.env\.wasm\.initTimeout\s*=\s*\d+/);
      }

      assert.equal(ex.wasm_active_bytes(), 0, "New WASM guards leaked memory!");
    }
  }
}

console.log("[PASS] komapress WebAssembly SIMD128 & web modules verified!");
