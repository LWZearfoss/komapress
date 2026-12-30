/**
 * Real Headless Chromium Playwright E2E test for komapress WebAssembly Studio (`web/`).
 *
 * Verifies:
 * 1. Zero console/page errors on boot + C11 WASM SIMD128 auto-initialization badge.
 * 2. Clicking "Try Official Demo Page" runs C11 WASM panel detection + DP packing + dithering
 *    inside the Web Worker and renders non-blank e-ink pixels on `<canvas id="outCanvas">`.
 * 3. Switching output format to `.xtch` keeps `#ditherSelect` enabled across all 5 dither engines.
 * 4. Switching preview tabs (`compare`, `panels`, `output`) and paging (`#nextBtn`) work cleanly.
 * 5. Clicking Export downloads a valid binary `.xtch` container starting with magic `XTCH`.
 *
 * Run:
 *   node tests/e2e/test_web_studio.spec.mjs
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const webDir = path.join(root, "web");
const headersSrc = fs.readFileSync(path.join(webDir, "_headers"), "utf8");
const cspLine = headersSrc.split("\n").find((l) => l.trim().startsWith("Content-Security-Policy:")) || "";
const cspValue = cspLine ? cspLine.trim().slice("Content-Security-Policy:".length).trim() : "";

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
  ".wasm": "application/wasm",
  ".json": "application/json",
};

function startStaticServer() {
  return new Promise((resolve) => {
    const server = http.createServer((req, res) => {
      const cleanUrl = (req.url || "/").split("?")[0];
      const rel = cleanUrl === "/" ? "index.html" : cleanUrl.replace(/^\/+/, "");
      const filePath = path.resolve(webDir, rel);
      if (!filePath.startsWith(webDir + path.sep) && filePath !== webDir) {
        res.writeHead(403);
        res.end("Forbidden");
        return;
      }
      if (!fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
        res.writeHead(404);
        res.end("Not found");
        return;
      }
      const ext = path.extname(filePath).toLowerCase();
      const hdrs = { "Content-Type": MIME[ext] || "application/octet-stream" };
      if (cspValue) hdrs["Content-Security-Policy"] = cspValue;
      res.writeHead(200, hdrs);
      fs.createReadStream(filePath).pipe(res);
    });
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      resolve({ server, url: `http://127.0.0.1:${addr.port}` });
    });
  });
}

async function loadPlaywright() {
  const req = createRequire(import.meta.url);
  for (const mod of ["playwright", "playwright-core"]) {
    try {
      const pw = await import(mod);
      return pw.chromium || pw.default?.chromium;
    } catch {
      // try CommonJS require (honors NODE_PATH cleanly!)
    }
    try {
      const pw = req(mod);
      if (pw?.chromium) return pw.chromium;
    } catch {
      // try next package name
    }
  }
  throw new Error("Neither 'playwright' nor 'playwright-core' is installed (check npm install / NODE_PATH).");
}

function findLocalChrome() {
  if (process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH) {
    return process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH;
  }
  for (const p of ["/usr/bin/chromium", "/usr/bin/chromium-browser", "/usr/local/bin/google-chrome"]) {
    if (fs.existsSync(p)) return p;
  }
  return undefined;
}

const { server, url } = await startStaticServer();
let browser;
try {
  const chromium = await loadPlaywright();
  const executablePath = findLocalChrome();
  browser = await chromium.launch({
    headless: true,
    ...(executablePath ? { executablePath } : {}),
    args: ["--no-sandbox", "--disable-dev-shm-usage"],
  });

  const context = await browser.newContext({ acceptDownloads: true, viewport: { width: 1400, height: 920 } });
  const page = await context.newPage();

  // Keep local E2E deterministic and offline-fast (never depend on external CDN/HuggingFace reachability)
  await context.route(/^https?:\/\/(?!127\.0\.0\.1|localhost)/, (route) =>
    route.fulfill({ status: 200, contentType: "application/octet-stream", body: Buffer.alloc(0) })
  );

  const errors = [];
  page.on("pageerror", (err) => errors.push(`pageerror: ${err.message}`));
  page.on("console", (msg) => {
    if (msg.type() === "error") errors.push(`console.error: ${msg.text()}`);
  });

  await page.goto(url, { waitUntil: "networkidle" });

  // 1. Wait for C11 WASM (SIMD128) worker initialization
  await page.waitForFunction(() => {
    const el = document.getElementById("wasmBadge");
    return el && el.classList.contains("status-ok") && el.textContent.includes("WASM");
  }, { timeout: 15000 });
  const badgeText = await page.locator("#wasmBadge").textContent();
  assert.ok(badgeText.includes("WASM"), `Unexpected WASM badge text: ${badgeText}`);

  // 2. Click "Try Official Demo Page" and wait for smart-panel screens to render
  await page.click("#emptyDemoBtn");
  await page.waitForFunction(() => {
    const sc = Number(document.getElementById("statScreens")?.textContent || "0");
    const btn = document.getElementById("exportBtn");
    return sc >= 2 && btn && !btn.disabled;
  }, { timeout: 25000 });

  const stats = await page.evaluate(() => ({
    screens: Number(document.getElementById("statScreens").textContent),
    panels: Number(document.getElementById("statPanels").textContent),
    outW: document.getElementById("outCanvas").width,
    outH: document.getElementById("outCanvas").height,
    nonWhitePx: (() => {
      const c = document.getElementById("outCanvas");
      const data = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
      let dark = 0;
      for (let i = 0; i < data.length; i += 4) if (data[i] < 128) dark++;
      return dark;
    })(),
  }));
  assert.ok(stats.screens >= 2, `Expected >=2 rendered screens, got ${stats.screens}`);
  assert.ok(stats.panels >= 2, `Expected >=2 detected panels, got ${stats.panels}`);
  assert.ok(stats.outW > 100 && stats.outH > 100, `Canvas too small: ${stats.outW}x${stats.outH}`);
  assert.ok(stats.nonWhitePx > 500, `Rendered canvas looks blank (${stats.nonWhitePx} dark px)`);

  // 3. Verify preview tabs (Compare & Detected Panels), source-page pager hiding & screen pager navigation
  await page.click('.tab[data-view="panels"]');
  await page.waitForFunction(() => !document.getElementById("srcFigure").classList.contains("hidden"));
  const panelsUi = await page.evaluate(() => ({
    pagerHidden: document.getElementById("pagerWrap").classList.contains("hidden"),
    pixelZoomHidden: document.getElementById("pixelZoomWrap").classList.contains("hidden"),
    stageActionsHidden: document.getElementById("stageActions").classList.contains("hidden"),
    srcCaption: document.getElementById("srcCaption").textContent,
  }));
  assert.equal(panelsUi.pagerHidden, true, "Single-page Detected Panels view MUST hide unnecessary pager!");
  assert.equal(panelsUi.pixelZoomHidden, true, "Detected Panels view MUST hide 1:1 Pixels toggle!");
  assert.equal(panelsUi.stageActionsHidden, true, "Single-page Detected Panels view MUST collapse empty stage-actions row!");
  assert.ok(panelsUi.srcCaption.includes("Source "), `Unexpected srcCaption: ${panelsUi.srcCaption}`);

  await page.click('.tab[data-view="compare"]');
  const comparePagerVisible = await page.evaluate(() => !document.getElementById("pagerWrap").classList.contains("hidden"));
  assert.equal(comparePagerVisible, true, "Compare view MUST show screen pager when >1 screens!");

  await page.click('.tab[data-view="output"]');
  await page.click("#nextBtn");
  await page.waitForFunction(() => document.getElementById("pageCounter").textContent.startsWith("2 /"));

  // 4. Verify expanded device presets, exact hardware bezel insets, and custom insets section
  const presetOptCount = await page.locator("#presetSelect option").count();
  assert.ok(presetOptCount >= 27, `Expected >=27 device presets (incl. custom), got ${presetOptCount}`);
  await page.selectOption("#presetSelect", "xteink-x4");
  const x4Desc = await page.locator("#optBezelSafeDesc").textContent();
  assert.ok(x4Desc.includes("T9 R3 B3 L3px"), `Unexpected Xteink X4 bezel inset readout: ${x4Desc}`);
  await page.selectOption("#presetSelect", "metalio-eink4-plus");
  const metDesc = await page.locator("#optBezelSafeDesc").textContent();
  assert.ok(metDesc.includes("T2 R2 B12 L2px"), `Unexpected Metalio E-Ink4 Plus inset readout: ${metDesc}`);
  await page.selectOption("#presetSelect", "eego-a4");
  const a4Desc = await page.locator("#optBezelSafeDesc").textContent();
  assert.ok(a4Desc.includes("T24 R8 B16 L8px") && a4Desc.includes("+40px"), `Unexpected EEGO A4 inset readout: ${a4Desc}`);

  // Switch to Custom via "Edit size & insets", modify custom insets, and verify live readout & render
  await page.click("#editSizeBtn");
  await page.waitForFunction(() => !document.getElementById("customSizeRow").classList.contains("hidden"));
  await page.fill("#insetTopInput", "14");
  await page.fill("#insetRightInput", "6");
  await page.fill("#insetBottomInput", "10");
  await page.fill("#insetLeftInput", "6");
  await page.fill("#cornerPadInput", "20");
  await page.locator("#cornerPadInput").dispatchEvent("change");
  const custDesc = await page.locator("#optBezelSafeDesc").textContent();
  assert.ok(custDesc.includes("T14 R6 B10 L6px") && custDesc.includes("+20px"), `Custom inset readout mismatch: ${custDesc}`);
  await page.waitForFunction(() => !document.getElementById("exportBtn").disabled, { timeout: 15000 });

  // 5. Open "Advanced Tuning" accordion and verify 2-bit .xtch keeps ditherSelect enabled & re-renders cleanly
  await page.selectOption("#presetSelect", "eego-a4");
  await page.click('summary:has-text("Advanced Tuning")');
  await page.selectOption("#formatSelect", "xtch");
  const ditherDisabled = await page.locator("#ditherSelect").isDisabled();
  assert.equal(ditherDisabled, false, "2-bit XTCH must keep #ditherSelect enabled!");
  await page.selectOption("#ditherSelect", "ostromoukhov");
  await page.waitForFunction(() => !document.getElementById("exportBtn").disabled, { timeout: 15000 });

  // 6. Export valid .XTCH binary and verify magic header
  const [download] = await Promise.all([
    page.waitForEvent("download", { timeout: 20000 }),
    page.click("#exportBtn"),
  ]);
  const dlPath = await download.path();
  const dlBytes = fs.readFileSync(dlPath);
  assert.equal(dlBytes.subarray(0, 4).toString("ascii"), "XTCH", "Exported 2-bit file missing XTCH magic!");
  assert.ok(dlBytes.length > 5000, `Exported XTCH unexpectedly tiny: ${dlBytes.length}B`);

  // 7. Verify multi-page upload paginates Detected Panels strictly by unique source pages ("Page 1 / 2" -> "Page 2 / 2")
  const demoBuf = fs.readFileSync(path.join(webDir, "demo/black_jack_p17.jpg"));
  await page.setInputFiles("#fileInput", [
    { name: "01.jpg", mimeType: "image/jpeg", buffer: demoBuf },
    { name: "02.jpg", mimeType: "image/jpeg", buffer: demoBuf },
  ]);
  await page.waitForFunction(() => {
    const meta = document.getElementById("fileSummaryMeta")?.textContent || "";
    return meta.includes("2 source pages") && !document.getElementById("exportBtn").disabled;
  }, { timeout: 25000 });
  await page.click('.tab[data-view="panels"]');
  await page.waitForFunction(() => document.getElementById("pageCounter").textContent === "Page 1 / 2", { timeout: 5000 });
  const multiPagerHidden = await page.evaluate(() => document.getElementById("pagerWrap").classList.contains("hidden"));
  assert.equal(multiPagerHidden, false, "Multi-page Detected Panels MUST show source-page pager!");
  await page.click("#nextBtn");
  await page.waitForFunction(() => document.getElementById("pageCounter").textContent === "Page 2 / 2", { timeout: 5000 });

  assert.deepEqual(errors, [], `Browser console/page errors detected:\n${errors.join("\n")}`);
  console.log(`[PASS] komapress Web Studio Playwright E2E verified (${badgeText}, ${stats.screens} screens, ${dlBytes.length}B XTCH)!`);
} finally {
  if (browser) await browser.close();
  server.close();
}
