/** Dedicated Web Worker running C11 eink_fast.wasm + Smart-Panel DP + container export off the main thread. */

import { buildCbzVolume, buildEpubVolume, buildXtcVolume, decodePageBlobToRgba } from "./formats.js";
import { decodeImageBytesToGray } from "./image_ops.js";
import { stampOverlayOnBlob } from "./overlay.js";
import { processSourceImageToCanvases } from "./packer.js";
import { initWasm, renderCanvasToPageWasm } from "./wasm.js";
import { extractArchivePages, naturalCompare } from "./zip.js";

// Cached decoded input chapters [{ name: string, pages: [{ name, gray, w, h }] }]
let _loadedChapters = [];
let _detectedMeta = { title: "", author: "", publisher: "", language: "", rtlHint: null };

// Last rendered output (for fast preview fetch + instant download without re-encoding!)
let _lastResult = null;

async function handleLoadFiles(files) {
  await initWasm();
  _loadedChapters = [];
  _detectedMeta = { title: "", author: "", publisher: "", language: "", rtlHint: null };

  const sorted = files.slice().sort((a, b) => naturalCompare(a.name, b.name));
  const looseImages = [];
  let totalPages = 0;

  for (const f of sorted) {
    const lower = f.name.toLowerCase();
    if (lower.endsWith(".cbz") || lower.endsWith(".zip") || lower.endsWith(".epub")) {
      self.postMessage({ type: "status", text: `Unpacking ${f.name}...` });
      const { entries, meta } = await extractArchivePages(f.buffer, f.name);
      if (meta.title && !_detectedMeta.title) _detectedMeta.title = meta.title;
      if (meta.author && !_detectedMeta.author) _detectedMeta.author = meta.author;
      if (meta.publisher && !_detectedMeta.publisher) _detectedMeta.publisher = meta.publisher;
      if (meta.language && !_detectedMeta.language) _detectedMeta.language = meta.language;
      if (meta.rtlHint !== null && _detectedMeta.rtlHint === null) _detectedMeta.rtlHint = meta.rtlHint;

      const pages = [];
      for (let i = 0; i < entries.length; i++) {
        const entry = entries[i];
        self.postMessage({
          type: "progress",
          phase: "decode",
          current: i + 1,
          total: entries.length,
          text: `Decoding ${f.name} (${i + 1}/${entries.length})...`,
        });
        try {
          const raw = await entry.readBytes();
          const { gray, w, h } = await decodeImageBytesToGray(raw);
          pages.push({ name: entry.name, gray, w, h });
          totalPages++;
        } catch {
          // Skip corrupt archive entries cleanly
        }
      }
      if (pages.length) {
        const stem = f.name.replace(/\.(cbz|zip|epub)$/i, "");
        _loadedChapters.push({ name: stem, pages });
      }
    } else if (/\.(png|jpe?g|webp|bmp|gif|avif)$/i.test(lower)) {
      looseImages.push(f);
    }
  }

  if (looseImages.length) {
    const pages = [];
    for (let i = 0; i < looseImages.length; i++) {
      const f = looseImages[i];
      self.postMessage({
        type: "progress",
        phase: "decode",
        current: i + 1,
        total: looseImages.length,
        text: `Decoding ${f.name} (${i + 1}/${looseImages.length})...`,
      });
      const { gray, w, h } = await decodeImageBytesToGray(f.buffer, f.type || "image/jpeg");
      pages.push({ name: f.name, gray, w, h });
      totalPages++;
    }
    const baseName = looseImages.length === 1
      ? looseImages[0].name.replace(/\.[^.]+$/, "")
      : "Chapter 1";
    _loadedChapters.push({ name: baseName, pages });
  }

  if (!_detectedMeta.title && _loadedChapters.length) {
    _detectedMeta.title = _loadedChapters[0].name;
  }

  self.postMessage({
    type: "loaded",
    chapterCount: _loadedChapters.length,
    pageCount: totalPages,
    meta: _detectedMeta,
  });
}

async function handleRender(config) {
  await initWasm();
  if (!_loadedChapters.length) {
    self.postMessage({ type: "error", message: "Drop a CBZ, EPUB, or manga image first." });
    return;
  }

  const totalSourcePages = _loadedChapters.reduce((a, c) => a + c.pages.length, 0);
  const tStart = performance.now();
  let wasmTotalMs = 0;
  let processedPages = 0;
  let blanksPruned = 0;

  const chaptersOut = [];
  const allScreensMeta = []; // { chapterName, blob, screen, debugPage }
  const chapStarts = [];
  let globalIdx = 0;

  const landRot = (config.layoutMode === "landscape_halves" && config.width !== config.height)
    ? (config.landscapeRotation || "cw")
    : null;

  for (const ch of _loadedChapters) {
    const chScreens = [];
    const chBlobs = [];
    chapStarts.push(globalIdx);

    for (const p of ch.pages) {
      processedPages++;
      self.postMessage({
        type: "progress",
        phase: "render",
        current: processedPages,
        total: totalSourcePages,
        text: `Smart-Panel + C11 WASM (${processedPages}/${totalSourcePages})...`,
      });

      const { screens, debugPages, blanksPruned: bp } = processSourceImageToCanvases(p.gray, p.w, p.h, config);
      blanksPruned += bp || 0;
      for (const scr of screens) {
        const { blob, elapsedMs } = renderCanvasToPageWasm(scr.gray, scr.w, scr.h, config);
        wasmTotalMs += elapsedMs;
        chScreens.push(scr);
        chBlobs.push(blob);
        allScreensMeta.push({
          chapterName: ch.name,
          sourceName: p.name,
          blob,
          screen: scr,
          debugPage: debugPages[scr.debugPageIdx],
        });
        globalIdx++;
      }
    }
    chaptersOut.push({ name: ch.name, screens: chScreens, blobs: chBlobs });
  }

  const totalScreens = allScreensMeta.length;
  if (totalScreens === 0) {
    self.postMessage({ type: "error", message: "No output screens produced (all pages skipped as blank)." });
    return;
  }

  // Apply overlay preview stamping to blobs so the live preview matches the exported file bit-for-bit!
  const activeInsets = config.bezelSafeArea ? (config.bezelInsets || [0, 0, 0, 0]) : [0, 0, 0, 0];
  const activeCornerPad = config.bezelSafeArea ? (config.footerCornerPad || 0) : 0;
  const previewBlobs = (config.progressBar || config.pageNumbers)
    ? allScreensMeta.map((m, idx) =>
        stampOverlayOnBlob(m.blob, idx, totalScreens, chapStarts, {
          showProgressBar: !!config.progressBar,
          showPageNumbers: !!config.pageNumbers,
          barHeight: config.progressBarHeight ?? 4,
          skipCover: true,
          landscapeRotation: landRot,
          insets: activeInsets,
          cornerPad: activeCornerPad,
        })
      )
    : allScreensMeta.map((m) => m.blob);

  const totalMs = performance.now() - tStart;
  const avgZoom = allScreensMeta.reduce((a, m) => a + m.screen.zoom, 0) / totalScreens;
  const estBytes = previewBlobs.reduce((a, b) => a + b.length, 0) + 512 + chaptersOut.length * 96 + totalScreens * 16;

  _lastResult = {
    config: { ...config },
    chaptersOut,
    allScreensMeta,
    previewBlobs,
    landRot,
  };

  // Send compact summary + first screen immediately
  const summaries = allScreensMeta.map((m, i) => ({
    index: i,
    chapterName: m.chapterName,
    sourceName: m.sourceName,
    zoom: m.screen.zoom,
    panelCount: m.screen.panelCount,
    hasPolygon: m.debugPage.regions.some((r) => !!r.polygon),
  }));

  self.postMessage({
    type: "rendered",
    totalScreens,
    totalSourcePages,
    blanksPruned,
    avgZoom,
    totalMs,
    wasmTotalMs,
    wasmPerScreenMs: wasmTotalMs / totalScreens,
    estBytes,
    summaries,
  });

  // Immediately transmit screen 0 preview
  sendPreview(0);
}

function sendPreview(index) {
  if (!_lastResult) return;
  const idx = Math.max(0, Math.min(_lastResult.previewBlobs.length - 1, index));
  const blob = _lastResult.previewBlobs[idx];
  const meta = _lastResult.allScreensMeta[idx];
  const decoded = decodePageBlobToRgba(blob, _lastResult.landRot);

  // Build source debug image RGBA (downscaled to <= 900px tall for fast transfer)
  const dp = meta.debugPage;
  const srcRgba = new Uint8ClampedArray(dp.w * dp.h * 4);
  for (let i = 0, j = 0; i < dp.gray.length; i++, j += 4) {
    const v = dp.gray[i];
    srcRgba[j] = v; srcRgba[j + 1] = v; srcRgba[j + 2] = v; srcRgba[j + 3] = 255;
  }

  self.postMessage(
    {
      type: "preview",
      index: idx,
      outW: decoded.w,
      outH: decoded.h,
      outRgba: decoded.rgba.buffer,
      srcW: dp.w,
      srcH: dp.h,
      srcRgba: srcRgba.buffer,
      regions: dp.regions.map((r) => ({ box: r.box, polygon: r.polygon, hasMask: !!r.mask })),
      zoom: meta.screen.zoom,
      panelCount: meta.screen.panelCount,
      chapterName: meta.chapterName,
      sourceName: meta.sourceName,
    },
    [decoded.rgba.buffer, srcRgba.buffer]
  );
}

async function handleExport(overrides) {
  if (!_lastResult) {
    self.postMessage({ type: "error", message: "Render pages first before exporting." });
    return;
  }
  const cfg = { ..._lastResult.config, ...overrides };
  const title = (cfg.title || _detectedMeta.title || "komapress_volume").trim();
  const author = (cfg.author || _detectedMeta.author || "").trim();
  const publisher = (cfg.publisher || _detectedMeta.publisher || "").trim();
  const language = (cfg.language || _detectedMeta.language || "en").trim();

  const fmt = cfg.format || (cfg.bitDepth === 2 ? "xtch" : "xtc");
  self.postMessage({ type: "status", text: `Packaging ${fmt.toUpperCase()}...` });

  let bytes;
  let ext;
  let mime;

  if (fmt === "cbz") {
    bytes = await buildCbzVolume({ title, author, publisher, language, chapters: _lastResult.chaptersOut, config: cfg });
    ext = ".cbz";
    mime = "application/vnd.comicbook+zip";
  } else if (fmt === "epub") {
    bytes = await buildEpubVolume({ title, author, publisher, language, chapters: _lastResult.chaptersOut, config: cfg });
    ext = ".epub";
    mime = "application/epub+zip";
  } else {
    bytes = buildXtcVolume({ title, author, publisher, language, chapters: _lastResult.chaptersOut, config: cfg });
    ext = cfg.bitDepth === 2 ? ".xtch" : ".xtc";
    mime = "application/octet-stream";
  }

  const safeName = title.replace(/[<>:"/\\|?*\x00-\x1f]+/g, "_").trim() || "komapress_volume";
  self.postMessage(
    {
      type: "exported",
      filename: `${safeName}${ext}`,
      mime,
      byteLength: bytes.byteLength,
      buffer: bytes.buffer,
    },
    [bytes.buffer]
  );
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  try {
    if (msg.type === "init") {
      try {
        await initWasm();
        self.postMessage({ type: "ready" });
      } catch (initErr) {
        self.postMessage({ type: "init_error", message: initErr?.message || String(initErr) });
      }
    } else if (msg.type === "load") {
      await handleLoadFiles(msg.files);
    } else if (msg.type === "render") {
      await handleRender(msg.config);
    } else if (msg.type === "preview") {
      sendPreview(msg.index);
    } else if (msg.type === "export") {
      await handleExport(msg.overrides || {});
    }
  } catch (err) {
    self.postMessage({ type: "error", message: err?.message || String(err) });
  }
};
