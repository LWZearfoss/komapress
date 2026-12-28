/** Dedicated Web Worker running C11 komapress.wasm + Hybrid RTMDet-Ins + Smart-Panel DP off the main thread. */

import { buildCbzVolume, buildEpubVolume, buildXtcVolume, decodePageBlobToRgba } from "./formats.js";
import { decodeImageBytesToGray } from "./image_ops.js";
import {
  detectPanelRegionsHybrid,
  ensureMlSession,
  getActiveMlProvider,
  isMobileBrowser,
  probeBrowserAccelerators,
  resetMlSession,
  setMobileHint,
} from "./hybrid_detector.js";
import { buildPreviewRegionOverlay, stampOverlayOnBlob } from "./overlay.js";
import { processSourceImageToCanvases, processSourceImageToCanvasesAsync } from "./packer.js";
import { getWasmInfo, initWasm, renderCanvasToPageWasm } from "./wasm.js";
import { extractArchivePages, naturalCompare } from "./zip.js";

// Cached decoded input chapters [{ name: string, pages: [{ name, gray, w, h }] }]
let _loadedChapters = [];
let _detectedMeta = { title: "", author: "", publisher: "", language: "", rtlHint: null };

// Last rendered output (for fast preview fetch + instant download without re-encoding!)
let _lastResult = null;
let _renderPool = [];
let _renderJobSeq = 0;
let _renderGen = 0;
let _nestedWorkersDisabled = false;
let _abortActivePool = null;

function destroyRenderPool() {
  for (const w of _renderPool) {
    try { w.terminate(); } catch { /* ignore */ }
  }
  _renderPool = [];
}

function cancelActiveJob() {
  _renderGen++;
  if (_abortActivePool) {
    const abortFn = _abortActivePool;
    _abortActivePool = null;
    abortFn();
  }
  return _renderGen;
}

function getRenderPool(taskCount) {
  if (_nestedWorkersDisabled || isMobileBrowser() || taskCount < 4 || typeof Worker === "undefined") return null;
  const hw = (typeof navigator !== "undefined" && navigator.hardwareConcurrency) ? navigator.hardwareConcurrency : 4;
  const desired = Math.min(Math.max(2, hw - 1), 6, taskCount);
  if (_renderPool.length < desired) {
    try {
      while (_renderPool.length < desired) {
        _renderPool.push(new Worker(new URL("./page_worker.js", import.meta.url), { type: "module" }));
      }
    } catch {
      _nestedWorkersDisabled = true;
      destroyRenderPool();
      return null;
    }
  }
  return _renderPool.slice(0, desired);
}

async function renderPagesParallel(tasks, config, gen, onProgress) {
  const pool = getRenderPool(tasks.length);
  if (!pool) return null;
  const jobId = ++_renderJobSeq;
  const results = new Array(tasks.length);
  let nextIdx = 0;
  let doneCount = 0;

  return new Promise((resolve, reject) => {
    let settled = false;
    const cleanup = () => {
      if (_abortActivePool === abort) _abortActivePool = null;
      for (const w of pool) {
        w.onmessage = null;
        w.onerror = null;
      }
    };
    const abort = () => {
      if (settled) return;
      settled = true;
      cleanup();
      destroyRenderPool();
      resolve(null);
    };
    _abortActivePool = abort;

    const fail = (err) => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(err);
    };
    const dispatch = (worker) => {
      if (settled || gen !== _renderGen || nextIdx >= tasks.length) return;
      const t = tasks[nextIdx++];
      worker.postMessage({
        type: "render_page",
        jobId,
        flatIdx: t.flatIdx,
        chapterIdx: t.chapterIdx,
        name: t.page.name,
        gray: t.page.gray,
        w: t.page.w,
        h: t.page.h,
        config,
      });
    };

    for (const worker of pool) {
      worker.onmessage = (ev) => {
        const msg = ev.data;
        if (settled || gen !== _renderGen || !msg || msg.jobId !== jobId) return;
        if (msg.type === "page_error") {
          fail(new Error(msg.message || "Worker page render error"));
          return;
        }
        if (msg.type === "page_done") {
          results[msg.flatIdx] = msg;
          doneCount++;
          onProgress(doneCount, tasks.length);
          if (doneCount === tasks.length) {
            settled = true;
            cleanup();
            resolve(results);
          } else {
            dispatch(worker);
          }
        }
      };
      worker.onerror = (err) => {
        // Nested worker not supported or crashed: disable nested pool permanently and fall back cleanly
        _nestedWorkersDisabled = true;
        destroyRenderPool();
        fail(new Error(err?.message || "Parallel render worker error"));
      };
      dispatch(worker);
    }
  });
}

async function handleLoadFiles(files) {
  const gen = cancelActiveJob();
  await initWasm();
  if (gen !== _renderGen) return;
  const loadedChapters = [];
  const detectedMeta = { title: "", author: "", publisher: "", language: "", rtlHint: null };

  const sorted = files.slice().sort((a, b) => naturalCompare(a.name, b.name));
  const looseImages = [];
  let totalPages = 0;

  for (const f of sorted) {
    if (gen !== _renderGen) return;
    const lower = f.name.toLowerCase();
    if (lower.endsWith(".cbz") || lower.endsWith(".zip") || lower.endsWith(".epub")) {
      self.postMessage({ type: "status", text: `Unpacking ${f.name}...` });
      const { entries, meta } = await extractArchivePages(f.buffer, f.name);
      if (gen !== _renderGen) return;
      if (meta.title && !detectedMeta.title) detectedMeta.title = meta.title;
      if (meta.author && !detectedMeta.author) detectedMeta.author = meta.author;
      if (meta.publisher && !detectedMeta.publisher) detectedMeta.publisher = meta.publisher;
      if (meta.language && !detectedMeta.language) detectedMeta.language = meta.language;
      if (meta.rtlHint !== null && detectedMeta.rtlHint === null) detectedMeta.rtlHint = meta.rtlHint;

      const pages = [];
      for (let i = 0; i < entries.length; i++) {
        if (gen !== _renderGen) return;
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
          if (gen !== _renderGen) return;
          const { gray, w, h } = await decodeImageBytesToGray(raw);
          if (gen !== _renderGen) return;
          pages.push({ name: entry.name, gray, w, h });
          totalPages++;
        } catch {
          // Skip corrupt archive entries cleanly
        }
      }
      if (pages.length) {
        const stem = f.name.replace(/\.(cbz|zip|epub)$/i, "");
        loadedChapters.push({ name: stem, pages });
      }
    } else if (/\.(png|jpe?g|webp|bmp|gif|avif)$/i.test(lower)) {
      looseImages.push(f);
    }
  }

  if (looseImages.length) {
    const pages = [];
    for (let i = 0; i < looseImages.length; i++) {
      if (gen !== _renderGen) return;
      const f = looseImages[i];
      self.postMessage({
        type: "progress",
        phase: "decode",
        current: i + 1,
        total: looseImages.length,
        text: `Decoding ${f.name} (${i + 1}/${looseImages.length})...`,
      });
      const { gray, w, h } = await decodeImageBytesToGray(f.buffer, f.type || "image/jpeg");
      if (gen !== _renderGen) return;
      pages.push({ name: f.name, gray, w, h });
      totalPages++;
    }
    const baseName = looseImages.length === 1
      ? looseImages[0].name.replace(/\.[^.]+$/, "")
      : "Chapter 1";
    loadedChapters.push({ name: baseName, pages });
  }

  if (gen !== _renderGen) return;
  if (totalPages === 0) {
    self.postMessage({ type: "error", message: "No readable manga pages found in the selected file(s)." });
    return;
  }
  if (!detectedMeta.title && loadedChapters.length) {
    detectedMeta.title = loadedChapters[0].name;
  }
  _loadedChapters = loadedChapters;
  _detectedMeta = detectedMeta;

  self.postMessage({
    type: "loaded",
    chapterCount: _loadedChapters.length,
    pageCount: totalPages,
    meta: _detectedMeta,
  });
}

async function handleRender(config) {
  const gen = cancelActiveJob();
  await initWasm();
  if (gen !== _renderGen) return;
  if (!_loadedChapters.length) {
    self.postMessage({ type: "error", message: "Drop a CBZ, EPUB, or manga image first." });
    return;
  }

  const chaptersSnapshot = _loadedChapters;
  const totalSourcePages = chaptersSnapshot.reduce((a, c) => a + c.pages.length, 0);
  const tStart = performance.now();
  let wasmTotalMs = 0;
  let processedPages = 0;
  let blanksPruned = 0;

  const chaptersOut = chaptersSnapshot.map((ch) => ({ name: ch.name, screens: [], blobs: [] }));
  const allScreensMeta = []; // { chapterName, blob, screen, debugPage }
  const chapStarts = [];
  let globalIdx = 0;

  const landRot = (config.layoutMode === "landscape_halves" && config.width < config.height)
    ? (config.landscapeRotation || "cw")
    : null;

  const useHybridMl = (config.layoutMode || "smart_panels") === "smart_panels";
  let neuralActive = false;
  let neuralLabel = "";
  if (useHybridMl) {
    try {
      const state = await ensureMlSession({
        onProgress: (text, current, total) => {
          if (gen !== _renderGen) return;
          self.postMessage({ type: "progress", phase: "ml_init", current, total, text });
        },
      });
      if (gen !== _renderGen) return;
      destroyRenderPool();
      neuralActive = true;
      neuralLabel = state.providerLabel;
      self.postMessage({
        type: "ml_status",
        active: true,
        provider: state.providerLabel,
        fromCache: !!state.fromCache,
      });
    } catch (mlErr) {
      if (gen !== _renderGen) return;
      neuralActive = false;
      self.postMessage({
        type: "ml_status",
        active: false,
        offlineReason: mlErr?.message || String(mlErr),
      });
    }
  }

  // Build deterministic flat task list across chapters for optional multi-worker parallel render
  const flatTasks = [];
  for (let ci = 0; ci < chaptersSnapshot.length; ci++) {
    for (const p of chaptersSnapshot[ci].pages) {
      flatTasks.push({ flatIdx: flatTasks.length, chapterIdx: ci, page: p });
    }
  }

  let parallelResults = null;
  if (!neuralActive && flatTasks.length >= 4) {
    try {
      parallelResults = await renderPagesParallel(flatTasks, config, gen, (done, tot) => {
        if (gen !== _renderGen) return;
        self.postMessage({
          type: "progress",
          phase: "render",
          current: done,
          total: tot,
          text: `Parallel C11 WASM (${done}/${tot})...`,
        });
      });
    } catch {
      parallelResults = null;
    }
    if (gen !== _renderGen) return;
  }

  if (parallelResults) {
    let lastCi = -1;
    for (const res of parallelResults) {
      while (lastCi < res.chapterIdx) {
        lastCi++;
        chapStarts.push(globalIdx);
      }
      const chOut = chaptersOut[res.chapterIdx];
      blanksPruned += res.blanksPruned || 0;
      wasmTotalMs += res.wasmMs || 0;
      for (let k = 0; k < res.screens.length; k++) {
        const scr = res.screens[k];
        const blob = res.blobs[k];
        chOut.screens.push(scr);
        chOut.blobs.push(blob);
        allScreensMeta.push({
          chapterName: chOut.name,
          sourceName: res.name,
          blob,
          screen: scr,
          debugPage: res.debugPages[scr.debugPageIdx],
        });
        globalIdx++;
      }
    }
    while (chapStarts.length < chaptersSnapshot.length) chapStarts.push(globalIdx);
  } else {
    for (let ci = 0; ci < chaptersSnapshot.length; ci++) {
      const ch = chaptersSnapshot[ci];
      const chOut = chaptersOut[ci];
      chapStarts.push(globalIdx);

      for (const p of ch.pages) {
        if (gen !== _renderGen) return;
        processedPages++;
        const engineLabel = neuralActive ? `RTMDet-Ins (${neuralLabel}) + C11 Variational` : "C11 WASM Structural";
        self.postMessage({
          type: "progress",
          phase: "render",
          current: processedPages,
          total: totalSourcePages,
          text: `${engineLabel} (${processedPages}/${totalSourcePages})...`,
        });

        let pageOut;
        if (neuralActive) {
          try {
            pageOut = await processSourceImageToCanvasesAsync(p.gray, p.w, p.h, config, detectPanelRegionsHybrid);
          } catch (rtErr) {
            // Runtime WebNN/WebGPU failure: step down through remaining EPs until ORT WASM before symbolic fallback
            resetMlSession({ blockCurrentProvider: true });
            let recovered = false;
            let lastErr = rtErr;
            for (let attempt = 0; attempt < 4 && neuralLabel !== "ORT WASM"; attempt++) {
              try {
                const retryState = await ensureMlSession({
                  onProgress: (text, current, total) => {
                    if (gen !== _renderGen) return;
                    self.postMessage({ type: "progress", phase: "ml_init", current, total, text });
                  },
                });
                if (gen !== _renderGen) return;
                neuralLabel = retryState.providerLabel;
                self.postMessage({
                  type: "ml_status",
                  active: true,
                  provider: retryState.providerLabel,
                  fromCache: !!retryState.fromCache,
                });
                pageOut = await processSourceImageToCanvasesAsync(p.gray, p.w, p.h, config, detectPanelRegionsHybrid);
                recovered = true;
                break;
              } catch (stepErr) {
                lastErr = stepErr;
                resetMlSession({ blockCurrentProvider: true });
              }
            }
            if (!recovered) {
              neuralActive = false;
              self.postMessage({
                type: "ml_status",
                active: false,
                offlineReason: lastErr?.message || String(lastErr),
              });
              pageOut = processSourceImageToCanvases(p.gray, p.w, p.h, config);
            }
          }
        } else {
          pageOut = processSourceImageToCanvases(p.gray, p.w, p.h, config);
        }
        const { screens, debugPages, blanksPruned: bp } = pageOut;
        if (gen !== _renderGen) return;
        blanksPruned += bp || 0;
        const keepScreenGray = config.format === "cbz" || config.format === "epub";
        for (const scr of screens) {
          const usePostDitherRot = Boolean(landRot && scr.visualGray && scr.visualW && scr.visualH);
          const { blob, elapsedMs } = usePostDitherRot
            ? renderCanvasToPageWasm(scr.visualGray, scr.visualW, scr.visualH, config, scr.w, scr.h, landRot)
            : renderCanvasToPageWasm(scr.gray, scr.w, scr.h, config);
          wasmTotalMs += elapsedMs;
          if (!keepScreenGray) {
            scr.gray = null;
            scr.visualGray = null;
          }
          chOut.screens.push(scr);
          chOut.blobs.push(blob);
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
    }
  }

  if (gen !== _renderGen) return;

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
          skipCover: config.progressBarSkipCover !== false,
          landscapeRotation: landRot,
          insets: activeInsets,
          cornerPad: activeCornerPad,
        })
      )
    : allScreensMeta.map((m) => m.blob);

  const totalMs = performance.now() - tStart;
  const avgZoom = allScreensMeta.reduce((a, m) => a + m.screen.zoom, 0) / totalScreens;
  const estBytes = previewBlobs.reduce((a, b) => a + b.length, 0) + 512 + chaptersOut.length * 96 + totalScreens * 16;

  // Build unique source-page index so "Detected Panels" paginates cleanly by source page (never repeating screens)
  const debugPageMap = new Map();
  const uniqueDebugPages = [];
  const debugPageFirstScreen = [];
  const screenDebugPageIdx = [];
  for (let i = 0; i < allScreensMeta.length; i++) {
    const m = allScreensMeta[i];
    let dpIdx = debugPageMap.get(m.debugPage);
    if (dpIdx === undefined) {
      dpIdx = uniqueDebugPages.length;
      debugPageMap.set(m.debugPage, dpIdx);
      uniqueDebugPages.push(m.debugPage);
      debugPageFirstScreen.push(i);
    }
    m.debugPageGlobalIdx = dpIdx;
    screenDebugPageIdx.push(dpIdx);
  }

  _lastResult = {
    config: { ...config },
    chaptersOut,
    allScreensMeta,
    uniqueDebugPages,
    debugPageFirstScreen,
    screenDebugPageIdx,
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
    layout: m.screen.layout || "solo",
    debugPageIndex: m.debugPageGlobalIdx,
    hasPolygon: m.debugPage.regions.some((r) => !!r.polygon),
  }));

  self.postMessage({
    type: "rendered",
    totalScreens,
    totalDebugPages: uniqueDebugPages.length,
    debugPageFirstScreen,
    screenDebugPageIdx,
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
  let dbgW = dp.w;
  let dbgH = dp.h;
  let srcRgba;
  if (dp.h > 900 && dp.w > 0) {
    const sc = 900 / dp.h;
    dbgW = Math.max(1, Math.round(dp.w * sc));
    dbgH = 900;
    srcRgba = new Uint8ClampedArray(dbgW * dbgH * 4);
    for (let y = 0; y < dbgH; y++) {
      const sy = Math.min(dp.h - 1, Math.floor((y + 0.5) * dp.h / dbgH));
      const srow = sy * dp.w;
      const drow = y * dbgW * 4;
      for (let x = 0; x < dbgW; x++) {
        const sx = Math.min(dp.w - 1, Math.floor((x + 0.5) * dp.w / dbgW));
        const v = dp.gray[srow + sx];
        const j = drow + x * 4;
        srcRgba[j] = v; srcRgba[j + 1] = v; srcRgba[j + 2] = v; srcRgba[j + 3] = 255;
      }
    }
  } else {
    srcRgba = new Uint8ClampedArray(dp.w * dp.h * 4);
    for (let i = 0, j = 0; i < dp.gray.length; i++, j += 4) {
      const v = dp.gray[i];
      srcRgba[j] = v; srcRgba[j + 1] = v; srcRgba[j + 2] = v; srcRgba[j + 3] = 255;
    }
  }

  const { srcLabels, regions: regionInfos } = buildPreviewRegionOverlay(dp, dbgW, dbgH);

  const transfers = [decoded.rgba.buffer, srcRgba.buffer];
  if (srcLabels) transfers.push(srcLabels.buffer);

  self.postMessage(
    {
      type: "preview",
      index: idx,
      debugPageIndex: meta.debugPageGlobalIdx ?? 0,
      totalDebugPages: _lastResult.uniqueDebugPages.length,
      outW: decoded.w,
      outH: decoded.h,
      outRgba: decoded.rgba.buffer,
      srcW: dbgW,
      srcH: dbgH,
      srcOrigW: dp.w,
      srcOrigH: dp.h,
      srcRgba: srcRgba.buffer,
      srcLabels: srcLabels ? srcLabels.buffer : null,
      regions: regionInfos,
      activeRegionIndices: meta.screen.regionIndices || [],
      layout: meta.screen.layout || "solo",
      zoom: meta.screen.zoom,
      panelCount: meta.screen.panelCount,
      chapterName: meta.chapterName,
      sourceName: meta.sourceName,
    },
    transfers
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

  const safeName = title.replace(/[<>:"/\\|?*\x00-\x1f\x7f]+/g, "_").replace(/^\.+$/, "").trim() || "komapress_volume";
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

// Serialize async worker messages so concurrent load/render never invoke overlapping ORT session.run()
let _msgQueue = Promise.resolve();

self.onmessage = (ev) => {
  const msg = ev.data;
  if (msg && (msg.type === "load" || msg.type === "render")) {
    cancelActiveJob();
  }
  _msgQueue = _msgQueue.then(async () => {
    try {
      if (msg.type === "init") {
        try {
          if (msg.mobileSafe) {
            setMobileHint(true);
            _nestedWorkersDisabled = true;
          }
          await initWasm();
          self.postMessage({
            type: "ready",
            ...getWasmInfo(),
            accelerators: probeBrowserAccelerators(),
            mlProvider: getActiveMlProvider(),
          });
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
  });
};
