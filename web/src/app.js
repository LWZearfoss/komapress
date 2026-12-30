/** Main UI controller for komapress v4.1.1 static WebAssembly studio. */

import {
  DEFAULT_CONFIG,
  DEVICE_PRESETS,
  FORMAT_LABELS,
  getPreset,
  getPresetDefaults,
} from "./presets.js";

const els = {
  dropOverlay: document.getElementById("dropOverlay"),
  wasmBadge: document.getElementById("wasmBadge"),
  themeToggle: document.getElementById("themeToggle"),

  fileInput: document.getElementById("fileInput"),
  dropZone: document.getElementById("dropZone"),
  browseBtn: document.getElementById("browseBtn"),
  loadedSourceBar: document.getElementById("loadedSourceBar"),
  fileSummaryTitle: document.getElementById("fileSummaryTitle"),
  fileSummaryMeta: document.getElementById("fileSummaryMeta"),
  replaceFilesBtn: document.getElementById("replaceFilesBtn"),

  presetSelect: document.getElementById("presetSelect"),
  deviceSpecText: document.getElementById("deviceSpecText"),
  editSizeBtn: document.getElementById("editSizeBtn"),
  customSizeRow: document.getElementById("customSizeRow"),
  widthInput: document.getElementById("widthInput"),
  heightInput: document.getElementById("heightInput"),
  insetTopInput: document.getElementById("insetTopInput"),
  insetRightInput: document.getElementById("insetRightInput"),
  insetBottomInput: document.getElementById("insetBottomInput"),
  insetLeftInput: document.getElementById("insetLeftInput"),
  cornerPadInput: document.getElementById("cornerPadInput"),
  formatSelect: document.getElementById("formatSelect"),
  layoutSelect: document.getElementById("layoutSelect"),
  landscapeRotField: document.getElementById("landscapeRotField"),
  landscapeRotSelect: document.getElementById("landscapeRotSelect"),
  dirRtlBtn: document.getElementById("dirRtlBtn"),
  dirLtrBtn: document.getElementById("dirLtrBtn"),

  optSkipBlank: document.getElementById("optSkipBlank"),
  optPruneFolios: document.getElementById("optPruneFolios"),
  optSplitSpreads: document.getElementById("optSplitSpreads"),
  optProgressBar: document.getElementById("optProgressBar"),
  optPageNumbers: document.getElementById("optPageNumbers"),
  optBezelSafeRow: document.getElementById("optBezelSafeRow"),
  optBezelSafeDesc: document.getElementById("optBezelSafeDesc"),
  optBezelSafe: document.getElementById("optBezelSafe"),

  metaBadge: document.getElementById("metaBadge"),
  metaTitle: document.getElementById("metaTitle"),
  metaAuthor: document.getElementById("metaAuthor"),
  metaPublisher: document.getElementById("metaPublisher"),
  metaLang: document.getElementById("metaLang"),

  ditherSelect: document.getElementById("ditherSelect"),
  ditherNote: document.getElementById("ditherNote"),
  gammaInput: document.getElementById("gammaInput"),
  gammaVal: document.getElementById("gammaVal"),
  strengthInput: document.getElementById("strengthInput"),
  strengthVal: document.getElementById("strengthVal"),
  thresholdInput: document.getElementById("thresholdInput"),
  thresholdVal: document.getElementById("thresholdVal"),
  smartPackingControls: document.getElementById("smartPackingControls"),
  targetZoomInput: document.getElementById("targetZoomInput"),
  targetZoomVal: document.getElementById("targetZoomVal"),
  maxZoomInput: document.getElementById("maxZoomInput"),
  maxZoomVal: document.getElementById("maxZoomVal"),
  panelGapInput: document.getElementById("panelGapInput"),
  panelGapVal: document.getElementById("panelGapVal"),
  marginPadInput: document.getElementById("marginPadInput"),
  marginPadVal: document.getElementById("marginPadVal"),
  optThumbnailRow: document.getElementById("optThumbnailRow"),
  optThumbnail: document.getElementById("optThumbnail"),
  resetPresetBtn: document.getElementById("resetPresetBtn"),

  exportBtn: document.getElementById("exportBtn"),

  tabs: Array.from(document.querySelectorAll(".tab")),
  stageActions: document.getElementById("stageActions"),
  pixelZoomWrap: document.getElementById("pixelZoomWrap"),
  pixelZoomToggle: document.getElementById("pixelZoomToggle"),
  pagerWrap: document.getElementById("pagerWrap"),
  prevBtn: document.getElementById("prevBtn"),
  nextBtn: document.getElementById("nextBtn"),
  pageCounter: document.getElementById("pageCounter"),
  kbdHint: document.getElementById("kbdHint"),
  stageViewport: document.querySelector(".stage-viewport"),

  progressBarWrap: document.getElementById("progressBarWrap"),
  progressFill: document.getElementById("progressFill"),
  progressText: document.getElementById("progressText"),
  statusBanner: document.getElementById("statusBanner"),
  statusBannerText: document.getElementById("statusBannerText"),
  statusBannerClose: document.getElementById("statusBannerClose"),

  statsBar: document.getElementById("statsBar"),
  statScreens: document.getElementById("statScreens"),
  statPanels: document.getElementById("statPanels"),
  statBlanksItem: document.getElementById("statBlanksItem"),
  statBlanks: document.getElementById("statBlanks"),
  statZoom: document.getElementById("statZoom"),
  statWasm: document.getElementById("statWasm"),
  statSize: document.getElementById("statSize"),

  emptyState: document.getElementById("emptyState"),
  emptyDeviceSpec: document.getElementById("emptyDeviceSpec"),
  emptyDemoBtn: document.getElementById("emptyDemoBtn"),

  previewContainer: document.getElementById("previewContainer"),
  srcFigure: document.getElementById("srcFigure"),
  srcCaption: document.getElementById("srcCaption"),
  srcCanvas: document.getElementById("srcCanvas"),
  outFigure: document.getElementById("outFigure"),
  outCaption: document.getElementById("outCaption"),
  outCanvas: document.getElementById("outCanvas"),
};

const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
worker.onerror = (err) => {
  setBusy(false);
  pendingRerender = false;
  pendingExport = false;
  els.wasmBadge.textContent = "Worker error";
  els.wasmBadge.className = "status-chip status-err";
  showBanner(`Background engine error: ${err?.message || "worker crashed (reload page to recover)"}`, "error");
};
worker.onmessageerror = () => {
  setBusy(false);
  showBanner("Background worker message deserialization error.", "error");
};

let hasLoadedInput = false;
let isBusy = false;
let pendingRerender = false;
let pendingExport = false;
let loadedDefaultTitle = "Loaded Manga";
let currentView = "output"; // "output" | "compare" | "panels"
let readingRtl = DEFAULT_CONFIG.rtl;
let totalScreens = 0;
let totalDebugPages = 0;
let currentIdx = 0;
let currentDebugPageIdx = 0;
let desiredIdx = 0;
let debugPageFirstScreen = [];
let screenDebugPageIdx = [];
let lastPreview = null;
let lastEstBytes = 0;
let rerenderTimer = null;
let dragDepth = 0;
let browserAccels = { webnn: false, webgpu: false, wasmSimd: true };
let activeMlProvider = null;
let wasmBaseBadge = "C11 WASM SIMD";

function formatBytes(n) {
  if (!n || n <= 0) return "0 KB";
  if (n >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(2)} MB`;
  return `${Math.max(1, Math.round(n / 1024))} KB`;
}

function clampInt(val, min, max, fallback) {
  const n = Math.round(Number(val));
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

function clampFloat(val, min, max, fallback) {
  const n = Number(val);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

function showBanner(text, kind = "error") {
  els.statusBannerText.textContent = text;
  els.statusBanner.className = `status-banner ${kind === "ok" ? "is-ok" : "is-error"}`;
}

function clearBanner() {
  els.statusBanner.classList.add("hidden");
}

function setReadingDirection(rtl) {
  readingRtl = !!rtl;
  els.dirRtlBtn.classList.toggle("active", readingRtl);
  els.dirRtlBtn.setAttribute("aria-pressed", String(readingRtl));
  els.dirLtrBtn.classList.toggle("active", !readingRtl);
  els.dirLtrBtn.setAttribute("aria-pressed", String(!readingRtl));
}

function syncRangeReadouts() {
  els.gammaVal.textContent = Number(els.gammaInput.value).toFixed(2);
  els.strengthVal.textContent = Number(els.strengthInput.value).toFixed(2);
  els.thresholdVal.textContent = String(Math.round(Number(els.thresholdInput.value)));
  els.targetZoomVal.textContent = `${Number(els.targetZoomInput.value).toFixed(2)}×`;
  els.maxZoomVal.textContent = `${Number(els.maxZoomInput.value).toFixed(2)}×`;
  els.panelGapVal.textContent = `${Math.round(Number(els.panelGapInput.value))} px`;
  els.marginPadVal.textContent = `${Math.round(Number(els.marginPadInput.value))} px`;
}

function updateMetaBadge() {
  const title = els.metaTitle.value.trim();
  els.metaBadge.textContent = title ? title : "Auto";
}

function readCustomInsets() {
  return {
    insets: [
      clampInt(els.insetTopInput.value, 0, 256, 0),
      clampInt(els.insetRightInput.value, 0, 256, 0),
      clampInt(els.insetBottomInput.value, 0, 256, 0),
      clampInt(els.insetLeftInput.value, 0, 256, 0),
    ],
    cornerPad: clampInt(els.cornerPadInput.value, 0, 256, 0),
  };
}

function setCustomInsetInputs(insets, cornerPad) {
  const [it, ir, ib, il] = Array.isArray(insets) && insets.length === 4 ? insets : [0, 0, 0, 0];
  els.insetTopInput.value = String(clampInt(it, 0, 256, 0));
  els.insetRightInput.value = String(clampInt(ir, 0, 256, 0));
  els.insetBottomInput.value = String(clampInt(ib, 0, 256, 0));
  els.insetLeftInput.value = String(clampInt(il, 0, 256, 0));
  els.cornerPadInput.value = String(clampInt(cornerPad, 0, 256, 0));
}

function updateDeviceAndControlStates() {
  const preset = getPreset(els.presetSelect.value);
  const isCustom = preset.id === "custom";
  const w = clampInt(els.widthInput.value, 64, 4096, preset.width);
  const h = clampInt(els.heightInput.value, 64, 4096, preset.height);
  const fmt = els.formatSelect.value;
  const fmtLabel = FORMAT_LABELS[fmt] || fmt.toUpperCase();

  // Reveal Width x Height + Custom Insets ONLY when Custom Size & Insets is active
  els.customSizeRow.classList.toggle("hidden", !isCustom);
  els.editSizeBtn.classList.toggle("hidden", isCustom);

  // Live compact spec strip
  const parts = [`${w} × ${h}`];
  if (!isCustom && preset.ppi) parts.push(`${preset.ppi} PPI`);
  parts.push(fmtLabel);
  els.deviceSpecText.textContent = parts.join(" · ");

  // Empty-state bezel header tracks selected device live
  const labelName = isCustom ? "Custom E-Ink" : preset.name;
  els.emptyDeviceSpec.textContent = `${labelName} · ${w} × ${h}`;

  // Hardware bezel safe-area toggle: enabled when active preset OR custom fields define insets/corner pad
  let activeInsets = null;
  let activeCornerPad = 0;
  if (isCustom) {
    const c = readCustomInsets();
    if (c.insets.some((v) => v > 0) || c.cornerPad > 0) {
      activeInsets = c.insets;
      activeCornerPad = c.cornerPad;
    }
  } else if (
    (Array.isArray(preset.bezelInsets) && preset.bezelInsets.some((v) => v > 0)) ||
    (preset.footerCornerPad || 0) > 0
  ) {
    activeInsets = preset.bezelInsets;
    activeCornerPad = preset.footerCornerPad || 0;
  }
  els.optBezelSafeRow.classList.toggle("hidden", !activeInsets);
  if (activeInsets) {
    const [it, ir, ib, il] = activeInsets;
    const prefix = isCustom ? "Custom inset" : "Safe inset";
    els.optBezelSafeDesc.textContent = activeCornerPad > 0
      ? `${prefix} T${it} R${ir} B${ib} L${il}px · corner +${activeCornerPad}px`
      : `${prefix} T${it} R${ir} B${ib} L${il}px`;
  }

  // Layout-dependent controls
  const layout = els.layoutSelect.value;
  const isSmart = layout === "smart_panels";
  const isLandscape = layout === "landscape_halves";
  els.landscapeRotField.classList.toggle("hidden", !isLandscape);
  els.smartPackingControls.classList.toggle("is-disabled", !isSmart);
  els.targetZoomInput.disabled = !isSmart;
  els.maxZoomInput.disabled = !isSmart;
  els.panelGapInput.disabled = !isSmart;

  // Format-dependent controls
  const isXtcContainer = fmt === "xtc" || fmt === "xtch";
  els.optThumbnail.disabled = !isXtcContainer;
  els.optThumbnailRow.classList.toggle("is-disabled", !isXtcContainer);

  els.ditherSelect.disabled = false;
  els.thresholdInput.disabled = fmt === "xtch";
  if (fmt === "xtch") {
    els.ditherNote.textContent = "2-bit XTCH supports all 5 C11 dither engines (including bubble-clean Hybrid Ostromoukhov).";
    els.ditherNote.classList.remove("hidden");
  } else if (fmt === "epub" || fmt === "cbz") {
    els.ditherNote.textContent = "EPUB/CBZ exports full grayscale PNGs; dithering shapes the e-ink preview.";
    els.ditherNote.classList.remove("hidden");
  } else {
    els.ditherNote.classList.add("hidden");
  }

  // Export CTA label
  const extMap = { xtc: ".XTC", xtch: ".XTCH", epub: ".EPUB", cbz: ".CBZ" };
  const ext = extMap[fmt] || ".XTC";
  const sizeSuffix = totalScreens > 0 && lastEstBytes > 0
    ? ` · ${isXtcContainer ? "" : "~"}${formatBytes(lastEstBytes)}`
    : "";
  els.exportBtn.textContent = `Download ${ext}${sizeSuffix}`;
}

let activeMinSoloRatio = DEFAULT_CONFIG.minSoloRatio;

function applyControlsFromConfig(cfg) {
  if (typeof cfg.minSoloRatio === "number" && Number.isFinite(cfg.minSoloRatio)) {
    activeMinSoloRatio = cfg.minSoloRatio;
  }
  els.widthInput.value = String(cfg.width);
  els.heightInput.value = String(cfg.height);
  setCustomInsetInputs(cfg.bezelInsets, cfg.footerCornerPad);
  els.formatSelect.value = cfg.format;
  els.layoutSelect.value = cfg.layoutMode;
  els.landscapeRotSelect.value = cfg.landscapeRotation || "cw";
  els.ditherSelect.value = cfg.ditherMode;

  els.optSkipBlank.checked = !!cfg.skipBlankPages;
  els.optPruneFolios.checked = !!cfg.prunePageNumbers;
  els.optSplitSpreads.checked = !!cfg.splitSpreads;
  els.optProgressBar.checked = !!cfg.progressBar;
  els.optPageNumbers.checked = !!cfg.pageNumbers;
  els.optBezelSafe.checked = !!cfg.bezelSafeArea;
  els.optThumbnail.checked = !!cfg.embedThumbnail;

  els.gammaInput.value = String(cfg.gamma);
  els.strengthInput.value = String(cfg.ditherStrength);
  els.thresholdInput.value = String(cfg.ditherThreshold);
  els.targetZoomInput.value = String(cfg.targetZoom);
  els.maxZoomInput.value = String(cfg.maxZoom);
  els.panelGapInput.value = String(cfg.panelGap);
  els.marginPadInput.value = String(cfg.marginPad);

  syncRangeReadouts();
  updateDeviceAndControlStates();
}

function applyPreset(presetId) {
  const defaults = getPresetDefaults(presetId);
  if (defaults) {
    applyControlsFromConfig(defaults);
  } else {
    updateDeviceAndControlStates();
  }
}

function readConfig() {
  const fmt = els.formatSelect.value;
  const targetZoom = clampFloat(els.targetZoomInput.value, 1.05, 2.0, DEFAULT_CONFIG.targetZoom);
  const maxZoom = Math.max(targetZoom, clampFloat(els.maxZoomInput.value, 1.5, 3.5, DEFAULT_CONFIG.maxZoom));
  const preset = getPreset(els.presetSelect.value);
  const isCustom = preset.id === "custom";
  const custom = isCustom ? readCustomInsets() : null;
  const rawInsets = isCustom ? custom.insets : (Array.isArray(preset.bezelInsets) ? preset.bezelInsets : [0, 0, 0, 0]);
  const rawCornerPad = isCustom ? custom.cornerPad : (preset.footerCornerPad || 0);
  const hasBezel = rawInsets.some((v) => v > 0) || rawCornerPad > 0;
  const bezelSafeArea = hasBezel && els.optBezelSafe.checked;

  return {
    ...DEFAULT_CONFIG,
    device: els.presetSelect.value,
    width: clampInt(els.widthInput.value, 64, 4096, DEFAULT_CONFIG.width),
    height: clampInt(els.heightInput.value, 64, 4096, DEFAULT_CONFIG.height),
    format: fmt,
    bitDepth: fmt === "xtch" ? 2 : 1,
    layoutMode: els.layoutSelect.value,
    landscapeRotation: els.landscapeRotSelect.value || "cw",
    ditherMode: els.ditherSelect.value,
    rtl: readingRtl,
    splitSpreads: els.optSplitSpreads.checked,
    prunePageNumbers: els.optPruneFolios.checked,
    skipBlankPages: els.optSkipBlank.checked,
    progressBar: els.optProgressBar.checked,
    pageNumbers: els.optPageNumbers.checked,
    bezelSafeArea,
    bezelInsets: bezelSafeArea ? rawInsets.slice() : [0, 0, 0, 0],
    footerCornerPad: bezelSafeArea ? rawCornerPad : 0,
    embedThumbnail: (fmt === "xtc" || fmt === "xtch") && els.optThumbnail.checked,
    gamma: clampFloat(els.gammaInput.value, 0.7, 1.6, DEFAULT_CONFIG.gamma),
    ditherStrength: clampFloat(els.strengthInput.value, 0.5, 1.0, DEFAULT_CONFIG.ditherStrength),
    ditherThreshold: clampFloat(els.thresholdInput.value, 96, 160, DEFAULT_CONFIG.ditherThreshold),
    panelGap: clampInt(els.panelGapInput.value, 0, 24, DEFAULT_CONFIG.panelGap),
    marginPad: clampInt(els.marginPadInput.value, 0, 16, DEFAULT_CONFIG.marginPad),
    targetZoom,
    maxZoom,
    minSoloRatio: preset.defaults?.minSoloRatio ?? activeMinSoloRatio,
    title: els.metaTitle.value.trim(),
    author: els.metaAuthor.value.trim(),
    publisher: els.metaPublisher.value.trim(),
    language: els.metaLang.value.trim() || "en",
  };
}

function setBusy(busy, label = "") {
  isBusy = busy;
  els.exportBtn.disabled = busy || totalScreens === 0;
  if (busy) {
    els.progressBarWrap.classList.remove("hidden");
    if (label) els.progressText.textContent = label;
  } else {
    els.progressBarWrap.classList.add("hidden");
  }
}

function setView(view) {
  currentView = view;
  els.tabs.forEach((tab) => {
    const active = tab.dataset.view === view;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-selected", String(active));
  });
  updatePager();
  updateViewVisibility();
  if (lastPreview && (view === "panels" || view === "compare")) {
    renderSourceOverlay(lastPreview);
  }
}

function updateViewVisibility() {
  const isPanels = currentView === "panels";
  if (els.pixelZoomWrap) els.pixelZoomWrap.classList.toggle("hidden", isPanels);

  const showPager = isPanels ? totalDebugPages > 1 : totalScreens > 1;
  if (els.pagerWrap) els.pagerWrap.classList.toggle("hidden", !showPager);
  if (els.stageActions) {
    const anyAction = !isPanels || showPager;
    els.stageActions.classList.toggle("hidden", !anyAction);
    els.stageActions.classList.toggle("pager-only", isPanels && showPager);
  }
  if (els.kbdHint) {
    els.kbdHint.innerHTML = isPanels
      ? (totalDebugPages > 1
          ? "<kbd>&larr;</kbd> <kbd>&rarr;</kbd> pages &middot; <kbd>1</kbd>&ndash;<kbd>3</kbd> view"
          : "<kbd>1</kbd>&ndash;<kbd>3</kbd> view")
      : "<kbd>&larr;</kbd> <kbd>&rarr;</kbd> screens &middot; <kbd>1</kbd>&ndash;<kbd>3</kbd> view";
  }

  if (totalScreens === 0) return;
  els.emptyState.classList.add("hidden");
  els.previewContainer.classList.remove("hidden");
  els.srcFigure.classList.toggle("hidden", currentView === "output");
  els.outFigure.classList.toggle("hidden", currentView === "panels");
  els.previewContainer.classList.toggle("native-zoom", !isPanels && els.pixelZoomToggle.checked);
}

function updatePager() {
  if (currentView === "panels") {
    els.pageCounter.textContent = totalDebugPages > 0 ? `Page ${currentDebugPageIdx + 1} / ${totalDebugPages}` : "0 / 0";
    els.prevBtn.disabled = currentDebugPageIdx <= 0;
    els.nextBtn.disabled = currentDebugPageIdx >= totalDebugPages - 1;
    els.prevBtn.setAttribute("aria-label", "Previous source page");
    els.nextBtn.setAttribute("aria-label", "Next source page");
  } else {
    els.pageCounter.textContent = totalScreens > 0 ? `${currentIdx + 1} / ${totalScreens}` : "0 / 0";
    els.prevBtn.disabled = currentIdx <= 0;
    els.nextBtn.disabled = currentIdx >= totalScreens - 1;
    els.prevBtn.setAttribute("aria-label", "Previous screen");
    els.nextBtn.setAttribute("aria-label", "Next screen");
  }
}

function triggerRender() {
  if (!hasLoadedInput) return;
  if (rerenderTimer) {
    clearTimeout(rerenderTimer);
    rerenderTimer = null;
  }
  if (isBusy) {
    pendingRerender = true;
    return;
  }
  pendingRerender = false;
  clearBanner();
  setBusy(true, "Rendering with C11 WASM…");
  els.progressFill.style.width = "10%";
  worker.postMessage({ type: "render", config: readConfig() });
}

function scheduleRerender(delayMs = 150) {
  updateDeviceAndControlStates();
  if (!hasLoadedInput) return;
  clearTimeout(rerenderTimer);
  rerenderTimer = setTimeout(() => {
    rerenderTimer = null;
    triggerRender();
  }, delayMs);
}

function resetMetadataInputs() {
  els.metaTitle.value = "";
  els.metaAuthor.value = "";
  els.metaPublisher.value = "";
  els.metaLang.value = "en";
  updateMetaBadge();
}

async function ingestFileObjects(fileList) {
  const arr = Array.from(fileList || []);
  if (!arr.length) return;
  clearBanner();
  resetMetadataInputs();
  desiredIdx = 0;
  setBusy(true, `Reading ${arr.length} file${arr.length > 1 ? "s" : ""}…`);
  els.progressFill.style.width = "6%";

  const payloads = [];
  const transfers = [];
  for (const f of arr) {
    const buf = await f.arrayBuffer();
    payloads.push({ name: f.name, type: f.type, buffer: buf });
    transfers.push(buf);
  }
  els.fileInput.value = "";
  worker.postMessage({ type: "load", files: payloads }, transfers);
}

async function loadDemoPage() {
  clearBanner();
  resetMetadataInputs();
  desiredIdx = 0;
  setBusy(true, "Loading official demo page…");
  els.progressFill.style.width = "15%";
  try {
    const resp = await fetch("/demo/black_jack_p17.jpg");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const buf = await resp.arrayBuffer();
    els.metaTitle.value = "Give My Regards to Black Jack (Demo)";
    els.metaAuthor.value = "SHUHO SATO";
    updateMetaBadge();
    setReadingDirection(true);
    worker.postMessage(
      {
        type: "load",
        files: [{ name: "Give My Regards to Black Jack p17.jpg", type: "image/jpeg", buffer: buf }],
      },
      [buf]
    );
  } catch (err) {
    setBusy(false);
    showBanner(`Could not load demo page: ${err.message}`, "error");
  }
}

const PANEL_PALETTE = [
  { hex: "#b88228", rgb: [184, 130, 40] },
  { hex: "#2563ab", rgb: [37, 99, 171] },
  { hex: "#1f7a53", rgb: [31, 122, 83] },
  { hex: "#c03e38", rgb: [192, 62, 56] },
  { hex: "#7e44a8", rgb: [126, 68, 168] },
  { hex: "#c96420", rgb: [201, 100, 32] },
];

const LAYOUT_LABELS = {
  solo: "Solo",
  vstack: "V-Stack",
  hstack: "H-Stack",
  composite: "Composite",
  grid_top2: "2D Grid",
  grid_bot2: "2D Grid",
  whole: "Whole Page",
  landscape_half: "Landscape Half",
  note: "Margin Note",
};

function renderSourceOverlay(p) {
  const { srcW, srcH, srcOrigW, srcOrigH, srcRgba, srcLabels, regions, activeRegionIndices } = p;
  els.srcCanvas.width = srcW;
  els.srcCanvas.height = srcH;
  const sctx = els.srcCanvas.getContext("2d");

  const highlightActive = currentView === "compare" && activeRegionIndices && activeRegionIndices.length > 0;
  const activeSet = highlightActive ? new Set(activeRegionIndices) : null;

  // Composite pixel-exact variational masks & razor-sharp 2px contours directly when available
  const rgba = new Uint8ClampedArray(srcRgba);
  if (srcLabels && srcLabels.length === srcW * srcH) {
    const bw = Math.max(2, Math.round(srcW / 240));
    for (let y = 0; y < srcH; y++) {
      const row = y * srcW;
      for (let x = 0; x < srcW; x++) {
        const lbl = srcLabels[row + x];
        if (!lbl) continue;
        const ri = lbl - 1;
        const isAct = !activeSet || activeSet.has(ri);
        // Check if within bw pixels of mask boundary (4-axis probe)
        let isEdge =
          x < bw || y < bw || x + bw >= srcW || y + bw >= srcH ||
          srcLabels[row + x - 1] !== lbl || srcLabels[row + x + 1] !== lbl ||
          srcLabels[row - srcW + x] !== lbl || srcLabels[row + srcW + x] !== lbl;
        if (!isEdge && bw >= 2) {
          isEdge =
            srcLabels[row + x - bw] !== lbl || srcLabels[row + x + bw] !== lbl ||
            srcLabels[row - bw * srcW + x] !== lbl || srcLabels[row + bw * srcW + x] !== lbl;
        }
        const [cr, cg, cb] = PANEL_PALETTE[ri % PANEL_PALETTE.length].rgb;
        const alpha = isEdge ? (isAct ? 0.94 : 0.36) : (isAct ? 0.14 : 0.04);
        const inv = 1 - alpha;
        const j = (row + x) * 4;
        rgba[j] = Math.round(rgba[j] * inv + cr * alpha);
        rgba[j + 1] = Math.round(rgba[j + 1] * inv + cg * alpha);
        rgba[j + 2] = Math.round(rgba[j + 2] * inv + cb * alpha);
      }
    }
  }
  sctx.putImageData(new ImageData(rgba, srcW, srcH), 0, 0);

  regions.forEach((r, idx) => {
    const color = PANEL_PALETTE[idx % PANEL_PALETTE.length].hex;
    const isAct = !activeSet || activeSet.has(idx);
    sctx.save();
    sctx.globalAlpha = isAct ? 1.0 : 0.38;

    // Draw vector polygon or bounding box only for regions not already raster-masked in srcLabels
    if (!(srcLabels && r.hasMask)) {
      sctx.lineWidth = Math.max(3, Math.round(srcW / 240));
      sctx.strokeStyle = color;
      sctx.fillStyle = `${color}22`;
      if (r.polygon && r.polygon.length >= 3) {
        sctx.beginPath();
        sctx.moveTo(r.polygon[0][0], r.polygon[0][1]);
        for (let k = 1; k < r.polygon.length; k++) sctx.lineTo(r.polygon[k][0], r.polygon[k][1]);
        sctx.closePath();
        sctx.fill();
        sctx.stroke();
      } else {
        const [x0, y0, x1, y1] = r.box;
        sctx.fillRect(x0, y0, x1 - x0, y1 - y0);
        sctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      }
    }

    // Reading-order badge anchored inside panel's actual top-left mask corner
    const [ax, ay] = r.badgeAnchor || r.box;
    const rad = Math.max(13, Math.round(srcW / 44));
    const cx = Math.min(srcW - rad - 3, Math.max(rad + 3, ax + rad + 5));
    const cy = Math.min(srcH - rad - 3, Math.max(rad + 3, ay + rad + 5));
    sctx.fillStyle = color;
    sctx.beginPath();
    sctx.arc(cx, cy, rad, 0, Math.PI * 2);
    sctx.fill();
    sctx.lineWidth = 1.5;
    sctx.strokeStyle = "rgba(255,255,255,0.85)";
    sctx.stroke();
    sctx.fillStyle = "#ffffff";
    sctx.font = `700 ${Math.round(rad * 1.15)}px -apple-system, BlinkMacSystemFont, sans-serif`;
    sctx.textAlign = "center";
    sctx.textBaseline = "middle";
    sctx.fillText(String(idx + 1), cx, cy + 1);
    sctx.restore();
  });

  const diagCount = regions.filter((r) => !!r.polygon).length;
  const overlapMaskCount = regions.filter((r) => !!r.isOverlapMasked).length;
  const notes = [];
  if (diagCount) notes.push(`${diagCount} polygon-masked`);
  if (overlapMaskCount) notes.push(`${overlapMaskCount} overlap-masked`);
  const pagePrefix = totalDebugPages > 1 ? `Page ${currentDebugPageIdx + 1}/${totalDebugPages} · ` : "";
  const dispW = srcOrigW || srcW;
  const dispH = srcOrigH || srcH;
  els.srcCaption.textContent =
    `${pagePrefix}Source ${dispW}×${dispH} · ${regions.length} panel${regions.length === 1 ? "" : "s"}` +
    (notes.length ? ` (${notes.join(", ")})` : "");
}

function drawPreview(msg) {
  // Draw E-Ink Output Screen
  els.outCanvas.width = msg.outW;
  els.outCanvas.height = msg.outH;
  const octx = els.outCanvas.getContext("2d");
  octx.putImageData(new ImageData(new Uint8ClampedArray(msg.outRgba), msg.outW, msg.outH), 0, 0);

  const fmt = els.formatSelect.value;
  const fmtCaption =
    fmt === "xtch" ? "2-bit XTCH" :
    fmt === "xtc" ? "1-bit XTC" :
    `${fmt.toUpperCase()} (1-bit preview)`;
  const layTag = LAYOUT_LABELS[msg.layout] || "";
  const panelDesc = layTag && msg.panelCount > 1
    ? `${layTag} (${msg.panelCount} panels)`
    : `${msg.panelCount} panel${msg.panelCount === 1 ? "" : "s"}${layTag && layTag !== "Solo" ? ` · ${layTag}` : ""}`;
  els.outCaption.textContent =
    `Screen ${msg.index + 1}/${totalScreens} · ${msg.outW}×${msg.outH} · ${fmtCaption} · ${msg.zoom.toFixed(2)}× · ${panelDesc}`;

  // Cache source data so switching Compare <-> Detected Panels updates highlights instantly without worker round-trip
  lastPreview = {
    srcW: msg.srcW,
    srcH: msg.srcH,
    srcOrigW: msg.srcOrigW,
    srcOrigH: msg.srcOrigH,
    srcRgba: new Uint8ClampedArray(msg.srcRgba),
    srcLabels: msg.srcLabels ? new Uint8Array(msg.srcLabels) : null,
    regions: msg.regions,
    activeRegionIndices: msg.activeRegionIndices || [],
  };
  renderSourceOverlay(lastPreview);
  updateViewVisibility();
}

function goToScreen(index) {
  if (totalScreens <= 0) return;
  const clamped = Math.max(0, Math.min(totalScreens - 1, index));
  if (clamped === currentIdx) return;
  desiredIdx = clamped;
  worker.postMessage({ type: "preview", index: clamped });
}

function goToDebugPage(pageIdx) {
  if (totalDebugPages <= 0) return;
  const clamped = Math.max(0, Math.min(totalDebugPages - 1, pageIdx));
  if (clamped === currentDebugPageIdx) return;
  const targetScreen = debugPageFirstScreen[clamped];
  if (targetScreen !== undefined) {
    goToScreen(targetScreen);
  }
}

function stepPrev() {
  if (currentView === "panels") goToDebugPage(currentDebugPageIdx - 1);
  else goToScreen(currentIdx - 1);
}

function stepNext() {
  if (currentView === "panels") goToDebugPage(currentDebugPageIdx + 1);
  else goToScreen(currentIdx + 1);
}

function stepFirst() {
  if (currentView === "panels") goToDebugPage(0);
  else goToScreen(0);
}

function stepLast() {
  if (currentView === "panels") goToDebugPage(totalDebugPages - 1);
  else goToScreen(totalScreens - 1);
}

worker.onmessage = (ev) => {
  const msg = ev.data;
  if (msg.type === "ready") {
    const kb = msg.byteLength ? `${(msg.byteLength / 1024).toFixed(1)} KB` : "";
    const tag = msg.simd ? "C11 WASM SIMD" : "C11 WASM";
    wasmBaseBadge = kb ? `${tag} · ${kb}` : tag;
    if (msg.accelerators) browserAccels = msg.accelerators;
    if (msg.mlProvider) activeMlProvider = msg.mlProvider;
    const targetHint = browserAccels.webnn
      ? "WebNN Ready"
      : (browserAccels.webgpu ? "WebGPU Ready" : (browserAccels.mobileSafe ? "Mobile Ready" : "Hybrid Ready"));
    els.wasmBadge.textContent = activeMlProvider ? `${wasmBaseBadge} · ${activeMlProvider}` : `${wasmBaseBadge} · ${targetHint}`;
    els.wasmBadge.className = "status-chip status-ok";
    updateDeviceAndControlStates();
  } else if (msg.type === "ml_status") {
    if (msg.active && msg.provider) {
      activeMlProvider = msg.provider;
      els.wasmBadge.textContent = `${wasmBaseBadge} · ${msg.provider}`;
      els.wasmBadge.className = "status-chip status-ok";
      updateDeviceAndControlStates();
    } else if (msg.offlineReason) {
      activeMlProvider = null;
      els.wasmBadge.textContent = `${wasmBaseBadge} · Offline Symbolic`;
      updateDeviceAndControlStates();
    }
  } else if (msg.type === "init_error") {
    els.wasmBadge.textContent = "WASM unavailable";
    els.wasmBadge.className = "status-chip status-err";
    showBanner(`C11 WebAssembly failed to initialize: ${msg.message || "unknown error"}`, "error");
  } else if (msg.type === "status") {
    els.progressText.textContent = msg.text;
  } else if (msg.type === "progress") {
    const pct = Math.max(5, Math.min(99, Math.round((msg.current / Math.max(1, msg.total)) * 100)));
    els.progressFill.style.width = `${pct}%`;
    els.progressText.textContent = msg.text;
  } else if (msg.type === "loaded") {
    hasLoadedInput = true;
    els.dropZone.classList.add("hidden");
    els.loadedSourceBar.classList.remove("hidden");
    const displayTitle = els.metaTitle.value.trim() || msg.meta.title || "Loaded Manga";
    loadedDefaultTitle = msg.meta.title || "Loaded Manga";
    els.fileSummaryTitle.textContent = displayTitle;
    els.fileSummaryMeta.textContent =
      `${msg.chapterCount} ch · ${msg.pageCount} source page${msg.pageCount === 1 ? "" : "s"}`;

    if (msg.meta.title && !els.metaTitle.value.trim()) els.metaTitle.value = msg.meta.title;
    if (msg.meta.author && !els.metaAuthor.value.trim()) els.metaAuthor.value = msg.meta.author;
    if (msg.meta.publisher && !els.metaPublisher.value.trim()) els.metaPublisher.value = msg.meta.publisher;
    if (msg.meta.language) els.metaLang.value = msg.meta.language;
    if (msg.meta.rtlHint !== null) setReadingDirection(msg.meta.rtlHint);
    updateMetaBadge();

    setBusy(false);
    triggerRender();
  } else if (msg.type === "rendered") {
    totalScreens = msg.totalScreens;
    totalDebugPages = msg.totalDebugPages || 1;
    debugPageFirstScreen = Array.isArray(msg.debugPageFirstScreen) ? msg.debugPageFirstScreen : [0];
    screenDebugPageIdx = Array.isArray(msg.screenDebugPageIdx) ? msg.screenDebugPageIdx : [];
    lastEstBytes = msg.estBytes;
    currentIdx = 0;
    currentDebugPageIdx = 0;

    const totalPanels = (msg.summaries || []).reduce((acc, s) => acc + (s.panelCount || 0), 0);
    const prunedBlanks = msg.blanksPruned || 0;

    els.statsBar.classList.remove("hidden");
    els.statScreens.textContent = String(msg.totalScreens);
    els.statPanels.textContent = String(totalPanels);
    els.statBlanks.textContent = String(prunedBlanks);
    els.statBlanksItem.classList.toggle("hidden", prunedBlanks === 0);
    els.statZoom.textContent = `${msg.avgZoom.toFixed(2)}×`;
    els.statWasm.textContent = `${msg.wasmPerScreenMs.toFixed(1)} ms`;
    els.statSize.textContent = formatBytes(msg.estBytes);

    updateDeviceAndControlStates();
    updatePager();
    updateViewVisibility();
    setBusy(false);

    if (desiredIdx > 0 && desiredIdx < totalScreens) {
      worker.postMessage({ type: "preview", index: desiredIdx });
    } else {
      desiredIdx = 0;
    }

    if (pendingRerender) {
      pendingRerender = false;
      triggerRender();
    } else if (pendingExport) {
      pendingExport = false;
      startExportNow();
    }
  } else if (msg.type === "preview") {
    currentIdx = msg.index;
    currentDebugPageIdx =
      typeof msg.debugPageIndex === "number"
        ? msg.debugPageIndex
        : (screenDebugPageIdx[msg.index] ?? 0);
    if (typeof msg.totalDebugPages === "number") totalDebugPages = msg.totalDebugPages;
    desiredIdx = msg.index;
    updatePager();
    drawPreview(msg);
  } else if (msg.type === "exported") {
    setBusy(false);
    const blob = new Blob([msg.buffer], { type: msg.mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = msg.filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
    showBanner(`Saved ${msg.filename} (${formatBytes(msg.byteLength)})`, "ok");
  } else if (msg.type === "error") {
    pendingExport = false;
    setBusy(false);
    showBanner(msg.message || "Unexpected processing error.", "error");
    if (pendingRerender) {
      pendingRerender = false;
      triggerRender();
    }
  }
};

// Theme toggle (honors OS preference by default, persists explicit choice)
function initTheme() {
  try {
    const saved = localStorage.getItem("komapress-theme");
    if (saved === "light" || saved === "dark") {
      document.documentElement.setAttribute("data-theme", saved);
    }
  } catch {
    // Storage unavailable in private/sandboxed mode
  }
}

els.themeToggle.addEventListener("click", () => {
  const cur = document.documentElement.getAttribute("data-theme");
  const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  const effectiveDark = cur ? cur === "dark" : prefersDark;
  const next = effectiveDark ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  try {
    localStorage.setItem("komapress-theme", next);
  } catch {
    // Ignore storage failures
  }
});

// Populate grouped device presets cleanly
const presetGroups = new Map();
for (const p of DEVICE_PRESETS) {
  const grpName = p.group || "Devices";
  let grpEl = presetGroups.get(grpName);
  if (!grpEl) {
    grpEl = document.createElement("optgroup");
    grpEl.label = grpName;
    presetGroups.set(grpName, grpEl);
    els.presetSelect.appendChild(grpEl);
  }
  const opt = document.createElement("option");
  opt.value = p.id;
  opt.textContent = p.name;
  grpEl.appendChild(opt);
}
els.presetSelect.value = DEFAULT_CONFIG.device;
applyPreset(DEFAULT_CONFIG.device);
setReadingDirection(DEFAULT_CONFIG.rtl);

// Device preset change -> apply optimal per-device defaults automatically
els.presetSelect.addEventListener("change", () => {
  applyPreset(els.presetSelect.value);
  if (els.presetSelect.value === "custom") {
    els.widthInput.focus();
    els.widthInput.select();
  }
  scheduleRerender(80);
});

els.editSizeBtn.addEventListener("click", () => {
  els.presetSelect.value = "custom";
  updateDeviceAndControlStates();
  scheduleRerender(80);
  els.widthInput.focus();
  els.widthInput.select();
});

for (const input of [els.widthInput, els.heightInput]) {
  input.addEventListener("input", () => {
    const n = Math.round(Number(input.value));
    if (Number.isFinite(n) && n >= 64 && n <= 4096) {
      updateDeviceAndControlStates();
    }
  });
  input.addEventListener("change", () => {
    const clamped = clampInt(
      input.value,
      64,
      4096,
      input === els.widthInput ? DEFAULT_CONFIG.width : DEFAULT_CONFIG.height
    );
    input.value = String(clamped);
    if (els.presetSelect.value !== "custom") {
      els.presetSelect.value = "custom";
    }
    scheduleRerender();
  });
}

for (const input of [
  els.insetTopInput,
  els.insetRightInput,
  els.insetBottomInput,
  els.insetLeftInput,
  els.cornerPadInput,
]) {
  input.addEventListener("input", () => {
    const c = readCustomInsets();
    if (c.insets.some((v) => v > 0) || c.cornerPad > 0) {
      els.optBezelSafe.checked = true;
    }
    updateDeviceAndControlStates();
  });
  input.addEventListener("change", () => {
    input.value = String(clampInt(input.value, 0, 256, 0));
    const c = readCustomInsets();
    if (c.insets.some((v) => v > 0) || c.cornerPad > 0) {
      els.optBezelSafe.checked = true;
    }
    if (els.presetSelect.value !== "custom") {
      els.presetSelect.value = "custom";
    }
    scheduleRerender();
  });
}

// Reset button inside Advanced Tuning
els.resetPresetBtn.addEventListener("click", () => {
  const targetId = els.presetSelect.value === "custom" ? DEFAULT_CONFIG.device : els.presetSelect.value;
  els.presetSelect.value = targetId;
  applyPreset(targetId);
  scheduleRerender(60);
});

// Reading order segmented buttons
els.dirRtlBtn.addEventListener("click", () => {
  if (readingRtl) return;
  setReadingDirection(true);
  scheduleRerender(80);
});
els.dirLtrBtn.addEventListener("click", () => {
  if (!readingRtl) return;
  setReadingDirection(false);
  scheduleRerender(80);
});

// Select & toggle auto-rerender bindings
for (const el of [
  els.formatSelect,
  els.layoutSelect,
  els.landscapeRotSelect,
  els.ditherSelect,
  els.optSkipBlank,
  els.optPruneFolios,
  els.optSplitSpreads,
  els.optProgressBar,
  els.optPageNumbers,
  els.optBezelSafe,
  els.optThumbnail,
]) {
  el.addEventListener("change", () => scheduleRerender());
}

// Range sliders with live readout & zoom-bound coupling
for (const slider of [
  els.gammaInput,
  els.strengthInput,
  els.thresholdInput,
  els.targetZoomInput,
  els.maxZoomInput,
  els.panelGapInput,
  els.marginPadInput,
]) {
  slider.addEventListener("input", () => {
    if (slider === els.targetZoomInput && Number(els.targetZoomInput.value) > Number(els.maxZoomInput.value)) {
      els.maxZoomInput.value = els.targetZoomInput.value;
    } else if (slider === els.maxZoomInput && Number(els.maxZoomInput.value) < Number(els.targetZoomInput.value)) {
      els.targetZoomInput.value = els.maxZoomInput.value;
    }
    syncRangeReadouts();
    scheduleRerender(160);
  });
}

els.metaTitle.addEventListener("input", () => {
  updateMetaBadge();
  if (hasLoadedInput) {
    els.fileSummaryTitle.textContent = els.metaTitle.value.trim() || loadedDefaultTitle;
  }
});

// File picker & drop zone
const openFilePicker = (e) => {
  if (e) e.stopPropagation();
  els.fileInput.click();
};

els.browseBtn.addEventListener("click", openFilePicker);
els.replaceFilesBtn.addEventListener("click", openFilePicker);
els.dropZone.addEventListener("click", () => els.fileInput.click());
els.dropZone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    els.fileInput.click();
  }
});
els.fileInput.addEventListener("change", () => ingestFileObjects(els.fileInput.files));

// Global window drag-and-drop so files can be dropped anywhere
window.addEventListener("dragenter", (e) => {
  if (!e.dataTransfer || !Array.from(e.dataTransfer.types).includes("Files")) return;
  e.preventDefault();
  dragDepth++;
  els.dropOverlay.classList.remove("hidden");
});
window.addEventListener("dragover", (e) => {
  if (!e.dataTransfer || !Array.from(e.dataTransfer.types).includes("Files")) return;
  e.preventDefault();
});
window.addEventListener("dragleave", () => {
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) els.dropOverlay.classList.add("hidden");
});
window.addEventListener("drop", (e) => {
  e.preventDefault();
  dragDepth = 0;
  els.dropOverlay.classList.add("hidden");
  if (e.dataTransfer?.files?.length) {
    ingestFileObjects(e.dataTransfer.files);
  }
});

els.emptyDemoBtn.addEventListener("click", loadDemoPage);
els.statusBannerClose.addEventListener("click", clearBanner);

function startExportNow() {
  clearBanner();
  setBusy(true, `Packaging ${els.formatSelect.value.toUpperCase()}…`);
  els.progressFill.style.width = "78%";
  worker.postMessage({ type: "export", overrides: readConfig() });
}

els.exportBtn.addEventListener("click", () => {
  if (!hasLoadedInput) return;
  // Never export stale blobs if a debounced setting edit or in-flight render is pending!
  if (rerenderTimer !== null || pendingRerender || isBusy) {
    pendingExport = true;
    triggerRender();
    return;
  }
  startExportNow();
});

// Stage view tabs, pixel zoom, and pager
els.tabs.forEach((tab) => {
  tab.addEventListener("click", () => setView(tab.dataset.view));
});
els.pixelZoomToggle.addEventListener("change", updateViewVisibility);

els.prevBtn.addEventListener("click", stepPrev);
els.nextBtn.addEventListener("click", stepNext);

// Touch swipe navigation on mobile/tablet preview stage (disabled in 1:1 pixel scroll mode)
if (els.stageViewport) {
  let touchX0 = 0;
  let touchY0 = 0;
  let trackingSwipe = false;
  els.stageViewport.addEventListener("touchstart", (e) => {
    if (e.touches.length !== 1 || (currentView !== "panels" && els.pixelZoomToggle.checked)) {
      trackingSwipe = false;
      return;
    }
    touchX0 = e.touches[0].clientX;
    touchY0 = e.touches[0].clientY;
    trackingSwipe = true;
  }, { passive: true });
  els.stageViewport.addEventListener("touchend", (e) => {
    if (!trackingSwipe || !e.changedTouches.length) return;
    trackingSwipe = false;
    const dx = e.changedTouches[0].clientX - touchX0;
    const dy = e.changedTouches[0].clientY - touchY0;
    if (Math.abs(dx) >= 48 && Math.abs(dx) > Math.abs(dy) * 1.5) {
      if (dx < 0) stepNext();
      else stepPrev();
    }
  }, { passive: true });
}

document.addEventListener("keydown", (e) => {
  const tag = e.target?.tagName;
  if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
  if (e.metaKey || e.ctrlKey || e.altKey) return;

  if (e.key === "Escape") {
    clearBanner();
  } else if (e.key === "ArrowLeft") {
    stepPrev();
  } else if (e.key === "ArrowRight") {
    stepNext();
  } else if (e.key === "Home") {
    stepFirst();
  } else if (e.key === "End") {
    stepLast();
  } else if (e.key === "1") {
    setView("output");
  } else if (e.key === "2") {
    setView("compare");
  } else if (e.key === "3") {
    setView("panels");
  }
});

initTheme();
updateViewVisibility();
const isMobileWebKitMain =
  /iPhone|iPad|iPod/i.test(navigator.userAgent || "") ||
  (/Macintosh/i.test(navigator.userAgent || "") && (navigator.maxTouchPoints || 0) > 1);
worker.postMessage({ type: "init", mobileSafe: isMobileWebKitMain });
