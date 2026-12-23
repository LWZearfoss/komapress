/** Main UI controller for komapress v1.4.0 static WebAssembly studio. */

import { DEFAULT_CONFIG, DEVICE_PRESETS, getPreset } from "./presets.js";

const els = {
  wasmBadge: document.getElementById("wasmBadge"),
  dropZone: document.getElementById("dropZone"),
  fileInput: document.getElementById("fileInput"),
  browseBtn: document.getElementById("browseBtn"),
  demoBtn: document.getElementById("demoBtn"),
  emptyDemoBtn: document.getElementById("emptyDemoBtn"),
  fileSummary: document.getElementById("fileSummary"),
  presetSelect: document.getElementById("presetSelect"),
  widthInput: document.getElementById("widthInput"),
  heightInput: document.getElementById("heightInput"),
  formatSelect: document.getElementById("formatSelect"),
  layoutSelect: document.getElementById("layoutSelect"),
  ditherSelect: document.getElementById("ditherSelect"),
  dirSelect: document.getElementById("dirSelect"),
  optSplitSpreads: document.getElementById("optSplitSpreads"),
  optPruneFolios: document.getElementById("optPruneFolios"),
  optDiagonal: document.getElementById("optDiagonal"),
  optSplitWide: document.getElementById("optSplitWide"),
  optSkipBlank: document.getElementById("optSkipBlank"),
  optProgressBar: document.getElementById("optProgressBar"),
  optPageNumbers: document.getElementById("optPageNumbers"),
  optThumbnail: document.getElementById("optThumbnail"),
  metaTitle: document.getElementById("metaTitle"),
  metaAuthor: document.getElementById("metaAuthor"),
  metaLang: document.getElementById("metaLang"),
  gammaInput: document.getElementById("gammaInput"),
  gammaVal: document.getElementById("gammaVal"),
  strengthInput: document.getElementById("strengthInput"),
  strengthVal: document.getElementById("strengthVal"),
  renderBtn: document.getElementById("renderBtn"),
  exportBtn: document.getElementById("exportBtn"),
  tabs: Array.from(document.querySelectorAll(".tab")),
  pixelZoomToggle: document.getElementById("pixelZoomToggle"),
  prevBtn: document.getElementById("prevBtn"),
  nextBtn: document.getElementById("nextBtn"),
  pageCounter: document.getElementById("pageCounter"),
  progressBarWrap: document.getElementById("progressBarWrap"),
  progressFill: document.getElementById("progressFill"),
  progressText: document.getElementById("progressText"),
  statsBar: document.getElementById("statsBar"),
  statScreens: document.getElementById("statScreens"),
  statZoom: document.getElementById("statZoom"),
  statWasm: document.getElementById("statWasm"),
  statSize: document.getElementById("statSize"),
  emptyState: document.getElementById("emptyState"),
  previewContainer: document.getElementById("previewContainer"),
  srcFigure: document.getElementById("srcFigure"),
  srcCaption: document.getElementById("srcCaption"),
  srcCanvas: document.getElementById("srcCanvas"),
  outFigure: document.getElementById("outFigure"),
  outCaption: document.getElementById("outCaption"),
  outCanvas: document.getElementById("outCanvas"),
};

const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });

let hasLoadedInput = false;
let isBusy = false;
let currentView = "output"; // "output" | "compare" | "panels"
let totalScreens = 0;
let currentIdx = 0;
let rerenderTimer = null;

function formatBytes(n) {
  if (n >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(2)} MB`;
  return `${Math.max(1, Math.round(n / 1024))} KB`;
}

function readConfig() {
  const fmt = els.formatSelect.value;
  return {
    ...DEFAULT_CONFIG,
    device: els.presetSelect.value,
    width: Math.max(64, Math.min(4096, Number(els.widthInput.value) || 552)),
    height: Math.max(64, Math.min(4096, Number(els.heightInput.value) || 768)),
    format: fmt,
    bitDepth: fmt === "xtch" ? 2 : 1,
    layoutMode: els.layoutSelect.value,
    ditherMode: els.ditherSelect.value,
    rtl: els.dirSelect.value === "rtl",
    splitSpreads: els.optSplitSpreads.checked,
    prunePageNumbers: els.optPruneFolios.checked,
    diagonalPanels: els.optDiagonal.checked,
    splitWidePanels: els.optSplitWide.checked,
    skipBlankPages: els.optSkipBlank.checked,
    progressBar: els.optProgressBar.checked,
    pageNumbers: els.optPageNumbers.checked,
    embedThumbnail: els.optThumbnail.checked,
    gamma: Number(els.gammaInput.value) || 1.06,
    ditherStrength: Number(els.strengthInput.value) || 0.94,
    title: els.metaTitle.value.trim(),
    author: els.metaAuthor.value.trim(),
    language: els.metaLang.value.trim() || "en",
  };
}

function updateExportButtonLabel() {
  const extMap = { xtc: ".XTC", xtch: ".XTCH", epub: ".EPUB", cbz: ".CBZ" };
  els.exportBtn.textContent = `Download ${extMap[els.formatSelect.value] || ".XTC"}`;
  els.ditherSelect.disabled = els.formatSelect.value === "xtch";
}

function setBusy(busy, label = "") {
  isBusy = busy;
  els.renderBtn.disabled = busy || !hasLoadedInput;
  els.exportBtn.disabled = busy || totalScreens === 0;
  if (busy) {
    els.progressBarWrap.classList.remove("hidden");
    if (label) els.progressText.textContent = label;
  } else {
    els.progressBarWrap.classList.add("hidden");
  }
}

function updateViewVisibility() {
  if (totalScreens === 0) return;
  els.emptyState.classList.add("hidden");
  els.previewContainer.classList.remove("hidden");
  els.srcFigure.classList.toggle("hidden", currentView === "output");
  els.outFigure.classList.toggle("hidden", currentView === "panels");
  els.previewContainer.classList.toggle("native-zoom", els.pixelZoomToggle.checked);
}

function updatePager() {
  els.pageCounter.textContent = totalScreens > 0 ? `${currentIdx + 1} / ${totalScreens}` : "0 / 0";
  els.prevBtn.disabled = currentIdx <= 0;
  els.nextBtn.disabled = currentIdx >= totalScreens - 1;
}

function triggerRender() {
  if (!hasLoadedInput || isBusy) return;
  setBusy(true, "Rendering with C11 WASM...");
  els.progressFill.style.width = "10%";
  worker.postMessage({ type: "render", config: readConfig() });
}

function scheduleRerender() {
  updateExportButtonLabel();
  if (!hasLoadedInput) return;
  clearTimeout(rerenderTimer);
  rerenderTimer = setTimeout(() => triggerRender(), 140);
}

async function ingestFileObjects(fileList) {
  const arr = Array.from(fileList || []);
  if (!arr.length) return;
  setBusy(true, `Reading ${arr.length} file(s)...`);
  els.progressFill.style.width = "5%";

  const payloads = [];
  const transfers = [];
  for (const f of arr) {
    const buf = await f.arrayBuffer();
    payloads.push({ name: f.name, type: f.type, buffer: buf });
    transfers.push(buf);
  }
  worker.postMessage({ type: "load", files: payloads }, transfers);
}

async function loadDemoPage() {
  setBusy(true, "Fetching official demo page...");
  els.progressFill.style.width = "15%";
  try {
    const resp = await fetch("/demo/black_jack_p17.jpg");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const buf = await resp.arrayBuffer();
    els.metaTitle.value = "Give My Regards to Black Jack (Demo)";
    els.metaAuthor.value = "SHUHO SATO";
    worker.postMessage(
      { type: "load", files: [{ name: "Give My Regards to Black Jack p17.jpg", type: "image/jpeg", buffer: buf }] },
      [buf]
    );
  } catch (err) {
    setBusy(false);
    els.wasmBadge.textContent = `Demo load failed: ${err.message}`;
    els.wasmBadge.className = "pill pill-err";
  }
}

function drawPreview(msg) {
  // Draw E-Ink Output Screen
  els.outCanvas.width = msg.outW;
  els.outCanvas.height = msg.outH;
  const octx = els.outCanvas.getContext("2d");
  octx.putImageData(new ImageData(new Uint8ClampedArray(msg.outRgba), msg.outW, msg.outH), 0, 0);
  const fmtLbl = els.formatSelect.value === "xtch" ? "2-bit XTH" : "1-bit XTG";
  els.outCaption.textContent =
    `Screen ${msg.index + 1}/${totalScreens} · ${msg.outW}×${msg.outH} ${fmtLbl} · ${msg.zoom.toFixed(2)}× zoom (${msg.panelCount} panel${msg.panelCount > 1 ? "s" : ""})`;

  // Draw Source Page + Detected Panel Overlays (with polygon outlines & reading order numbers)
  els.srcCanvas.width = msg.srcW;
  els.srcCanvas.height = msg.srcH;
  const sctx = els.srcCanvas.getContext("2d");
  sctx.putImageData(new ImageData(new Uint8ClampedArray(msg.srcRgba), msg.srcW, msg.srcH), 0, 0);

  const colors = ["#b08a47", "#1e6bd6", "#1d8a55", "#c23b3b", "#8a42c2", "#d97706"];
  msg.regions.forEach((r, idx) => {
    const color = colors[idx % colors.length];
    sctx.save();
    sctx.lineWidth = Math.max(3, Math.round(msg.srcW / 240));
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
    // Order badge
    const [bx0, by0] = r.box;
    const rad = Math.max(16, Math.round(msg.srcW / 44));
    sctx.fillStyle = color;
    sctx.beginPath();
    sctx.arc(bx0 + rad + 6, by0 + rad + 6, rad, 0, Math.PI * 2);
    sctx.fill();
    sctx.fillStyle = "#ffffff";
    sctx.font = `bold ${Math.round(rad * 1.15)}px -apple-system, sans-serif`;
    sctx.textAlign = "center";
    sctx.textBaseline = "middle";
    sctx.fillText(String(idx + 1), bx0 + rad + 6, by0 + rad + 7);
    sctx.restore();
  });

  const diagCount = msg.regions.filter((r) => !!r.polygon).length;
  els.srcCaption.textContent =
    `Source (${msg.srcW}×${msg.srcH}) · ${msg.regions.length} panels detected` +
    (diagCount ? ` (${diagCount} polygon-masked)` : "");

  updateViewVisibility();
}

worker.onmessage = (ev) => {
  const msg = ev.data;
  if (msg.type === "ready") {
    els.wasmBadge.textContent = "C11 WASM Active (12.6 KB)";
    els.wasmBadge.className = "pill pill-ok";
  } else if (msg.type === "status") {
    els.progressText.textContent = msg.text;
  } else if (msg.type === "progress") {
    const pct = Math.max(5, Math.min(99, Math.round((msg.current / Math.max(1, msg.total)) * 100)));
    els.progressFill.style.width = `${pct}%`;
    els.progressText.textContent = msg.text;
  } else if (msg.type === "loaded") {
    hasLoadedInput = true;
    els.fileSummary.classList.remove("hidden");
    els.fileSummary.textContent =
      `Loaded ${msg.chapterCount} chapter(s), ${msg.pageCount} page(s)` +
      (msg.meta.title ? ` — ${msg.meta.title}` : "");
    if (msg.meta.title && !els.metaTitle.value) els.metaTitle.value = msg.meta.title;
    if (msg.meta.author && !els.metaAuthor.value) els.metaAuthor.value = msg.meta.author;
    if (msg.meta.language) els.metaLang.value = msg.meta.language;
    if (msg.meta.rtlHint !== null) els.dirSelect.value = msg.meta.rtlHint ? "rtl" : "ltr";
    setBusy(false);
    triggerRender();
  } else if (msg.type === "rendered") {
    totalScreens = msg.totalScreens;
    currentIdx = 0;
    els.statsBar.classList.remove("hidden");
    els.statScreens.textContent = String(msg.totalScreens);
    els.statZoom.textContent = `${msg.avgZoom.toFixed(2)}×`;
    els.statWasm.textContent = `${msg.wasmPerScreenMs.toFixed(2)} ms`;
    els.statSize.textContent = formatBytes(msg.estBytes);
    updatePager();
    setBusy(false);
  } else if (msg.type === "preview") {
    currentIdx = msg.index;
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
  } else if (msg.type === "error") {
    setBusy(false);
    els.wasmBadge.textContent = `Error: ${msg.message}`;
    els.wasmBadge.className = "pill pill-err";
  }
};

// Populate device presets
for (const p of DEVICE_PRESETS) {
  const opt = document.createElement("option");
  opt.value = p.id;
  opt.textContent = p.id === "custom" ? p.name : `${p.name} (${p.width}×${p.height})`;
  els.presetSelect.appendChild(opt);
}
els.presetSelect.value = DEFAULT_CONFIG.device;

els.presetSelect.addEventListener("change", () => {
  const p = getPreset(els.presetSelect.value);
  if (p.id !== "custom") {
    els.widthInput.value = String(p.width);
    els.heightInput.value = String(p.height);
  }
  scheduleRerender();
});

for (const input of [els.widthInput, els.heightInput]) {
  input.addEventListener("change", () => {
    els.presetSelect.value = "custom";
    scheduleRerender();
  });
}

for (const el of [
  els.formatSelect, els.layoutSelect, els.ditherSelect, els.dirSelect,
  els.optSplitSpreads, els.optPruneFolios, els.optDiagonal, els.optSplitWide,
  els.optSkipBlank, els.optProgressBar, els.optPageNumbers, els.optThumbnail,
]) {
  el.addEventListener("change", scheduleRerender);
}

els.gammaInput.addEventListener("input", () => {
  els.gammaVal.textContent = Number(els.gammaInput.value).toFixed(2);
  scheduleRerender();
});
els.strengthInput.addEventListener("input", () => {
  els.strengthVal.textContent = Number(els.strengthInput.value).toFixed(2);
  scheduleRerender();
});

// Drag & drop + file picker
els.browseBtn.addEventListener("click", (e) => { e.stopPropagation(); els.fileInput.click(); });
els.dropZone.addEventListener("click", () => els.fileInput.click());
els.fileInput.addEventListener("change", () => ingestFileObjects(els.fileInput.files));
els.dropZone.addEventListener("dragover", (e) => { e.preventDefault(); els.dropZone.classList.add("dragover"); });
els.dropZone.addEventListener("dragleave", () => els.dropZone.classList.remove("dragover"));
els.dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  els.dropZone.classList.remove("dragover");
  ingestFileObjects(e.dataTransfer?.files);
});

els.demoBtn.addEventListener("click", (e) => { e.stopPropagation(); loadDemoPage(); });
els.emptyDemoBtn.addEventListener("click", loadDemoPage);
els.renderBtn.addEventListener("click", triggerRender);
els.exportBtn.addEventListener("click", () => {
  setBusy(true, "Packaging volume...");
  els.progressFill.style.width = "75%";
  worker.postMessage({ type: "export", overrides: readConfig() });
});

els.tabs.forEach((tab) => {
  tab.addEventListener("click", () => {
    els.tabs.forEach((t) => t.classList.remove("active"));
    tab.classList.add("active");
    currentView = tab.dataset.view;
    updateViewVisibility();
  });
});

els.pixelZoomToggle.addEventListener("change", updateViewVisibility);

els.prevBtn.addEventListener("click", () => {
  if (currentIdx > 0) worker.postMessage({ type: "preview", index: currentIdx - 1 });
});
els.nextBtn.addEventListener("click", () => {
  if (currentIdx < totalScreens - 1) worker.postMessage({ type: "preview", index: currentIdx + 1 });
});

document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  if (e.key === "ArrowLeft" && currentIdx > 0) {
    worker.postMessage({ type: "preview", index: currentIdx - 1 });
  } else if (e.key === "ArrowRight" && currentIdx < totalScreens - 1) {
    worker.postMessage({ type: "preview", index: currentIdx + 1 });
  }
});

updateExportButtonLabel();
worker.postMessage({ type: "init" });
