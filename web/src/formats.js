/**
 * Strict CrossPoint v2.1.0 .xtc/.xtch container builder, .cbz (+ComicInfo.xml),
 * Fixed-Layout Pre-Paginated EPUB 3.0 exporter, and XTG/XTH bitplane RGBA decoder.
 */

import { rotateGray90 } from "./image_ops.js";
import { stampOverlayOnGray } from "./overlay.js";
import {
  MAX_WASM_DIM,
  XTG_HEADER_SIZE,
  buildXtcVolumeWasm,
  decodePageBlobToGrayWasm,
} from "./wasm.js";
import { buildZip } from "./zip.js";

function cleanXml(str) {
  const s = String(str || "").replace(/[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]/g, "");
  let out = "";
  for (let i = 0; i < s.length; i++) {
    const code = s.charCodeAt(i);
    if (code >= 0xd800 && code <= 0xdbff) {
      const next = i + 1 < s.length ? s.charCodeAt(i + 1) : 0;
      if (next >= 0xdc00 && next <= 0xdfff) {
        out += s[i] + s[i + 1];
        i++;
      }
    } else if (code < 0xdc00 || code > 0xdfff) {
      out += s[i];
    }
  }
  return out;
}

function xmlEscape(str) {
  return cleanXml(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

/** Decode an XTG (1-bit) or XTH (2-bit) blob back to grayscale Uint8Array { gray, w, h } via C11-WASM. */
export function decodePageBlobToGray(blob) {
  return decodePageBlobToGrayWasm(blob);
}

/** Decode an XTG/XTH blob to RGBA ImageData pixels (optionally un-rotating landscape_halves for upright preview). */
export function decodePageBlobToRgba(blob, landscapeRotation = null) {
  let { gray, w, h } = decodePageBlobToGray(blob);
  if (landscapeRotation === "cw") {
    ({ gray, w, h } = rotateGray90(gray, w, h, "ccw"));
  } else if (landscapeRotation === "ccw") {
    ({ gray, w, h } = rotateGray90(gray, w, h, "cw"));
  }
  const rgba = new Uint8ClampedArray(w * h * 4);
  for (let i = 0, j = 0; i < gray.length; i++, j += 4) {
    const v = gray[i];
    rgba[j] = v;
    rgba[j + 1] = v;
    rgba[j + 2] = v;
    rgba[j + 3] = 255;
  }
  return { rgba, w, h };
}

/**
 * Assemble a CrossPoint v2.1.0 .xtc / .xtch binary container from chapter page blobs via C11-WASM.
 * chapters: [{ name: string, blobs: Uint8Array[] }]
 */
export function buildXtcVolume({ title, author, publisher, language, chapters, config }) {
  const validChaps = chapters.filter((c) => c.blobs.length > 0);
  const allBlobs = [];
  const chapRecords = [];
  for (const ch of validChaps) {
    const startIdx = allBlobs.length;
    allBlobs.push(...ch.blobs);
    chapRecords.push({ name: ch.name, start: startIdx + 1, end: allBlobs.length }); // 1-based!
  }
  const pageCount = allBlobs.length;
  if (pageCount === 0) throw new Error("Cannot build empty XTC volume");
  if (pageCount > 65535) throw new Error("XTC container supports at most 65535 pages");

  const isXth = config.bitDepth === 2;
  const expectedMagic2 = isXth ? 0x48 : 0x47;
  let volW = 0;
  let volH = 0;
  for (let i = 0; i < allBlobs.length; i++) {
    const b = allBlobs[i];
    if (!(b instanceof Uint8Array) || b.length < XTG_HEADER_SIZE) {
      throw new Error(`Page ${i} blob is truncated (${b ? b.length : 0} bytes)`);
    }
    if (b[0] !== 0x58 || b[1] !== 0x54 || b[2] !== expectedMagic2 || b[3] !== 0x00) {
      throw new Error(`Page ${i} blob magic mismatch for ${isXth ? "XTCH" : "XTC"} container`);
    }
    const bdv = new DataView(b.buffer, b.byteOffset, XTG_HEADER_SIZE);
    const pw = bdv.getUint16(4, true);
    const ph = bdv.getUint16(6, true);
    const declared = bdv.getUint32(10, true);
    if (pw < 1 || ph < 1 || pw > MAX_WASM_DIM || ph > MAX_WASM_DIM || b[8] !== 0 || b[9] !== 0) {
      throw new Error(`Page ${i} blob has invalid header (${pw}x${ph}, cm=${b[8]}, comp=${b[9]})`);
    }
    const expPayload = isXth ? pw * ((ph + 7) >> 3) * 2 : ((pw + 7) >> 3) * ph;
    if (declared !== expPayload || b.length !== XTG_HEADER_SIZE + expPayload) {
      throw new Error(`Page ${i} blob payload mismatch: declared=${declared}, expected=${expPayload}, len=${b.length}`);
    }
    if (i === 0) {
      volW = pw;
      volH = ph;
    } else if (pw !== volW || ph !== volH) {
      throw new Error(`Page ${i} dimensions (${pw}x${ph}) do not match volume (${volW}x${volH})`);
    }
  }

  const landRot = (config.layoutMode === "landscape_halves" && config.width < config.height)
    ? (config.landscapeRotation || "cw")
    : null;
  const rotMode = landRot === "cw" ? 1 : landRot === "ccw" ? 2 : 0;
  const activeInsets = config.bezelSafeArea ? (config.bezelInsets || [0, 0, 0, 0]) : [0, 0, 0, 0];
  const activeCornerPad = config.bezelSafeArea ? (config.footerCornerPad || 0) : 0;

  return buildXtcVolumeWasm({
    bitDepth: isXth ? 2 : 1,
    width: volW,
    height: volH,
    rtl: !!config.rtl,
    title: title || "Untitled",
    author: author || "",
    publisher: publisher || "",
    language: language || "en",
    createdTs: Math.floor(Date.now() / 1000),
    chapters: chapRecords,
    pageBlobs: allBlobs,
    pageRots: new Int32Array(pageCount).fill(rotMode),
    showProgressBar: !!config.progressBar,
    barHeight: config.progressBarHeight ?? 4,
    skipCover: config.progressBarSkipCover !== false,
    showPageNumbers: !!config.pageNumbers,
    insets: activeInsets,
    cornerPad: activeCornerPad,
    embedThumbnail: !!config.embedThumbnail,
  });
}

async function grayToEncodedImageBytes(gray, w, h, mime = "image/png", quality = 0.9) {
  const c = new OffscreenCanvas(w, h);
  const ctx = c.getContext("2d");
  const img = ctx.createImageData(w, h);
  const d = img.data;
  for (let i = 0, j = 0; i < gray.length; i++, j += 4) {
    const v = gray[i];
    d[j] = v; d[j + 1] = v; d[j + 2] = v; d[j + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  const blob = await c.convertToBlob({ type: mime, quality });
  return new Uint8Array(await blob.arrayBuffer());
}

/** Export pre-cropped e-ink canvases as a CBZ archive with ComicInfo.xml. */
export async function buildCbzVolume({ title, author, publisher, language, chapters, config }) {
  const te = new TextEncoder();
  const allScreens = [];
  const chapStarts = [];
  for (const ch of chapters) {
    if (!ch.screens.length) continue;
    chapStarts.push({ idx: allScreens.length, name: ch.name });
    for (const s of ch.screens) allScreens.push(s);
  }
  const total = allScreens.length;
  if (total === 0) throw new Error("Cannot build empty CBZ volume");
  const cleanTitle = cleanXml(title || "").trim() || "Untitled";
  const files = [];
  const pagesXml = [];

  const rawInsets = config.bezelSafeArea ? (config.bezelInsets || [0, 0, 0, 0]) : [0, 0, 0, 0];
  const isLandPortrait = config.layoutMode === "landscape_halves" && config.width < config.height;
  const rotDir = isLandPortrait ? (config.landscapeRotation || "cw") : null;
  const logicalInsets = rotDir
    ? (rotDir === "cw"
      ? [rawInsets[1], rawInsets[2], rawInsets[3], rawInsets[0]]
      : [rawInsets[3], rawInsets[0], rawInsets[1], rawInsets[2]])
    : rawInsets;

  for (let i = 0; i < total; i++) {
    const s = allScreens[i];
    const hasVisual = !!s.visualGray;
    const srcGray = hasVisual ? s.visualGray : s.gray;
    const sw = hasVisual ? s.visualW : s.w;
    const sh = hasVisual ? s.visualH : s.h;
    const stamped = stampOverlayOnGray(
      srcGray, sw, sh, i, total, chapStarts.map((c) => c.idx),
      {
        showProgressBar: !!config.progressBar,
        showPageNumbers: !!config.pageNumbers,
        barHeight: config.progressBarHeight ?? 4,
        bitDepth: config.bitDepth,
        skipCover: config.progressBarSkipCover !== false,
        insets: hasVisual ? logicalInsets : rawInsets,
        cornerPad: config.bezelSafeArea ? (config.footerCornerPad || 0) : 0,
        landscapeRotation: hasVisual ? null : rotDir,
      }
    );
    const png = await grayToEncodedImageBytes(stamped, sw, sh, "image/png");
    files.push({ name: `page_${String(i + 1).padStart(4, "0")}.png`, data: png, store: true });
    const bm = chapStarts.find((c) => c.idx === i);
    const attrs = i === 0 ? ' Type="FrontCover"' : "";
    const bmAttr = bm ? ` Bookmark="${xmlEscape(bm.name)}"` : "";
    pagesXml.push(`    <Page Image="${i}"${attrs}${bmAttr} ImageWidth="${sw}" ImageHeight="${sh}" />`);
  }

  const comicInfo = `<?xml version="1.0" encoding="utf-8"?>
<ComicInfo>
  <Title>${xmlEscape(cleanTitle)}</Title>
  <Writer>${xmlEscape(author || "")}</Writer>
  <Publisher>${xmlEscape(publisher || "")}</Publisher>
  <LanguageISO>${xmlEscape(language || "en")}</LanguageISO>
  <PageCount>${total}</PageCount>
  <Manga>${config.rtl ? "YesAndRightToLeft" : "No"}</Manga>
  <Pages>
${pagesXml.join("\n")}
  </Pages>
</ComicInfo>
`;
  files.unshift({ name: "ComicInfo.xml", data: te.encode(comicInfo), store: false });
  return buildZip(files);
}

/** Export pre-cropped e-ink canvases as a Fixed-Layout Pre-Paginated EPUB 3.0 book. */
export async function buildEpubVolume({ title, author, publisher, language, chapters, config }) {
  const te = new TextEncoder();
  const cleanTitle = cleanXml(title || "").trim() || "Untitled";
  const cleanAuthor = cleanXml(author || "").trim() || "Unknown";
  const cleanLang = cleanXml(language || "").trim() || "en";
  const prog = config.rtl ? "rtl" : "ltr";

  const allScreens = [];
  const chapStarts = [];
  for (const ch of chapters) {
    if (!ch.screens.length) continue;
    chapStarts.push({ idx: allScreens.length, name: ch.name || `Chapter ${chapStarts.length + 1}` });
    for (const s of ch.screens) allScreens.push(s);
  }
  const total = allScreens.length;
  if (total === 0) throw new Error("Cannot build empty EPUB volume");
  const uid = `urn:komapress:${Date.now().toString(16)}`;
  const modified = new Date().toISOString().replace(/\.\d+Z$/, "Z");

  const files = [
    { name: "mimetype", data: te.encode("application/epub+zip"), store: true },
    {
      name: "META-INF/container.xml",
      data: te.encode(
        '<?xml version="1.0" encoding="utf-8"?>\n' +
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n' +
        '  <rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>\n' +
        "</container>\n"
      ),
      store: false,
    },
  ];

  const manifestItems = [
    '    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>',
    '    <item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>',
  ];
  const spineItems = [];

  const rawInsets = config.bezelSafeArea ? (config.bezelInsets || [0, 0, 0, 0]) : [0, 0, 0, 0];
  const isLandPortrait = config.layoutMode === "landscape_halves" && config.width < config.height;
  const rotDir = isLandPortrait ? (config.landscapeRotation || "cw") : null;
  const logicalInsets = rotDir
    ? (rotDir === "cw"
      ? [rawInsets[1], rawInsets[2], rawInsets[3], rawInsets[0]]
      : [rawInsets[3], rawInsets[0], rawInsets[1], rawInsets[2]])
    : rawInsets;

  for (let i = 0; i < total; i++) {
    const num = String(i + 1).padStart(4, "0");
    const s = allScreens[i];
    const hasVisual = !!s.visualGray;
    const srcGray = hasVisual ? s.visualGray : s.gray;
    const sw = hasVisual ? s.visualW : s.w;
    const sh = hasVisual ? s.visualH : s.h;
    const stamped = stampOverlayOnGray(
      srcGray, sw, sh, i, total, chapStarts.map((c) => c.idx),
      {
        showProgressBar: !!config.progressBar,
        showPageNumbers: !!config.pageNumbers,
        barHeight: config.progressBarHeight ?? 4,
        bitDepth: config.bitDepth,
        skipCover: config.progressBarSkipCover !== false,
        insets: hasVisual ? logicalInsets : rawInsets,
        cornerPad: config.bezelSafeArea ? (config.footerCornerPad || 0) : 0,
        landscapeRotation: hasVisual ? null : rotDir,
      }
    );
    const png = await grayToEncodedImageBytes(stamped, sw, sh, "image/png");
    files.push({ name: `OEBPS/images/page_${num}.png`, data: png, store: true });

    const xhtml = `<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="${xmlEscape(cleanLang)}">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=${sw}, height=${sh}"/>
  <title>Page ${i + 1}</title>
  <style>html,body{margin:0;padding:0;width:100%;height:100%;background:#fff;}img{display:block;width:100%;height:100%;object-fit:contain;}</style>
</head>
<body><img src="../images/page_${num}.png" alt="Page ${i + 1}"/></body>
</html>
`;
    files.push({ name: `OEBPS/text/page_${num}.xhtml`, data: te.encode(xhtml), store: false });

    const covProp = i === 0 ? ' properties="cover-image"' : "";
    manifestItems.push(`    <item id="img_${num}" href="images/page_${num}.png" media-type="image/png"${covProp}/>`);
    manifestItems.push(`    <item id="page_${num}" href="text/page_${num}.xhtml" media-type="application/xhtml+xml"/>`);
    spineItems.push(`    <itemref idref="page_${num}"/>`);
  }

  const navLis = chapStarts.map(
    (c) => `      <li><a href="text/page_${String(c.idx + 1).padStart(4, "0")}.xhtml">${xmlEscape(c.name)}</a></li>`
  );
  const navXhtml = `<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">
<head><meta charset="utf-8"/><title>${xmlEscape(cleanTitle)}</title></head>
<body>
  <nav epub:type="toc" id="toc">
    <h1>Contents</h1>
    <ol>
${navLis.join("\n")}
    </ol>
  </nav>
</body>
</html>
`;
  const ncxPoints = chapStarts.map(
    (c, idx) =>
      `    <navPoint id="np-${idx + 1}" playOrder="${idx + 1}">\n` +
      `      <navLabel><text>${xmlEscape(c.name)}</text></navLabel>\n` +
      `      <content src="text/page_${String(c.idx + 1).padStart(4, "0")}.xhtml"/>\n` +
      `    </navPoint>`
  );
  const tocNcx = `<?xml version="1.0" encoding="utf-8"?>
<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">
  <head><meta name="dtb:uid" content="${xmlEscape(uid)}"/></head>
  <docTitle><text>${xmlEscape(cleanTitle)}</text></docTitle>
  <navMap>
${ncxPoints.join("\n")}
  </navMap>
</ncx>
`;

  const pubXml = publisher ? `    <dc:publisher>${xmlEscape(publisher)}</dc:publisher>\n` : "";
  const opf = `<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="bookid" prefix="rendition: http://www.idpf.org/vocab/rendition/#">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="bookid">${xmlEscape(uid)}</dc:identifier>
    <dc:title>${xmlEscape(cleanTitle)}</dc:title>
    <dc:creator>${xmlEscape(cleanAuthor)}</dc:creator>
${pubXml}    <dc:language>${xmlEscape(cleanLang)}</dc:language>
    <meta property="dcterms:modified">${modified}</meta>
    <meta property="rendition:layout">pre-paginated</meta>
    <meta property="rendition:orientation">auto</meta>
    <meta property="rendition:spread">none</meta>
  </metadata>
  <manifest>
${manifestItems.join("\n")}
  </manifest>
  <spine toc="ncx" page-progression-direction="${prog}">
${spineItems.join("\n")}
  </spine>
</package>
`;

  files.push(
    { name: "OEBPS/content.opf", data: te.encode(opf), store: false },
    { name: "OEBPS/nav.xhtml", data: te.encode(navXhtml), store: false },
    { name: "OEBPS/toc.ncx", data: te.encode(tocNcx), store: false }
  );

  return buildZip(files);
}
