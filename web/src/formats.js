/**
 * Strict CrossPoint v2.1.0 .xtc/.xtch container builder, .cbz (+ComicInfo.xml),
 * Fixed-Layout Pre-Paginated EPUB 3.0 exporter, and XTG/XTH bitplane RGBA decoder.
 */

import { resizeGray, rotateGray90 } from "./image_ops.js";
import { stampOverlayOnBlob, stampOverlayOnGray } from "./overlay.js";
import { XTG_HEADER_SIZE, renderCanvasToPageWasm } from "./wasm.js";
import { buildZip } from "./zip.js";

const XTC_HEADER_SIZE = 56;
const XTC_METADATA_SIZE = 256;
const XTC_CHAPTER_ENTRY_SIZE = 96;
const XTC_PAGE_ENTRY_SIZE = 16;

function encodeUtf8Fixed(str, maxBytes) {
  const te = new TextEncoder();
  const raw = te.encode(str || "");
  const out = new Uint8Array(maxBytes);
  let len = Math.min(raw.length, maxBytes - 1);
  // Avoid cutting inside a multi-byte UTF-8 character
  while (len > 0 && (raw[len] & 0xc0) === 0x80) len--;
  out.set(raw.subarray(0, len), 0);
  return out;
}

function xmlEscape(str) {
  return String(str || "")
    .replace(/[\x00-\x08\x0b\x0c\x0e-\x1f]/g, "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

/** Decode an XTG (1-bit) or XTH (2-bit) blob back to grayscale Uint8Array { gray, w, h }. */
export function decodePageBlobToGray(blob) {
  const isXth = blob[2] === 0x48;
  const dv = new DataView(blob.buffer, blob.byteOffset, XTG_HEADER_SIZE);
  const w = dv.getUint16(4, true);
  const h = dv.getUint16(6, true);
  const gray = new Uint8Array(w * h);

  if (!isXth) {
    const rowBytes = (w + 7) >> 3;
    for (let y = 0; y < h; y++) {
      const rowOff = XTG_HEADER_SIZE + y * rowBytes;
      const dstOff = y * w;
      for (let x = 0; x < w; x++) {
        const bit = (blob[rowOff + (x >> 3)] >> (7 - (x & 7))) & 1;
        gray[dstOff + x] = bit ? 255 : 0;
      }
    }
  } else {
    const colBytes = (h + 7) >> 3;
    const planeSize = w * colBytes;
    const lut = [255, 85, 170, 0]; // CrossPoint XTH: (b1<<1)|b2: 00->255, 01->85 (dark), 10->170 (light), 11->0
    for (let x = 0; x < w; x++) {
      const colOff = (w - 1 - x) * colBytes;
      for (let y = 0; y < h; y++) {
        const idx = colOff + (y >> 3);
        const shift = 7 - (y & 7);
        const b1 = (blob[XTG_HEADER_SIZE + idx] >> shift) & 1;
        const b2 = (blob[XTG_HEADER_SIZE + planeSize + idx] >> shift) & 1;
        gray[y * w + x] = lut[(b1 << 1) | b2];
      }
    }
  }
  return { gray, w, h };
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

function buildCoverThumbnailXtg(firstBlob, landscapeRotation) {
  let { gray, w, h } = decodePageBlobToGray(firstBlob);
  if (landscapeRotation === "cw") ({ gray, w, h } = rotateGray90(gray, w, h, "ccw"));
  else if (landscapeRotation === "ccw") ({ gray, w, h } = rotateGray90(gray, w, h, "cw"));

  const maxSide = 200;
  const scale = Math.min(maxSide / w, maxSide / h, 1.0);
  const tw = Math.max(8, Math.round(w * scale));
  const th = Math.max(8, Math.round(h * scale));
  const small = resizeGray(gray, w, h, tw, th);
  const { blob } = renderCanvasToPageWasm(small, tw, th, {
    bitDepth: 1,
    ditherMode: "floyd",
    gamma: 1.0,
    ditherStrength: 0.94,
    ditherThreshold: 128.0,
  });
  return { blob, w: tw, h: th };
}

/**
 * Assemble a CrossPoint v2.1.0 .xtc / .xtch binary container from chapter page blobs.
 * chapters: [{ name: string, blobs: Uint8Array[] }]
 */
export function buildXtcVolume({ title, author, publisher, language, chapters, config }) {
  const validChaps = chapters.filter((c) => c.blobs.length > 0);
  const allBlobs = [];
  const chapRecords = [];
  const chapStarts = [];
  for (const ch of validChaps) {
    const startIdx = allBlobs.length;
    chapStarts.push(startIdx);
    allBlobs.push(...ch.blobs);
    chapRecords.push({ name: ch.name, start: startIdx + 1, end: allBlobs.length }); // 1-based!
  }
  const pageCount = allBlobs.length;
  if (pageCount === 0) throw new Error("Cannot build empty XTC volume");
  if (pageCount > 65535) throw new Error("XTC container supports at most 65535 pages");

  const landRot = (config.layoutMode === "landscape_halves" && config.width !== config.height)
    ? (config.landscapeRotation || "cw")
    : null;
  const activeInsets = config.bezelSafeArea ? (config.bezelInsets || [0, 0, 0, 0]) : [0, 0, 0, 0];
  const activeCornerPad = config.bezelSafeArea ? (config.footerCornerPad || 0) : 0;
  const finalBlobs = (config.progressBar || config.pageNumbers)
    ? allBlobs.map((b, idx) =>
        stampOverlayOnBlob(b, idx, pageCount, chapStarts, {
          showProgressBar: !!config.progressBar,
          showPageNumbers: !!config.pageNumbers,
          barHeight: config.progressBarHeight ?? 4,
          skipCover: true,
          landscapeRotation: landRot,
          insets: activeInsets,
          cornerPad: activeCornerPad,
        })
      )
    : allBlobs;

  const isXth = config.bitDepth === 2;
  const thumb = config.embedThumbnail ? buildCoverThumbnailXtg(allBlobs[0], landRot) : null;

  const metaOffset = XTC_HEADER_SIZE;
  const chapterOffset = metaOffset + XTC_METADATA_SIZE;
  const chapterBytes = chapRecords.length * XTC_CHAPTER_ENTRY_SIZE;
  const indexOffset = chapterOffset + chapterBytes;
  const indexBytes = pageCount * XTC_PAGE_ENTRY_SIZE;
  const dataOffset = indexOffset + indexBytes;

  let totalData = 0;
  for (const b of finalBlobs) totalData += b.length;
  const thumbOffset = thumb ? dataOffset + totalData : 0;
  const thumbDataOffset = thumb ? thumbOffset + XTC_PAGE_ENTRY_SIZE : 0;
  const totalBytes = thumb ? thumbDataOffset + thumb.blob.length : dataOffset + totalData;

  const out = new Uint8Array(totalBytes);
  const dv = new DataView(out.buffer);

  // 56-byte XTC/XTCH header
  out[0] = 0x58; out[1] = 0x54; out[2] = 0x43; out[3] = isXth ? 0x48 : 0x00;
  out[4] = 1; out[5] = 0; // version 1.0
  dv.setUint16(6, pageCount, true);
  out[8] = config.rtl ? 1 : 0; // readDirection
  out[9] = 1; // hasMetadata
  out[10] = thumb ? 1 : 0; // hasThumbnails
  out[11] = chapRecords.length > 0 ? 1 : 0; // hasChapters
  dv.setUint32(12, 0, true); // currentPage
  dv.setBigUint64(16, BigInt(metaOffset), true);
  dv.setBigUint64(24, BigInt(indexOffset), true);
  dv.setBigUint64(32, BigInt(dataOffset), true);
  dv.setBigUint64(40, BigInt(thumbOffset), true);
  dv.setBigUint64(48, BigInt(chapterOffset), true);

  // 256-byte metadata block
  out.set(encodeUtf8Fixed(title || "Untitled", 128), metaOffset);
  out.set(encodeUtf8Fixed(author || "", 64), metaOffset + 128);
  out.set(encodeUtf8Fixed(publisher || "", 32), metaOffset + 192);
  out.set(encodeUtf8Fixed(language || "en", 16), metaOffset + 224);
  dv.setUint32(metaOffset + 240, Math.floor(Date.now() / 1000), true);
  dv.setUint16(metaOffset + 244, 0, true);
  dv.setUint16(metaOffset + 246, chapRecords.length, true);

  // Chapter table (96 bytes/entry: 80B name + u16 start + u16 end + 12B pad)
  let coff = chapterOffset;
  for (const ch of chapRecords) {
    out.set(encodeUtf8Fixed(ch.name, 80), coff);
    dv.setUint16(coff + 80, ch.start, true);
    dv.setUint16(coff + 82, ch.end, true);
    coff += XTC_CHAPTER_ENTRY_SIZE;
  }

  // Page index & page payloads
  let ioff = indexOffset;
  let poff = dataOffset;
  for (const b of finalBlobs) {
    const bdv = new DataView(b.buffer, b.byteOffset, XTG_HEADER_SIZE);
    const pw = bdv.getUint16(4, true);
    const ph = bdv.getUint16(6, true);
    dv.setBigUint64(ioff, BigInt(poff), true);
    dv.setUint32(ioff + 8, b.length, true);
    dv.setUint16(ioff + 12, pw, true);
    dv.setUint16(ioff + 14, ph, true);
    out.set(b, poff);
    ioff += XTC_PAGE_ENTRY_SIZE;
    poff += b.length;
  }

  // Optional 1-bit cover thumbnail table & payload
  if (thumb) {
    dv.setBigUint64(thumbOffset, BigInt(thumbDataOffset), true);
    dv.setUint32(thumbOffset + 8, thumb.blob.length, true);
    dv.setUint16(thumbOffset + 12, thumb.w, true);
    dv.setUint16(thumbOffset + 14, thumb.h, true);
    out.set(thumb.blob, thumbDataOffset);
  }

  return out;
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
  const files = [];
  const pagesXml = [];

  for (let i = 0; i < total; i++) {
    const s = allScreens[i];
    const srcGray = s.visualGray || s.gray;
    const sw = s.visualW || s.w;
    const sh = s.visualH || s.h;
    const stamped = stampOverlayOnGray(
      srcGray, sw, sh, i, total, chapStarts.map((c) => c.idx),
      {
        showProgressBar: !!config.progressBar,
        showPageNumbers: !!config.pageNumbers,
        barHeight: config.progressBarHeight ?? 4,
        bitDepth: config.bitDepth,
        skipCover: true,
        insets: config.bezelSafeArea ? (config.bezelInsets || [0, 0, 0, 0]) : [0, 0, 0, 0],
        cornerPad: config.bezelSafeArea ? (config.footerCornerPad || 0) : 0,
        landscapeRotation: (config.layoutMode === "landscape_halves" && config.width !== config.height)
          ? (config.landscapeRotation || "cw")
          : null,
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
  <Title>${xmlEscape(title || "Untitled")}</Title>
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
  const cleanTitle = (title || "").trim() || "Untitled";
  const cleanAuthor = (author || "").trim() || "Unknown";
  const cleanLang = (language || "").trim() || "en";
  const prog = config.rtl ? "rtl" : "ltr";

  const allScreens = [];
  const chapStarts = [];
  for (const ch of chapters) {
    if (!ch.screens.length) continue;
    chapStarts.push({ idx: allScreens.length, name: ch.name || `Chapter ${chapStarts.length + 1}` });
    for (const s of ch.screens) allScreens.push(s);
  }
  const total = allScreens.length;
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

  for (let i = 0; i < total; i++) {
    const num = String(i + 1).padStart(4, "0");
    const s = allScreens[i];
    const srcGray = s.visualGray || s.gray;
    const sw = s.visualW || s.w;
    const sh = s.visualH || s.h;
    const stamped = stampOverlayOnGray(
      srcGray, sw, sh, i, total, chapStarts.map((c) => c.idx),
      {
        showProgressBar: !!config.progressBar,
        showPageNumbers: !!config.pageNumbers,
        barHeight: config.progressBarHeight ?? 4,
        bitDepth: config.bitDepth,
        skipCover: true,
        insets: config.bezelSafeArea ? (config.bezelInsets || [0, 0, 0, 0]) : [0, 0, 0, 0],
        cornerPad: config.bezelSafeArea ? (config.footerCornerPad || 0) : 0,
        landscapeRotation: (config.layoutMode === "landscape_halves" && config.width !== config.height)
          ? (config.landscapeRotation || "cw")
          : null,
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
