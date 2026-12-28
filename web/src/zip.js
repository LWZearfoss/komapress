/** Zero-dependency pure-JS ZIP / CBZ / EPUB reader and writer (uses native browser CompressionStream/DecompressionStream). */

const IMAGE_RE = /\.(png|jpe?g|webp|bmp|gif|avif)$/i;

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    t[i] = c >>> 0;
  }
  return t;
})();

export function crc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

export function naturalSortKey(str) {
  return str.split(/(\d+)/).map((p) => (/^\d+$/.test(p) ? Number(p) : p.toLowerCase()));
}

export function naturalCompare(a, b) {
  const ka = naturalSortKey(a);
  const kb = naturalSortKey(b);
  const n = Math.min(ka.length, kb.length);
  for (let i = 0; i < n; i++) {
    if (ka[i] === kb[i]) continue;
    if (typeof ka[i] === "number" && typeof kb[i] === "number") return ka[i] - kb[i];
    return String(ka[i]) < String(kb[i]) ? -1 : 1;
  }
  return ka.length - kb.length;
}

export function isValidArchiveImage(name) {
  const norm = name.replace(/\\/g, "/");
  if (norm.endsWith("/")) return false;
  const parts = norm.split("/");
  if (parts.some((p) => p === "__MACOSX" || p.startsWith("."))) return false;
  return IMAGE_RE.test(norm);
}

const MAX_ARCHIVE_IMAGE_BYTES = 64 * 1024 * 1024;
const MAX_TOTAL_ARCHIVE_BYTES = 512 * 1024 * 1024;
const MAX_ZIP_ENTRIES = 65535;
const MAX_EPUB_ITEMREFS = 4096;

function xmlUnescape(s) {
  if (!s) return "";
  return s
    .replace(/&#x([0-9a-fA-F]+);/g, (_, hex) => {
      const cp = parseInt(hex, 16);
      return Number.isFinite(cp) && cp > 0 && cp <= 0x10ffff ? String.fromCodePoint(cp) : "";
    })
    .replace(/&#(\d+);/g, (_, dec) => {
      const cp = parseInt(dec, 10);
      return Number.isFinite(cp) && cp > 0 && cp <= 0x10ffff ? String.fromCodePoint(cp) : "";
    })
    .replace(/&quot;/g, '"')
    .replace(/&apos;/g, "'")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&amp;/g, "&");
}

async function inflateRaw(compressed, maxBytes = MAX_ARCHIVE_IMAGE_BYTES) {
  if (typeof DecompressionStream === "undefined") {
    throw new Error("Browser lacks DecompressionStream('deflate-raw') needed for compressed ZIP/CBZ archives.");
  }
  const ds = new DecompressionStream("deflate-raw");
  const writer = ds.writable.getWriter();
  const writePromise = (async () => {
    try {
      await writer.write(compressed);
      await writer.close();
    } catch {
      // Errors surface on the readable stream or abort; suppress unhandled rejection
    }
  })();
  const chunks = [];
  const reader = ds.readable.getReader();
  let total = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      total += value.byteLength;
      if (total > maxBytes) {
        await reader.cancel();
        throw new Error(`ZIP entry decompressed size exceeds limit (${maxBytes} bytes)`);
      }
      chunks.push(value);
    }
  } finally {
    await writePromise;
  }
  const out = new Uint8Array(total);
  let off = 0;
  for (const ch of chunks) {
    out.set(ch, off);
    off += ch.byteLength;
  }
  return out;
}

async function deflateRaw(data) {
  if (typeof CompressionStream === "undefined") return null;
  const cs = new CompressionStream("deflate-raw");
  const writer = cs.writable.getWriter();
  const writePromise = (async () => {
    try {
      await writer.write(data);
      await writer.close();
    } catch {
      // Suppress unhandled write rejection
    }
  })();
  const chunks = [];
  const reader = cs.readable.getReader();
  let total = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      total += value.byteLength;
    }
  } finally {
    await writePromise;
  }
  const out = new Uint8Array(total);
  let off = 0;
  for (const ch of chunks) {
    out.set(ch, off);
    off += ch.byteLength;
  }
  return out;
}

function decodeXmlBytes(u8) {
  if (u8.length >= 2 && u8[0] === 0xff && u8[1] === 0xfe) {
    return new TextDecoder("utf-16le").decode(u8.subarray(2));
  }
  if (u8.length >= 2 && u8[0] === 0xfe && u8[1] === 0xff) {
    return new TextDecoder("utf-16be").decode(u8.subarray(2));
  }
  const body = (u8.length >= 3 && u8[0] === 0xef && u8[1] === 0xbb && u8[2] === 0xbf) ? u8.subarray(3) : u8;
  return new TextDecoder("utf-8").decode(body);
}

function stripXmlComments(xml) {
  return xml.replace(/<!--[\s\S]*?-->/g, "");
}

/**
 * Parse a ZIP/CBZ/EPUB ArrayBuffer into a Map<string, { name, method, compSize, uncompSize, readBytes() }>
 * with an attached `_all` array preserving duplicate archive member names.
 */
export function openZip(buffer) {
  const u8 = new Uint8Array(buffer);
  const dv = new DataView(buffer);
  // Locate End of Central Directory (0x06054b50) scanning backwards up to 65KB, verifying exact comment length
  let eocd = -1;
  const minOff = Math.max(0, u8.length - 65558);
  for (let i = u8.length - 22; i >= minOff; i--) {
    if (dv.getUint32(i, true) === 0x06054b50) {
      const commentLen = dv.getUint16(i + 20, true);
      if (i + 22 + commentLen === u8.length) {
        eocd = i;
        break;
      }
    }
  }
  if (eocd < 0) throw new Error("Invalid ZIP/CBZ/EPUB archive (missing central directory).");

  let cdCount = dv.getUint16(eocd + 10, true);
  let cdOffset = dv.getUint32(eocd + 16, true);
  if ((cdCount === 0xffff || cdOffset === 0xffffffff) && eocd >= 20 && dv.getUint32(eocd - 20, true) === 0x07064b50) {
    const z64Off = Number(dv.getBigUint64(eocd - 12, true));
    if (z64Off >= 0 && z64Off + 56 <= u8.length && dv.getUint32(z64Off, true) === 0x06064b50) {
      cdCount = Number(dv.getBigUint64(z64Off + 32, true));
      cdOffset = Number(dv.getBigUint64(z64Off + 48, true));
    }
  }
  if (cdCount > MAX_ZIP_ENTRIES || cdOffset < 0 || cdOffset > u8.length) {
    throw new Error(`Invalid ZIP central directory (entries=${cdCount}).`);
  }
  const td = new TextDecoder("utf-8");
  const entries = new Map();
  const allEntries = [];
  let totalReadBytes = 0;

  let pos = cdOffset;
  for (let i = 0; i < cdCount && pos + 46 <= u8.length; i++) {
    if (dv.getUint32(pos, true) !== 0x02014b50) break;
    const flags = dv.getUint16(pos + 8, true);
    const method = dv.getUint16(pos + 10, true);
    const expectedCrc = dv.getUint32(pos + 16, true);
    let compSize = dv.getUint32(pos + 20, true);
    let uncompSize = dv.getUint32(pos + 24, true);
    const nameLen = dv.getUint16(pos + 28, true);
    const extraLen = dv.getUint16(pos + 30, true);
    const commentLen = dv.getUint16(pos + 32, true);
    let localOff = dv.getUint32(pos + 42, true);
    if (pos + 46 + nameLen + extraLen + commentLen > u8.length) break;
    if (compSize === 0xffffffff || uncompSize === 0xffffffff || localOff === 0xffffffff) {
      let ep = pos + 46 + nameLen;
      const eend = ep + extraLen;
      while (ep + 4 <= eend) {
        const tag = dv.getUint16(ep, true);
        const sz = dv.getUint16(ep + 2, true);
        ep += 4;
        if (ep + sz > eend) break;
        if (tag === 0x0001) {
          let q = ep;
          if (uncompSize === 0xffffffff && q + 8 <= ep + sz) { uncompSize = Number(dv.getBigUint64(q, true)); q += 8; }
          if (compSize === 0xffffffff && q + 8 <= ep + sz) { compSize = Number(dv.getBigUint64(q, true)); q += 8; }
          if (localOff === 0xffffffff && q + 8 <= ep + sz) { localOff = Number(dv.getBigUint64(q, true)); }
        }
        ep += sz;
      }
    }
    const name = td.decode(u8.subarray(pos + 46, pos + 46 + nameLen));
    pos += 46 + nameLen + extraLen + commentLen;
    if ((flags & 1) !== 0) continue; // skip encrypted entries safely

    const entry = {
      name,
      method,
      crc: expectedCrc,
      compSize,
      uncompSize,
      async readBytes() {
        if (localOff < 0 || localOff + 30 > u8.length || dv.getUint32(localOff, true) !== 0x04034b50) {
          throw new Error(`Corrupt local header for ${name}`);
        }
        const lNameLen = dv.getUint16(localOff + 26, true);
        const lExtraLen = dv.getUint16(localOff + 28, true);
        const dataStart = localOff + 30 + lNameLen + lExtraLen;
        if (dataStart < localOff || dataStart + compSize > u8.length) {
          throw new Error(`Truncated ZIP entry payload for ${name}`);
        }
        if (uncompSize > MAX_ARCHIVE_IMAGE_BYTES) {
          throw new Error(`ZIP entry ${name} exceeds maximum allowed size (${MAX_ARCHIVE_IMAGE_BYTES} bytes)`);
        }
        if (totalReadBytes + uncompSize > MAX_TOTAL_ARCHIVE_BYTES) {
          throw new Error(`ZIP archive total extracted size exceeds limit (${MAX_TOTAL_ARCHIVE_BYTES} bytes)`);
        }
        const slice = u8.subarray(dataStart, dataStart + compSize);
        let out;
        if (method === 0) {
          if (compSize !== uncompSize) throw new Error(`Stored ZIP entry size mismatch for ${name}`);
          out = new Uint8Array(slice);
        } else if (method === 8) {
          out = await inflateRaw(slice, Math.min(MAX_ARCHIVE_IMAGE_BYTES, MAX_TOTAL_ARCHIVE_BYTES - totalReadBytes));
          if (out.length !== uncompSize) throw new Error(`Deflated ZIP entry size mismatch for ${name}`);
        } else {
          throw new Error(`Unsupported ZIP compression method ${method} for ${name}`);
        }
        if (crc32(out) !== expectedCrc) {
          throw new Error(`ZIP CRC-32 mismatch for ${name}`);
        }
        totalReadBytes += out.length;
        return out;
      },
    };
    entries.set(name, entry);
    allEntries.push(entry);
  }
  entries._all = allEntries;
  return entries;
}

function resolveRelPath(baseFile, href) {
  let cleanHref = xmlUnescape(href).split("#")[0].split("?")[0].trim();
  if (!cleanHref || cleanHref.includes("://") || cleanHref.startsWith("data:")) return "";
  try {
    cleanHref = decodeURIComponent(cleanHref);
  } catch {
    // Keep raw path when href contains malformed percent escapes
  }
  const normHref = cleanHref.replace(/\\/g, "/");
  const baseParts = normHref.startsWith("/") ? [] : baseFile.replace(/\\/g, "/").split("/").slice(0, -1);
  for (const part of normHref.split("/")) {
    if (!part || part === ".") continue;
    if (part === "..") {
      if (!baseParts.length) return "";
      baseParts.pop();
    } else {
      baseParts.push(part);
    }
  }
  return baseParts.join("/");
}

/**
 * Extract ordered image entries & basic metadata from a CBZ/ZIP or image-based EPUB archive.
 */
export async function extractArchivePages(buffer, filename = "") {
  const entries = openZip(buffer);
  const normLookup = new Map();
  for (const [rawName, entry] of entries) {
    const norm = rawName.replace(/\\/g, "/").replace(/^\/+/, "");
    normLookup.set(norm, entry);
    normLookup.set(norm.toLowerCase(), entry);
  }
  const findEntry = (p) => {
    if (!p) return null;
    const norm = p.replace(/\\/g, "/").replace(/^\/+/, "");
    return entries.get(p) || normLookup.get(norm) || normLookup.get(norm.toLowerCase()) || null;
  };
  const containerEntry = findEntry("META-INF/container.xml");
  const isEpub = filename.toLowerCase().endsWith(".epub") || !!containerEntry;
  const meta = { title: "", author: "", publisher: "", language: "", rtlHint: null };

  // Parse ComicInfo.xml if present
  for (const [name, entry] of entries) {
    const clean = name.replace(/\\/g, "/");
    if (clean.toLowerCase().endsWith("comicinfo.xml") && !clean.includes("__MACOSX")) {
      try {
        const xml = stripXmlComments(decodeXmlBytes(await entry.readBytes()));
        const tag = (t) => {
          const m = xml.match(new RegExp(`<${t}[^>]*>([^<]+)</${t}>`, "i"));
          return m ? xmlUnescape(m[1].trim()) : "";
        };
        meta.title = tag("Series") || tag("Title");
        meta.author = tag("Writer") || tag("Penciller");
        meta.publisher = tag("Publisher");
        meta.language = tag("LanguageISO");
        const manga = tag("Manga").toLowerCase();
        if (manga.includes("yes")) meta.rtlHint = true;
        else if (manga === "no") meta.rtlHint = false;
      } catch {
        // Soft-ignore malformed metadata XML
      }
      break;
    }
  }

  // EPUB OPF spine-order extraction
  if (isEpub && containerEntry) {
    try {
      const cXml = stripXmlComments(decodeXmlBytes(await containerEntry.readBytes()));
      const opfMatch = cXml.match(/full-path\s*=\s*["']([^"']+)["']/i);
      const opfPathRaw = opfMatch ? resolveRelPath("", opfMatch[1]) : "";
      const opfEntry = opfPathRaw ? findEntry(opfPathRaw) : null;
      if (opfMatch && opfEntry) {
        const opfPath = opfEntry.name.replace(/\\/g, "/");
        const opfXml = stripXmlComments(decodeXmlBytes(await opfEntry.readBytes()));
        const dcTag = (t) => {
          const m = opfXml.match(new RegExp(`<dc:${t}[^>]*>([^<]+)</dc:${t}>`, "i"));
          return m ? xmlUnescape(m[1].trim()) : "";
        };
        if (!meta.title) meta.title = dcTag("title");
        if (!meta.author) meta.author = dcTag("creator");
        if (!meta.publisher) meta.publisher = dcTag("publisher");
        if (!meta.language) meta.language = dcTag("language");
        const prog = opfXml.match(/page-progression-direction\s*=\s*["'](rtl|ltr)["']/i);
        if (prog) meta.rtlHint = prog[1].toLowerCase() === "rtl";

        const manifest = new Map();
        const tagRe = /<item\b((?:[^>"']|"[^"]*"|'[^']*')*)\/?>/gi;
        for (const m of opfXml.matchAll(tagRe)) {
          const attrs = m[1];
          const id = (attrs.match(/(?:^|\s)id\s*=\s*["']([^"']+)["']/i) || [])[1];
          const href = (attrs.match(/(?:^|\s)href\s*=\s*["']([^"']+)["']/i) || [])[1];
          if (id && href) manifest.set(xmlUnescape(id), resolveRelPath(opfPath, href));
        }
        const orderedImages = [];
        const seen = new Set();
        const parsedDocs = new Set();
        let itemrefCount = 0;
        for (const m of opfXml.matchAll(/<itemref\b((?:[^>"']|"[^"]*"|'[^']*')*)\/?>/gi)) {
          if (++itemrefCount > MAX_EPUB_ITEMREFS) break;
          const idrefM = m[1].match(/(?:^|\s)idref\s*=\s*["']([^"']+)["']/i);
          if (!idrefM) continue;
          const docPath = manifest.get(xmlUnescape(idrefM[1]));
          const docEntry = findEntry(docPath);
          if (!docPath || !docEntry) continue;
          if (isValidArchiveImage(docPath)) {
            if (!seen.has(docEntry.name)) {
              seen.add(docEntry.name);
              orderedImages.push(docEntry);
            }
            continue;
          }
          if (parsedDocs.has(docEntry.name)) continue;
          parsedDocs.add(docEntry.name);
          const xhtml = stripXmlComments(decodeXmlBytes(await docEntry.readBytes()));
          for (const tm of xhtml.matchAll(/<(img|image)\b((?:[^>"']|"[^"]*"|'[^']*')*)\/?>/gi)) {
            const tag = tm[1].toLowerCase();
            const attrs = tm[2];
            const attrRe = tag === "img" ? /(?:^|\s)src\s*=\s*["']([^"']+)["']/gi : /(?:^|\s)(?:xlink:)?href\s*=\s*["']([^"']+)["']/gi;
            for (const am of attrs.matchAll(attrRe)) {
              const imgPath = resolveRelPath(docEntry.name, am[1]);
              const imgEntry = findEntry(imgPath);
              if (imgEntry && isValidArchiveImage(imgEntry.name) && !seen.has(imgEntry.name)) {
                seen.add(imgEntry.name);
                orderedImages.push(imgEntry);
              }
            }
          }
        }
        if (orderedImages.length > 0) {
          return { entries: orderedImages, meta };
        }
      }
    } catch {
      // Fall back to natural-sorted image scan
    }
  }

  const allEntries = entries._all || Array.from(entries.values());
  const imageEntries = allEntries
    .filter((e) => isValidArchiveImage(e.name))
    .sort((a, b) => naturalCompare(a.name, b.name));

  return { entries: imageEntries, meta };
}

/**
 * Build a spec-compliant ZIP archive from [{ name: string, data: Uint8Array, store?: boolean }].
 */
export async function buildZip(files) {
  if (files.length > 0xffff) {
    throw new RangeError(`ZIP archive exceeds 65535 entry limit (got ${files.length})`);
  }
  const te = new TextEncoder();
  const localParts = [];
  const centralParts = [];
  let offset = 0;

  for (const f of files) {
    const nameBytes = te.encode(f.name);
    const raw = f.data instanceof Uint8Array ? f.data : new Uint8Array(f.data);
    const crc = crc32(raw);

    let method = 0;
    let payload = raw;
    if (!f.store && raw.length > 128) {
      const deflated = await deflateRaw(raw);
      if (deflated && deflated.length < raw.length) {
        method = 8;
        payload = deflated;
      }
    }

    const lhdr = new Uint8Array(30 + nameBytes.length);
    const ldv = new DataView(lhdr.buffer);
    ldv.setUint32(0, 0x04034b50, true);
    ldv.setUint16(4, 20, true); // version needed
    ldv.setUint16(6, 0x0800, true); // UTF-8 flag
    ldv.setUint16(8, method, true);
    ldv.setUint32(14, crc, true);
    ldv.setUint32(18, payload.length, true);
    ldv.setUint32(22, raw.length, true);
    ldv.setUint16(26, nameBytes.length, true);
    lhdr.set(nameBytes, 30);

    const chdr = new Uint8Array(46 + nameBytes.length);
    const cdv = new DataView(chdr.buffer);
    cdv.setUint32(0, 0x02014b50, true);
    cdv.setUint16(4, 20, true);
    cdv.setUint16(6, 20, true);
    cdv.setUint16(8, 0x0800, true);
    cdv.setUint16(10, method, true);
    cdv.setUint32(16, crc, true);
    cdv.setUint32(20, payload.length, true);
    cdv.setUint32(24, raw.length, true);
    cdv.setUint16(28, nameBytes.length, true);
    cdv.setUint32(42, offset, true);
    chdr.set(nameBytes, 46);

    localParts.push(lhdr, payload);
    centralParts.push(chdr);
    offset += lhdr.length + payload.length;
  }

  let cdSize = 0;
  for (const c of centralParts) cdSize += c.length;
  if (offset > 0xffffffff || cdSize > 0xffffffff) {
    throw new RangeError("ZIP archive exceeds 4 GiB standard ZIP32 offset limit");
  }

  const eocd = new Uint8Array(22);
  const edv = new DataView(eocd.buffer);
  edv.setUint32(0, 0x06054b50, true);
  edv.setUint16(8, files.length, true);
  edv.setUint16(10, files.length, true);
  edv.setUint32(12, cdSize, true);
  edv.setUint32(16, offset, true);

  const totalSize = offset + cdSize + 22;
  const out = new Uint8Array(totalSize);
  let pos = 0;
  for (const p of localParts) {
    out.set(p, pos);
    pos += p.length;
  }
  for (const c of centralParts) {
    out.set(c, pos);
    pos += c.length;
  }
  out.set(eocd, pos);
  return out;
}
