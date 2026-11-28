// png-squeeze-01 entry (v2): a lossless PNG recompressor.
//
// Reads /input/<id>/image.png (1280x720 RGBA stored PNGs), writes the same image to
// /output/<id>/image.png in as few bytes as possible. Per image: decode, analyse, build
// candidate forms (palette / grey / grey+alpha / RGB / RGBA / tRNS-key), filter each form
// several ways, screen all candidates with zlib level 6, then encode the winner: small,
// highly compressible streams go to real zopfli (google/zopfli, Apache-2.0, compiled to
// WebAssembly and embedded below); the rest use a built-in zopfli-style DEFLATE
// (hash-chain match cache + optimal-parsing DP iterated against the parse's own
// statistics + block splitting + package-merge Huffman), keeping whichever final stream
// is smallest. Deterministic: all budgets are fixed by input size.
// Node 22 built-ins only. Plain JavaScript (Node strips types; this file needs none).

import { deflateSync, inflateSync, constants } from 'node:zlib';
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

/* ================= PNG writing ================= */

const CRC_TABLE = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c;
  }
  return t;
})();

function crc32(bytes, start, end) {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

function adler32(bytes) {
  let a = 1;
  let b = 0;
  const n = bytes.length;
  let i = 0;
  while (i < n) {
    const end = Math.min(n, i + 5552);
    for (; i < end; i++) {
      a += bytes[i];
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

const SIGNATURE = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);
const ascii = (s) => Uint8Array.from(s, (ch) => ch.charCodeAt(0));

function pngOf(chunks) {
  let size = SIGNATURE.length;
  for (const [, data] of chunks) size += 12 + data.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set(SIGNATURE, 0);
  let at = SIGNATURE.length;
  for (const [type, data] of chunks) {
    view.setUint32(at, data.length);
    out.set(ascii(type), at + 4);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}

function ihdrOf(width, height, colourType) {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8;
  d[9] = colourType;
  return d;
}

/* ================= PNG decoding (mirrors the contest decoder's acceptance) ================= */

const CHANNELS = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

function paeth(a, b, c) {
  const p = a + b - c;
  const pa = p > a ? p - a : a - p;
  const pb = p > b ? p - b : b - p;
  const pc = p > c ? p - c : c - p;
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

function decodePng(bytes) {
  // Returns { width, height, rgba } — inputs are well-formed contest PNGs; throws otherwise.
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = SIGNATURE.length;
  let header = null;
  let palette = null;
  let trns = null;
  const idat = [];
  while (at < bytes.length) {
    const len = view.getUint32(at);
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (type === 'IHDR') {
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      header = { width: dv.getUint32(0), height: dv.getUint32(4), colourType: data[9] };
    } else if (type === 'PLTE') palette = data;
    else if (type === 'tRNS') trns = data;
    else if (type === 'IDAT') idat.push(data);
    else if (type === 'IEND') break;
  }
  const { width, height, colourType } = header;
  const bpp = CHANNELS[colourType];
  const stride = width * bpp;
  const expected = height * (stride + 1);
  const joined = idat.length === 1 ? idat[0] : Buffer.concat(idat);
  const raw = inflateSync(joined, { maxOutputLength: expected + 1 });
  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    const src = y * (stride + 1) + 1;
    const o = y * stride;
    const p = o - stride;
    if (ft === 0) samples.set(raw.subarray(src, src + stride), o);
    else if (ft === 1) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (i >= bpp ? samples[o + i - bpp] : 0);
    } else if (ft === 2) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (y > 0 ? samples[p + i] : 0);
    } else if (ft === 3) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (((i >= bpp ? samples[o + i - bpp] : 0) + (y > 0 ? samples[p + i] : 0)) >> 1);
    } else {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[o + i - bpp] : 0;
        const b = y > 0 ? samples[p + i] : 0;
        const c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
        samples[o + i] = raw[src + i] + paeth(a, b, c);
      }
    }
  }
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (colourType === 6) rgba.set(samples);
  else if (colourType === 2) {
    const key = trns === null ? -1 : (trns[1] << 16) | (trns[3] << 8) | trns[5];
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      rgba[d] = samples[s];
      rgba[d + 1] = samples[s + 1];
      rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = ((samples[s] << 16) | (samples[s + 1] << 8) | samples[s + 2]) === key ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns === null ? -1 : trns[1];
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = rgba[d + 1] = rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    }
  } else {
    const entries = palette.length / 3;
    const lut = new Uint8Array(entries * 4);
    for (let e = 0; e < entries; e++) {
      lut[e * 4] = palette[e * 3];
      lut[e * 4 + 1] = palette[e * 3 + 1];
      lut[e * 4 + 2] = palette[e * 3 + 2];
      lut[e * 4 + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i];
      rgba[d] = lut[e * 4];
      rgba[d + 1] = lut[e * 4 + 1];
      rgba[d + 2] = lut[e * 4 + 2];
      rgba[d + 3] = lut[e * 4 + 3];
    }
  }
  return { width, height, rgba };
}

/* ================= Filters ================= */

function filterRow(type, cur, prev, bpp, out) {
  const n = cur.length;
  if (type === 0) out.set(cur);
  else if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
  } else if (type === 2) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (prev === null ? 0 : prev[i]);
  } else if (type === 3) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (((i >= bpp ? cur[i - bpp] : 0) + (prev === null ? 0 : prev[i])) >> 1);
  } else {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
      out[i] = cur[i] - paeth(a, b, c);
    }
  }
}

function signedSum(row) {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

function pairsOf(row, seen, stamp) {
  let n = 0;
  for (let i = 1; i < row.length; i++) {
    const pair = (row[i - 1] << 8) | row[i];
    if (seen[pair] !== stamp) {
      seen[pair] = stamp;
      n++;
    }
  }
  return n;
}

// Filter `samples` by `choice`: a fixed type 0..4, 'minsum' or 'pairs' (per-row, lower type on a tie).
function filtered(samples, width, height, bpp, choice) {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  if (typeof choice === 'number') {
    for (let y = 0; y < height; y++) {
      const cur = samples.subarray(y * stride, (y + 1) * stride);
      const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
      const at = y * (stride + 1);
      raw[at] = choice;
      filterRow(choice, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
    }
    return raw;
  }
  const trial = Array.from({ length: 5 }, () => new Uint8Array(stride));
  const seen = new Uint32Array(65536);
  let stamp = 0;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    let type = 0;
    let best = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trial[t]);
      const cost = choice === 'minsum' ? signedSum(trial[t]) : pairsOf(trial[t], seen, ++stamp);
      if (cost < best) {
        best = cost;
        type = t;
      }
    }
    const at = y * (stride + 1);
    raw[at] = type;
    raw.set(trial[type], at + 1);
  }
  return raw;
}

/* ================= Analysis and forms ================= */

function wordsOf(rgba) {
  const at = rgba.byteOffset % 4 === 0 ? rgba : rgba.slice();
  return new Uint32Array(at.buffer, at.byteOffset, at.length >>> 2);
}

function analyse(rgba) {
  const n = rgba.length >>> 2;
  const u32 = wordsOf(rgba);
  let opaque = true;
  let grey = true;
  const counts = new Map();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const c = u32[i];
      const k = counts.get(c);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(c, 1);
      } else counts.set(c, k + 1);
    }
  }
  const colours = many ? null : [...counts.keys()].map((c) => {
    const b = new Uint8Array(Uint32Array.of(c).buffer);
    return { rgba: [b[0], b[1], b[2], b[3]], word: c, count: counts.get(c) };
  });
  return { opaque, grey, colours };
}

function transparentKey(rgba, grey) {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

function samplesOf(rgba, ct) {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 3];
    } else {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 1];
      out[s + 2] = rgba[d + 2];
    }
  }
  return out;
}

// Palette entry orders. Transparent entries always lead (so tRNS stays short), sorted by
// alpha; the rest follow `order`: 'count', 'luminance', or 'nn' (greedy nearest neighbour in
// RGBA space, seeded by the most frequent colour, weighted by the candidate's count).
function paletteOrder(colours, order) {
  const lum = (c) => 299 * c.rgba[0] + 587 * c.rgba[1] + 114 * c.rgba[2];
  const head = colours.filter((c) => c.rgba[3] !== 255)
    .sort((x, y) => x.rgba[3] - y.rgba[3] || x.word - y.word);
  const rest = colours.filter((c) => c.rgba[3] === 255);
  if (order === 'luminance') {
    rest.sort((x, y) => lum(x) - lum(y) || x.word - y.word);
  } else if (order === 'nn' && rest.length > 2) {
    const pool = [...rest];
    pool.sort((x, y) => y.count - x.count || x.word - y.word);
    const picked = [pool.shift()];
    while (pool.length > 0) {
      const last = picked[picked.length - 1].rgba;
      let bi = 0;
      let bs = Infinity;
      for (let i = 0; i < pool.length; i++) {
        const c = pool[i].rgba;
        const dr = c[0] - last[0];
        const dg = c[1] - last[1];
        const db = c[2] - last[2];
        const da = c[3] - last[3];
        const score = (dr * dr + dg * dg + db * db + da * da) / Math.sqrt(pool[i].count);
        if (score < bs) {
          bs = score;
          bi = i;
        }
      }
      picked.push(pool.splice(bi, 1)[0]);
    }
    return [...head, ...picked];
  } else {
    rest.sort((x, y) => y.count - x.count || x.word - y.word);
  }
  return [...head, ...rest];
}

function paletteForm(rgba, colours, order) {
  const entries = paletteOrder(colours, order);
  const index = new Map(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.rgba[0];
    plte[i * 3 + 1] = c.rgba[1];
    plte[i * 3 + 2] = c.rgba[2];
    if (c.rgba[3] !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.rgba[3]);
  const n = rgba.length >>> 2;
  const u32 = wordsOf(rgba);
  const indices = new Uint8Array(n);
  for (let i = 0; i < n; i++) indices[i] = index.get(u32[i]);
  return { plte, trns, indices };
}

const FILTERS_PALETTE = [0, 1, 2, 3, 4, 'minsum', 'pairs'];
const FILTERS_CHANNELS = [0, 1, 2, 3, 4, 'minsum', 'pairs'];

// The candidate forms for an image: each { colourType, bpp, samples, plte, trns, filters }.
function formsOf(rgba) {
  const { opaque, grey, colours } = analyse(rgba);
  const forms = [];
  if (colours !== null) {
    // The three palette orders share one index computation: the first form is built
    // directly, the others remap its indices through the order permutation.
    const base = paletteForm(rgba, colours, 'count');
    const baseEntries = paletteOrder(colours, 'count');
    const baseIndex = new Map(baseEntries.map((c, i) => [c.word, i]));
    forms.push({ colourType: 3, bpp: 1, samples: base.indices, plte: base.plte, trns: base.trns, filters: FILTERS_PALETTE, tag: 'pal-count' });
    for (const order of ['luminance', 'nn']) {
      const entries = paletteOrder(colours, order);
      const perm = new Uint8Array(entries.length);
      entries.forEach((c, i) => {
        perm[baseIndex.get(c.word)] = i;
      });
      const indices = new Uint8Array(base.indices.length);
      for (let i = 0; i < indices.length; i++) indices[i] = perm[base.indices[i]];
      const plte = new Uint8Array(entries.length * 3);
      let transparent = 0;
      entries.forEach((c, i) => {
        plte[i * 3] = c.rgba[0];
        plte[i * 3 + 1] = c.rgba[1];
        plte[i * 3 + 2] = c.rgba[2];
        if (c.rgba[3] !== 255) transparent = i + 1;
      });
      const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.rgba[3]);
      forms.push({ colourType: 3, bpp: 1, samples: indices, plte, trns, filters: FILTERS_PALETTE, tag: 'pal-' + order });
    }
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct;
  let trns = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct];
  forms.push({ colourType: ct, bpp, samples: samplesOf(rgba, ct), plte: null, trns, filters: FILTERS_CHANNELS, tag: 'ct' + ct });
  return forms;
}

const chunkBytes = (form) => (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);

function pngOfForm(width, height, form, idat) {
  const chunks = [['IHDR', ihdrOf(width, height, form.colourType)]];
  if (form.plte !== null) chunks.push(['PLTE', form.plte]);
  if (form.trns !== null) chunks.push(['tRNS', form.trns]);
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

/* ================= DEFLATE ================= */

const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

const LEN_SYM = new Uint16Array(259);
const LEN_EXT = new Uint8Array(259);
for (let s = 0; s < 29; s++) {
  const top = s === 28 ? 258 : LEN_BASE[s + 1] - 1;
  for (let l = LEN_BASE[s]; l <= top; l++) {
    LEN_SYM[l] = 257 + s;
    LEN_EXT[l] = LEN_EXTRA[s];
  }
}
const DIST_SYM = new Uint16Array(32769);
const DIST_EXT = new Uint8Array(32769);
for (let s = 0; s < 30; s++) {
  const top = s === 29 ? 32768 : DIST_BASE[s + 1] - 1;
  for (let d = DIST_BASE[s]; d <= top; d++) {
    DIST_SYM[d] = s;
    DIST_EXT[d] = DIST_EXTRA[s];
  }
}
// The largest length of each length-symbol range: the only lengths a DP must price for a
// fixed distance (the cost is constant across a range, so its top dominates).
const REC_LEN = [3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 22, 26, 30, 34, 42, 50, 58, 66, 82, 98, 114, 130, 162, 194, 226, 257, 258];

class BitWriter {
  constructor() {
    this.bytes = [];
    this.acc = 0;
    this.nbits = 0;
  }
  write(value, n) {
    if (n === 0) return;
    this.acc |= (value & ((1 << n) - 1)) << this.nbits;
    this.nbits += n;
    while (this.nbits >= 8) {
      this.bytes.push(this.acc & 0xff);
      this.acc >>>= 8;
      this.nbits -= 8;
    }
  }
  finish() {
    if (this.nbits > 0) {
      this.bytes.push(this.acc & 0xff);
      this.acc = 0;
      this.nbits = 0;
    }
    return Uint8Array.from(this.bytes);
  }
}

function reverseBits(code, len) {
  let r = 0;
  for (let i = 0; i < len; i++) {
    r = (r << 1) | (code & 1);
    code >>>= 1;
  }
  return r;
}

// Length-limited Huffman code lengths by package-merge (optimal). freq entries of 0 get
// length 0. The result is Kraft-complete when at least two symbols are used.
function huffmanLengths(freq, maxLen) {
  const n = freq.length;
  const lengths = new Array(n).fill(0);
  const syms = [];
  for (let i = 0; i < n; i++) if (freq[i] > 0) syms.push(i);
  if (syms.length === 0) return lengths;
  if (syms.length === 1) {
    lengths[syms[0]] = 1;
    return lengths;
  }
  const byWeight = (a, b) => a.w - b.w || a.leaves[0] - b.leaves[0];
  const fresh = () => syms.map((s) => ({ w: freq[s], leaves: [s] })).sort(byWeight);
  let list = fresh();
  for (let level = 1; level < maxLen; level++) {
    const packaged = [];
    for (let i = 0; i + 1 < list.length; i += 2) {
      packaged.push({ w: list[i].w + list[i + 1].w, leaves: list[i].leaves.concat(list[i + 1].leaves) });
    }
    const leaves = fresh();
    const merged = [];
    let a = 0;
    let b = 0;
    while (a < leaves.length || b < packaged.length) {
      if (b >= packaged.length || (a < leaves.length && leaves[a].w <= packaged[b].w)) merged.push(leaves[a++]);
      else merged.push(packaged[b++]);
    }
    list = merged;
  }
  const take = 2 * syms.length - 2;
  for (let i = 0; i < take; i++) {
    for (const s of list[i].leaves) lengths[s]++;
  }
  return lengths;
}

function canonicalCodes(lengths) {
  let maxLen = 0;
  for (const l of lengths) if (l > maxLen) maxLen = l;
  const blCount = new Array(maxLen + 2).fill(0);
  for (const l of lengths) if (l > 0) blCount[l]++;
  const next = new Array(maxLen + 2).fill(0);
  let code = 0;
  for (let b = 1; b <= maxLen; b++) {
    code = (code + blCount[b - 1]) << 1;
    next[b] = code;
  }
  const codes = new Array(lengths.length).fill(0);
  for (let s = 0; s < lengths.length; s++) {
    if (lengths[s] > 0) codes[s] = next[lengths[s]]++;
  }
  return codes;
}

// Reversed canonical codes ready for the bit writer.
function reversedCodes(lengths) {
  const codes = canonicalCodes(lengths);
  return codes.map((c, s) => (lengths[s] > 0 ? reverseBits(c, lengths[s]) : 0));
}

/* ---- LZ77 sequences: parallel arrays; kind 0 = literal (lit), 1 = match (len, dist) ---- */

function makeSeq(capacity) {
  return {
    count: 0,
    kind: new Uint8Array(capacity),
    lit: new Uint8Array(capacity),
    len: new Uint16Array(capacity),
    dist: new Uint16Array(capacity),
  };
}
function seqLit(seq, b) {
  const i = seq.count++;
  seq.kind[i] = 0;
  seq.lit[i] = b;
}
function seqMatch(seq, len, dist) {
  const i = seq.count++;
  seq.kind[i] = 1;
  seq.len[i] = len;
  seq.dist[i] = dist;
}
function seqCounts(seq, from, to) {
  const lit = new Float64Array(288);
  const dist = new Float64Array(30);
  for (let i = from; i < to; i++) {
    if (seq.kind[i] === 0) lit[seq.lit[i]]++;
    else {
      lit[LEN_SYM[seq.len[i]]]++;
      dist[DIST_SYM[seq.dist[i]]]++;
    }
  }
  lit[256] += 1; // end of block
  return { lit, dist };
}

/* ---- Match finding: hash chains over 4-byte prefixes ---- */

const HASH_BITS = 17;
const HASH_SIZE = 1 << HASH_BITS;

function hash4(data, i) {
  const v = data[i] | (data[i + 1] << 8) | (data[i + 2] << 16) | (data[i + 3] << 24);
  return (Math.imul(v, 0x9e3779b1) >>> (32 - HASH_BITS)) & (HASH_SIZE - 1);
}

function hash8(data, i) {
  const v = (data[i] | (data[i + 1] << 8) | (data[i + 2] << 16) | (data[i + 3] << 24)) >>> 0;
  const w = (data[i + 4] | (data[i + 5] << 8) | (data[i + 6] << 16) | (data[i + 7] << 24)) >>> 0;
  return (Math.imul(v ^ Math.imul(w, 0x9e3779b1), 0x85ebca6b) >>> (32 - HASH_BITS)) & (HASH_SIZE - 1);
}

function insertOnly(data, j, head, prev) {
  if (j + 3 >= data.length) return;
  const h = hash4(data, j);
  prev[j] = head[h];
  head[h] = j;
}

// Find matches at position i (inserting i into the chains). Fills out.len1/dist1
// (longest, nearest on ties), out.len2/dist2 (nearest verified match), out.len3/dist3
// (nearest verified match of length >= 12) and out.len4/dist4 (nearest verified match
// of length >= 48). The first three verified candidates are always fully checked
// (they carry the near slots); later candidates must pass the probe at the current
// best length. When tab8 ({head8, prev8}) is given, the search runs in two phases:
// first the 8-byte-hash chain (thin in low-entropy data; carries the long matches)
// with maxChain steps, then the 4-byte chain with shortChain steps for the short
// near matches. seedLen/seedDist optionally pre-seed the longest match (inheritance).
function findMatches(data, i, head, prev, maxChain, out, seedLen = 0, seedDist = 0, vBudget = 0, tab8 = null, shortChain = 0) {
  const n = data.length;
  const h = hash4(data, i);
  let cand = head[h];
  prev[i] = cand;
  head[h] = i;
  let cand8 = -1;
  if (tab8 !== null && i + 8 <= n) {
    const h8 = hash8(data, i);
    cand8 = tab8.head8[h8];
    tab8.prev8[i] = cand8;
    tab8.head8[h8] = i;
  }
  let bestLen = 0;
  let bestDist = 0;
  let nearLen = 0;
  let nearDist = 0;
  let cheapLen = 0;
  let cheapDist = 0;
  let longLen = 0;
  let longDist = 0;
  const maxLen = Math.min(258, n - i);
  if (seedLen >= 3 && seedDist >= 1 && seedDist <= i && seedDist <= 32768) {
    // The seed match is guaranteed for seedLen-1 bytes at i; extend it forward.
    const src = i - seedDist;
    let l = seedLen - 1;
    while (l < maxLen && data[src + l] === data[i + l]) l++;
    if (l >= 3) {
      bestLen = l;
      bestDist = seedDist;
    }
  }
  let verified = 0;
  let spent = 0;
  const consider = (l, dist) => {
    if (l < 3) return false;
    verified++;
    if (nearLen === 0) {
      nearLen = l;
      nearDist = dist;
    }
    if (cheapLen === 0 && l >= 12) {
      cheapLen = l;
      cheapDist = dist;
    }
    if (longLen === 0 && l >= 48) {
      longLen = l;
      longDist = dist;
    }
    if (l > bestLen) {
      bestLen = l;
      bestDist = dist;
      if (l >= maxLen) return true;
    }
    return false;
  };
  const walk = (prevArr, startCand, steps) => {
    let cur = startCand;
    let chain = steps;
    while (cur >= 0 && chain > 0) {
      if (i - cur > 32768) break; // DEFLATE window; the chain only gets older from here
      chain--;
      const dist = i - cur;
      let cap = 0;
      if (verified === 0) cap = maxLen;
      else if (verified <= 2) cap = 96;
      else if (
        bestLen < maxLen &&
        data[cur + bestLen] === data[i + bestLen] &&
        data[cur + bestLen - 1] === data[i + bestLen - 1]
      ) {
        cap = maxLen;
      }
      if (cap > 0) {
        let l = 0;
        const lim = Math.min(cap, maxLen);
        while (l < lim && data[cur + l] === data[i + l]) l++;
        spent += l;
        if (consider(l, dist)) return;
        if (vBudget > 0 && spent > vBudget) return;
        if (bestLen >= 128) chain = Math.min(chain, steps >> 2);
        else if (bestLen >= 32) chain = Math.min(chain, steps >> 1);
      }
      cur = prevArr[cur];
    }
  };
  if (maxLen >= 3) {
    if (cand8 >= 0) walk(tab8.prev8, cand8, maxChain);
    if (bestLen < maxLen) walk(prev, cand, tab8 !== null ? shortChain : maxChain);
  }
  out.len1 = bestLen;
  out.dist1 = bestDist;
  out.len2 = nearLen;
  out.dist2 = nearDist;
  out.len3 = cheapLen;
  out.dist3 = cheapDist;
  out.len4 = longLen;
  out.dist4 = longDist;
}

function greedyParse(data, maxChain) {
  const n = data.length;
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  const seq = makeSeq(n + 1);
  const m = { len1: 0, dist1: 0, len2: 0, dist2: 0 };
  const m2 = { len1: 0, dist1: 0, len2: 0, dist2: 0 };
  let i = 0;
  let curLen = 0;
  let curDist = 0;
  if (n >= 4) {
    findMatches(data, 0, head, prev, maxChain, m);
    curLen = m.len1;
    curDist = m.dist1;
  }
  while (i < n) {
    if (curLen >= 3) {
      if (i + 1 < n && i + 4 < n) {
        findMatches(data, i + 1, head, prev, maxChain, m2);
        if (m2.len1 > curLen) {
          seqLit(seq, data[i]);
          i++;
          curLen = m2.len1;
          curDist = m2.dist1;
          continue;
        }
      }
      seqMatch(seq, curLen, curDist);
      const end = Math.min(i + curLen, n);
      for (let j = i + 2; j < end; j++) insertOnly(data, j, head, prev);
      i += curLen;
      curLen = 0;
      if (i + 3 < n) {
        findMatches(data, i, head, prev, maxChain, m);
        curLen = m.len1;
        curDist = m.dist1;
      }
    } else {
      seqLit(seq, data[i]);
      i++;
      curLen = 0;
      if (i + 3 < n) {
        findMatches(data, i, head, prev, maxChain, m);
        curLen = m.len1;
        curDist = m.dist1;
      }
    }
  }
  seq.kind = seq.kind.subarray(0, seq.count);
  seq.lit = seq.lit.subarray(0, seq.count);
  seq.len = seq.len.subarray(0, seq.count);
  seq.dist = seq.dist.subarray(0, seq.count);
  return seq;
}

// The match cache: for every position, its longest, nearest, cheap and long matches.
// The search is inlined here (it runs once per input byte): each position is seeded by
// the previous position's longest match (inheritance, pre-extended), then searched in
// two phases — the 8-byte-hash chain (`maxChain` steps; thin in low-entropy data and
// carrying the long matches), then the 4-byte chain (`chain4` steps) for short near
// matches. Slots: len1/dist1 longest (nearest on ties), len2/dist2 nearest verified,
// len3/dist3 nearest verified >= 12, len4/dist4 nearest verified >= 48. The first
// three verified candidates are always fully checked; later ones must pass the probe
// at the current best length; total verified bytes per position are budgeted.

// Length of the match between data[a..] and data[b..], capped at lim. Word-width
// compares with a byte-wise tail; returns exactly what the naive loop returns.
function matchLenW(data, a, b, lim) {
  let l = 0;
  while (l + 4 <= lim) {
    const x = data[a + l] | (data[a + l + 1] << 8) | (data[a + l + 2] << 16) | (data[a + l + 3] << 24);
    const y = data[b + l] | (data[b + l + 1] << 8) | (data[b + l + 2] << 16) | (data[b + l + 3] << 24);
    if (x !== y) break;
    l += 4;
  }
  while (l < lim && data[a + l] === data[b + l]) l++;
  return l;
}

function buildCache(data, maxChain, chain4 = 48, rowPeriod = 0, skipAbove = 0) {
  const n = data.length;
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  const head8 = new Int32Array(HASH_SIZE).fill(-1);
  const prev8 = new Int32Array(n).fill(-1);
  const cache = {
    len1: new Uint16Array(n),
    dist1: new Uint16Array(n),
    len2: new Uint16Array(n),
    dist2: new Uint16Array(n),
    len3: new Uint16Array(n),
    dist3: new Uint16Array(n),
    len4: new Uint16Array(n),
    dist4: new Uint16Array(n),
  };
  const { len1, dist1, len2, dist2, len3, dist3, len4, dist4 } = cache;
  let seedLen = 0;
  let seedDist = 0;
  for (let i = 0; i + 3 < n; i++) {
    const maxLen = Math.min(258, n - i);
    // Insert i into both chains, capturing the previous heads as walk starts.
    const h = hash4(data, i);
    let cand = head[h];
    prev[i] = cand;
    head[h] = i;
    let cand8 = -1;
    if (i + 8 <= n) {
      const h8 = hash8(data, i);
      cand8 = head8[h8];
      prev8[i] = cand8;
      head8[h8] = i;
    }
    // Inheritance: extend the previous position's longest match to this position.
    let bestLen = 0;
    let bestDist = 0;
    if (seedLen >= 4 && seedDist >= 1 && seedDist <= i) {
      const src = i - seedDist;
      let l = seedLen - 1 + matchLenW(data, src + seedLen - 1, i + seedLen - 1, maxLen - (seedLen - 1));
      if (l >= 3) {
        bestLen = l;
        bestDist = seedDist;
      }
    }
    let nearLen = 0;
    let nearDist = 0;
    let cheapLen = 0;
    let cheapDist = 0;
    let longLen = 0;
    let longDist = 0;
    let verified = 0;
    let spent = 0;
    let stop = false;
    // Two-phase walk; phase = 0: 8-byte chain, phase = 1: 4-byte chain.
    for (let phase = 0; phase < 2 && !stop; phase++) {
      if (phase === 1 && bestLen >= 64) break;
      let cur = phase === 0 ? cand8 : cand;
      if (cur < 0) continue;
      const prevArr = phase === 0 ? prev8 : prev;
      let chain = phase === 0 ? maxChain : chain4;
      const steps = chain;
      while (cur >= 0 && chain > 0) {
        if (i - cur > 32768) break; // DEFLATE window; the chain only gets older
        chain--;
        const dist = i - cur;
        let cap = 0;
        if (verified === 0) cap = maxLen;
        else if (verified <= 2) cap = 96;
        else if (
          bestLen < maxLen &&
          data[cur + bestLen] === data[i + bestLen] &&
          data[cur + bestLen - 1] === data[i + bestLen - 1]
        ) {
          cap = maxLen;
        }
        if (cap > 0) {
          const lim = Math.min(cap, maxLen);
          const l = matchLenW(data, cur, i, lim);
          spent += l;
          if (l >= 3) {
            verified++;
            if (nearLen === 0) {
              nearLen = l;
              nearDist = dist;
            }
            if (cheapLen === 0 && l >= 12) {
              cheapLen = l;
              cheapDist = dist;
            }
            if (longLen === 0 && l >= 48) {
              longLen = l;
              longDist = dist;
            }
            if (l > bestLen) {
              bestLen = l;
              bestDist = dist;
              if (l >= maxLen) {
                stop = true;
                break;
              }
            }
            if (bestLen >= 128) chain = Math.min(chain, steps >> 2);
            else if (bestLen >= 32) chain = Math.min(chain, steps >> 1);
          }
          if (spent > 768) break;
        }
        cur = prevArr[cur];
      }
    }
    len1[i] = bestLen;
    dist1[i] = bestDist;
    len2[i] = nearLen;
    dist2[i] = nearDist;
    len3[i] = cheapLen;
    dist3[i] = cheapDist;
    len4[i] = longLen;
    dist4[i] = longDist;
    if (nearLen === 0 && bestLen >= 3 && bestDist !== 0) {
      // No walk candidate verified: the inherited match is the near fallback.
      len2[i] = bestLen;
      dist2[i] = bestDist;
    }
    seedLen = bestLen;
    seedDist = bestDist;
  }
  return cache;
}

/* ---- Cost model from symbol counts ---- */

function costsFromCounts(litCounts, distCounts) {
  const litTotal = litCounts.reduce((a, b) => a + b, 0);
  const distTotal = distCounts.reduce((a, b) => a + b, 0);
  const litCost = new Float64Array(288);
  for (let s = 0; s < 288; s++) litCost[s] = -Math.log2((litCounts[s] + 0.5) / (litTotal + 144));
  const distSymCost = new Float64Array(30);
  for (let s = 0; s < 30; s++) distSymCost[s] = -Math.log2((distCounts[s] + 0.5) / (distTotal + 15));
  const lenCost = new Float64Array(259);
  for (let l = 3; l <= 258; l++) lenCost[l] = litCost[LEN_SYM[l]] + LEN_EXT[l];
  const distCost = new Float64Array(32769);
  for (let d = 1; d <= 32768; d++) distCost[d] = distSymCost[DIST_SYM[d]] + DIST_EXT[d];
  const litCostByByte = new Float64Array(256);
  for (let b = 0; b < 256; b++) litCostByByte[b] = litCost[b];
  return { litCostByByte, lenCost, distCost };
}

function costsOfSeq(seq, from, to) {
  const { lit, dist } = seqCounts(seq, from, to);
  return costsFromCounts(lit, dist);
}

// DP costs from an actual Huffman plan's code lengths (zopfli-style feedback: the
// previous parse's real code lengths price the next parse). Symbols the plan does
// not use get a flat penalty — using one would regrow the header.
function costsFromLengths(litLen, distLen) {
  const UNUSED = 16;
  const litCostByByte = new Float64Array(256);
  for (let b = 0; b < 256; b++) litCostByByte[b] = litLen[b] > 0 ? litLen[b] : UNUSED;
  const lenCost = new Float64Array(259);
  for (let l = 3; l <= 258; l++) {
    const s = LEN_SYM[l];
    lenCost[l] = (litLen[s] > 0 ? litLen[s] : UNUSED) + LEN_EXT[l];
  }
  const distCost = new Float64Array(32769);
  for (let d = 1; d <= 32768; d++) {
    const s = DIST_SYM[d];
    distCost[d] = (distLen[s] > 0 ? distLen[s] : UNUSED) + DIST_EXT[d];
  }
  return { litCostByByte, lenCost, distCost };
}

/* ---- Optimal parsing: shortest-path DP over [start, end) using the match cache ---- */

function dpParse(data, start, end, cache, costs) {
  const size = end - start;
  const cost = new Float64Array(size + 1).fill(Infinity);
  const fromLen = new Int32Array(size + 1);
  const fromDist = new Uint16Array(size + 1);
  cost[0] = 0;
  const { len1, dist1, len2, dist2, len3, dist3, len4, dist4 } = cache;
  const { litCostByByte, lenCost, distCost } = costs;
  for (let i = 0; i < size; i++) {
    const ci = cost[i];
    if (ci === Infinity) continue;
    const pos = start + i;
    const cl = ci + litCostByByte[data[pos]];
    if (cl < cost[i + 1]) {
      cost[i + 1] = cl;
      fromLen[i + 1] = 0;
      fromDist[i + 1] = 0;
    }
    let L = len1[pos];
    if (L >= 3) {
      if (i + L > size) L = size - i;
      if (L >= 3) relaxMatch(cost, fromLen, fromDist, ci, i, L, dist1[pos], distCost, lenCost);
    }
    const d1 = dist1[pos];
    const d2 = dist2[pos];
    if (d2 !== 0 && d2 !== d1) {
      let L2 = len2[pos];
      if (i + L2 > size) L2 = size - i;
      if (L2 >= 3) relaxMatch(cost, fromLen, fromDist, ci, i, L2, d2, distCost, lenCost);
    }
    const d3 = dist3[pos];
    if (d3 !== 0 && d3 !== d1 && d3 !== d2) {
      let L3 = len3[pos];
      if (i + L3 > size) L3 = size - i;
      if (L3 >= 3) relaxMatch(cost, fromLen, fromDist, ci, i, L3, d3, distCost, lenCost);
    }
    const d4 = dist4[pos];
    if (d4 !== 0 && d4 !== d1 && d4 !== d2 && d4 !== d3) {
      let L4 = len4[pos];
      if (i + L4 > size) L4 = size - i;
      if (L4 >= 3) relaxMatch(cost, fromLen, fromDist, ci, i, L4, d4, distCost, lenCost);
    }
  }
  const seq = makeSeq(size + 1);
  const rev = [];
  let j = size;
  while (j > 0) {
    const l = fromLen[j];
    if (l === 0) {
      rev.push([0, data[start + j - 1], 0]);
      j -= 1;
    } else {
      rev.push([1, l, fromDist[j]]);
      j -= l;
    }
  }
  for (let k = rev.length - 1; k >= 0; k--) {
    const [kind, a, b] = rev[k];
    if (kind === 0) seqLit(seq, a);
    else seqMatch(seq, a, b);
  }
  seq.kind = seq.kind.subarray(0, seq.count);
  seq.lit = seq.lit.subarray(0, seq.count);
  seq.len = seq.len.subarray(0, seq.count);
  seq.dist = seq.dist.subarray(0, seq.count);
  return seq;
}

function relaxMatch(cost, fromLen, fromDist, ci, i, L, dist, distCost, lenCost) {
  const dc = distCost[dist];
  let last = 0;
  const r0 = L >= 64 ? 10 : 0;
  for (let r = r0; r < REC_LEN.length; r++) {
    const l = REC_LEN[r];
    if (l > L) break;
    last = l;
    const c = ci + lenCost[l] + dc;
    if (c < cost[i + l]) {
      cost[i + l] = c;
      fromLen[i + l] = l;
      fromDist[i + l] = dist;
    }
  }
  if (last !== L) {
    const c = ci + lenCost[L] + dc;
    if (c < cost[i + L]) {
      cost[i + L] = c;
      fromLen[i + L] = L;
      fromDist[i + L] = dist;
    }
  }
}

/* ---- Block emission ---- */

const FIXED_LIT = (() => {
  const a = new Array(288).fill(8);
  for (let i = 144; i <= 255; i++) a[i] = 9;
  for (let i = 256; i <= 279; i++) a[i] = 7;
  return a;
})();
const FIXED_DIST = new Array(30).fill(5);
const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

function rleEncode(seq) {
  const out = [];
  const n = seq.length;
  let i = 0;
  while (i < n) {
    const v = seq[i];
    if (v === 0) {
      let run = 0;
      while (i + run < n && seq[i + run] === 0) run++;
      i += run;
      while (run >= 11) {
        const take = Math.min(run, 138);
        out.push([18, take - 11, 7]);
        run -= take;
      }
      if (run >= 3) {
        out.push([17, run - 3, 3]);
        run = 0;
      }
      while (run > 0) {
        out.push([0, 0, 0]);
        run--;
      }
    } else {
      out.push([v, 0, 0]);
      let run = 0;
      while (i + 1 + run < n && seq[i + 1 + run] === v) run++;
      i += 1 + run;
      while (run >= 3) {
        const take = Math.min(run, 6);
        out.push([16, take - 3, 2]);
        run -= take;
      }
      while (run > 0) {
        out.push([v, 0, 0]);
        run--;
      }
    }
  }
  return out;
}

// Dynamic-header plan for the given code lengths: trims, RLE, CL code, exact bit count
// (excluding the 3 BFINAL/BTYPE bits and the data bits).
function dynHeader(litLen, distLen) {
  let hlit = 286;
  while (hlit > 257 && litLen[hlit - 1] === 0) hlit--;
  let hdist = 30;
  while (hdist > 1 && distLen[hdist - 1] === 0) hdist--;
  const seq = new Array(hlit + hdist);
  for (let i = 0; i < hlit; i++) seq[i] = litLen[i];
  for (let i = 0; i < hdist; i++) seq[hlit + i] = distLen[i];
  const rle = rleEncode(seq);
  const clFreq = new Array(19).fill(0);
  for (const [s] of rle) clFreq[s]++;
  // The CL code must hold at least two symbols for a complete code; pad the frequencies of
  // unused symbols (declared in the header, never emitted) when needed.
  let used = 0;
  for (let s = 0; s < 19; s++) if (clFreq[s] > 0) used++;
  if (used < 2) {
    for (let s = 0; s < 19 && used < 2; s++) {
      if (clFreq[s] === 0) {
        clFreq[s] = 1;
        used++;
      }
    }
  }
  const clLen = huffmanLengths(clFreq, 7);
  let hclen = 19;
  while (hclen > 4 && clLen[CL_ORDER[hclen - 1]] === 0) hclen--;
  let bits = 5 + 5 + 4 + hclen * 3;
  for (const [s, , eb] of rle) bits += clLen[s] + eb;
  return { hlit, hdist, rle, clLen, hclen, bits };
}

function dataBits(seq, from, to, litLen, distLen) {
  let bits = litLen[256];
  for (let i = from; i < to; i++) {
    if (seq.kind[i] === 0) bits += litLen[seq.lit[i]];
    else {
      bits += litLen[LEN_SYM[seq.len[i]]] + LEN_EXT[seq.len[i]];
      bits += distLen[DIST_SYM[seq.dist[i]]] + DIST_EXT[seq.dist[i]];
    }
  }
  return bits;
}

// Choose dynamic vs fixed Huffman for one block; returns the plan with exact total bits.
function blockPlan(seq, from, to) {
  const { lit, dist } = seqCounts(seq, from, to);
  const litLen = huffmanLengths(lit, 15);
  const distLen = huffmanLengths(dist, 15);
  // The distance code must be complete: with fewer than two used symbols, pin two 1-bit
  // codes — the used symbol (if any) keeps a valid code, plus one unused symbol.
  let usedDist = 0;
  let usedSym = -1;
  for (let s = 0; s < 30; s++) {
    if (distLen[s] > 0) {
      usedDist++;
      usedSym = s;
    }
  }
  if (usedDist < 2) {
    for (let s = 0; s < 30; s++) distLen[s] = 0;
    const a = usedSym >= 0 ? usedSym : 0;
    distLen[a] = 1;
    distLen[a === 1 ? 2 : 1] = 1;
  }
  const dyn = dynHeader(litLen, distLen);
  const dynBits = 3 + dyn.bits + dataBits(seq, from, to, litLen, distLen);
  const fixBits = 3 + dataBits(seq, from, to, FIXED_LIT, FIXED_DIST);
  if (dynBits <= fixBits) return { mode: 2, litLen, distLen, dyn, bits: dynBits };
  return { mode: 1, litLen: FIXED_LIT, distLen: FIXED_DIST, dyn: null, bits: fixBits };
}

function emitBlock(w, seq, from, to, plan, bfinal) {
  w.write(bfinal, 1);
  w.write(plan.mode, 2);
  const litRev = reversedCodes(plan.litLen);
  const distRev = reversedCodes(plan.distLen);
  if (plan.mode === 2) {
    const dyn = plan.dyn;
    w.write(dyn.hlit - 257, 5);
    w.write(dyn.hdist - 1, 5);
    w.write(dyn.hclen - 4, 4);
    const clRev = reversedCodes(dyn.clLen);
    for (let i = 0; i < dyn.hclen; i++) w.write(dyn.clLen[CL_ORDER[i]], 3);
    for (const [s, ev, eb] of dyn.rle) {
      w.write(clRev[s], dyn.clLen[s]);
      if (eb > 0) w.write(ev, eb);
    }
  }
  const litLen = plan.litLen;
  const distLen = plan.distLen;
  for (let i = from; i < to; i++) {
    if (seq.kind[i] === 0) {
      const b = seq.lit[i];
      w.write(litRev[b], litLen[b]);
    } else {
      const ls = LEN_SYM[seq.len[i]];
      w.write(litRev[ls], litLen[ls]);
      if (LEN_EXT[seq.len[i]] > 0) w.write(seq.len[i] - LEN_BASE[ls - 257], LEN_EXT[seq.len[i]]);
      const ds = DIST_SYM[seq.dist[i]];
      w.write(distRev[ds], distLen[ds]);
      if (DIST_EXT[seq.dist[i]] > 0) w.write(seq.dist[i] - DIST_BASE[ds], DIST_EXT[seq.dist[i]]);
    }
  }
  w.write(litRev[256], litLen[256]);
}

// Emit a sequence as one or more blocks; segments are [from, to) symbol-index ranges.
function emitSeq(seq, segments) {
  const w = new BitWriter();
  for (let k = 0; k < segments.length; k++) {
    const [from, to] = segments[k];
    const plan = blockPlan(seq, from, to);
    emitBlock(w, seq, from, to, plan, k === segments.length - 1 ? 1 : 0);
  }
  return w.finish();
}

function zlibWrap(deflateBytes, raw) {
  const out = new Uint8Array(2 + deflateBytes.length + 4);
  out[0] = 0x78;
  out[1] = 0x9c;
  out.set(deflateBytes, 2);
  const ad = adler32(raw);
  const o = 2 + deflateBytes.length;
  out[o] = (ad >>> 24) & 0xff;
  out[o + 1] = (ad >>> 16) & 0xff;
  out[o + 2] = (ad >>> 8) & 0xff;
  out[o + 3] = ad & 0xff;
  return out;
}

/* ---- Block splitting: entropy-guided splits at symbol boundaries ---- */

function segmentEntropy(litC, distC) {
  let total = 0;
  for (let s = 0; s < 288; s++) total += litC[s];
  for (let s = 0; s < 30; s++) total += distC[s];
  if (total === 0) return 0;
  let bits = 0;
  for (let s = 0; s < 288; s++) {
    const c = litC[s];
    if (c > 0) bits += c * Math.log2(total / c);
  }
  for (let s = 0; s < 30; s++) {
    const c = distC[s];
    if (c > 0) bits += c * Math.log2(total / c);
  }
  return bits;
}

// Returns symbol-index boundaries (ascending, excluding 0 and seq.count) where splitting
// the block reduces the estimated total by more than the per-block penalty.
function findSplits(seq, granularity, penaltyBits, maxDepth) {
  const n = seq.count;
  // Data end position of each symbol, and candidate boundaries at position multiples.
  const candSym = [];
  const candPos = [];
  let pos = 0;
  let nextMark = granularity;
  for (let i = 0; i < n; i++) {
    pos += seq.kind[i] === 0 ? 1 : seq.len[i];
    if (pos >= nextMark && i + 1 < n) {
      candSym.push(i + 1);
      candPos.push(pos);
      nextMark = (Math.floor(pos / granularity) + 1) * granularity;
    }
  }
  if (candSym.length === 0) return [];
  // Prefix counts at each candidate (plus the empty prefix at index -1 conceptually).
  const m = candSym.length;
  const preLit = [];
  const preDist = [];
  const litC = new Float64Array(288);
  const distC = new Float64Array(30);
  let ci = 0;
  for (let i = 0; i < n && ci < m; i++) {
    if (i === candSym[ci]) {
      preLit.push(Float64Array.from(litC));
      preDist.push(Float64Array.from(distC));
      ci++;
    }
    if (seq.kind[i] === 0) litC[seq.lit[i]]++;
    else {
      litC[LEN_SYM[seq.len[i]]]++;
      distC[DIST_SYM[seq.dist[i]]]++;
    }
  }
  while (ci < m) {
    preLit.push(Float64Array.from(litC));
    preDist.push(Float64Array.from(distC));
    ci++;
  }
  const totLit = litC;
  const totDist = distC;
  const ent = (aIdx, bIdx) => {
    // Entropy (bits) of the segment between prefix indices aIdx and bIdx, plus one EOB.
    const L = new Float64Array(288);
    const D = new Float64Array(30);
    const la = aIdx < 0 ? null : preLit[aIdx];
    const lb = bIdx >= m ? totLit : preLit[bIdx];
    const da = aIdx < 0 ? null : preDist[aIdx];
    const db = bIdx >= m ? totDist : preDist[bIdx];
    for (let s = 0; s < 288; s++) L[s] = lb[s] - (la === null ? 0 : la[s]);
    for (let s = 0; s < 30; s++) D[s] = db[s] - (da === null ? 0 : da[s]);
    L[256] += 1;
    return segmentEntropy(L, D);
  };
  const bounds = [];
  // A segment is a pair of prefix indices (a, b): symbols [S(a), S(b)) where S(-1) = 0,
  // S(k) = candSym[k] for 0 <= k < m, S(m) = seq.count. An interior split at candidate k
  // divides it into (a, k) and (k, b).
  const recurse = (aIdx, bIdx, depth) => {
    if (depth === 0 || bIdx - aIdx < 2) return;
    const whole = ent(aIdx, bIdx);
    let bestGain = penaltyBits;
    let bestK = -1;
    for (let k = aIdx + 1; k <= bIdx - 1; k++) {
      const gain = whole - ent(aIdx, k) - ent(k, bIdx);
      if (gain > bestGain) {
        bestGain = gain;
        bestK = k;
      }
    }
    if (bestK >= 0) {
      bounds.push(candSym[bestK]);
      recurse(aIdx, bestK, depth - 1);
      recurse(bestK, bIdx, depth - 1);
    }
  };
  recurse(-1, m, maxDepth);
  bounds.sort((a, b) => a - b);
  return bounds;
}

/* ---- Deflate orchestration ---- */

function appendSeq(dst, src) {
  for (let i = 0; i < src.count; i++) {
    if (src.kind[i] === 0) seqLit(dst, src.lit[i]);
    else seqMatch(dst, src.len[i], src.dist[i]);
  }
}

function sliceSeq(seq, from, to) {
  const out = makeSeq(to - from + 1);
  for (let i = from; i < to; i++) {
    if (seq.kind[i] === 0) seqLit(out, seq.lit[i]);
    else seqMatch(out, seq.len[i], seq.dist[i]);
  }
  out.kind = out.kind.subarray(0, out.count);
  out.lit = out.lit.subarray(0, out.count);
  out.len = out.len.subarray(0, out.count);
  out.dist = out.dist.subarray(0, out.count);
  return out;
}

function deflateGreedy(data, chain) {
  const seq = greedyParse(data, chain);
  return emitSeq(seq, [[0, seq.count]]);
}

// cfg: { greedyChain, chain, iterations, splitGranularity (0 = off), splitPenalty, splitIterations }
function deflateOptimal(data, cfg) {
  const n = data.length;
  const greedy = greedyParse(data, cfg.greedyChain);
  let costs = costsOfSeq(greedy, 0, greedy.count);
  const cache = buildCache(data, cfg.chain, cfg.chain4 ?? 48, cfg.rowPeriod ?? 0, cfg.skipAbove ?? 0);
  let seq = greedy;
  for (let it = 0; it < cfg.iterations; it++) {
    seq = dpParse(data, 0, n, cache, costs);
    if (cfg.lenFeedback && it + 1 < cfg.iterations) {
      const plan = blockPlan(seq, 0, seq.count);
      costs = costsFromLengths(plan.litLen, plan.distLen);
    } else {
      costs = costsOfSeq(seq, 0, seq.count);
    }
  }
  let best = emitSeq(seq, [[0, seq.count]]);
  if (cfg.splitGranularity > 0) {
    const bounds = findSplits(seq, cfg.splitGranularity, cfg.splitPenalty, 3);
    if (bounds.length > 0) {
      const posAt = new Int32Array(seq.count + 1);
      for (let i = 0; i < seq.count; i++) posAt[i + 1] = posAt[i] + (seq.kind[i] === 0 ? 1 : seq.len[i]);
      const cuts = [0, ...bounds, seq.count];
      const merged = makeSeq(n + cuts.length + 2);
      const segments = [];
      for (let s = 0; s + 1 < cuts.length; s++) {
        const symFrom = cuts[s];
        const symTo = cuts[s + 1];
        const pFrom = posAt[symFrom];
        const pTo = posAt[symTo];
        let segSeq;
        if (cfg.splitIterations > 0) {
          let segCosts = costsOfSeq(seq, symFrom, symTo);
          segSeq = null;
          for (let it = 0; it < cfg.splitIterations; it++) {
            segSeq = dpParse(data, pFrom, pTo, cache, segCosts);
            segCosts = costsOfSeq(segSeq, 0, segSeq.count);
          }
        } else {
          segSeq = sliceSeq(seq, symFrom, symTo);
        }
        const startIdx = merged.count;
        appendSeq(merged, segSeq);
        segments.push([startIdx, merged.count]);
      }
      const alt = emitSeq(merged, segments);
      if (alt.length < best.length) best = alt;
    }
  }
  return best;
}

// Engine budgets by raw size (deterministic; tuned by measurement, see V2-REPORT.md).
function optimalCfg(n) {
  if (n <= 1200000) return { greedyChain: 128, chain: 128, chain4: 8, iterations: 1, splitGranularity: 65536, splitPenalty: 150, splitIterations: 1 };
  if (n <= 3000000) return { greedyChain: 128, chain: 96, chain4: 8, iterations: 1, splitGranularity: 65536, splitPenalty: 150, splitIterations: 1 };
  return { greedyChain: 128, chain: 80, chain4: 8, iterations: 1, splitGranularity: 65536, splitPenalty: 150, splitIterations: 1 };
}

/* ================= zopfli (real, WASM) back-end =================
   google/zopfli 1.0.3 (Apache License 2.0; Copyright Google Inc. — full text
   at https://www.apache.org/licenses/LICENSE-2.0) compiled to WebAssembly
   with zig cc (wasm32-wasi) from the unmodified C sources plus a thin buffer
   shim (lz_inbuf / lz_run / lz_outbuf / lz_free_all around
   ZopfliZlibCompress); the module is embedded below as base64. Loaded with
   Node built-ins only. The wasi_snapshot_preview1 imports are deterministic
   stubs: zopfli runs with verbose=0 and never touches stdio; the clock reads
   0, random reads zeros, fd output is discarded. Zopfli is deterministic:
   same input + same options -> same stream, on any machine.               */
const ZOPFLI_WASM_B64 =
  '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IAIgAC0AADoAACAAIAE6AAAgBEF/aiEEIABBAWohACACQQFqIQIMAAsLC8ACAQZ/I4CAgIAAQTBrIgUkgICAgAACQCAEKAIAIgYgBCgCBCIHIAFsaiIIIAYgByAAbGoiCSAEKAIMIgogBCgCCCIEEYGAgIAAgICAgABBAE4NACADIAMoAgBBAWo2AgAgBSAKNgIMIAUgBDYCCCAFIAc2AgQgBSAGNgIAIAUgASAAEJeAgIAACwJAIAYgByACbGogCCAKIAQRgYCAgACAgICAAEEATg0AIAMgAygCAEEBajYCACAFIAo2AhwgBSAENgIYIAUgBzYCFCAFIAY2AhAgBUEQaiACIAEQl4CAgAALAkAgCCAJIAogBBGBgICAAICAgIAAQQBODQAgAyADKAIAQQFqNgIAIAUgCjYCLCAFIAQ2AiggBSAHNgIkIAUgBjYCICAFQSBqIAEgABCXgICAAAsgBUEwaiSAgICAAAvwAQEGfyOAgICAAEEQayIEJICAgIAAIAMoAgwhBSADKAIIIQYgAygCBCEHIAMoAgAhCANAAkACQCABIABrIgNBAEgNACADQQF0IABqIglBAWoiAyACTw0AAkAgCUECaiIJIAJPDQAgCSADIAggAyAHbGogCCAJIAdsaiAFIAYRgYCAgACAgICAAEEASBshAwsgCCADIAdsaiAIIAEgB2xqIAUgBhGBgICAAICAgIAAQQBODQELIARBEGokgICAgAAPCyAEIAU2AgwgBCAGNgIIIAQgBzYCBCAEIAg2AgAgBCADIAEQl4CAgAAgAyEBDAALC7MCAgR/AX4jgICAgABBEGsiBCSAgICAAAJAAkAgASACIAEgAhD8gICAAEUNAEEAIQUMAQtBACEFIAJCMIinIgZB//8BcSIHQf//AUYNAAJAIAcNACABIAJC////////P4OEUA0BIAQgASACIAJCEIYgAUIwiIQiCHkgAUIQhnlCwAB8IAhCAFIbpyIFQQFqQf8AcRCFgYCAACAEKQMAQgAgBUH/AHFB7wBJIgcbIQFBgoB/IAVrIQUgAkKAgICAgICAgIB/gyAEKQMIQv///////z+DQgAgBxuEQoCAgICAgID/P4QhAgwBCyACQv///////7+AgH+DQoCAgICAgID/P4QhAiAGQf//AXFBgoB/aiEFCyADIAU2AgAgACACNwMIIAAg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IANCADcDkAIgA0IANwOIAiADQgA3A4ACIANCADcD+AEgA0IANwPwASADIAI2ApgCAkACQEEAIAEgA0GYAmogA0HQAGogA0HwAWoQuICAgABBAE4NAEF/IQAMAQsgACAAKAIAIgRBX3E2AgACQAJAAkACQCAAKAIsDQAgAEHQADYCLCAAQQA2AhggAEIANwMQIAAoAighBSAAIAM2AigMAQtBACEFIAAoAhANAQtBfyECIAAQr4CAgAANAQsgACABIANBmAJqIANB0ABqIANB8AFqELiAgIAAIQILIARBIHEhAQJAIAVFDQAgAEEAQQAgACgCIBGBgICAAICAgIAAGiAAQQA2AiwgACAFNgIoIABBADYCGCAAKAIUIQUgAEIANwMQIAJBfyAFGyECCyAAIAAoAgAiBSABcjYCAEF/IAIgBUEgcRshAAsgA0GgAmokgICAgAAgAAutSwYafwJ+BX8BfgJ/AX4jgICAgABBwD9rIgUkgICAgAAgBUHAA2ohBiAFQfADakF8aiEHIAVBmQNqIQggBUGXA2ohCSAFQb8DaiEKIAVBwANqQX9qIQsgBUHAA2pBCHIhDCAFQcADakEJciENIAVBtANqQQpqIQ4gBUGYA2ohD0EAIRBBACERAkACQANAQQAhEgJAA0AgASETIBIgEUH/////B3NKDQEgEiARaiERAkACQAJAAkACQAJAAkACQAJAIBMtAAAiEkUNACATIQEDQAJAAkACQCASQf8BcSISRQ0AIBJBJUcNAiABIRIDQCABQQFqLQAAQSVHDQIgEkEBaiESIAFBAmoiAS0AAEElRg0ADAILCyABIRILIBIgE2siEiARQf////8HcyIUSg0MAkAgAEUNACAALQAAQSBxDQAgEyASIAAQsICAgAAaCyASDQsgAUEBaiEVQX8hFgJAIAEsAAEiF0FQaiISQQlLDQAgAS0AAkEkRw0AIAFBA2ohFSABLAADIRdBASEQIBIhFgtBACEYAkACQCAXQWBqIgFBH00NACAVIQEMAQsCQEEBIAF0IhJBidEEcQ0AIBUhAQwBCyAVQQFqIRVBACEYA0AgEiAYciEYIBUiASwAACIXQWBqIhJBIE8NASABQQFqIRVBASASdCISQYnRBHENAAsLAkAgF0EqRw0AAkACQCABLAABQVBqIhJBCUsNACABLQACQSRHDQACQAJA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AiAAELCAgIAAGgsgE0GAfmoiE0H/AUsNAAsLIAAtAABBIHENACAFQfADaiATIAAQsICAgAAaDAALCwtBAEE9NgLY6YCCAAtBfyERCyAFQcA/aiSAgICAACARC5wFAQF/I4CAgIAAQRBrIgMkgICAgAACQAJAAkACQAJAAkACQAJAAkACQAJAAkACQAJAAkACQAJAAkACQCABQXdqDhIAAQIFAwQGBwgJCgsMDQ4PEBESCyACIAIoAgAiAUEEajYCACAAIAEoAgA2AgAMEQsgAiACKAIAIgFBBGo2AgAgACABNAIANwMADBALIAIgAigCACIBQQRqNgIAIAAgATUCADcDAAwPCyACIAIoAgAiAUEEajYCACAAIAE0AgA3AwAMDgsgAiACKAIAIgFBBGo2AgAgACABNQIANwMADA0LIAIgAigCAEEHakF4cSIBQQhqNgIAIAAgASkDADcDAAwMCyACIAIoAgAiAUEEajYCACAAIAEyAQA3AwAMCwsgAiACKAIAIgFBBGo2AgAgACABMwEANwMADAoLIAIgAigCACIBQQRqNgIAIAAgATAAADcDAAwJCyACIAIoAgAiAUEEajYCACAAIAExAAA3AwAMCAsgAiACKAIAQQdqQXhxIgFBCGo2AgAgACABKQMANwMADAcLIAIgAigCACIBQQRqNgIAIAAgATUCADcDAAwGCyACIAIoAgBBB2pBeHEiAUEIajYCACAAIAEpAwA3AwAMBQsgAiACKAIAQQdqQXhxIgFBCGo2AgAgACABKQMANwMADAQLIAIgAigCACIBQQRqNgIAIAAgATQCADcDAAwDCyACIAIoAgAiAUEEajYCACAAIAE1AgA3AwAMAgsgAiACKAIAQQdqQXhxIgFBCGo2AgAgAyABKwMAEIOBgIAAIAAgAykDCDcDCCAAIAMpAwA3AwAMAQsgAiACKAIAQQ9qQXBxIgFBEGo2AgAgACABKQMANwMAIAAgASkDCDcDCAsgA0EQaiSAgICAAAujAQEBfyOAgICAAEGAAmsiBSSAgICAAAJAIAIgA0wNACAEQYDABHENAAJAIAIgA2siA0GAAiADQYACSSICGyIERQ0AIAUgASAE/AsACwJAIAINAANAAkAgAC0AAEEgcQ0AIAVBgAIgABCwgICAABoLIANBgH5qIgNB/wFLDQALCyAALQAAQSBxDQAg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IA0gBiAHIAgQzoCAgAAMAQsCQCALIBBjRQ0AAkAgBUUNACAAQQEgAyAJQbABakEAIAkoArgBIAYgByAIEM6AgIAADAILIABBASADIAlBBGogASANIAYgByAIEM6AgIAADAELIABBAiADIAlBBGogASANIAYgByAIEM6AgIAACyAJQbABahDdgICAAAsgD0EEaiEPIA5BAWoiDiAJKAIoIgxNDQALIAlBBGoQ3YCAgAAgChCfgICAACAJKAIsEJ+AgIAACyAJQbAKaiSAgICAAAvFBQEFfyAAQQBHIQcDQCAHIAMgAmtB//8DcUH//wMgAkH//wNqIANLGyIIIAJqIgkgA09xIAQgBSAGENCAgIAAQQAgBCAFIAYQ0ICAgABBACAEIAUgBhDQgICAACAEQQA6AAACQAJAIAYoAgAiACAAQX9qcUUNACAFKAIAIQoMAQsCQAJAIAANAEEAIQBBARCbgICAACEKDAELIAUoAgAgAEEBdBCggICAACEKIAYoAgAhAAsgBSAKNgIACyAKIABqIAg6AAAgBiAGKAIAIgpBAWoiADYCAAJAAkAgACAKcUUNACAFKAIAIQsMAQsCQAJAIAANAEEAIQBBARCbgICAACELDAELIAUoAgAgAEEBdBCggICAACELIAYoAgAhAAsgBSALNgIACyAIQf//A3MhCiALIABqIAhBCHY6AAAgBiAGKAIAIgtBAWoiADYCAAJAAkAgACALcUUNACAFKAIAIQsMAQsCQAJAIAANAEEAIQBBARCbgICAACELDAELIAUoAgAgAEEBdBCggICAACELIAYoAgAhAAsgBSALNgIACyALIABqIAo6AAAgBiAGKAIAIgtBAWoiADYCAAJAAkAgACALcUUNACAFKAIAIQsMAQsCQAJAIAANAEEAIQBBARCbgICAACELDAELIAUoAgAgAEEBdBCggICAACELIAYoAgAhAAsgBSALNgIACyALIABqIApBCHY6AAAgBiAGKAIAQQFqIgA2AgACQCAIRQ0AIAEgAmohAgNAAkACQCAAIABBf2pxRQ0AIAUoAgAhCgwBCwJAAkAgAA0AQQAhAEEBEJuAgIAAIQoMAQsgBSgCACAAQQF0EKCAgIAAIQogBigCACEACyAFIAo2AgALIAogAGogAi0AADoAACAGIAYoAgBBAWoiADYCACACQQFqIQIgCEF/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akEAOgAAIAQgBCgCAEEBaiIBNgIAIAItAAAhBgsgAygCACABakF/aiIBIAEtAAAgByAGQf8BcXRyOgAAIAIgAi0AAEEBakEHcSIGOgAAIAVBf2oiBUF/Rw0ACwsLxgEBBH8jgICAgABBEGsiCCSAgICAACAHKAIAIQlBACEKIAJBAEchCwNAIAAgASALIApBwIQ9aiAETyICcSADIAogBCAKa0HAhD0gAhsgCmoiAiAFIAYgBxDMgICAACACIQogAiAESQ0ACwJAIAAoAgBFDQAgCCAHKAIAIAlrIgo2AgQgCCAENgIAIAggBCAKa7hEAAAAAAAAWUCiIAS4ozkDCEEAKAKAgICCAEGpjoCCACAIELuAgIAAGgsgCEEQaiSAgICAAAttAQF/IAFBgIAQEJuAgIAANgIAIAEgAEEBdCICEJuAgIAANgIEIAEgAEECdCIAEJuAgIAANgIIIAEgAhCbgICAADYCICABQYCAEBCbgICAADYCECABIAIQm4CAgAA2AhQgASAAEJuAgIAANgIYC+EBAQN/QQAhAiABQQA2AgwgASgCAEH/AUGAgBD8CwACQCAADQAgAUEANgIcIAEoAhBB/wFBgIAQ/AsADwsgASgCCCEDIAEoAgQhBANAIANBfzYCACAEIAI7AQAgBEECaiEEIANBBGohAyAAIAJBAWoiAkcNAAtBACECAkAgAEEBdCIDRQ0AIAEoAiBBACAD/AsACyABQQA2AhwgASgCEEH/AUGAgBD8CwAgASgCGCEDIAEoAhQhBANAIANBfzYCACAEIAI7AQAgBEECaiEEIANBBGohAyAAIAJBAWoiAkcNAAsLTwAgACgCABCfgICAACAAKAIEEJ+AgIAAIAAoAggQn4CAgAAgACgCEBCfgICAACAAKAIUEJ+AgIAAIAAoAhgQn4CAgAAgACgCIBCfgICAAAu9AwEHf0EAIQQCQCABQQNqIAJLDQAgACABakECai0AACEECyADIAMoAgxBBXRB4P8BcSAEcyIENgIMIAMoAggiBSABQf//AXEiBkECdGogBDYCACABQf//AXEiByEEAkAgAygCACADKAIMIghBAnRqIgkoAgAiCkF/Rg0AIAogByAFIApBAnRqKAIAIAhGGyEECyADKAIEIAZBAXQiBWogBDsBACAJIAY2AgACQCABIAMoAiAiCCABQX9qQf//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IQIgAUIAUw0BIAFCgICAgICAgPj/AINCgICAgICAgPj/AFENASAARAAAAAAAADBDor1CgICAgICAgOB8fCEBDAILIABEAAAAAAAA8L+gIgAgACAARAAAAAAAAKBBoiICoCACoSICIAKiRAAAAAAAAOC/oiIDoCIEIAAgACAAoiIFoiIGIABEy/3/////z7+iRHdVVVVVVdU/oCAFRAzdlZmZmck/oqAgBiAARDDeRKMkScI/okSnRWdVVVXFv6AgBURlPUKk//+/v6KgIAYgAET/aLBD65m5v6JEytYqKIRxvD+gIAVEhdCv94KBtz+ioCAGRM1F0XUTUrW/oqCioKKgoiADIAAgBKGgIAAgAqAgACACoUQAAAAAAADgv6KioKCgIQILIAIPCyABQoCAgICAgICNQHwiB0ItiKdB/wBxQQR0IggrA8jIgIIAIAdCNIinQRR0QRR1tyICRAA4+v5CLuY/oqAiBSAIKwPAyICCACABIAdCgICAgICAgHiDfb8gCCsDwNiAggChIAgrA8jYgIIAoaIiAKAiBiACRDBnx5NX8y49oiAAIAUgBqGgoCAAIACiIgJEAQAAAAAA4L+ioCAAIAKiIABEkEXr////z7+iRFswUVVVVdU/oCACIABEn8gG5XVVxb+iRBEB8SSzmck/oKKgoqCgC3EDAX8CfgF/I4CAgIAAQRBrIgEkgICAgAAgASAAKQMAIgIgACkDCCIDIAN5IAJ5QsAAfCADQgBSG6dBcWoiBEH/AHEQhYGAgAAgACABKQMANwMAIAAgASkDCDcDCCABQRBqJICAgIAAQQEgBEH/AXFrC+wCAQx+IAUgAkL/////D4MiBiAAQiCIIgd+IgggAkIgiCICIABC/////w+DIgB+fCIJQiCGIgogBiAAfnwiCzcDACAFIAsgClStIAFC/////w+DIgogBn4iDCACIAd+fCINIANC/////w+DIgsgAH58Ig4gCUIgiCAJIAhUrUIghoR8IgkgBiABQiCIIgF+Ig8gCiACfnwiCCAAIANCIIgiBn58IgAgCyAHfnwiA0IghnwiEHw3AwggBCAHIAZ+IhEgAiABfnwiByALIAp+fCICIA0gDFStIA4gDVStfHwiDSALIAF+IgwgCiAGfnwiCkIghnwiCyADQiCIIAggD1StIAAgCFStfCADIABUrXxCIIaEfCIAIAkgDlStIBAgCVStfHwiAzcDACAEIAcgEVStIAIgB1StfCAGIAF+fCANIAJUrXwgCiAMVK1CIIYgCkIgiIR8IAsgDVStfCAAIAtUrXwgAyAAVK18NwMIC8QIBAF/An4DfwF+I4CAgIAAQYABayIFJICAgIAAIAUgBEL///////8/gyIGNwNYIAUgAzcDUCAFIAJC////////P4M3A0ggBSABNwNAIAQgAoVCgICAgICAgICAf4MhByAEQjCIp0H//wFxIQgCQAJAAkACQCACQjCIp0H//wFxIglBgYB+akGCgH5JDQBBACEKIAhBgYB+akGCgH5PDQELAkAgAVAgAkL///////////8AgyILQoCAgICAgMD//wBUIAtCgICAgICAwP//AFEbDQAgAkKAgICAgIAghCEHDAMLAkAgA1AgBEL///////////8AgyICQoCAgICAgMD//wBUIAJCgICAgICAwP//AFEbDQAgBEKAgICAgIAghCEHIAMhAQwDCwJAAkACQAJAAkAgASALQoCAgICAgMD//wCFhEIAUg0AIAMgAoRQRQ0BQoCAgICAgOD//wAhBwwGCyADIAJCgICAgICAwP//AIWEUA0DIAEgC4RQDQVCACEBIAMgAoRCAFENBkEAIQogC0KAgICAgIDAAFQNAQwCCyAHQoCAgICAgMD//wCEIQcMBAsgBUHAAGoQ9oCAgAAhCgsgAkKAgICAgIDAAFoNASAFQdAAahD2gICAACAKaiEKIAUpA1ghBiAFKQNQIQMMAQsgASALhCECQgAhAQJAIAJQRQ0AQoCAgICAgOD//wAhBwwDCyAHQoCAgICAgMD//wCEIQcMAgsgBSkDQCAFKQNIQoCAgICAgMAAhCADQg+GIAZCD4YgA0IxiIRCgICAgICAgICAf4QgBUHgAGogBUHwAGoQ94CAgAAgCSAIaiAKakGBgH9qIQggBSkDYCECAkACQCAFKQNoIgFCgICAgICAwACDUA0AIAhBAWohCAwBCyAFIAUpA3AiBEIBhjcDcCAFIAUpA3giA0IBhiAEQj+IhDcDeCABQgGGIAJCP4iEIQEgAkIBhiADQj+IhCECCwJAIAhB/v8BTA0AIAdCgICAgICAwP//AIQhBwwBCwJAAkAgCEEBSA0AIAitQjCGIAFC////////P4OEIQYgBSkDeCEBIAUpA3AhBAwBC0EBIAhrIglB/wBLDQEgBUEgaiACIAEgCEF/akH/AHEiCBCFgYCAACAFQRBqIAUpA3AiBCAFKQN4IgMgCRCEgYCAACAFIAIgASAJEISBgIAAIAVBMGogBCADIAgQhYGAgAAgBSkDECAFKQMghCAFKQMwIAUpAziEQgBSrYQhBCAFKQMYIAUpAyiEIQEgBSkDCCEGIAUpAwAhAgsgBiACIARCAFIgAUKAgICAgICAgIB/ViABQoCAgICAgICAgH9RG618IgMgAlStfCAEIAFCgICAgICAgICAf4WEUK0gA4NCAYMiAiADfCIBIAJUrXwgB4QhBwwBC0IAIQELIAAgBzcDCCAAIAE3AwAgBUGAAWokgICAgAALVAEBfyOAgICAAEEQayIFJICAgIAAIAUgASACIAMgBEKAgICAgICAgIB/hRD6gICAACAFKQMIIQQgACAFKQMANwMAIAAgBDcDCCAFQRBqJICAgIAAC5oJBQF/AX4BfwJ+AX8jgICAgABB4ABrIgUkgICAgAAgBEL///////////8AgyEGAkACQAJAIAFQIgcgAkL///////////8AgyIIQoCAgICAgMCAgH98QoCAgICAgMCAgH9UIAhQGw0AIANQIAZCgICAgICAwICAf3wiCUKAgICAgIDAgIB/VCAJQoCAgICAgMCAgH9RG0UNAQsCQCAHIAhCgICAgICAwP//AFQgCEKAgICAgIDA//8AURsNACACQoCAgICAgCCEIQQgASEDDAILAkAgA1AgBkKAgICAgIDA//8AVCAGQoCAgICAgMD//wBRGw0AIARCgICAgICAIIQhBAwCCwJAIAEgCEKAgICAgIDA//8AhYRCAFINAEKAgICAgIDg//8AIAIgAyABhSAEIAKFQoCAgICAgICAgH+FhFAiBxshBEIAIAEgBxshAwwCCyADIAZCgICAgICAwP//AIWEUA0BAkAgASAIhEIAUg0AIAMgBoRQRQ0CIAMgAYMhAyAEIAKDIQQMAgsgAyAGhFBFDQAgASEDIAIhBAwBCyAFIAEgAyADIAFWIAYgCFYgBiAIURsiBxsiCDcDUCAFIAMgASAHGzcDQCAFIAIgBCAHGyIGQv///////z+DIgE3A1ggBSAEIAIgBxsiA0L///////8/gzcDSCAGQjCIp0H//wFxIQoCQCADQjCIp0H//wFxIgcNACAFQcAAahD2gICAACEHCwJAIAoNACAFQdAAahD2gICAACEKIAUpA1ghASAFKQNQIQgLIAUpA0hCA4YgBSkDQCIJQj2IhCEGIAFCA4YgCEI9iIRCgICAgICAgASEIQEgCEIDhiEIIAQgAoUhBAJAIAcgCkYNAAJAIAcgCmsiCkH/AE0NAEIAIQFCASEIDAELIAVBMGogCCABQQAgCmtB/wBxEIWBgIAAIAVBIGogCCABIAoQhIGAgAAgBSkDICAFKQMwIAUpAziEQgBSrYQhCCAFKQMoIQELIAZCgICAgICAgASEIQYgCUIDhiECIANCgICAgICAgICAf4MhCQJAAkACQAJAIARCf1UNAEIAIQNCACEEIAIgCIUgBiABhYRQRQ0BDAQLIAEgBnwgCCACfCIDIAhUrXwiBEKAgICAgICACINQDQEgA0IBiCAEQj+GhCAIQgGDhCEDIAdBAWohByAEQgGIIQQMAQsgAiAIfSEDIAYgAX0gAiAIVK19IgRC/////////wNWDQAgBUEQaiADIAQgBHkgA3lCwAB8IARCAFIbp0F0aiIKEIWBgIAAIAcgCmshByAFKQMYIQQgBSkDECEDDAELIAdB/v8BTA0AIAlCgICAgICAwP//AIQhBEIAIQMMAQsCQCAHQQBKDQAgBSADIARBBCAHaxCEgYCAACAFKQMIIAmEIQQgBSkDACEDDAELIAetQjCGIARCA4hC////////P4OEIAmEIANCA4ggBEI9hoQiCCADQgeDIgNCBFatfCIEIAhUrXwgA0IEUa0gBINCAYMiCCAEfCIDIAhUrXwhBAsgACADNwMAIAAgBDcDCCAFQeAAaiSAgICAAAtIAQF/I4CAgIAAQRBrIgUkgICAgAAgBSABIAIgAyAEEPqAgIAAIAUpAwghBCAAIAUpAwA3AwAgACAENwMIIAVBEGokgICAgAALYwAgAEIAUiABQv///////////wCDIgBCgICAgICAwP//AFYgAEKAgICAgIDA//8AURsgAkIAUiADQv///////////wCDIgBCgICAgICAwP//AFYgAEKAgICAgIDA//8AURtyC5YCAgF/An5BwOiAggAhBQJAIAFCAFIgAkL///////////8AgyIGQoCAgICAgMD//wBWIAZCgICAgICAwP//AFEbDQAgA1AgBEL/////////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ZXNzIGluIHVzZQBCcm9rZW4gcGlwZQBJL08gZXJyb3IATm8gc3VjaCBkZXZpY2Ugb3IgYWRkcmVzcwBObyBzdWNoIGRldmljZQBOb3QgYSBkaXJlY3RvcnkASXMgYSBkaXJlY3RvcnkAVGV4dCBmaWxlIGJ1c3kARXhlYyBmb3JtYXQgZXJyb3IASW52YWxpZCBhcmd1bWVudABBcmd1bWVudCBsaXN0IHRvbyBsb25nAFN5bWJvbGljIGxpbmsgbG9vcABGaWxlbmFtZSB0b28gbG9uZwBUb28gbWFueSBvcGVuIGZpbGVzIGluIHN5c3RlbQBObyBmaWxlIGRlc2NyaXB0b3JzIGF2YWlsYWJsZQBCYWQgZmlsZSBkZXNjcmlwdG9yAE5vIGNoaWxkIHByb2Nlc3MAQmFkIGFkZHJlc3MARmlsZSB0b28gbGFyZ2UAVG9vIG1hbnkgbGlua3MATm8gbG9ja3MgYXZhaWxhYmxlAFJlc291cmNlIGRlYWRsb2NrIHdvdWxkIG9jY3VyAFN0YXRlIG5vdCByZWNvdmVyYWJsZQBQcmV2aW91cyBvd25lciBkaWVkAE9wZXJhdGlvbiBjYW5jZWxlZABGdW5jdGlvbiBub3QgaW1wbGVtZW50ZWQATm8gbWVzc2FnZSBvZiBkZXNpcmVkIHR5cGUASWRlbnRpZmllciByZW1vdmVkAExpbmsgaGFzIGJlZW4gc2V2ZXJlZABQcm90b2NvbCBlcnJvcgBCYWQgbWVzc2FnZQBOb3QgYSBzb2NrZXQARGVzdGluYXRpb24gYWRkcmVzcyByZXF1aXJlZABNZXNzYWdlIHRvbyBsYXJnZQBQcm90b2NvbCB3cm9uZyB0eXBlIGZvciBzb2NrZXQAUHJvdG9jb2wgbm90IGF2YWlsYWJsZQBQcm90b2NvbCBub3Qgc3VwcG9ydGVkAE5vdCBzdXBwb3J0ZWQAQWRkcmVzcyBmYW1pbHkgbm90IHN1cHBvcnRlZCBieSBwcm90b2NvbABBZGRyZXNzIG5vdCBhdmFpbGFibGUATmV0d29yayBpcyBkb3duAE5ldHdvcmsgdW5yZWFjaGFibGUAQ29ubmVjdGlvbiByZXNldCBieSBuZXR3b3JrAENvbm5lY3Rpb24gYWJvcnRlZABObyBidWZmZXIgc3BhY2UgYXZhaWxhYmxlAFNvY2tldCBpcyBjb25uZWN0ZWQAU29ja2V0IG5vdCBjb25uZWN0ZWQAT3BlcmF0aW9uIGFscmVhZHkgaW4gcHJvZ3Jlc3MAT3BlcmF0aW9uIGluIHByb2dyZXNzAFN0YWxlIGZpbGUgaGFuZGxlAFF1b3RhIGV4Y2VlZGVkAE11bHRpaG9wIGF0dGVtcHRlZABDYXBhYmlsaXRpZXMgaW5zdWZmaWNpZW50AAAAAAAAAAAAAAAAAAAAdQJOANYB4gS5BBgBjgXtAhYE8gCXAwEDOAWvAYIBTwMvBB4A1AWiABIDHgPCAd4DCACsBQABZALxAWUFNAKMAs8CLQNMBOMFnwL4BBwFCAWxAksFFQJ4AFICPAPxA+QAwwN9BMwAqgN5BSQCbgFtAyIEqwREAPsBrgCDA2AA5QEHBJQEXgQrAFgBOQGSAMIFmwFDAkYB9gUtKyAgIDBYMHgALTBYKzBYIDBYLTB4KzB4IDB4ACAleABuYW4AaW5mAE5BTgBJTkYAKGhleDoALgAobnVsbCkAJWQgAGJsb2NrIHNwbGl0IHBvaW50czogAEl0ZXJhdGlvbiAlZDogJWQgYml0CgBPcmlnaW5hbCBTaXplOiAlbHUsIERlZmxhdGU6ICVsdSwgQ29tcHJlc3Npb246ICVmJSUgUmVtb3ZlZAoAT3JpZ2luYWwgU2l6ZTogJWQsIFpsaWI6ICVkLCBDb21wcmVzc2lvbjogJWYlJSBSZW1vdmVkCgB0cmVlc2l6ZTogJWQKAEVycm9yOiBPdXQgb2YgbWVtb3J5LiBUcmllZCBhbGxvY2F0aW5nICVsdSBieXRlcyBvZiBtZW1vcnkuCgBjb21wcmVzc2VkIGJsb2NrIHNpemU6ICVkICglZGspICh1bmM6ICVkKQoAAAAAAAAAAAAAAAAAGQALABkZGQAAAAAFAAAAAAAACQAAAAALAAAAAAAAAAAZAAoKGRkZAwoHAAEbCQsYAAAJBgsAAAsABhkAAAAZGRkAAAAAAAAAAAAAAAAAAAAADgAAAAAAAAAAGQALDRkZGQANAAACAAkOAAAACQAOAAAOAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAwAAAAAAAAAAAAAABMAAAAAEwAAAAAJDAAAAAAADAAADAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAPAAAABA8AAAAACRAAAAAAABAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEgAAAAAAAAAAAAAAEQAAAAARAAAAAAkSAAAAAAASAAASAAAaAAAAGhoaAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABoAAAAaGhoAAAAAAAAJAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAUAAAAAAAAAAAAAAAXAAAAABcAAAAACRQAAAAAABQAABQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAFgAAAAAAAAAAAAAAFQAAAAAVAAAAAAkWAAAAAAAWAAAWAAAwMTIzNDU2Nzg5QUJDREVGAAAAAAAAAAAAAAAAAQEAAAIBAAADAQAABAEAAAUBAAAGAQAABwEAAAgBAAAJAQAACQEAAAoBAAAKAQAACwEAAAsBAAAMAQAADAEAAA0BAAANAQAADQEAAA0BAAAOAQAADgEAAA4BAAAOAQAADwEAAA8BAAAPAQAADwEAABABAAAQAQAAEAEAABABAAARAQAAEQEAABEBAAARAQAAEQEAABEBAAARAQAAEQEAABIBAAASAQAAEgEAABIBAAASAQAAEgEAABIBAAASAQAAEwEAABMBAAATAQAAEwEAABMBAAATAQAAEwEAABMBAAAUAQAAFAEAABQBAAAUAQAAFAEAABQBAAAUAQAAFAEAABUBAAAVAQAAFQEAABUBAAAVAQAAFQEAABUBAAAVAQAAFQEAABUBAAAVAQAAFQEAABUBAAAVAQAAFQEAABUBAAAWAQAAFgEAABYBAAAWAQAAFgEAABYBAAAWAQAAFgEAABYBAAAWAQAAFgEAABYBAAAWAQAAFgEAABYBAAAWAQAAFwEAABcBAAAXAQAAFwEAABcBAAAXAQAAFwEAABcBAAAXAQAAFwEAABcBAAAXAQAAFwEAABcBAAAXAQAAFwEAABgBAAAYAQAAGAEAABgBAAAYAQAAGAEAABgBAAAYAQAAGAEAABgBAAAYAQAAGAEAABgBAAAYAQAAGAEAABgBAAAZAQAAGQEAABkBAAAZAQAAGQEAABkBAAAZAQAAGQEAABkBAAAZAQAAGQEAABkBAAAZAQAAGQEAABkBAAAZAQAAGQEAABkBAAAZAQAAGQEAABkBAAAZAQAAGQEAABkBAAAZAQAAGQEAABkBAAAZAQAAGQEAABkBAAAZAQAAGQEAABoBAAAaAQAAGgEAABoBAAAaAQAAGgEAABoBAAAaAQAAGgEAABoBAAAaAQAAGgEAABoBAAAaAQAAGgEAABoBAAAaAQAAGgEAABoBAAAaAQAAGgEAABoBAAAaAQAAGgEAABoBAAAaAQAAGgEAABoBAAAaAQAAGgEAABoBAAAaAQAAGwEAABsBAAAbAQAAGwEAABsBAAAbAQAAGwEAABsBAAAbAQAAGwEAABsBAAAbAQAAGwEAABsBAAAbAQAAGwEAABsBAAAbAQAAGwEAABsBAAAbAQAAGwEAABsBAAAbAQAAGwEAABsBAAAbAQAAGwEAABsBAAAbAQAAGwEAABsBAAAcAQAAHAEAABwBAAAcAQAAHAEAABwBAAAcAQAAHAEAABwBAAAcAQAAHAEAABwBAAAcAQAAHAEAABwBAAAcAQAAHAEAABwBAAAcAQAAHAEAABwBAAAcAQAAHAEAABwBAAAcAQAAHAEAABwBAAAcAQAAHAEAABwBAAAcAQAAHQEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAABAAAAAQAAAAEAAAACAAAAAgAAAAIAAAACAAAAAwAAAAMAAAADAAAAAwAAAAQAAAAEAAAABAAAAAQAAAAFAAAABQAAAAUAAAAFAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAQAAAAIAAAACAAAAAwAAAAMAAAAEAAAABAAAAAUAAAAFAAAABgAAAAYAAAAHAAAABwAAAAgAAAAIAAAACQAAAAkAAAAKAAAACgAAAAsAAAALAAAADAAAAAwAAAANAAAADQAAAAAAAAAAAAAAEAAAABEAAAASAAAAAAAAAAgAAAAHAAAACQAAAAYAAAAKAAAABQAAAAsAAAAEAAAADAAAAAMAAAANAAAAAgAAAA4AAAABAAAADwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAEAAAAAAAAAAQAAAAAAAAABAAAAAAAAAAEAAAACAAAAAwAAAAAAAAABAAAAAgAAAAMAAAAAAAAAAQAAAAIAAAADAAAAAAAAAAEAAAACAAAAAwAAAAAAAAABAAAAAgAAAAMAAAAEAAAABQAAAAYAAAAHAAAAAAAAAAEAAAACAAAAAwAAAAQAAAAFAAAABgAAAAcAAAAAAAAAAQAAAAIAAAADAAAABAAAAAUAAAAGAAAABwAAAAAAAAABAAAAAgAAAAMAAAAEAAAABQAAAAYAAAAHAAAAAAAAAAEAAAACAAAAAwAAAAQAAAAFAAAABgAAAAcAAAAIAAAACQAAAAoAAAALAAAADAAAAA0AAAAOAAAADwAAAAAAAAABAAAAAgAAAAMAAAAEAAAABQAAAAYAAAAHAAAACAAAAAkAAAAKAAAACwAAAAwAAAANAAAADgAAAA8AAAAAAAAAAQAAAAIAAAADAAAABAAAAAUAAAAGAAAABwAAAAgAAAAJAAAACgAAAAsAAAAMAAAADQAAAA4AAAAPAAAAAAAAAAEAAAACAAAAAwAAAAQAAAAFAAAABgAAAAcAAAAIAAAACQAAAAoAAAALAAAADAAAAA0AAAAOAAAADwAAAAAAAAABAAAAAgAAAAMAAAAEAAAABQAAAAYAAAAHAAAACAAAAAkAAAAKAAAACwAAAAwAAAANAAAADgAAAA8AAAAQAAAAEQAAABIAAAATAAAAFAAAABUAAAAWAAAAFwAAABgAAAAZAAAAGgAAABsAAAAcAAAAHQAAAB4AAAAfAAAAAAAAAAEAAAACAAAAAwAAAAQAAAAFAAAABgAAAAcAAAAIAAAACQAAAAoAAAALAAAADAAAAA0AAAAOAAAADwAAABAAAAARAAAAEgAAABMAAAAUAAAAFQAAABYAAAAXAAAAGAAAABkAAAAaAAAAGwAAABwAAAAdAAAAHgAAAB8AAAAAAAAAAQAAAAIAAAADAAAABAAAAAUAAAAGAAAABwAAAAgAAAAJAAAACgAAAAsAAAAMAAAADQAAAA4AAAAPAAAAEAAAABEAAAASAAAAEwAAABQAAAAVAAAAFgAAABcAAAAYAAAAGQAAABoAAAAbAAAAHAAAAB0AAAAeAAAAHwAAAAAAAAABAAAAAgAAAAMAAAAEAAAABQAAAAYAAAAHAAAACAAAAAkAAAAKAAAACwAAAAwAAAANAAAADgAAAA8AAAAQAAAAEQAAABIAAAATAAAAFAAAABUAAAAWAAAAFwAAABgAAAAZAAAAGgAAABsAAAAcAAAAHQAAAB4AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAEAAAACAAAAAgAAAAIAAAACAAAAAgAAAAIAAAACAAAAAgAAAAIAAAACAAAAAgAAAAIAAAACAAAAAgAAAAIAAAACAAAAAwAAAAMAAAADAAAAAwAAAAMAAAADAAAAAwAAAAMAAAADAAAAAwAAAAMAAAADAAAAAwAAAAMAAAADAAAAAwAAAAMAAAADAAAAAwAAAAMAAAADAAAAAwAAAAMAAAADAAAAAwAAAAMAAAADAAAAAwAAAAMAAAADAAAAAwAAAAMAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAEAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAUAAAAFAAAABQAAAAAAAAACAAAAAwAAAAcAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEBAAACAQAAAwEAAAQBAAAFAQAABgEAAAcBAAAIAQAACQEAAAkBAAAKAQAACgEAAAsBAAALAQAADAEAAAwBAAANAQAADQEAAA0BAAANAQAADgEAAA4BAAAOAQAADgEAAA8BAAAPAQAADwEAAA8BAAAQAQAAEAEAABABAAAQAQAAEQEAABEBAAARAQAAEQEAABEBAAARAQAAEQEAABEBAAASAQAAEgEAABIBAAASAQAAEgEAABIBAAASAQAAEgEAABMBAAATAQAAEwEAABMBAAATAQAAEwEAABMBAAATAQAAFAEAABQBAAAUAQAAFAEAABQBAAAUAQAAFAEAABQBAAAVAQAAFQEAABUBAAAVAQAAFQEAABUBAAAVAQAAFQEAABUBAAAVAQAAFQEAABUBAAAVAQAAFQEAABUBAAAVAQAAFgEAABYBAAAWAQAAFgEAABYBAAAWAQAAFgEAABYBAAAWAQAAFgEAABYBAAAWAQAAFgEAABYBAAAWAQAAFgEAABcBAAAXAQAAFwEAABcBAAAXAQAAFwEAABcBAAAXAQAAFwEAABcBAAAXAQAAFwEAABcBAAAXAQAAFwEAABcBAAAYAQAAGAEAABgBAAAYAQAAGAEAABgBAAAYAQAAGAEAABgBAAAYAQAAGAEAABgBAAAYAQAAGAEAABgBAAAYAQAAGQEAABkBAAAZAQAAGQEAABkBAAAZAQAAGQEAABkBAAAZAQAAGQEAABkBAAAZAQAAGQEAABkBAAAZAQAAGQEAABkBAAAZAQAAGQEAABkBAAAZAQAAGQEAABkBAAAZAQAAGQEAABkBAAAZAQAAGQEAABkBAAAZAQAAGQEAABkBAAAaAQAAGgEAABoBAAAaAQAAGgEAABoBAAAaAQAAGgEAABoBAAAaAQAAGgEAABoBAAAaAQAAGgEAABoBAAAaAQAAGgEAABoBAAAaAQAAGgEAABoBAAAaAQAAGgEAABoBAAAaAQAAGgEAABoBAAAaAQAAGgEAABoBAAAaAQAAGgEAABsBAAAbAQAAGwEAABsBAAAbAQAAGwEAABsBAAAbAQAAGwEAABsBAAAbAQAAGwEAABsBAAAbAQAAGwEAABsBAAAbAQAAGwEAABsBAAAbAQAAGwEAABsBAAAbAQAAGwEAABsBAAAbAQAAGwEAABsBAAAbAQAAGwEAABsBAAAbAQAAHAEAABwBAAAcAQAAHAEAABwBAAAcAQAAHAEAABwBAAAcAQAAHAEAABwBAAAcAQAAHAEAABwBAAAcAQAAHAEAABwBAAAcAQAAHAEAABwBAAAcAQAAHAEAABwBAAAcAQAAHAEAABwBAAAcAQAAHAEAABwBAAAcAQAAHAEAAB0BAAAAAAAAAAAAAAAAAAAAAAAAAQEAAAIBAAADAQAABAEAAAUBAAAGAQAABwEAAAgBAAAJAQAACQEAAAoBAAAKAQAACwEAAAsBAAAMAQAADAEAAA0BAAANAQAADQEAAA0BAAAOAQAADgEAAA4BAAAOAQAADwEAAA8BAAAPAQAADwEAABABAAAQAQAAEAEAABABAAARAQAAEQEAABEBAAARAQAAEQEAABEBAAARAQAAEQEAABIBAAASAQAAEgEAABIBAAASAQAAEgEAABIBAAASAQAAEwEAABMBAAATAQAAEwEAABMBAAATAQAAEwEAABMBAAAUAQAAFAEAABQBAAAUAQAAFAEAABQBAAAUAQAAFAEAABUBAAAVAQAAFQEAABUBAAAVAQAAFQEAABUBAAAVAQAAFQEAABUBAAAVAQAAFQEAABUBAAAVAQAAFQEAABUBAAAWAQAAFgEAABYBAAAWAQAAFgEAABYBAAAWAQAAFgEAABYBAAAWAQAAFgEAABYBAAAWAQAAFgEAABYBAAAWAQAAFwEAABcBAAAXAQAAFwEAABcBAAAXAQAAFwEAABcBAAAXAQAAFwEAABcBAAAXAQAAFwEAABcBAAAXAQAAFwEAABgBAAAYAQAAGAEAABgBAAAYAQAAGAEAABgBAAAYAQAAGAEAABgBAAAYAQAAGAEAABgBAAAYAQAAGAEAABgBAAAZAQAAGQEAABkBAAAZAQAAGQEAABkBAAAZAQAAGQEAABkBAAAZAQAAGQEAABkBAAAZAQAAGQEAABkBAAAZAQAAGQEAABkBAAAZAQAAGQEAABkBAAAZAQAAGQEAABkBAAAZAQAAGQEAABkBAAAZAQAAGQEAABkBAAAZAQAAGQEAABoBAAAaAQAAGgEAABoBAAAaAQAAGgEAABoBAAAaAQAAGgEAABoBAAAaAQAAGgEAABoBAAAaAQAAGgEAABoBAAAaAQAAGgEAABoBAAAaAQAAGgEAABoBAAAaAQAAGgEAABoBAAAaAQAAGgEAABoBAAAaAQAAGgEAABoBAAAaAQAAGwEAABsBAAAbAQAAGwEAABsBAAAbAQAAGwEAABsBAAAbAQAAGwEAABsBAAAbAQAAGwEAABsBAAAbAQAAGwEAABsBAAAbAQAAGwEAABsBAAAbAQAAGwEAABsBAAAbAQAAGwEAABsBAAAbAQAAGwEAABsBAAAbAQAAGwEAABsBAAAcAQAAHAEAABwBAAAcAQAAHAEAABwBAAAcAQAAHAEAABwBAAAcAQAAHAEAABwBAAAcAQAAHAEAABwBAAAcAQAAHAEAABwBAAAcAQAAHAEAABwBAAAcAQAAHAEAABwBAAAcAQAAHAEAABwBAAAcAQAAHAEAABwBAAAcAQAAHQEAAAAAAAABAAAAAgAAAAMAAAAEAAAABQAAAAcAAAAJAAAADQAAABEAAAAZAAAAIQAAADEAAABBAAAAYQAAAIEAAADBAAAAAQEAAIEBAAABAgAAAQMAAAEEAAABBgAAAQgAAAEMAAABEAAAARgAAAEgAAABMAAAAUAAAAFgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAEAAAACAAAAAgAAAAIAAAACAAAAAgAAAAIAAAACAAAAAgAAAAIAAAACAAAAAgAAAAIAAAACAAAAAgAAAAIAAAACAAAAAwAAAAMAAAADAAAAAwAAAAMAAAADAAAAAwAAAAMAAAADAAAAAwAAAAMAAAADAAAAAwAAAAMAAAADAAAAAwAAAAMAAAADAAAAAwAAAAMAAAADAAAAAwAAAAMAAAADAAAAAwAAAAMAAAADAAAAAwAAAAMAAAADAAAAAwAAAAMAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQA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';
let zopfliEx = null;
function zopfliInit() {
  const bytes = Buffer.from(ZOPFLI_WASM_B64, 'base64');
  let mem = null;
  const view = () => new DataView(mem.buffer);
  const stubs = {
    args_get: () => 0,
    args_sizes_get: (a, b) => { view().setUint32(a, 0, true); view().setUint32(b, 0, true); return 0; },
    environ_get: () => 0,
    environ_sizes_get: (a, b) => { view().setUint32(a, 0, true); view().setUint32(b, 0, true); return 0; },
    fd_prestat_get: () => 8,
    fd_prestat_dir_name: () => 8,
    fd_fdstat_get: (fd, ptr) => { new Uint8Array(mem.buffer, ptr, 24).fill(0); return 0; },
    fd_write: (fd, iovs, iovsLen, resultPtr) => {
      let total = 0;
      const v = view();
      for (let i = 0; i < iovsLen; i++) total += v.getUint32(iovs + i * 8 + 4, true);
      v.setUint32(resultPtr, total, true);
      return 0;
    },
    fd_read: (fd, iovs, iovsLen, resultPtr) => { view().setUint32(resultPtr, 0, true); return 0; },
    fd_close: () => 0,
    fd_seek: (fd, off, whence, resultPtr) => { view().setBigUint64(resultPtr, 0n, true); return 0; },
    fd_sync: () => 0,
    fd_datasync: () => 0,
    fd_filestat_get: (fd, ptr) => { new Uint8Array(mem.buffer, ptr, 64).fill(0); return 0; },
    path_open: () => 44,
    proc_exit: (code) => { throw new Error('zopfli wasm proc_exit(' + code + ')'); },
    clock_time_get: (id, prec, resultPtr) => { view().setBigUint64(resultPtr, 0n, true); return 0; },
    clock_res_get: (id, resultPtr) => { view().setBigUint64(resultPtr, 1n, true); return 0; },
    random_get: (buf, len) => { new Uint8Array(mem.buffer, buf, len).fill(0); return 0; },
    sched_yield: () => 0,
    poll_oneoff: () => 0,
    sock_recv: () => 8,
    sock_send: () => 8,
    sock_shutdown: () => 8,
  };
  const module = new WebAssembly.Module(bytes);
  const importObject = {};
  for (const imp of WebAssembly.Module.imports(module)) {
    if (imp.kind !== 'function') continue;
    (importObject[imp.module] ??= {})[imp.name] = stubs[imp.name] ?? (() => 8);
  }
  const instance = new WebAssembly.Instance(module, importObject);
  mem = instance.exports.memory;
  if (typeof instance.exports._initialize === 'function') instance.exports._initialize();
  zopfliEx = instance.exports;
}

function zopfliCompress(data, iterations, bsplitMax = 15) {
  if (zopfliEx === null) zopfliInit();
  const ex = zopfliEx;
  const inPtr = ex.lz_inbuf(data.length);
  new Uint8Array(ex.memory.buffer, inPtr, data.length).set(data);
  const outLen = ex.lz_run(data.length, iterations, 1, bsplitMax);
  const out = new Uint8Array(ex.memory.buffer, ex.lz_outbuf(), outLen).slice();
  ex.lz_free_all();
  return out;
}

// Back-end policy (deterministic: a pure function of the data length and the
// level-6 screen stream's length — never the clock). Real zopfli (WASM) is
// several times slower than the built-in optimal parse, so it is spent only
// where measurement showed it earns its wall: small, highly compressible
// streams. There it replaces the JS optimal parse (the screen stream stays
// as the floor). Everything else keeps the JS parse, with reduced DP
// iterations on the mid/big tiers to fund the zopfli wall (measured trades,
// see LEAP-REPORT.md). Any zopfli failure falls back to the JS parse.
function encodeData(data, screenZlib) {
  const n = data.length;
  if (screenZlib !== null && n <= 1200000) {
    const ratio = screenZlib.length / n;
    // [iterations, blocksplittingmax] per screen-ratio band (v3t trim build,
    // measured in V3T-REPORT.md): capping block splits at 4 keeps the bytes
    // and cuts the zopfli wall; the 2-3% band (pure JS in v3) earns more from
    // one zopfli iteration than the JS parse it replaces costs. Front-end
    // mission addition: the most-compressible small band (ratio < 1.5%,
    // n <= 1.2 MB) gets a 2nd iteration back — measured +116 B on i001 for
    // +0.6k ms (the C4 cut to 1 iteration had cost those bytes; the bsplit
    // cap was byte-neutral).
    const zcfg = ratio < 0.015 ? (n <= 1200000 ? [2, 4] : [1, 4]) : ratio < 0.02 ? [1, 4] : ratio < 0.03 ? [1, 8] : null;
    if (zcfg !== null) {
      try {
        const zs = zopfliCompress(data, zcfg[0], zcfg[1]);
        return zs.length < screenZlib.length ? zs : screenZlib;
      } catch (err) {
        // fall through to the JS parse
      }
    }
  }
  const cfg = optimalCfg(data.length);
  let best = zlibWrap(deflateOptimal(data, cfg), data);
  if (screenZlib !== null && screenZlib.length < best.length) best = screenZlib;
  return best;
}

/* ================= Front-end v4: block refine ============================
   Added by the front-end mission (see FRONTEND-REPORT.md):
   - refineData: post-DP block refinement. The winning stream's rows are
     split into blocks of REFINE_ROWS; each block independently adopts the
     best candidate assignment (from the streams this pipeline already
     computed for the form, plus the fixed-filter assemblies) scored by
     the level-6 compressed size of the block with the preceding stream
     (<= 32 KB) as dictionary. Adoption is margin-guarded at the whole
     stream level (max(24 B, 0.05%) at level 6): a noise-level screen
     gain can flip the data against the final back-end. Measured value
     on the practice set: ~+2.2k headline for ~+2.3k ms total CPU.
   - The duplicate-palette ("shadow-PLTE") maker was measured REAL on
     flat images (i005: -253 B stream at zopfli-15) but dropped from the
     shipped entry on CPU economics: arbitrating it honestly needs a
     zopfli-class encode of both variants (~+8.6k ms for ~+0.95k
     headline). Full measurements in FRONTEND-REPORT.md. */

const REFINE_ROWS = 30;

function refineData(rows, width, height, bpp, current, candidates) {
  const stride = width * bpp;
  const rowLen = stride + 1;
  const out = new Uint8Array(current);
  for (let y0 = 0; y0 < height; y0 += REFINE_ROWS) {
    const y1 = Math.min(height - 1, y0 + REFINE_ROWS - 1);
    // A candidate whose filter byte matches the current stream's on every
    // row of this block has identical block bytes (same samples): skip it.
    // If every candidate matches, the block needs no evaluation at all.
    const differing = [];
    for (const s of candidates) {
      let same = true;
      for (let y = y0; y <= y1; y++) {
        if (s[y * rowLen] !== out[y * rowLen]) { same = false; break; }
      }
      if (!same) differing.push(s);
    }
    if (differing.length === 0) continue;
    const tail = out.subarray(Math.max(0, y0 * rowLen - 32768), y0 * rowLen);
    const cost = (blk) => tail.length === 0
      ? deflateSync(blk, SCREEN).length
      : deflateSync(blk, { ...SCREEN, dictionary: tail }).length;
    let bestBlk = out.subarray(y0 * rowLen, (y1 + 1) * rowLen);
    let bestCost = cost(bestBlk);
    for (const s of differing) {
      const blk = s.subarray(y0 * rowLen, (y1 + 1) * rowLen);
      const c = cost(blk);
      if (c < bestCost) {
        bestCost = c;
        bestBlk = blk;
      }
    }
    if (bestBlk !== out.subarray(y0 * rowLen, (y1 + 1) * rowLen)) out.set(bestBlk, y0 * rowLen);
  }
  return out;
}

/* ================= Screen + per-image encode ================= */

const SCREEN = Object.freeze({ level: 6, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY });

// All five filtered variants of every row (each including its filter-type byte).
function rowVariants(samples, width, height, bpp) {
  const stride = width * bpp;
  const rows = new Array(height);
  const trial = Array.from({ length: 5 }, () => new Uint8Array(stride));
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    rows[y] = [];
    for (let f = 0; f < 5; f++) {
      filterRow(f, cur, prev, bpp, trial[f]);
      const row = new Uint8Array(stride + 1);
      row[0] = f;
      row.set(trial[f], 1);
      rows[y].push(row);
    }
  }
  return rows;
}

// Sequential greedy filter choice: each row's filter minimises the level-4 compressed
// size of the row given the preceding stream (last 32 KB) as dictionary.
const rowsCache = new WeakMap();
function getRows(samples, width, height, bpp) {
  let r = rowsCache.get(samples);
  if (r === undefined) {
    r = rowVariants(samples, width, height, bpp);
    rowsCache.set(samples, r);
  }
  return r;
}

// Assemble a filtered stream from precomputed row variants; byte-identical to
// filtered(samples, width, rows, bpp, choice) on the first `rows` rows.
function assembleFromRows(rows, stride, choice, rowCount) {
  const raw = new Uint8Array(rowCount * (stride + 1));
  if (typeof choice === 'number') {
    for (let y = 0; y < rowCount; y++) raw.set(rows[y][choice], y * (stride + 1));
    return raw;
  }
  const seen = new Uint32Array(65536);
  let stamp = 0;
  for (let y = 0; y < rowCount; y++) {
    let type = 0;
    let best = Infinity;
    for (let t = 0; t < 5; t++) {
      const cost = choice === 'minsum' ? signedSum(rows[y][t].subarray(1)) : pairsOf(rows[y][t].subarray(1), seen, ++stamp);
      if (cost < best) {
        best = cost;
        type = t;
      }
    }
    raw.set(rows[y][type], y * (stride + 1));
  }
  return raw;
}

function bruteData(samples, width, height, bpp) {
  const stride = width * bpp;
  const rows = getRows(samples, width, height, bpp);
  const data = new Uint8Array(height * (stride + 1));
  for (let y = 0; y < height; y++) {
    const at = y * (stride + 1);
    const dict = y === 0 ? null : data.subarray(Math.max(0, at - 32768), at);
    let bestF = 0;
    let bestC = Infinity;
    for (let f = 0; f < 5; f++) {
      const c = dict === null ? deflateSync(rows[y][f], { level: 4 }).length : deflateSync(rows[y][f], { level: 4, dictionary: dict }).length;
      if (c < bestC) {
        bestC = c;
        bestF = f;
      }
    }
    data.set(rows[y][bestF], at);
  }
  return data;
}

// Viterbi filter choice: dynamic programming over rows x filter states, where the
// transition cost of a row is its level-6 compressed size with the previous row
// (under the previous state) as dictionary.
function viterbiData(samples, width, height, bpp) {
  const stride = width * bpp;
  const rows = getRows(samples, width, height, bpp);
  let dpPrev = [0, 0, 0, 0, 0];
  const bp = new Array(height);
  for (let y = 0; y < height; y++) {
    const dpCur = [Infinity, Infinity, Infinity, Infinity, Infinity];
    bp[y] = [0, 0, 0, 0, 0];
    for (let f = 0; f < 5; f++) {
      for (let pf = 0; pf < 5; pf++) {
        const c = dpPrev[pf] + (y === 0 ? deflateSync(rows[y][f], SCREEN).length : deflateSync(rows[y][f], { ...SCREEN, dictionary: rows[y - 1][pf] }).length);
        if (c < dpCur[f]) {
          dpCur[f] = c;
          bp[y][f] = pf;
        }
      }
    }
    dpPrev = dpCur;
  }
  let f = 0;
  for (let k = 1; k < 5; k++) if (dpPrev[k] < dpPrev[f]) f = k;
  const choice = new Array(height);
  for (let y = height - 1; y >= 0; y--) {
    choice[y] = f;
    f = bp[y][f];
  }
  const data = new Uint8Array(height * (stride + 1));
  for (let y = 0; y < height; y++) data.set(rows[y][choice[y]], y * (stride + 1));
  return data;
}

const DEBUG = process.env.MF_DEBUG === '1';
function phaseMs(t0) {
  const u = process.cpuUsage(t0);
  return ((u.user + u.system) / 1000).toFixed(0);
}

function encodeImage(rgba, width, height) {
  const forms = formsOf(rgba);
  // Two-stage screen at level 6: stage 1 ranks the forms on a subset of choices,
  // stage 2 screens the remaining choices only for forms within 5% of the lead.
  const stage1 = [0, 'pairs'];
  const screenForm = (form, choices, fb) => {
    const chunks = chunkBytes(form);
    for (const choice of choices) {
      if (!form.filters.includes(choice)) continue;
      const data = assembleFromRows(getRows(form.samples, width, height, form.bpp), width * form.bpp, choice, height);
      const zlib = deflateSync(data, SCREEN);
      const bytes = zlib.length + chunks;
      if (fb === null || bytes < fb.bytes) {
        fb = { form, data, zlib: new Uint8Array(zlib.buffer, zlib.byteOffset, zlib.length), bytes, chunks, choice };
      }
    }
    return fb;
  };
  const formBest = forms.map((form) => screenForm(form, stage1, null));
  let best = formBest.reduce((a, b) => (a === null || b.bytes < a.bytes ? b : a), null);
  const PROWS = Number(process.env.MF_PROWS ?? 180);
  for (let k = 0; k < forms.length; k++) {
    if (formBest[k].bytes > best.bytes * 1.03) continue;
    const rest = forms[k].filters.filter((c) => !stage1.includes(c));
    if (rest.length === 0) continue;
    const form = forms[k];
    const incPrefix = deflateSync(assembleFromRows(getRows(form.samples, width, height, form.bpp), width * form.bpp, formBest[k].choice, PROWS), SCREEN).length;
    for (const c of rest) {
      const p = deflateSync(assembleFromRows(getRows(form.samples, width, height, form.bpp), width * form.bpp, c, PROWS), SCREEN).length;
      if (DEBUG) console.error(`    stage2 gate ${form.tag}/${String(c)}: prefix ${p} vs inc ${incPrefix} ratio ${(p / incPrefix).toFixed(3)}`);
      if (p <= incPrefix * 1.03) {
        formBest[k] = screenForm(form, [c], formBest[k]);
        if (formBest[k].bytes < best.bytes) best = formBest[k];
      }
    }
  }
  if (DEBUG) console.error(`  screen done: winner ${best.form.tag} ${best.bytes} B`);
  // Extra filter strategies for the winning form only: brute-force sequential
  // (grey forms only — it never won elsewhere in measurement) and the Viterbi DP.
  // The level-6 screen arbitrates; its ranking matched the final-encoder ranking
  // on every measured instance.
  const candStreams = [];
  {
    const fb = formBest.find((x) => x.form === best.form);
    const makers = fb.form.colourType === 0 || fb.form.colourType === 4 ? [bruteData, viterbiData] : [viterbiData];
    let bruteWonBig = false;
    for (const make of makers) {
      if (make === viterbiData && bruteWonBig) continue;
      const t0 = DEBUG ? process.cpuUsage() : null;
      const data = make(fb.form.samples, width, height, fb.form.bpp);
      candStreams.push(data);
      const zlib = deflateSync(data, SCREEN);
      const bytes = zlib.length + fb.chunks;
      if (DEBUG) console.error(`  ${make.name} ${fb.form.tag}: L6 ${bytes} B (${phaseMs(t0)} ms)`);
      if (make === bruteData && bytes <= fb.bytes * 0.98) bruteWonBig = true;
      if (bytes < best.bytes) {
        best = { form: fb.form, data, zlib: new Uint8Array(zlib.buffer, zlib.byteOffset, zlib.length), bytes };
      }
    }
  }
  // Block refinement of the winning stream against every candidate stream
  // this pipeline produced for the winning form (plus the fixed/minsum/
  // pairs assemblies). Adopted only if the full-stream screen improves by
  // a margin (max(24 B, 0.05%)): a noise-level screen gain can flip the
  // data against the final back-end (measured: i003 -8 B at L6 became
  // +382 B after the JS-DP encode), so small gains are not trusted.
  const refineAdopt = (form, data, dataZlib, extraCands) => {
    const rows = getRows(form.samples, width, height, form.bpp);
    const stride = width * form.bpp;
    const cands = [...extraCands];
    // Fixed-filter assemblies only (cheap memcpys of cached row variants);
    // minsum/pairs assemblies cost a full per-row pass each and their
    // streams rarely win a block (measured in the refine probes).
    const choices = data.length > 2000000 ? [0, 1, 2, 4] : [0, 1, 2, 3, 4];
    for (const choice of choices) {
      cands.push(assembleFromRows(rows, stride, choice, height));
    }
    const refined = refineData(rows, width, height, form.bpp, data, cands);
    if (refined === data) return { data, zlib: dataZlib };
    const zlib = deflateSync(refined, SCREEN);
    const margin = Math.max(24, Math.floor(dataZlib.length * 0.0005));
    if (dataZlib.length - zlib.length >= margin) {
      if (DEBUG) console.error(`  refine: L6 ${dataZlib.length} -> ${zlib.length} B`);
      return { data: refined, zlib: new Uint8Array(zlib.buffer, zlib.byteOffset, zlib.length) };
    }
    return { data, zlib: dataZlib };
  };
  {
    const r = refineAdopt(best.form, best.data, best.zlib, candStreams);
    best = { ...best, data: r.data, zlib: r.zlib };
  }
  const t0 = DEBUG ? process.cpuUsage() : null;
  const stream = encodeData(best.data, best.zlib);
  if (DEBUG) console.error(`  deflate: ${stream.length} B (${phaseMs(t0)} ms)`);
  return pngOfForm(width, height, best.form, stream);
}

/* ================= Main ================= */

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const only = process.argv.slice(2);
for (const id of readdirSync(I).sort()) {
  if (only.length > 0 && !only.includes(id)) continue;
  const image = decodePng(new Uint8Array(readFileSync(join(I, id, 'image.png'))));
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'image.png'), encodeImage(image.rgba, image.width, image.height));
}
if (process.env.MF_CPU) process.on('exit', () => { const u = process.cpuUsage(); console.error('CPUMS ' + ((u.user + u.system) / 1000).toFixed(0)); });
