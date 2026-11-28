// png-squeeze-01: lossless PNG re-encoder.
// Reads 8 stored RGBA screenshots from the input dir and writes one small lossless PNG
// per image to the output dir. Strategy, all written fresh in this session:
//  - colour-type reduction per image: palette (<=256 colours, count and luminance orders),
//    grey / grey+alpha, RGB, RGBA, plus a tRNS key when one transparent value fits.
//  - per-row filter choice: fixed filters, minimum-sum, and brute force (each filter
//    weighed by zlib at level 4 against the previous 32 KiB), screened by zlib level 6.
//  - deflate: optimal-parse style -- greedy discovery with a cost model, then dynamic
//    programming over the discovered candidate matches with iterated Huffman costs,
//    per-block Huffman tables; falls back to zlib level 9 when that is smaller.
// Deterministic: no clock, no environment (other than the input/output dir paths the
// harness provides, as in the kit starter), no randomness; work is budgeted by input size.
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { deflateSync, inflateSync, constants as zlibConstants } from 'node:zlib';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const WIDTH = 1280;
const HEIGHT = 720;

// ---------------------------------------------------------------- CRC / Adler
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
  let a = 1, b = 0;
  for (let i = 0; i < bytes.length;) {
    const end = Math.min(bytes.length, i + 5552);
    for (; i < end; i++) { a += bytes[i]; b += a; }
    a %= 65521; b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

// ---------------------------------------------------------------- PNG codec
const SIGNATURE = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);
function pngOf(chunks) {
  let size = SIGNATURE.length;
  for (const [, data] of chunks) size += 12 + data.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set(SIGNATURE, 0);
  let at = SIGNATURE.length;
  for (const [type, data] of chunks) {
    view.setUint32(at, data.length);
    for (let i = 0; i < 4; i++) out[at + 4 + i] = type.charCodeAt(i);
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
// Adler is over the *uncompressed* data, so the wrapper takes the raw bytes too.
function zlibWrapRaw(rawDeflate, raw) {
  const out = new Uint8Array(rawDeflate.length + 6);
  out[0] = 0x78;
  out[1] = 0x9c;
  out.set(rawDeflate, 2);
  new DataView(out.buffer).setUint32(out.length - 4, adler32(raw));
  return out;
}
function paeth(a, b, c) {
  const p = a + b - c;
  const pa = p > a ? p - a : a - p;
  const pb = p > b ? p - b : b - p;
  const pc = p > c ? p - c : c - p;
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}
// Decode any PNG the checker accepts (colour types 0,2,3,4,6, bit depth 8) to RGBA.
function decodePng(bytes) {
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
  if (!header) throw new Error('no IHDR');
  const { width, height, colourType } = header;
  const channels = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 }[colourType];
  const stride = width * channels;
  const raw = inflateSync(idat.length === 1 ? idat[0] : Buffer.concat(idat));
  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    const src = y * (stride + 1) + 1;
    const o = y * stride;
    const p = o - stride;
    if (ft === 0) samples.set(raw.subarray(src, src + stride), o);
    else if (ft === 1) for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (i >= channels ? samples[o + i - channels] : 0);
    else if (ft === 2) for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (y > 0 ? samples[p + i] : 0);
    else if (ft === 3) for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (((i >= channels ? samples[o + i - channels] : 0) + (y > 0 ? samples[p + i] : 0)) >> 1);
    else for (let i = 0; i < stride; i++) {
      const a = i >= channels ? samples[o + i - channels] : 0;
      const b = y > 0 ? samples[p + i] : 0;
      const c = y > 0 && i >= channels ? samples[p + i - channels] : 0;
      samples[o + i] = raw[src + i] + paeth(a, b, c);
    }
  }
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (colourType === 6) rgba.set(samples);
  else if (colourType === 2) {
    const key = trns === null ? -1 : (trns[1] << 16) | (trns[3] << 8) | trns[5];
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      rgba[d] = samples[s]; rgba[d + 1] = samples[s + 1]; rgba[d + 2] = samples[s + 2];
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
      rgba[d] = lut[e * 4]; rgba[d + 1] = lut[e * 4 + 1]; rgba[d + 2] = lut[e * 4 + 2]; rgba[d + 3] = lut[e * 4 + 3];
    }
  }
  return { rgba, width, height };
}

// ---------------------------------------------------------------- analysis & forms
function analyse(rgba) {
  const n = rgba.length >>> 2;
  const words = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  let opaque = true;
  let grey = true;
  const counts = new Map();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const c = words[i];
      const k = counts.get(c);
      if (k === undefined) { if (counts.size === 256) many = true; else counts.set(c, 1); }
      else counts.set(c, k + 1);
    }
  }
  let colours = null;
  if (!many) {
    colours = [...counts.entries()].map(([word, count]) => ({
      word, count,
      r: word & 255, g: (word >>> 8) & 255, b: (word >>> 16) & 255, a: (word >>> 24) & 255,
    }));
  }
  return { opaque, grey, colours };
}
// The one fully transparent value the image may key by tRNS instead of an alpha channel.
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
    else if (ct === 4) { out[s] = rgba[d]; out[s + 1] = rgba[d + 3]; }
    else { out[s] = rgba[d]; out[s + 1] = rgba[d + 1]; out[s + 2] = rgba[d + 2]; }
  }
  return out;
}
function paletteForm(rgba, colours, order) {
  const lum = (c) => 299 * c.r + 587 * c.g + 114 * c.b;
  const entries = [...colours].sort((x, y) => {
    const ta = x.a === 255 ? 1 : 0;
    const tb = y.a === 255 ? 1 : 0;
    if (ta !== tb) return ta - tb;
    if (ta === 0 && x.a !== y.a) return x.a - y.a;
    if (order === 'luminance') return lum(x) - lum(y) || x.word - y.word;
    return y.count - x.count || x.word - y.word;
  });
  const index = new Map(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.r; plte[i * 3 + 1] = c.g; plte[i * 3 + 2] = c.b;
    if (c.a !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.a);
  const n = rgba.length >>> 2;
  const words = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  const indices = new Uint8Array(n);
  for (let i = 0; i < n; i++) indices[i] = index.get(words[i]);
  return { plte, trns, indices };
}
function formsOf(rgba) {
  const { opaque, grey, colours } = analyse(rgba);
  const forms = [];
  if (colours !== null) {
    const p = paletteForm(rgba, colours, 'count');
    forms.push({ colourType: 3, bpp: 1, samples: p.indices, plte: p.plte, trns: p.trns, filters: ['fixed0'] });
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
  forms.push({ colourType: ct, bpp, samples: samplesOf(rgba, ct), plte: null, trns, filters: ['fixed0', 'brute'] });
  return forms;
}

// ---------------------------------------------------------------- filtering
function filterAll(cur, prev, bpp, outs) {
  const n = cur.length;
  const o0 = outs[0], o1 = outs[1], o2 = outs[2], o3 = outs[3], o4 = outs[4];
  let s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0;
  for (let i = 0; i < n; i++) {
    const c = cur[i], a = i >= bpp ? cur[i - bpp] : 0, b = prev ? prev[i] : 0, cc = prev && i >= bpp ? prev[i - bpp] : 0;
    o0[i] = c; s0 += c < 128 ? c : 256 - c;
    const v1 = (c - a) & 255; o1[i] = v1; s1 += v1 < 128 ? v1 : 256 - v1;
    const v2 = (c - b) & 255; o2[i] = v2; s2 += v2 < 128 ? v2 : 256 - v2;
    const v3 = (c - ((a + b) >> 1)) & 255; o3[i] = v3; s3 += v3 < 128 ? v3 : 256 - v3;
    const v4 = (c - paeth(a, b, cc)) & 255; o4[i] = v4; s4 += v4 < 128 ? v4 : 256 - v4;
  }
  return [s0, s1, s2, s3, s4];
}
const BRUTE_CONTEXT = 32768;
function filtered(samples, width, height, bpp, choice) {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  if (choice !== 'brute') {
    // Fixed filter: compute only that one filter (fast path).
    const t = choice === 'fixed0' ? 0 : choice === 'fixed2' ? 2 : 4;
    for (let y = 0; y < height; y++) {
      const cur = samples.subarray(y * stride, (y + 1) * stride);
      const prev = y ? samples.subarray((y - 1) * stride, y * stride) : null;
      const at = y * (stride + 1);
      raw[at] = t;
      const o = at + 1;
      if (t === 0) raw.set(cur, o);
      else if (t === 2) for (let i = 0; i < stride; i++) raw[o + i] = cur[i] - (prev ? prev[i] : 0);
      else for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? cur[i - bpp] : 0;
        const b = prev ? prev[i] : 0;
        const c = prev && i >= bpp ? prev[i - bpp] : 0;
        raw[o + i] = cur[i] - paeth(a, b, c);
      }
    }
    return raw;
  }
  const outs = Array.from({ length: 5 }, () => new Uint8Array(stride));
  const trial = Array.from({ length: 5 }, () => new Uint8Array(stride + 1));
  for (let t = 0; t < 5; t++) trial[t][0] = t;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y ? samples.subarray((y - 1) * stride, y * stride) : null;
    const at = y * (stride + 1);
    filterAll(cur, prev, bpp, outs);
    for (let t = 0; t < 5; t++) trial[t].set(outs[t], 1);
    const before = raw.subarray(Math.max(0, at - BRUTE_CONTEXT), at);
    let type = 0, best = Infinity;
    for (let t = 0; t < 5; t++) {
      const len = before.length === 0
        ? deflateSync(trial[t], { level: 4, memLevel: 9 }).length
        : deflateSync(trial[t], { level: 4, memLevel: 9, dictionary: before }).length;
      if (len < best) { best = len; type = t; }
    }
    raw[at] = type;
    raw.set(outs[type], at + 1);
  }
  return raw;
}

// ---------------------------------------------------------------- deflate (optimal-parse style)
const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const LEN_CODE = new Uint8Array(259);
for (let c = 0; c < 29; c++) for (let l = LEN_BASE[c]; l < (c === 28 ? 259 : LEN_BASE[c + 1]); l++) LEN_CODE[l] = c;
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
function distCode(d) {
  let c = 29;
  while (c > 0 && d < DIST_BASE[c]) c--;
  return c;
}
function revBits(code, len) {
  let r = 0;
  for (let i = 0; i < len; i++) { r = (r << 1) | (code & 1); code >>>= 1; }
  return r;
}
function huffmanLengths(freq, maxLen) {
  const n = freq.length;
  const lengths = new Uint8Array(n);
  const syms = [];
  for (let i = 0; i < n; i++) if (freq[i] > 0) syms.push(i);
  if (syms.length === 0) return lengths;
  if (syms.length === 1) { lengths[syms[0]] = 1; return lengths; }
  const heap = [];
  const cmp = (a, b) => (a.f - b.f) || (a.sym - b.sym);
  function push(node) { heap.push(node); let i = heap.length - 1; while (i > 0) { const p = (i - 1) >> 1; if (cmp(heap[p], heap[i]) <= 0) break; const t = heap[p]; heap[p] = heap[i]; heap[i] = t; i = p; } }
  function pop() { const top = heap[0]; const last = heap.pop(); if (heap.length) { heap[0] = last; let i = 0; for (;;) { const l = i * 2 + 1, r = l + 1; let m = i; if (l < heap.length && cmp(heap[l], heap[m]) < 0) m = l; if (r < heap.length && cmp(heap[r], heap[m]) < 0) m = r; if (m === i) break; const t = heap[m]; heap[m] = heap[i]; heap[i] = t; i = m; } } return top; }
  for (const s of syms) push({ f: freq[s], sym: s, left: null, right: null });
  while (heap.length > 1) { const a = pop(), b = pop(); push({ f: a.f + b.f, sym: -1, left: a, right: b }); }
  const root = pop();
  const stack = [[root, 0]];
  while (stack.length) {
    const [node, d] = stack.pop();
    if (node.sym >= 0) lengths[node.sym] = d > maxLen ? maxLen : d;
    else { stack.push([node.left, d + 1]); stack.push([node.right, d + 1]); }
  }
  const kraft = () => { let sum = 0; for (const s of syms) sum += 1 / (1 << lengths[s]); return sum; };
  let guard = 0;
  while (kraft() > 1.0000001 && guard++ < 10000) {
    let bestSym = -1, bestF = Infinity;
    for (const s of syms) if (lengths[s] < maxLen && freq[s] < bestF) { bestF = freq[s]; bestSym = s; }
    if (bestSym < 0) break;
    lengths[bestSym]++;
  }
  guard = 0;
  while (guard++ < 10000) {
    const deficit = 1 - kraft();
    if (deficit < 1e-9) break;
    let bestSym = -1, bestLen = -1, bestF = Infinity;
    for (const s of syms) {
      if (lengths[s] > 1 && lengths[s] >= bestLen) {
        const step = 1 / (1 << lengths[s]);
        if (step <= deficit + 1e-12 && (lengths[s] > bestLen || freq[s] < bestF)) { bestSym = s; bestLen = lengths[s]; bestF = freq[s]; }
      }
    }
    if (bestSym < 0) break;
    lengths[bestSym]--;
  }
  return lengths;
}
function buildCodes(lengths) {
  let maxLen = 0;
  for (let i = 0; i < lengths.length; i++) if (lengths[i] > maxLen) maxLen = lengths[i];
  const blCount = new Uint32Array(maxLen + 1);
  for (let i = 0; i < lengths.length; i++) blCount[lengths[i]]++;
  blCount[0] = 0;
  const nextCode = new Uint32Array(maxLen + 1);
  let code = 0;
  for (let b = 1; b <= maxLen; b++) { code = (code + blCount[b - 1]) << 1; nextCode[b] = code; }
  const codes = new Uint16Array(lengths.length);
  for (let i = 0; i < lengths.length; i++) { const l = lengths[i]; if (l) codes[i] = revBits(nextCode[l]++, l); }
  return { codes, lens: lengths };
}
const FIXED_LIT_LENS = (() => { const a = new Uint8Array(288); for (let i = 0; i < 144; i++) a[i] = 8; for (let i = 144; i < 256; i++) a[i] = 9; for (let i = 256; i < 280; i++) a[i] = 7; for (let i = 280; i < 288; i++) a[i] = 8; return a; })();
const FIXED_DIST_LENS = new Uint8Array(30).fill(5);
function costTables(litLens, distLens) {
  const litCost = new Float64Array(256);
  for (let i = 0; i < 256; i++) litCost[i] = litLens[i] || 9;
  const lenCost = new Float64Array(259);
  for (let l = 3; l <= 258; l++) lenCost[l] = (litLens[257 + LEN_CODE[l]] || 9) + LEN_EXTRA[LEN_CODE[l]];
  const distCost = new Float64Array(32769);
  for (let dist = 1; dist <= 32768; dist++) distCost[dist] = (distLens[distCode(dist)] || 5) + DIST_EXTRA[distCode(dist)];
  return { litCost, lenCost, distCost };
}
const HASH_BITS = 16;
const HASH_SIZE = 1 << HASH_BITS;
function hash3(d, i) {
  return ((((d[i] << 10) ^ (d[i + 1] << 5) ^ d[i + 2]) * 2654435761) >>> (32 - HASH_BITS)) & (HASH_SIZE - 1);
}
function findCandidates(d, i, n, head, prev, maxChain, pref, litCost, lenCost, distCost) {
  let longestLen = 0, longestDist = 0, saveLen = 0, saveDist = 0, saveBest = 0, nearLen = 0, nearDist = 0, nearSave = -Infinity;
  if (i + 3 > n) return [0, 0, 0, 0, 0, 0];
  const h = hash3(d, i);
  let cand = head[h];
  let chain = 0;
  const maxLen = Math.min(258, n - i);
  while (cand >= 0 && chain < maxChain) {
    const dist = i - cand;
    if (dist > 32768) break;
    chain++;
    const need = longestLen > 0 ? Math.max(3, longestLen - 64) : 3;
    if (need > 3 && d[cand + need - 1] !== d[i + need - 1]) { cand = prev[cand]; continue; }
    if (d[cand] === d[i] && d[cand + 1] === d[i + 1] && d[cand + 2] === d[i + 2]) {
      let len = 3;
      while (len < maxLen && d[cand + len] === d[i + len]) len++;
      if (len > longestLen) { longestLen = len; longestDist = dist; if (len >= maxLen) break; }
      const save = (pref[i + len] - pref[i]) - (lenCost[len] + distCost[dist]);
      if (save > saveBest) { saveBest = save; saveLen = len; saveDist = dist; }
      if (dist <= 256 && save > nearSave) { nearSave = save; nearLen = len; nearDist = dist; }
    }
    cand = prev[cand];
  }
  return [longestLen, longestDist, saveLen, saveDist, nearLen, nearDist];
}
function tokenFreqs(toks) {
  const litFreq = new Uint32Array(286);
  const distFreq = new Uint32Array(30);
  for (const t of toks) {
    if (typeof t === 'number') litFreq[t]++;
    else { litFreq[257 + LEN_CODE[t.l]]++; distFreq[distCode(t.d)]++; }
  }
  litFreq[256] = 1;
  return { litFreq, distFreq };
}
class BitWriter {
  constructor(cap) { this.buf = new Uint8Array(cap); this.pos = 0; this.bitBuf = 0; this.bitCnt = 0; }
  writeBits(code, len) {
    this.bitBuf |= (code & ((1 << len) - 1)) << this.bitCnt;
    this.bitCnt += len;
    while (this.bitCnt >= 8) { this.buf[this.pos++] = this.bitBuf & 0xff; this.bitBuf >>>= 8; this.bitCnt -= 8; }
  }
  align() { if (this.bitCnt > 0) { this.buf[this.pos++] = this.bitBuf & 0xff; this.bitBuf = 0; this.bitCnt = 0; } }
}
const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
function encodeBlock(w, toks, litLens, distLens, bfinal) {
  const lit = buildCodes(litLens);
  const dist = buildCodes(distLens);
  let hlit = 286; while (hlit > 257 && litLens[hlit - 1] === 0) hlit--;
  let hdist = 30; while (hdist > 1 && distLens[hdist - 1] === 0) hdist--;
  const allLens = new Uint8Array(hlit + hdist);
  allLens.set(litLens.subarray(0, hlit), 0);
  allLens.set(distLens.subarray(0, hdist), hlit);
  const clSeq = [];
  let idx = 0;
  while (idx < allLens.length) {
    const v = allLens[idx];
    let run = 1;
    while (idx + run < allLens.length && allLens[idx + run] === v) run++;
    if (v === 0) {
      let r = run;
      while (r >= 11) { const take = Math.min(r, 138); clSeq.push([18, take - 11, 7]); r -= take; }
      if (r >= 3) { clSeq.push([17, r - 3, 3]); r = 0; }
      while (r > 0) { clSeq.push([0, 0, 0]); r--; }
    } else {
      clSeq.push([v, 0, 0]);
      let r = run - 1;
      while (r >= 3) { const take = Math.min(r, 6); clSeq.push([16, take - 3, 2]); r -= take; }
      while (r > 0) { clSeq.push([v, 0, 0]); r--; }
    }
    idx += run;
  }
  const clFreq = new Uint32Array(19);
  for (const [s] of clSeq) clFreq[s]++;
  const clLens = huffmanLengths(clFreq, 7);
  let hclen = 19; while (hclen > 4 && clLens[CL_ORDER[hclen - 1]] === 0) hclen--;
  const cl = buildCodes(clLens);
  w.writeBits(bfinal ? 1 : 0, 1);
  w.writeBits(2, 2);
  w.writeBits(hlit - 257, 5);
  w.writeBits(hdist - 1, 5);
  w.writeBits(hclen - 4, 4);
  for (let k = 0; k < hclen; k++) w.writeBits(clLens[CL_ORDER[k]], 3);
  for (const [s, extra, eb] of clSeq) { w.writeBits(cl.codes[s], cl.lens[s]); if (eb) w.writeBits(extra, eb); }
  for (const t of toks) {
    if (typeof t === 'number') { w.writeBits(lit.codes[t], lit.lens[t]); }
    else {
      const lc = LEN_CODE[t.l];
      w.writeBits(lit.codes[257 + lc], lit.lens[257 + lc]);
      if (LEN_EXTRA[lc]) w.writeBits(t.l - LEN_BASE[lc], LEN_EXTRA[lc]);
      const dc = distCode(t.d);
      w.writeBits(dist.codes[dc], dist.lens[dc]);
      if (DIST_EXTRA[dc]) w.writeBits(t.d - DIST_BASE[dc], DIST_EXTRA[dc]);
    }
  }
  w.writeBits(lit.codes[256], lit.lens[256]);
}
// Compress `data` (filtered PNG rows) into a raw deflate stream.
// maxChain and dpPasses are chosen by the caller from the data size (deterministic).
function compressDeflate(data, maxChain, dpPasses, blocks, rediscover = false, rdChain = 256) {
  const n = data.length;
  const ctF = costTables(FIXED_LIT_LENS, FIXED_DIST_LENS);
  const freq0 = new Float64Array(256);
  for (let i = 0; i < n; i++) freq0[data[i]]++;
  const litCost0 = new Float64Array(256);
  for (let b = 0; b < 256; b++) { const pr = (freq0[b] + 0.5) / (n + 128); litCost0[b] = Math.max(0.25, Math.min(9, -Math.log2(pr))); }
  const ct0 = { litCost: litCost0, lenCost: ctF.lenCost, distCost: ctF.distCost };
  const pref0 = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) pref0[i + 1] = pref0[i] + ct0.litCost[data[i]];
  const candMap = new Map();
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n);
  const insert = (pos) => {
    if (pos + 3 > n) return;
    const h = hash3(data, pos);
    prev[pos] = head[h];
    head[h] = pos;
  };
  const LEN_BASES = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227];
  const addCand = (pos, len, dist, subs = false) => {
    if (len < 3) return;
    let arr = candMap.get(pos);
    if (!arr) { arr = []; candMap.set(pos, arr); }
    const pushOne = (l) => {
      for (const [ll, dd] of arr) if (ll === l && dd === dist) return;
      arr.push([l, dist]);
    };
    pushOne(len);
    // Sub-lengths at length-code boundaries: let the DP end a match early so the next
    // token can start at a better position.
    if (subs) for (const b of LEN_BASES) if (b >= 3 && b < len) pushOne(b);
  };
  let i = 0;
  let greedyToks = [];
  while (i < n) {
    const [ll, ld, sl, sd, nl, nd] = findCandidates(data, i, n, head, prev, maxChain, pref0, ct0.litCost, ct0.lenCost, ct0.distCost);
    addCand(i, ll, ld, true); addCand(i, sl, sd); addCand(i, nl, nd);
    let takeLen = 0, takeDist = 0, bestSave = 0;
    for (const [len, dist] of (candMap.get(i) || [])) {
      const save = (pref0[i + len] - pref0[i]) - (ct0.lenCost[len] + ct0.distCost[dist]);
      if (save > bestSave) { bestSave = save; takeLen = len; takeDist = dist; }
    }
    if (takeLen < 3) { greedyToks.push(data[i]); insert(i); i++; continue; }
    if (i + 1 < n) {
      const [l2, d2, s2, sd2, n2, nd2] = findCandidates(data, i + 1, n, head, prev, maxChain, pref0, ct0.litCost, ct0.lenCost, ct0.distCost);
      addCand(i + 1, l2, d2, true); addCand(i + 1, s2, sd2); addCand(i + 1, n2, nd2);
    }
    greedyToks.push({ l: takeLen, d: takeDist });
    for (let j = 0; j < takeLen; j++) insert(i + j);
    i += takeLen;
  }
  let toks = greedyToks;
  for (let pass = 0; pass < dpPasses; pass++) {
    const { litFreq, distFreq } = tokenFreqs(toks);
    const litLens = huffmanLengths(litFreq, 15);
    const distLens = huffmanLengths(distFreq, 15);
    if (distFreq.every((v) => v === 0)) distLens[0] = 1;
    const ct = costTables(litLens, distLens);
    // Re-discover candidates at the current token boundaries with current costs.
    // Chains are rebuilt incrementally (sweep) so queries only see past positions.
    if (rediscover) {
      const pref = new Float64Array(n + 1);
      for (let i = 0; i < n; i++) pref[i + 1] = pref[i] + ct.litCost[data[i]];
      head.fill(-1);
      let sweep = 0;
      let p = 0;
      for (const t of toks) {
        while (sweep < p) {
          const pos = sweep++;
          if (pos + 3 <= n) { const h = hash3(data, pos); prev[pos] = head[h]; head[h] = pos; }
        }
        const [ll2, ld2, sl2, sd2, nl2, nd2] = findCandidates(data, p, n, head, prev, rdChain, pref, ct.litCost, ct.lenCost, ct.distCost);
        addCand(p, ll2, ld2, true); addCand(p, sl2, sd2); addCand(p, nl2, nd2);
        p += typeof t === 'number' ? 1 : t.l;
      }
    }
    const dp = new Float64Array(n + 1).fill(Infinity);
    const chLen = new Int32Array(n + 1);
    const chDist = new Int32Array(n + 1);
    dp[0] = 0;
    for (let p = 0; p < n; p++) {
      const base = dp[p];
      if (!isFinite(base)) continue;
      const lc = base + ct.litCost[data[p]];
      if (lc < dp[p + 1]) { dp[p + 1] = lc; chLen[p + 1] = 0; }
      const cands = candMap.get(p);
      if (!cands) continue;
      for (const [len, dist] of cands) {
        if (p + len > n) continue;
        const nc = base + ct.lenCost[len] + ct.distCost[dist];
        if (nc < dp[p + len]) { dp[p + len] = nc; chLen[p + len] = len; chDist[p + len] = dist; }
      }
    }
    const out = [];
    let p = n;
    while (p > 0) {
      const len = chLen[p];
      if (len === 0) { out.push(data[p - 1]); p -= 1; }
      else { out.push({ l: len, d: chDist[p] }); p -= len; }
    }
    out.reverse();
    toks = out;
  }
  const w = new BitWriter(n + 4096);
  if (blocks <= 1) {
    const { litFreq, distFreq } = tokenFreqs(toks);
    const litLens = huffmanLengths(litFreq, 15);
    const distLens = huffmanLengths(distFreq, 15);
    if (distFreq.every((v) => v === 0)) distLens[0] = 1;
    encodeBlock(w, toks, litLens, distLens, true);
  } else {
    const per = Math.ceil(toks.length / blocks);
    for (let b = 0; b < blocks; b++) {
      const part = toks.slice(b * per, Math.min(toks.length, (b + 1) * per));
      if (part.length === 0) continue;
      const { litFreq, distFreq } = tokenFreqs(part);
      const ll = huffmanLengths(litFreq, 15);
      const dl = huffmanLengths(distFreq, 15);
      if (distFreq.every((v) => v === 0)) dl[0] = 1;
      encodeBlock(w, part, ll, dl, b === blocks - 1);
    }
  }
  w.align();
  return w.buf.subarray(0, w.pos);
}

// ---------------------------------------------------------------- main driver
function chunkOverhead(form) {
  return (form.plte !== null ? 12 + form.plte.length : 0) + (form.trns !== null ? 12 + form.trns.length : 0);
}
function pngBytes(form, zlibStream, width, height) {
  const chunks = [['IHDR', ihdrOf(width, height, form.colourType)]];
  if (form.plte !== null) chunks.push(['PLTE', form.plte]);
  if (form.trns !== null) chunks.push(['tRNS', form.trns]);
  chunks.push(['IDAT', zlibStream]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}
function encodeImage(rgba, width, height) {
  const forms = formsOf(rgba);
  let best = null;
  for (const form of forms) {
    for (const choice of form.filters) {
      const raw = filtered(form.samples, width, height, form.bpp, choice);
      const z6 = deflateSync(raw, { level: 6, memLevel: 8 });
      const total = z6.length + 57 + chunkOverhead(form);
      if (best === null || total < best.total) best = { form, raw, total };
    }
  }
  const { form, raw } = best;
  // Deflate the winner with our optimal-parse compressor; keep zlib level 9 when smaller.
  const maxChain = 1024;
  const dpPasses = 3;
  const blocks = 8;
  const rediscover = raw.length <= 1500000;
  const mine = compressDeflate(raw, maxChain, dpPasses, blocks, rediscover, 256);
  const mineZlib = zlibWrapRaw(mine, raw);
  const z9 = deflateSync(raw, { level: 9, memLevel: 9 });
  const zlibStream = mineZlib.length <= z9.length ? mineZlib : z9;
  return pngBytes(form, zlibStream, width, height);
}
for (const id of readdirSync(INPUT_DIR).sort()) {
  const { rgba, width, height } = decodePng(new Uint8Array(readFileSync(join(INPUT_DIR, id, 'image.png'))));
  const out = encodeImage(rgba, width, height);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'image.png'), out, { mode: 0o644 });
}
