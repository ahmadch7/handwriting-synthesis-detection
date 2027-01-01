"use strict";
// Port of hwsd.preprocess.pipeline + hwsd.detector.infer (Python) to the browser.
// Every constant matches the Python package so scores agree with `hwsd-detect`.
// Two models, one job each: "page" scores whole pages on grey pixels (V9), "line" scores one clean digital line (V1).
const WEIGHTS = "../src/hwsd/weights/", MODELS = { page: { file: "detector_pages" }, line: { file: "detector_mix" } }, MIN_LINES = 4, MIN_RESCUE = 0.45;
const CROP_W = 256, H = 64, INK_THRESHOLD = 0.6;
let session = null, threshold = 0.5, lineMark = 0.5, kind = "page", cvReady = null;
const $ = id => document.getElementById(id);

// Python's round() rounds halves to even; JS Math.round does not. Sizes must match.
function pyRound(x) { const f = Math.floor(x), d = x - f; if (d > 0.5) return f + 1; if (d < 0.5) return f; return f % 2 === 0 ? f : f + 1; }

async function getCv() {
  // opencv.js builds differ: window.cv may be a Promise, a module that is still
  // compiling, or ready already. Poll instead of relying on onRuntimeInitialized,
  // which never fires if the runtime finished before the handler was attached.
  if (!cvReady) cvReady = (async () => {
    for (let i = 0; i < 600; i++) {
      const c = window.cv;
      // Emscripten modules are "thenable" and resolve to themselves, so awaiting or returning one from an async
      // function loops forever and freezes the tab. This happened when OpenCV was ready before this script ran.
      if (c && c.Mat) { delete c.then; if (c.then) c.then = undefined; return c; }
      // Still compiling: register a callback once and keep polling.
      if (c && typeof c.then === "function" && !c.__hwsdHooked) {
        c.__hwsdHooked = true;
        c.then(m => { if (m && m.Mat) { delete m.then; window.cv = m; } });
      }
      await new Promise(r => setTimeout(r, 100));
    }
    throw new Error("OpenCV.js did not load");
  })();
  return cvReady;
}

function rect(cv, w, h) { return cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(w, h)); }

function removeRules(cv, ink) {               // ink: CV_8U 0/1
  const length = Math.max(40, Math.floor(ink.cols / 20));
  const hor = new cv.Mat(), ver = new cv.Mat();
  let k = rect(cv, length, 1); cv.morphologyEx(ink, hor, cv.MORPH_OPEN, k); k.delete();
  k = rect(cv, 1, length); cv.morphologyEx(ink, ver, cv.MORPH_OPEN, k); k.delete();
  const a = ink.data, h = hor.data, v = ver.data;
  for (let i = 0; i < a.length; i++) if (h[i] | v[i]) a[i] = 0;
  hor.delete(); ver.delete();
}

function dropJunk(cv, ink, minArea = 15) {
  const lab = new cv.Mat(), st = new cv.Mat(), ce = new cv.Mat();
  const n = cv.connectedComponentsWithStats(ink, lab, st, ce, 8, cv.CV_32S);
  const w = ink.cols, h = ink.rows, s = st.data32S, keep = new Uint8Array(n);
  for (let i = 1; i < n; i++) {
    const x = s[i*5], y = s[i*5+1], bw = s[i*5+2], bh = s[i*5+3], area = s[i*5+4];
    const border = x <= 2 || y <= 2 || x + bw >= w - 3 || y + bh >= h - 3;
    keep[i] = (area >= minArea && !border) ? 1 : 0;
  }
  const L = lab.data32S, a = ink.data;
  for (let i = 0; i < a.length; i++) a[i] = keep[L[i]];
  lab.delete(); st.delete(); ce.delete();
}

function dropBindingHoles(cv, ink, minCount = 12) {
  const lab = new cv.Mat(), st = new cv.Mat(), ce = new cv.Mat();
  const n = cv.connectedComponentsWithStats(ink, lab, st, ce, 8, cv.CV_32S);
  if (n <= 1) { lab.delete(); st.delete(); ce.delete(); return; }
  const w = ink.cols, h = ink.rows, s = st.data32S, c = ce.data64F;
  const cand = [], band = [];
  for (let i = 1; i < n; i++) {
    const cx = c[i*2], small = s[i*5+2] < 0.05*w && s[i*5+3] < 0.05*h, margin = cx < 0.15*w || cx > 0.85*w;
    cand[i] = small && margin; band[i] = Math.floor(cx / (0.025*w));
  }
  const drop = new Uint8Array(n), counts = new Map();
  for (let i = 1; i < n; i++) if (cand[i]) counts.set(band[i], (counts.get(band[i]) || 0) + 1);
  for (const [b, cnt] of counts) if (cnt >= minCount) for (let i = 1; i < n; i++) if (cand[i] && Math.abs(band[i] - b) <= 1) drop[i] = 1;
  const L = lab.data32S, a = ink.data;
  for (let i = 0; i < a.length; i++) if (drop[L[i]]) a[i] = 0;
  lab.delete(); st.delete(); ce.delete();
}

function binarize(cv, gray, realHoles = false) {  // returns CV_8U: ink 0, paper 255
  const g = new cv.Mat(); cv.medianBlur(gray, g, 3);
  const k = Math.max(31, Math.floor(Math.min(g.rows, g.cols) / 40) | 1);
  const bg = new cv.Mat(), kk = rect(cv, k, k);
  cv.morphologyEx(g, bg, cv.MORPH_CLOSE, kk); kk.delete(); cv.medianBlur(bg, bg, 21);
  const ink = new cv.Mat(g.rows, g.cols, cv.CV_8U), gd = g.data, bd = bg.data, id = ink.data;
  for (let i = 0; i < gd.length; i++) id[i] = (Math.fround(gd[i]) / Math.max(bd[i], 1)) < INK_THRESHOLD ? 1 : 0;
  g.delete(); bg.delete();
  removeRules(cv, ink); dropJunk(cv, ink); (realHoles ? dropRealHoles : dropBindingHoles)(cv, ink);
  const out = new cv.Mat(ink.rows, ink.cols, cv.CV_8U), od = out.data, now = ink.data;   // read ink.data again: OpenCV may have moved its memory
  for (let i = 0; i < now.length; i++) od[i] = now[i] ? 0 : 255;
  ink.delete(); return out;
}

function estimateSkew(cv, binary) {
  const ink = new cv.Mat(binary.rows, binary.cols, cv.CV_8U);
  let nz = 0; for (let i = 0; i < binary.data.length; i++) { const v = binary.data[i] < 128 ? 255 : 0; ink.data[i] = v; if (v) nz++; }
  if (nz < 50) { ink.delete(); return 0; }
  const scale = Math.min(1, 600 / ink.cols), small = new cv.Mat();
  cv.resize(ink, small, new cv.Size(0, 0), scale, scale, cv.INTER_AREA); ink.delete();
  const w = small.cols, h = small.rows, rot = new cv.Mat();
  let best = 0, bestScore = -1;
  for (let k = 0; k <= 40; k++) {
    const angle = -10 + 0.5 * k, M = cv.getRotationMatrix2D(new cv.Point(w / 2, h / 2), angle, 1);
    cv.warpAffine(small, rot, M, new cv.Size(w, h)); M.delete();
    const d = rot.data, rows = new Float64Array(h);
    for (let y = 0; y < h; y++) { let s = 0; for (let x = 0; x < w; x++) s += d[y*w + x]; rows[y] = s; }
    let mean = 0; for (const r of rows) mean += r; mean /= h;
    let v = 0; for (const r of rows) v += (r - mean) ** 2; v /= h;
    if (v > bestScore) { best = angle; bestScore = v; }
  }
  small.delete(); rot.delete(); return best;
}

function deskew(cv, binary) {                 // returns [page, angle]; angle 0 = left as it was
  const angle = estimateSkew(cv, binary);
  if (Math.abs(angle) < 0.3) return [binary, 0];
  const M = cv.getRotationMatrix2D(new cv.Point(binary.cols / 2, binary.rows / 2), angle, 1), out = new cv.Mat();
  cv.warpAffine(binary, out, M, new cv.Size(binary.cols, binary.rows), cv.INTER_NEAREST, cv.BORDER_CONSTANT, new cv.Scalar(255));
  M.delete(); binary.delete(); return [out, angle];
}

function lineSpans(binary, minGap = 3, minHeight = 8) {
  const w = binary.cols, h = binary.rows, d = binary.data, thr = Math.max(1, Math.floor(0.01 * w));
  const isText = new Array(h);
  for (let y = 0; y < h; y++) { let c = 0; for (let x = 0; x < w; x++) if (d[y*w + x] < 128) c++; isText[y] = c > thr; }
  const spans = []; let start = null, gap = 0;
  for (let y = 0; y < h; y++) {
    if (isText[y]) { if (start === null) start = y; gap = 0; }
    else if (start !== null) { gap++; if (gap >= minGap) { const end = y - gap + 1; if (end - start >= minHeight) spans.push([start, end]); start = null; gap = 0; } }
  }
  if (start !== null && h - start >= minHeight) spans.push([start, h]);
  return spans;
}

function normalizeHeight(cv, line) {          // pipeline.normalize_height
  const nw = Math.max(1, pyRound(line.cols * H / line.rows)), out = new cv.Mat();
  cv.resize(line, out, new cv.Size(nw, H), 0, 0, line.rows > H ? cv.INTER_AREA : cv.INTER_CUBIC); return out;
}

// Where a line sits on the original page: its box on the straightened page, rotated back.
function pageCorners([x, y, w, h], deg, cx, cy) {
  const t = deg * Math.PI / 180, c = Math.cos(t), s = Math.sin(t);
  return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]].map(([px, py]) => { const dx = px - cx, dy = py - cy; return [cx + c*dx - s*dy, cy + s*dx + c*dy]; });
}

// pipeline.page_lines: lines are found on the black-and-white page but cut from the grey one. Black and white
// alone erased the fine stroke texture, and with it every sign of AI.
function flatten(cv, gray) {                  // flatten_illumination(medianBlur(gray)) * 255
  const g = new cv.Mat(); cv.medianBlur(gray, g, 3);
  const k = Math.max(31, Math.floor(Math.min(g.rows, g.cols) / 40) | 1), bg = new cv.Mat(), kk = rect(cv, k, k);
  cv.morphologyEx(g, bg, cv.MORPH_CLOSE, kk); kk.delete(); cv.medianBlur(bg, bg, 21);
  const gd = g.data, bd = bg.data;
  for (let i = 0; i < gd.length; i++) gd[i] = Math.fround(Math.min(Math.fround(gd[i] / Math.max(bd[i], 1)), 1) * 255);
  bg.delete(); return g;
}
function whiten(cv, m) {                      // generator.base.whiten_background
  const tmp = new cv.Mat(), t = cv.threshold(m, tmp, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU); tmp.delete();
  const d = m.data, hist = new Uint32Array(256); let n = 0; for (const v of d) if (v > t) { hist[v]++; n++; }
  if (!n) return m;
  const pos = (n - 1) * 0.1, lo = Math.floor(pos), at = k => { let c = 0; for (let v = 0; v < 256; v++) { c += hist[v]; if (c > k) return v; } return 255; };
  const a = at(lo), white = Math.max(a + (at(Math.min(lo + 1, n - 1)) - a) * (pos - lo), 1), f = Math.fround(255 / white);
  for (let i = 0; i < d.length; i++) d[i] = Math.min(Math.fround(d[i] * f), 255);
  return m;
}
function greyLines(cv, gray, realHoles) {     // pipeline._grey_lines with drop_slivers: { lines, angle }
  const [bin, angle] = deskew(cv, binarize(cv, gray, realHoles)); let flat = flatten(cv, gray); const w = bin.cols, h = bin.rows, d = bin.data;
  if (angle) {
    const M = cv.getRotationMatrix2D(new cv.Point(w / 2, h / 2), angle, 1), o = new cv.Mat();
    cv.warpAffine(flat, o, M, new cv.Size(w, h), cv.INTER_LINEAR, cv.BORDER_CONSTANT, new cv.Scalar(255)); M.delete(); flat.delete(); flat = o;
  }
  const out = [], heights = [];
  for (const [a, b] of lineSpans(bin)) {
    let y0 = Infinity, y1 = -1, x0 = Infinity, x1 = -1;
    for (let y = a; y < b; y++) for (let x = 0; x < w; x++) if (d[y*w + x] < 128) { if (y < y0) y0 = y; if (y > y1) y1 = y; if (x < x0) x0 = x; if (x > x1) x1 = x; }
    if (y1 < 0) continue;
    y0 = Math.max(y0 - 4, 0); y1 = Math.min(y1 + 5, h); x0 = Math.max(x0 - 4, 0); x1 = Math.min(x1 + 5, w);
    const r = flat.roi(new cv.Rect(x0, y0, x1 - x0, y1 - y0)), n = whiten(cv, normalizeHeight(cv, r)); r.delete();
    n.corners = pageCorners([x0, y0, x1 - x0, y1 - y0], angle, w / 2, h / 2); out.push(n); heights.push(y1 - y0);
  }
  bin.delete(); flat.delete();
  const hs = [...heights].sort((p, q) => p - q), n = hs.length, med = n % 2 ? hs[(n - 1) / 2] : (hs[n/2 - 1] + hs[n/2]) / 2;
  const lines = out.filter((l, i) => { const ok = heights[i] >= 0.5 * med && l.cols / l.rows < 60; if (!ok) l.delete(); return ok; });
  return { lines, angle };
}
function pageLines(cv, page, minW = 96, opt = MODELS.page) {
  const only = opt.paper ? onlyPaper(cv, page) : null, gray = only || page, { rescue, level, realHoles } = opt, wide = ls => ls.filter(l => { const ok = l.cols >= minW; if (!ok) l.delete(); return ok; });
  try {
    const first = greyLines(cv, gray, realHoles), lines = wide(first.lines), instead = more => { lines.forEach(l => l.delete()); return more; };
    if (rescue && (lines.length < MIN_LINES || Math.abs(first.angle) >= 9.5)) { const more = wide(rescueLines(cv, gray, realHoles)); if (more.length >= MIN_LINES) return instead(more); more.forEach(l => l.delete()); }
    if (level && lines.length < MIN_LINES) {
      const even = levelInk(cv, gray);
      if (even) { const { lines: found, angle } = greyLines(cv, even, realHoles), n = found.length, more = found.filter(l => { const ok = l.cols >= minW && penMarks(cv, l); if (!ok) l.delete(); return ok; }); even.delete(); if (more.length >= Math.max(MIN_LINES, 0.7 * n) && Math.abs(angle) < 9.5) return instead(more); more.forEach(l => l.delete()); }
    }
    return lines;
  } finally { only?.delete(); }
}

// ---- Second try for faint, crowded or tilted pages: pipeline.rescue_lines ------------------
const percentile = (sorted, q) => { const p = (sorted.length - 1) * q / 100, i = Math.floor(p); return sorted[i] + (sorted[Math.min(i + 1, sorted.length - 1)] - sorted[i]) * (p - i); };
const median = a => percentile([...a].sort((x, y) => x - y), 50);
function skewOf(cv, small, angles) {          // small: 0/255
  const h = small.rows, w = small.cols, d = Math.floor(Math.hypot(h, w)) + 2, rot = new cv.Mat(); let best = 0, top = -1;
  for (const a of angles) {
    const M = cv.getRotationMatrix2D(new cv.Point(w / 2, h / 2), a, 1); M.data64F[2] += d / 2 - w / 2; M.data64F[5] += d / 2 - h / 2;
    cv.warpAffine(small, rot, M, new cv.Size(d, d)); M.delete();
    const q = rot.data; let last = 0, v = 0;
    for (let y = 0; y < d; y++) { let t = 0; for (let x = 0; x < d; x++) t += q[y*d + x]; if (y) v += (t - last) ** 2; last = t; }
    if (v > top) { best = a; top = v; }
  }
  rot.delete(); return best;
}
function valleySpans(cv, rows) {              // pipeline._valley_spans
  const n = rows.length, p = new Float64Array(n); let max = 0, mean = 0;
  for (let i = 0; i < n; i++) { let t = 0; for (let k = -2; k <= 2; k++) t += rows[i + k] ?? 0; p[i] = t / 5; max = Math.max(max, p[i]); mean += p[i]; }
  if (n < 60 || max <= 0) return [[], 0];
  mean /= n; const lim = Math.max(15, Math.floor(n / 4)), ac = lag => { let t = 0; for (let i = lag; i < n; i++) t += (p[i] - mean) * (p[i - lag] - mean); return t; };
  const A = []; for (let i = 0; i <= lim; i++) A.push(ac(i));
  let pitch = 0; for (let i = 14; i < lim; i++) if (A[i] >= A[i - 1] && A[i] >= A[i + 1] && A[i] > 0.12 * A[0]) { pitch = i; break; }
  if (!pitch) return [[], 0];
  const m = cv.matFromArray(n, 1, cv.CV_32F, p); cv.GaussianBlur(m, m, new cv.Size(1, Math.max(3, Math.floor(pitch * 0.25)) | 1), 0); const g = Float32Array.from(m.data32F); m.delete();
  const r = Math.max(3, Math.floor(pitch * 0.4)), top = 0.25 * percentile([...g].sort((x, y) => x - y), 95); let peaks = [];
  for (let y = 0; y < n; y++) if (g[y] > top) { let hi = -1; for (let k = Math.max(0, y - r); k <= Math.min(n - 1, y + r); k++) hi = Math.max(hi, g[k]); if (g[y] === hi) peaks.push(y); }
  peaks = peaks.filter((y, i) => !i || y - peaks[i - 1] > r); if (peaks.length < 2) return [[], 0];
  const cuts = [], deep = [];
  for (let i = 1; i < peaks.length; i++) { let c = peaks[i - 1]; for (let y = c; y < peaks[i]; y++) if (g[y] < g[c]) c = y; cuts.push(c); deep.push(1 - g[c] / Math.min(g[peaks[i - 1]], g[peaks[i]])); }
  const half = Math.floor(0.75 * pitch), E = [Math.max(0, peaks[0] - half), ...cuts, Math.min(n, peaks.at(-1) + half)];
  return [peaks.map((y, i) => [Math.max(E[i], y - pitch), Math.min(E[i + 1], y + pitch)]), median(deep)];
}
function rescueLines(cv, gray0, realHoles = false) {
  const k = 2200 / Math.max(gray0.rows, gray0.cols), scale = k < 1 ? k : 1, gray = new cv.Mat();
  if (k < 1) cv.resize(gray0, gray, new cv.Size(Math.max(1, pyRound(gray0.cols * k)), Math.max(1, pyRound(gray0.rows * k))), 0, 0, cv.INTER_AREA); else gray0.copyTo(gray);
  if (Math.min(gray.rows, gray.cols) < 60) { gray.delete(); return []; }
  const h = gray.rows, w = gray.cols, flat = flatten(cv, gray), t = new cv.Mat(), sheet = new cv.Mat();
  cv.resize(gray, t, new cv.Size(200, 200), 0, 0, cv.INTER_AREA); let e = rect(cv, 15, 15); cv.morphologyEx(t, t, cv.MORPH_CLOSE, e); e.delete();
  cv.GaussianBlur(t, t, new cv.Size(0, 0), 3); const lit = 0.6 * percentile([...t.data].sort((x, y) => x - y), 90);
  for (let i = 0, d = t.data; i < d.length; i++) d[i] = d[i] > lit ? 1 : 0;
  cv.resize(t, sheet, new cv.Size(w, h), 0, 0, cv.INTER_NEAREST); t.delete(); gray.delete();
  const inkOf = (f, on, cut) => { const m = new cv.Mat(f.rows, f.cols, cv.CV_8U), a = f.data, b = on.data, o = m.data, c = cut * 255; for (let i = 0; i < a.length; i++) o[i] = a[i] < c && b[i] ? 1 : 0; removeRules(cv, m); dropJunk(cv, m); return m; };
  let best = [], bestScore = 0, sideways = false;
  for (const cut of [0.6, 0.75, 0.87]) {
    const ink = inkOf(flat, sheet, cut); let sum = 0; for (const v of ink.data) sum += v;
    if (sum < 200) { ink.delete(); continue; }
    const z = Math.min(1, 500 / Math.max(h, w)), small = new cv.Mat(); for (let i = 0, d = ink.data; i < d.length; i++) d[i] *= 255;
    cv.resize(ink, small, new cv.Size(0, 0), z, z, cv.INTER_AREA); ink.delete(); for (let i = 0, d = small.data; i < d.length; i++) d[i] = d[i] > 60 ? 255 : 0;
    for (const [lo, prior] of [[-45, 1], [45, 0.6]]) {
      let a = skewOf(cv, small, Array.from({ length: 31 }, (_, i) => lo + 3 * i)); a = skewOf(cv, small, Array.from({ length: 13 }, (_, i) => a - 3 + 0.5 * i));
      const M = cv.getRotationMatrix2D(new cv.Point(w / 2, h / 2), a, 1), c = Math.abs(M.data64F[0]), n = Math.abs(M.data64F[1]), W = Math.floor(h * n + w * c), H = Math.floor(h * c + w * n);
      M.data64F[2] += W / 2 - w / 2; M.data64F[5] += H / 2 - h / 2; const f8 = new cv.Mat(), on = new cv.Mat(), size = new cv.Size(W, H);
      cv.warpAffine(flat, f8, M, size, cv.INTER_LINEAR, cv.BORDER_CONSTANT, new cv.Scalar(255)); cv.warpAffine(sheet, on, M, size, cv.INTER_NEAREST, cv.BORDER_CONSTANT, new cv.Scalar(0)); M.delete();
      const ink2 = inkOf(f8, on, cut); on.delete(); (realHoles ? dropRealHoles : dropBindingHoles)(cv, ink2);
      const rows = new Float64Array(H); let all = 0; for (let y = 0, d = ink2.data; y < H; y++) { let q = 0; for (let x = 0; x < W; x++) q += d[y*W + x]; rows[y] = q; all += q; }
      const [spans, depth] = valleySpans(cv, rows); let cand = [];
      if (depth >= 0.4) {
        const lab = new cv.Mat(), st = new cv.Mat(), ce = new cv.Mat(); cv.connectedComponentsWithStats(ink2, lab, st, ce, 8, cv.CV_32S);
        const L = lab.data32S, S = st.data32S, d = ink2.data;
        for (const [y0, y1] of spans) {
          const cols = new Uint32Array(W); let cnt = 0, top = -1, bot = -1;
          for (let y = y0; y < y1; y++) for (let x = 0; x < W; x++) if (d[y*W + x]) { cols[x]++; cnt++; if (top < 0) top = y; bot = y; }
          if (cnt < 40) continue;
          const nth = q => { let s2 = 0; for (let x = 0; x < W; x++) { s2 += cols[x]; if (s2 > q) return x; } return W - 1; }, pc = q => { const p = (cnt - 1) * q / 100, i = Math.floor(p), u = nth(i); return Math.floor(u + (nth(Math.min(i + 1, cnt - 1)) - u) * (p - i)); };
          const y2 = Math.max(top - 4, 0), y3 = Math.min(bot + 5, H), x0 = Math.max(pc(0.5) - 6, 0), x1 = Math.min(pc(99.5) + 7, W), hh = y3 - y2, ww = x1 - x0;
          let on2 = 0, tall = 0, huge = 0; for (let y = y2; y < y3; y++) for (let x = x0; x < x1; x++) if (d[y*W + x]) { on2++; const q = S[L[y*W + x]*5 + 3]; if (q >= 0.25 * hh) tall++; if (q > 2.5 * hh) huge++; }
          const cover = on2 / (hh * ww); if (hh < 12 || ww / hh < 2.5 || ww / hh >= 60 || cover < 0.02 || cover > 0.4 || !(tall / on2 > 0.6) || !(huge / on2 < 0.35)) continue;
          cand.push({ x: x0, y: y2, w: ww, h: hh, on: on2 });
        }
        lab.delete(); st.delete(); ce.delete();
      }
      if (cand.length) { const med = median(cand.map(q => q.h)); cand = cand.filter(q => 0.5 * med <= q.h && q.h <= 1.8 * med); }
      if (cand.length) {
        const hist = new Uint32Array(256), d = ink2.data, f = f8.data; let nd = 0; for (const q of cand) for (let y = q.y; y < q.y + q.h; y++) for (let x = q.x; x < q.x + q.w; x++) if (d[y*W + x]) { hist[f[y*W + x]]++; nd++; }
        const kth = i => { let s2 = 0; for (let v = 0; v < 256; v++) { s2 += hist[v]; if (s2 > i) return v; } return 255; }, p10 = (nd - 1) * 0.1, i10 = Math.floor(p10), dark = kth(i10) + (kth(Math.min(i10 + 1, nd - 1)) - kth(i10)) * (p10 - i10);
        const span = Math.max(...cand.map(q => q.y + q.h)) - Math.min(...cand.map(q => q.y)), overlap = cand.reduce((s2, q) => s2 + q.h, 0) > 1.6 * span, inside = Math.min(cand.reduce((s2, q) => s2 + q.on, 0) / Math.max(all, 1), 1);
        const score = cand.length >= 0.5 * spans.length && dark < (cut - 0.13) * 255 && !overlap ? depth ** 2 * inside * prior : 0;
        if (score > Math.max(MIN_RESCUE, bestScore * (cut === 0.6 ? 1 : 1.15))) {
          best.forEach(l => l.delete()); bestScore = score; sideways = lo > 0; const th = a * Math.PI / 180, co = Math.cos(th), si = Math.sin(th);
          best = cand.map(q => {
            const roi = f8.roi(new cv.Rect(q.x, q.y, q.w, q.h)), l = whiten(cv, normalizeHeight(cv, roi)); roi.delete();
            l.corners = [[q.x, q.y], [q.x + q.w, q.y], [q.x + q.w, q.y + q.h], [q.x, q.y + q.h]].map(([X, Y]) => { const u = X - W / 2, v = Y - H / 2; return [(w / 2 + co*u - si*v) / scale, (h / 2 + si*u + co*v) / scale]; }); return l;
          });
        }
      }
      ink2.delete(); f8.delete();
    }
    small.delete();
  }
  flat.delete(); sheet.delete(); if (sideways) { best.forEach(l => l.delete()); return []; } return best;
}

// ---- Line steps for V18, all off unless detector_pages.json asks for them: real_holes, level, paper ----------------
// Ports of pipeline.find_holes, drop_real_holes, level_ink, _pen_marks, find_paper and only_paper. Keep both sides equal: tests/browser/lines_check.mjs
function findHoles(cv, ink, minCount = 8) {
  const h = ink.rows, w = ink.cols, lab = new cv.Mat(), st = new cv.Mat(), ce = new cv.Mat(), n = cv.connectedComponentsWithStats(ink, lab, st, ce, 8, cv.CV_32S), s = st.data32S, c = ce.data64F, L = lab.data32S;
  const bw = i => s[i*5+2], bh = i => s[i*5+3], cx = i => c[i*2], cy = i => c[i*2+1], cand = [], circle = {}, tall = [];
  for (let i = 1; i < n; i++) {
    if (bh(i) >= 8) tall.push(bh(i));
    const x = cx(i); if (!(x < 0.15*w || x > 0.85*w) || bw(i) < 6 || bh(i) < 6 || !(bw(i) < 0.06*w && bh(i) < 0.06*h && bw(i) < 3.2*bh(i) && bh(i) < 3.2*bw(i))) continue;
    const x0 = s[i*5], y0 = s[i*5+1], m = new cv.Mat(bh(i), bw(i), cv.CV_8U), d = m.data; for (let y = 0; y < bh(i); y++) for (let a = 0; a < bw(i); a++) d[y*bw(i) + a] = L[(y0 + y)*w + x0 + a] === i ? 1 : 0;
    const cs = new cv.MatVector(), hi = new cv.Mat(); cv.findContours(m, cs, hi, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE); let best = null; for (let k = 0; k < cs.size(); k++) { const q = cs.get(k); if (!best || q.rows > best.rows) { if (best) best.delete(); best = q; } else q.delete(); }
    const hull = new cv.Mat(); cv.convexHull(best, hull); const solid = s[i*5+4] / Math.max(cv.contourArea(hull) + best.rows / 2, 1); circle[i] = s[i*5+4] / (Math.PI / 4 * bw(i) * bh(i));
    [m, cs, hi, hull, best].forEach(q => q.delete()); if (solid > 0.78) cand.push(i);
  }
  const letters = n >= 3 && tall.length ? median(tall) : 0, out = [];
  if (n >= 3) for (const side of [cand.filter(i => cx(i) < 0.5*w), cand.filter(i => cx(i) >= 0.5*w)]) {
    let left = side;
    while (left.length >= 2) {
      let best = [];
      for (const i of left) {
        const same = left.filter(j => Math.abs(bw(j) - bw(i)) <= 0.25*bw(i) + 1 && Math.abs(bh(j) - bh(i)) <= 0.25*bh(i) + 1); if (same.length <= best.length || same.length < 2) continue;
        for (const j of same) if (Math.abs(cy(j) - cy(i)) > 0.1*h) { const k = (cx(j) - cx(i)) / (cy(j) - cy(i)); if (Math.abs(k) < 0.2) { const on = same.filter(q => Math.abs(cx(q) - cx(i) - k*(cy(q) - cy(i))) < 0.2*bw(i) + 1); if (on.length > best.length) best = on; } }
      }
      if (best.length < 2) break;
      const y = best.map(cy).sort((a, b) => a - b), gap = y.slice(1).map((v, i) => v - y[i]), pitch = median(gap), steps = gap.map(g => g / pitch), span = y.at(-1) - y[0], N = best.length;
      const even = steps.filter(v => Math.abs(v - Math.max(pyRound(v), 1)) < 0.12).length / steps.length, mw = median(best.map(bw)), mh = median(best.map(bh)), big = mh > 1.25*letters && median(best.map(i => circle[i])) > 0.85 && Math.abs(median(best.map(i => bw(i) / bh(i))) - 1) < 0.2;
      if ((N >= minCount && span > 0.3*h && even >= 0.8) || (N <= 7 && big && span > 0.2*h)) {
        const my = best.reduce((a, i) => a + cy(i), 0) / N, mx = best.reduce((a, i) => a + cx(i), 0) / N, k = best.reduce((a, i) => a + (cy(i) - my)*(cx(i) - mx), 0) / best.reduce((a, i) => a + (cy(i) - my)**2, 0), a0 = mx - k*my, rx = 0.7*mw + 2, ry = 0.7*mh + 2, ys = best.map(cy);
        if (N >= minCount) { gap.forEach((g, i) => { for (let q = 1; q < pyRound(steps[i]); q++) ys.push(y[i] + q*g / pyRound(steps[i])); }); ys.push(y[0] - pitch, y.at(-1) + pitch); }
        for (const v of ys) out.push([a0 + k*v - rx, v - ry, a0 + k*v + rx, v + ry]);
      }
      left = left.filter(i => !best.includes(i));
    }
  }
  return { box: out, n, lab, st, ce };
}
function dropRealHoles(cv, ink) {
  const { box, n, lab, st, ce } = findHoles(cv, ink), s = st.data32S, L = lab.data32S, a = ink.data, W = ink.cols, H0 = ink.rows, drop = new Uint8Array(n);
  if (box.length) {
    for (let i = 1; i < n; i++) { const x = s[i*5], y = s[i*5+1], w = s[i*5+2], h = s[i*5+3]; if (box.some(([x0, y0, x1, y1]) => Math.min(x + w, x1) - Math.max(x, x0) >= 0.8*w && Math.min(y + h, y1) - Math.max(y, y0) >= 0.8*h)) drop[i] = 1; }
    for (let i = 0; i < a.length; i++) if (drop[L[i]]) a[i] = 0;
    for (const [x0, y0, x1, y1] of box) {       // a hole that touches the writing: take out only its solid area
      const X = (x0 + x1) / 2, Y = (y0 + y1) / 2, rx = (x1 - x0) / 2.8, ry = (y1 - y0) / 2.8, l = Math.max(Math.trunc(X - rx), 0), r = Math.trunc(X + rx) + 1, t = Math.max(Math.trunc(Y - ry), 0), b = Math.trunc(Y + ry) + 1; let sum = 0, cnt = 0;
      for (let y = t; y < Math.min(b, H0); y++) for (let x = l; x < Math.min(r, W); x++) { sum += a[y*W + x]; cnt++; }
      if (cnt && sum / cnt > 0.6) for (let y = Math.max(t - 3, 0); y < Math.min(b + 3, H0); y++) for (let x = Math.max(l - 3, 0); x < Math.min(r + 3, W); x++) a[y*W + x] = 0;
    }
  }
  lab.delete(); st.delete(); ce.delete();
}
function levelInk(cv, gray) {                 // null: almost no ink, or strokes too close to the paper
  const g = new cv.Mat(); cv.medianBlur(gray, g, 3); const k = Math.max(31, Math.floor(Math.min(g.rows, g.cols) / 40) | 1), bg = new cv.Mat(), kk = rect(cv, k, k);
  cv.morphologyEx(g, bg, cv.MORPH_CLOSE, kk); kk.delete(); cv.medianBlur(bg, bg, 21); const gd = g.data, bd = bg.data, f = new Float32Array(gd.length); let m = 0;
  for (let i = 0; i < f.length; i++) { f[i] = Math.min(Math.fround(gd[i] / Math.max(bd[i], 1)), 1); if (f[i] < Math.fround(0.93)) m++; }
  bg.delete(); if (m < 500) { g.delete(); return null; }
  const ink = new Float32Array(m); for (let i = 0, j = 0; i < f.length; i++) if (f[i] < Math.fround(0.93)) ink[j++] = f[i];
  const dark = percentile(ink.sort(), 10); if (dark > 0.88) { g.delete(); return null; }
  const d0 = Math.fround(dark), d1 = Math.fround(1 - dark); for (let i = 0; i < f.length; i++) gd[i] = Math.fround(Math.min(Math.max(Math.fround(Math.fround(f[i] - d0) / d1), 0), 1) * 255);
  return g;
}
function penMarks(cv, line) {                 // pipeline._pen_marks and _texty
  const h = line.rows, w = line.cols, ink = new cv.Mat(h, w, cv.CV_8U), d = ink.data, a = line.data; let on = 0; for (let i = 0; i < a.length; i++) { d[i] = a[i] < 150 ? 1 : 0; on += d[i]; }
  const cover = on / a.length, lab = new cv.Mat(), st = new cv.Mat(), ce = new cv.Mat(); cv.connectedComponentsWithStats(ink, lab, st, ce, 8, cv.CV_32S); let tall = 0, huge = 0; const L = lab.data32S, s = st.data32S, dd = ink.data;
  for (let i = 0; i < dd.length; i++) if (dd[i]) { const q = s[L[i]*5 + 3]; if (q >= 0.25*h) tall++; if (q > 2.5*h) huge++; }
  [ink, lab, st, ce].forEach(q => q.delete()); return h >= 12 && w / h >= 2.5 && w / h < 60 && cover >= 0.02 && cover <= 0.4 && tall / on > 0.6 && huge / on < 0.35;
}
function findPaper(cv, gray) {                // null, or a small 0/1 mask of the sheet
  const k = 320 / Math.max(gray.rows, gray.cols), small = new cv.Mat(), flat = new cv.Mat(); cv.resize(gray, small, new cv.Size(0, 0), k, k, cv.INTER_AREA); const h = small.rows, w = small.cols;
  let e = rect(cv, 9, 9); cv.morphologyEx(small, flat, cv.MORPH_CLOSE, e); e.delete(); cv.medianBlur(flat, flat, 5); small.delete(); let sheet = null;
  for (const step of [4, 3, 2, 1]) {
    let best = null, most = -1;
    for (const [y, x] of [[0.5, 0.5], [0.35, 0.5], [0.65, 0.5], [0.5, 0.35], [0.5, 0.65]]) {
      const m = cv.Mat.zeros(h + 2, w + 2, cv.CV_8U), im = flat.clone(), v = cv.Scalar.all(step); cv.floodFill(im, m, new cv.Point(Math.trunc(x*w), Math.trunc(y*h)), new cv.Scalar(0), new cv.Rect(0, 0, 0, 0), v, v, 4 | (1 << 8) | cv.FLOODFILL_MASK_ONLY); im.delete();
      let sum = 0; for (const q of m.data) sum += q; if (sum > most) { if (best) best.delete(); best = m; most = sum; } else m.delete();
    }
    const roi = best.roi(new cv.Rect(1, 1, w, h)), m = roi.clone(); roi.delete(); best.delete(); e = rect(cv, 5, 5); cv.morphologyEx(m, m, cv.MORPH_OPEN, e); e.delete(); e = rect(cv, 15, 15); cv.morphologyEx(m, m, cv.MORPH_CLOSE, e); e.delete();
    const cs = new cv.MatVector(), hi = new cv.Mat(); cv.findContours(m, cs, hi, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE); m.delete(); hi.delete(); let c = null, own = -1; for (let i = 0; i < cs.size(); i++) { const q = cs.get(i), a = cv.contourArea(q); if (a > own) { if (c) c.delete(); c = q; own = a; } else q.delete(); }
    cs.delete(); if (!c) continue;
    const hull = new cv.Mat(); cv.convexHull(c, hull); c.delete(); const area = cv.contourArea(hull);
    if (area > 0.42*h*w && area < 0.97*h*w && own > 0.93*area) { const s = cv.Mat.zeros(h, w, cv.CV_8U); cv.fillConvexPoly(s, hull, new cv.Scalar(1)); if (sheetEdge(cv, flat, s)) sheet = s; else s.delete(); }
    hull.delete(); if (sheet || area <= 0.42*h*w) break;
  }
  flat.delete(); return sheet;
}
function sheetEdge(cv, flat, sheet) {         // a real edge all around, not a shadow on one side
  const h = sheet.rows, w = sheet.cols, inn = new cv.Mat(), grey = new cv.Mat(); let e = rect(cv, 3, 3); cv.erode(sheet, inn, e, new cv.Point(-1, -1), 1, cv.BORDER_CONSTANT, new cv.Scalar(0)); e.delete(); e = rect(cv, 7, 7); cv.morphologyEx(flat, grey, cv.MORPH_GRADIENT, e); e.delete();
  let ring = 0, inside = 0, edge = 0; for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = y*w + x; if (sheet.data[i] && !inn.data[i]) { ring++; if (y >= 4 && y < h - 4 && x >= 4 && x < w - 4) { inside++; if (grey.data[i] > 12) edge++; } } }
  inn.delete(); grey.delete(); return inside >= 0.6*ring && edge / inside > 0.8;
}
function onlyPaper(cv, gray) {                // a new page with empty paper around the sheet, or null when nothing changes
  const m = findPaper(cv, gray); if (!m) return null;
  const h = m.rows, w = m.cols, size = new cv.Size(gray.cols, gray.rows), inside = new cv.Mat(), small = new cv.Mat(); let e = rect(cv, 5, 5); cv.erode(m, inside, e, new cv.Point(-1, -1), 1, cv.BORDER_CONSTANT, new cv.Scalar(1)); e.delete(); m.delete();
  cv.resize(gray, small, new cv.Size(w, h), 0, 0, cv.INTER_AREA); e = rect(cv, 9, 9); cv.morphologyEx(small, small, cv.MORPH_CLOSE, e); e.delete();
  const near = new cv.Mat(h, w, cv.CV_32F), weight = new cv.Mat(h, w, cv.CV_32F), fill = cv.Mat.zeros(h, w, cv.CV_32F), have = new Uint8Array(h*w), on = []; for (let i = 0; i < have.length; i++) { const q = inside.data[i]; near.data32F[i] = q ? small.data[i] : 0; weight.data32F[i] = q; if (q) on.push(small.data[i]); }
  for (const s of [3, 10, 40, 160]) { const a = new cv.Mat(), b = new cv.Mat(); cv.GaussianBlur(near, a, new cv.Size(0, 0), s); cv.GaussianBlur(weight, b, new cv.Size(0, 0), s); for (let i = 0; i < have.length; i++) if (!have[i] && b.data32F[i] > Math.fround(0.02)) { fill.data32F[i] = a.data32F[i] / b.data32F[i]; have[i] = 1; } a.delete(); b.delete(); }
  if (have.includes(0)) { const v = median(on); for (let i = 0; i < have.length; i++) if (!have[i]) fill.data32F[i] = v; }
  const big = new cv.Mat(), keep = new cv.Mat(); cv.GaussianBlur(fill, fill, new cv.Size(0, 0), 2); cv.resize(fill, big, size, 0, 0, cv.INTER_LINEAR); cv.resize(inside, keep, size, 0, 0, cv.INTER_NEAREST);
  const out = gray.clone(), o = out.data, kd = keep.data, bd = big.data32F; for (let i = 0; i < o.length; i++) if (!kd[i]) o[i] = Math.min(Math.max(bd[i], 0), 255);
  [inside, small, near, weight, fill, big, keep].forEach(q => q.delete()); return out;
}

function normalizeTextHeight(cv, arr, pad = 4) { // lines.normalize_text_height
  const w = arr.cols, d = arr.data; let r0 = -1, r1 = -1;
  for (let y = 0; y < arr.rows; y++) { for (let x = 0; x < w; x++) if (d[y*w + x] < 160) { if (r0 < 0) r0 = y; r1 = y; break; } }
  if (r0 < 0) { r0 = 0; r1 = arr.rows - 1; }   // very pale ink: keep every row
  const y0 = Math.max(r0 - pad, 0), y1 = Math.min(r1 + pad + 1, arr.rows);
  const c = arr.roi(new cv.Rect(0, y0, w, y1 - y0)), nw = Math.max(1, pyRound(c.cols * H / c.rows)), out = new cv.Mat();
  cv.resize(c, out, new cv.Size(nw, H), 0, 0, cv.INTER_AREA); c.delete(); return out;
}

const windowsIn = w => w <= CROP_W ? 1 : Math.ceil((w - CROP_W) / (CROP_W / 2)) + 1;

async function scoreLine(cv, raw, stop = () => {}) {
  const line = normalizeTextHeight(cv, raw), lw = line.cols, W = Math.max(lw, CROP_W);
  const padded = new Uint8Array(H * W).fill(255);
  for (let y = 0; y < H; y++) padded.set(line.data.subarray(y*lw, y*lw + lw), y*W);
  const xs = []; for (let x = 0; x <= W - CROP_W; x += CROP_W / 2) xs.push(x);
  if (xs[xs.length - 1] !== W - CROP_W) xs.push(W - CROP_W);
  const logit = [], cams = []; let ch, cw;
  try { for (let s = 0; s < xs.length; s += 32) {     // at most 32 windows at a time, so Cancel keeps working
    if (s) { await breathe(); stop(); }
    const part = xs.slice(s, s + 32), batch = new Float32Array(part.length * H * CROP_W);
    part.forEach((x0, k) => { for (let y = 0; y < H; y++) for (let x = 0; x < CROP_W; x++) batch[k*H*CROP_W + y*CROP_W + x] = padded[y*W + x0 + x] / 255; });
    const out = await session.run({ windows: new ort.Tensor("float32", batch, [part.length, 1, H, CROP_W]) });
    [, ch, cw] = out.cam.dims; logit.push(...out.logit.data);
    for (let k = 0; k < part.length; k++) cams.push(Array.from(out.cam.data.subarray(k*ch*cw, (k+1)*ch*cw)));
  } } catch (e) { line.delete(); throw e; }
  let mean = 0; for (const l of logit) mean += 1 / (1 + Math.exp(-l)); mean /= logit.length;
  // Heatmap: each window's CAM resized (bilinear) to 256x64, overlapping windows averaged.
  const heat = new Float32Array(H * W), cnt = new Float32Array(H * W);
  xs.forEach((x0, k) => {
    const src = cv.matFromArray(ch, cw, cv.CV_32F, cams[k]), dst = new cv.Mat();
    cv.resize(src, dst, new cv.Size(CROP_W, H), 0, 0, cv.INTER_LINEAR);
    for (let y = 0; y < H; y++) for (let x = 0; x < CROP_W; x++) { heat[y*W + x0 + x] += dst.data32F[y*CROP_W + x]; cnt[y*W + x0 + x] += 1; }
    src.delete(); dst.delete();
  });
  let mx = 0; for (let i = 0; i < heat.length; i++) { heat[i] /= Math.max(cnt[i], 1); if (i % W < lw && heat[i] > mx) mx = heat[i]; }
  const img = new Uint8Array(line.data); line.delete();
  return { score: mean, img, heat, lw, W, mx };
}

// lines.stroke_sharpness: how steep the stroke edges of a 64 px line are, as a share of its ink depth (75% point). Out of
// focus pages of real people looked like AI to the page model, so below min_sharpness a page is never flagged.
function strokeSharpness(d, w, h = H) {
  const hist = new Uint32Array(256); for (const v of d) hist[v]++;
  const pos = (d.length - 1) * 0.02, lo = Math.floor(pos), kth = i => { let c = 0; for (let v = 0; v < 256; v++) { c += hist[v]; if (c > i) return v; } return 255; };
  const p2 = kth(lo) + (kth(Math.min(lo + 1, d.length - 1)) - kth(lo)) * (pos - lo), depth = 255 - p2; if (depth < 20 || w < 3) return null;
  const lim = 255 - 0.3 * depth, near = new Uint8Array(d.length), steep = [];
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (d[y*w + x] < lim) for (let b = Math.max(y - 1, 0); b <= Math.min(y + 1, h - 1); b++) for (let a = Math.max(x - 1, 0); a <= Math.min(x + 1, w - 1); a++) near[b*w + a] = 1;
  for (let y = 1; y < h; y++) for (let x = 1; x < w; x++) if (near[y*w + x]) { const v = d[y*w + x]; steep.push(Math.hypot(v - d[y*w + x - 1], v - d[(y - 1)*w + x])); }
  return steep.length ? percentile(Float64Array.from(steep).sort(), 75) / depth : null;
}
const pageSharpness = rs => { const v = rs.map(r => strokeSharpness(r.img, r.lw)).filter(s => s !== null); return v.length ? median(v) : null; };

// scripts/v18_page_softness.py: how soft the whole page is, before anything is cut, in pixels of a 1,024-pixel page; null: cannot measure.
// SWITCHED OFF: used only when the model's .json brings "page_softness": { coefficients, line }. The live model has none.
function pageSoftness(cv, gray, coef) {
  const Z = new Set(), M = m => { Z.add(m); return m; }, F = cv.CV_32F, one = new cv.Size(0, 0), sq = n => M(cv.Mat.ones(n, n, cv.CV_8U)), odd = v => Math.floor(v) | 1, med = v => { const s = Float64Array.from(v).sort(), n = s.length; return n % 2 ? s[n >> 1] : (s[n / 2 - 1] + s[n / 2]) / 2; };
  try {
    if (Math.min(gray.rows, gray.cols) < 64) return null;
    const k = 1600 / Math.max(gray.rows, gray.cols); let g8 = gray; if (k < 1) { g8 = M(new cv.Mat()); cv.resize(gray, g8, new cv.Size(pyRound(gray.cols * k), pyRound(gray.rows * k)), 0, 0, cv.INTER_AREA); }
    const big = Math.max(g8.rows, g8.cols), u = 1024 / big, s8 = M(new cv.Mat()), wide = g8.cols, all = g8.rows * wide; cv.GaussianBlur(g8, s8, one, .6);
    const d = M(new cv.Mat()), n = odd(30 / 1600 * big), c8 = M(new cv.Mat()); cv.morphologyEx(s8, c8, cv.MORPH_CLOSE, sq(n)); cv.subtract(c8, s8, c8); c8.convertTo(d, F);
    const w = odd(80 / 1600 * big), a = M(new cv.Mat()), b = M(new cv.Mat()), dd = M(new cv.Mat()); cv.multiply(d, d, dd); cv.boxFilter(d, a, -1, new cv.Size(w, w)); cv.boxFilter(dd, b, -1, new cv.Size(w, w));
    const D0 = d.data32F.slice(), A = a.data32F.slice(), B = b.data32F.slice(), hist = new Uint32Array(256);          // copies: a view dies when OpenCV needs more memory
    for (let i = 0; i < all; i++) { if (!(A[i] * A[i] < .45 * (B[i] + 1))) D0[i] = 0; else if (D0[i] > 12) hist[D0[i]]++; }
    const dark = hist.reduce((s, v) => s + v, 0); if (dark < 200) return null;
    let top = 0; for (let left = Math.floor(.9 * (dark - 1)); left >= hist[top]; top++) left -= hist[top];          // the 90% point; whole grey levels
    // from here on only the part with writing, and 20 pixels around it: the same numbers in less time
    let x0 = wide, x1 = -1, y0 = -1, y1 = 0; for (let i = 0; i < all; i++) if (D0[i] > .5 * top) { const x = i % wide, y = (i - x) / wide; if (y0 < 0) y0 = y; y1 = y; if (x < x0) x0 = x; if (x > x1) x1 = x; }
    x0 = Math.max(0, x0 - 20); y0 = Math.max(0, y0 - 20); const cols = Math.min(wide, x1 + 21) - x0, rows = Math.min(all / wide, y1 + 21) - y0, N = rows * cols, D = new Float32Array(N); for (let y = 0; y < rows; y++) D.set(D0.subarray((y + y0) * wide + x0, (y + y0) * wide + x0 + cols), y * cols);
    const part = M(s8.roi(new cv.Rect(x0, y0, cols, rows))), g = M(new cv.Mat()), dp = M(new cv.Mat(rows, cols, F)); part.convertTo(g, F); dp.data32F.set(D);
    const sobel = m => { const x = M(new cv.Mat()), y = M(new cv.Mat()); cv.Sobel(m, x, F, 1, 0, 3, .125); cv.Sobel(m, y, F, 0, 1, 3, .125); return [x.data32F.slice(), y.data32F.slice()]; };
    const [gx, gy] = sobel(g), G = M(new cv.Mat(g.rows, g.cols, F)), Gd = M(new cv.Mat()), P = M(new cv.Mat()), three = sq(3), ink = M(new cv.Mat(g.rows, g.cols, cv.CV_8U)), wid = M(new cv.Mat()), wd = M(new cv.Mat());
    const q = new Float32Array(N), on = new Uint8Array(N); for (let i = 0; i < N; i++) { q[i] = Math.sqrt(gx[i] * gx[i] + gy[i] * gy[i]); on[i] = D[i] > .5 * top ? 1 : 0; } G.data32F.set(q); ink.data.set(on);
    cv.dilate(G, Gd, three); cv.dilate(dp, P, sq(7)); cv.distanceTransform(ink, wid, cv.DIST_L2, 3); cv.dilate(wid, wd, three);
    const at = [], ridge = [], p = P.data32F.slice(), m = Gd.data32F.slice(), W = wid.data32F.slice(), V = wd.data32F.slice(); for (let i = 0; i < N; i++) { if (q[i] > 2 && p[i] > .5 * top && q[i] >= m[i] - 1e-4) at.push(i); if (W[i] > 0 && W[i] >= V[i] - 1e-4) ridge.push(W[i]); }
    if (at.length < 300 || !ridge.length) return null;
    // exactly 45 degrees lies on the border of two directions; NumPy rounds it down (44.999996), so the same here
    const six = Array.from({ length: 6 }, () => [[], [], []]), way = at.map(i => gx[i] === gy[i] && gx[i] > 0 ? 1 : pyRound(((Math.atan2(gy[i], gx[i]) * 180 / Math.PI) % 180 + 180) % 180 / 30) % 6); at.forEach((i, j) => six[way[j]][0].push(q[i] / p[i]));
    // Gaussian blur and slope in one step, and only at the points that are needed
    const I = g.data32F.slice(), mirror = (v, n) => v < 0 ? -v : v >= n ? 2 * n - 2 - v : v;
    [1.5, 3].forEach((sd, r) => {
      const h = Math.round(sd * 4), K = Array.from({ length: 2 * h + 1 }, (_, i) => Math.exp(-((i - h) ** 2) / (2 * sd * sd))), sum = K.reduce((a, v) => a + v), at0 = i => (K[i] ?? 0) / sum, R = h + 1, n = 2 * R + 1;
      const slope = Float64Array.from({ length: n }, (_, i) => at0(i - 2) - at0(i)), even = Float64Array.from({ length: n }, (_, i) => at0(i - 2) + 2 * at0(i - 1) + at0(i));
      at.forEach((i, j) => {
        const x = i % cols, y = (i - x) / cols, inside = x >= R && x + R < cols; let hx = 0, hy = 0;
        for (let b = 0; b < n; b++) { const row = mirror(y + b - R, rows) * cols; let dx = 0, sx = 0; for (let a = 0; a < n; a++) { const v = I[row + (inside ? x + a - R : mirror(x + a - R, cols))]; dx += slope[a] * v; sx += even[a] * v; } hx += even[b] * dx; hy += slope[b] * sx; }
        six[way[j]][r + 1].push(Math.sqrt(hx * hx + hy * hy) / 8 / q[i]);
      });
    });
    let best = null; for (const v of six) if (v[0].length >= 40) { const o = v.map(med); if (!best || o[0] < best[0]) best = o; }
    if (!best) return null;
    const x = [best[0] / u, best[1], best[2], Math.max(med(ridge) * 2 * u, .3)].map(Math.log), f = [1, ...x]; for (let i = 0; i < 4; i++) for (let j = i; j < 4; j++) f.push(x[i] * x[j]);
    return Math.exp(Math.min(Math.log(4), Math.max(Math.log(.2), f.reduce((s, v, i) => s + v * coef[i], 0))));
  } finally { Z.forEach(z => z.delete()); }
}

function jet(v) { // ~ cv2.COLORMAP_JET
  const r = Math.min(Math.max(1.5 - Math.abs(4*v - 3), 0), 1), g = Math.min(Math.max(1.5 - Math.abs(4*v - 2), 0), 1), b = Math.min(Math.max(1.5 - Math.abs(4*v - 1), 0), 1);
  return [r*255, g*255, b*255];
}

function drawLine(res) {
  const c = document.createElement("canvas"); c.width = res.lw; c.height = H;
  const ctx = c.getContext("2d"), im = ctx.createImageData(res.lw, H);
  for (let y = 0; y < H; y++) for (let x = 0; x < res.lw; x++) {
    const g = res.img[y*res.lw + x], v = res.mx > 0 ? res.heat[y*res.W + x] / res.mx : 0, [r, gg, b] = jet(v), o = (y*res.lw + x) * 4;
    im.data[o] = 0.6*g + 0.4*r; im.data[o+1] = 0.6*g + 0.4*gg; im.data[o+2] = 0.6*g + 0.4*b; im.data[o+3] = 255;
  }
  ctx.putImageData(im, 0, 0); return c;
}

// ---- PDF support -----------------------------------------------------------------------
const PDFJS = new URL("vendor/pdfjs/", document.baseURI).href;
const PDF_DPI = 200, MAX_SCORED_PAGES = 5, MAX_PAGE_PX = 20e6, MAX_READ_PAGES = 300;
// Fonts that imitate handwriting. Real pen or tablet ink is stored as strokes or pictures,
// never as text in one of these fonts, so finding one shows that the text was typed.
const HAND_FONTS = ["caveat", "architectsdaughter", "coveredbyyourgrace", "dancingscript", "gloriahallelujah", "handlee",
  "homemadeapple", "indieflower", "kalam", "nanumpen", "nanumbrush", "patrickhand", "reeniebeanie", "shadowsintolight",
  "permanentmarker", "rocksalt", "nothingyoucoulddo", "justanotherhand", "justmeagaindownhere", "waitingforthesunrise",
  "gochihand", "neucha", "sueellenfrancisco", "schoolbell", "overtherainbow", "cedarvillecursive", "labelleaurore",
  "zeyada", "mrssaintdelafield", "herrvonmuellerhoff", "marckscript", "badscript", "satisfy", "sacramento", "greatvibes",
  "allura", "pacifico", "virgil", "excalifont", "gaegu", "himelody", "swankyandmoomoo", "delius", "kristi", "sedgwickave",
  "nanumpenscript", "segoeprint", "segoescript", "inkfree", "bradleyhand", "lucidahandwriting", "noteworthy",
  "markerfelt", "chalkduster", "snellroundhand", "freestylescript", "mistral", "caveatbrush", "bradleyhanditc", "comingsoon", "craftygirls", "walterturncoat"];
// The whole family name has to match, not a part of it: "Kristiansand" is not "Kristi".
function fontKey(n) {
  let k = n.replace(/^[A-Z]{6}\+/, "").toLowerCase().replace(/[^a-z0-9]/g, ""), before;
  do { before = k; k = k.replace(/(regular|normal|book|thin|extralight|light|medium|semibold|demibold|extrabold|bold|black|heavy|wide|italic|oblique|roman|variablefontwght|variable|wght|std|mt|ps)$/, ""); } while (k !== before && k);
  return k || before;
}
const isHandFont = n => HAND_FONTS.includes(fontKey(n));

let pdfLib = null;
async function getPdf() {
  if (!pdfLib) { pdfLib = await import(PDFJS + "pdf.min.mjs"); pdfLib.GlobalWorkerOptions.workerSrc = PDFJS + "pdf.worker.min.mjs"; }
  return pdfLib;
}

// What one page draws: visible text per font, the tilt of every piece of handwriting-font text, how
// much of the page is covered by pictures, and how many pen-like strokes there are. Invisible text
// (mode 3, the OCR layer scanners add), text off the page and comments are skipped.
const mul = (m, n) => [m[0]*n[0] + m[2]*n[1], m[1]*n[0] + m[3]*n[1], m[0]*n[2] + m[2]*n[3], m[1]*n[2] + m[3]*n[3], m[0]*n[4] + m[2]*n[5] + m[4], m[1]*n[4] + m[3]*n[5] + m[5]];
// Slanted or curved path pieces: pens and drawings make them, ruled lines and table borders don't.
function penLike([ops, xy], O) {
  let n = 0, i = 0, x = 0, y = 0;
  for (const op of ops || []) {
    if (op === O.moveTo) { x = xy[i]; y = xy[i + 1]; i += 2; }
    else if (op === O.lineTo) { if (Math.abs(xy[i] - x) > 0.3 && Math.abs(xy[i + 1] - y) > 0.3) n++; x = xy[i]; y = xy[i + 1]; i += 2; }
    else if (op === O.curveTo) { n++; x = xy[i + 4]; y = xy[i + 5]; i += 6; }
    else if (op === O.curveTo2 || op === O.curveTo3) { n++; x = xy[i + 2]; y = xy[i + 3]; i += 4; }
    else if (op === O.rectangle) i += 4;
  }
  return n;
}
const six = a => a.length === 6 ? a : a[0];
async function readPage(lib, page) {
  const ops = await page.getOperatorList({ annotationMode: lib.AnnotationMode.DISABLE }), O = lib.OPS, ID = [1, 0, 0, 1, 0, 0];
  const out = { used: new Map(), tilts: [], hand: 0, picture: 0, strokes: 0, ink: 0 }, stack = [], [x0, y0, x1, y1] = page.view, area = Math.max(1, (x1 - x0) * (y1 - y0));
  const pictures = new Set([O.paintImageXObject, O.paintInlineImageXObject, O.paintImageMaskXObject]);
  let st = { font: null, mode: 0, ctm: ID }, tm = ID;
  const nameOf = id => { try { const f = (id.startsWith("g_") ? page.commonObjs : page.objs).get(id); return (f && f.name) || id; } catch { return id; } };
  ops.fnArray.forEach((fn, i) => {
    const a = ops.argsArray[i];
    if (fn === O.save) stack.push({ ...st });
    else if (fn === O.paintFormXObjectBegin) { stack.push({ ...st }); if (a[0]) st.ctm = mul(st.ctm, a[0]); }
    else if (fn === O.restore || fn === O.paintFormXObjectEnd) st = stack.pop() || st;
    else if (fn === O.transform) st.ctm = mul(st.ctm, six(a));
    else if (fn === O.beginText) tm = ID;
    else if (fn === O.setTextMatrix) tm = six(a);
    else if (fn === O.moveText || fn === O.setLeadingMoveText) tm = mul(tm, [1, 0, 0, 1, a[0], a[1]]);
    else if (fn === O.setFont) st.font = a[0];
    else if (fn === O.setGState) { for (const [k, v] of a[0]) if (k === "Font") st.font = v[0]; }
    else if (fn === O.setTextRenderingMode) st.mode = a[0];
    else if (pictures.has(fn)) out.picture += Math.abs(st.ctm[0] * st.ctm[3] - st.ctm[1] * st.ctm[2]) / area;
    else if (fn === O.constructPath) out.strokes += penLike(a, O);
    else if (fn === O.showText && st.font && st.mode !== 3 && st.mode !== 7) {
      const n = a[0].filter(g => g && typeof g === "object" && (g.unicode || "").trim()).length, m = mul(st.ctm, tm);
      if (!n || m[4] < x0 - 20 || m[4] > x1 || m[5] < y0 - 20 || m[5] > y1 + 20) return;
      const nm = nameOf(st.font); out.used.set(nm, (out.used.get(nm) || 0) + n);
      if (isHandFont(nm)) { out.hand += n; out.tilts.push(Math.atan2(m[1], m[0]) * 180 / Math.PI); }
    }
  });
  // Apple Pencil and other markup tools save handwriting as annotations, outside the page's own content.
  out.ink = (await page.getAnnotations()).filter(a => ["Ink", "Stamp"].includes(a.subtype)).length;
  return out;
}
// A page is called "typed in a handwriting font" only when that text is the writing on it. A heading,
// a signature or a teacher's worksheet filled in by hand must never decide the verdict. So one pen annotation,
// a picture, or a dozen pen-like strokes is enough to hold back; strokes alone don't count when a program also
// faked the wobble of a hand, because nobody does that to a worksheet.
const isFontPage = (p, faked) => p.hand >= 100 && !p.ink && p.picture < 0.03 && (p.strokes < 12 || faked);

// Programs that fake handwriting tilt each line by a different random fraction of a degree. Word
// processors place typed text level, or all at one angle, so tilts are compared with their median;
// rounding inside a file moves them by less than 0.1 degrees.
function fakedWobble(tilts) {
  const t = tilts.map(v => v - 90 * Math.round(v / 90)).sort((a, b) => a - b), n = t.length; if (n < 6) return null;
  const med = t[n >> 1], at = q => t[Math.min(n - 1, Math.floor(q * n))], spread = at(0.9) - at(0.1);
  const kinds = new Set(t.map(v => v.toFixed(2))).size, moved = t.filter(v => Math.abs(v - med) > 0.05).length;
  return spread >= 0.25 && spread < 10 && kinds >= Math.min(12, 0.5 * n) && moved >= 0.6 * n ? { lines: n, range: at(0.95) - at(0.05) } : null;
}
// Only the "made with" fields are read, and only names that cannot be a person, school or scanner.
const AI_TOOL = /\bchatgpt\b|\bopenai\b|\banthropic\b|\bclaude(\.ai| code| ai)\b|\bgoogle gemini\b|\b(microsoft|github) copilot\b|\bmidjourney\b|\bdall[-\u00b7]e\b|\bstable diffusion\b/i;
const CODE_TOOL = /reportlab|pymupdf|\bfpdf|jspdf|pdfmake|weasyprint|\bborb\b|matplotlib/i;
// Standard label (IPTC, also used in C2PA Content Credentials) that image generators write into files.
const AI_LABEL = "digitalsourcetype/trainedAlgorithmicMedia";
// "yes": every source label in the file says AI. "part": another part carries a different label, such as a camera's,
// so the AI label may belong to a sticker or an edit and must not decide the verdict.
async function saysAiMade(file) {
  const text = new TextDecoder("latin1").decode(await file.arrayBuffer()); if (!text.includes(AI_LABEL)) return "";
  return new Set([...text.matchAll(/digitalsourcetype\/(\w+)/g)].map(m => m[1])).size > 1 ? "part" : "yes";
}

async function renderPage(job, page, dpi = PDF_DPI) {
  // A page can claim to be any size, so cap the pixels: a hostile PDF must not eat all the memory.
  const one = page.getViewport({ scale: 1 }), scale = Math.min(dpi / 72, Math.sqrt(MAX_PAGE_PX / (one.width * one.height)));
  const vp = page.getViewport({ scale }), c = document.createElement("canvas");
  c.width = Math.floor(vp.width); c.height = Math.floor(vp.height);
  const ctx = c.getContext("2d"); ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, c.width, c.height);
  job.render = page.render({ canvasContext: ctx, viewport: vp }); await orCancel(job, job.render.promise); return c;
}

// ---- Progress and time left ------------------------------------------------------------
// Time left = work left x how fast this device has been. Speeds are measured while working
// and remembered, so the first estimate on the next file is already close.
const speed = Object.assign({ mp: 1300, win: 45 }, (() => { try { return JSON.parse(localStorage.getItem("hwsd-speed")) || {}; } catch { return {}; } })());
const learn = (k, v) => { speed[k] = 0.8 * speed[k] + 0.2 * v; try { localStorage.setItem("hwsd-speed", JSON.stringify(speed)); } catch {} };
const clock = ms => { const s = Math.ceil(ms / 1000); return s <= 1 ? "Almost done" : s < 60 ? `About ${s} seconds left` : `About ${Math.floor(s / 60)} min ${String(s % 60).padStart(2, "0")} s left`; };
const breathe = () => new Promise(r => setTimeout(r, 0));
let shown = 0;
// `next` = how long the coming step should take. The bar glides there by itself (CSS), so it
// keeps moving while the page is busy computing.
async function progress(text, doneMs, leftMs, next = 0) {
  $("status").textContent = text; $("eta").textContent = leftMs == null ? "Starting…" : clock(leftMs);
  const total = doneMs + (leftMs || 1), to = Math.max(shown, Math.min(1, (doneMs + next) / total)), f = $("fill");
  f.style.transition = `transform ${Math.max(150, next)}ms linear`; f.style.transform = `scaleX(${to})`;
  shown = Math.max(shown, Math.min(1, doneMs / total)); $("track").setAttribute("aria-valuenow", Math.round(shown * 100));
  await new Promise(r => { let k = 0; const go = () => k++ || r(); requestAnimationFrame(() => setTimeout(go, 0)); setTimeout(go, 60); }); // let it paint
}
class Cancelled extends Error {}
const orCancel = (job, promise) => Promise.race([promise, job.aborted]);   // Cancel works even inside a slow step

// ---- Models: the page model starts downloading at once, the line model only when a line is checked --
async function download(url, dl) {
  const res = await fetch(url); if (!res.ok) throw new Error("the model could not be downloaded");
  const parts = [], rd = res.body.getReader(); dl.t0 = performance.now();
  if (!res.headers.get("content-encoding")) dl.total = +res.headers.get("content-length") || dl.total;
  for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); dl.got += value.length; }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}
function load(which) {
  const m = MODELS[which]; if (m.loading) return; m.loading = true; m.error = null; m.dl = { got: 0, total: 44.8e6, t0: performance.now() };
  (async () => {
    ort.env.wasm.numThreads = 1; ort.env.wasm.wasmPaths = new URL("vendor/ort/", document.baseURI).href;
    const [meta, bytes] = await Promise.all([fetch(WEIGHTS + m.file + ".json").then(r => r.json()), download(WEIGHTS + m.file + ".onnx", m.dl), getCv()]);
    m.threshold = meta.page_threshold ?? meta.threshold_1pct_fpr_from_val; m.lineMark = meta.line_mark ?? m.threshold; m.rescue = !!meta.rescue; m.minSharp = meta.min_sharpness ?? 0; m.level = !!meta.level; m.realHoles = !!meta.real_holes; m.paper = !!meta.paper; m.softness = meta.page_softness ?? null;
    m.session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  })().catch(e => { m.error = e; m.loading = false; console.error(e); });
}
load("page");
async function useModel(job, which) {
  const m = MODELS[which]; if (!m.session) load(which);      // also retries after a failed download
  while (!m.session) {
    if (m.error) throw new Error("The detector did not load: " + m.error.message + ". Check your connection and try again.");
    if (job.cancelled) throw new Cancelled();
    const { got, total, t0 } = m.dl, ms = performance.now() - t0, left = got ? Math.max(0, total - got) * ms / got : null;
    await progress(`Downloading the ${which} detector, first time only: ${Math.min(got, total) / 1e6 | 0} of ${Math.round(total / 1e6)} MB`, ms, left);
    await new Promise(r => setTimeout(r, 200));
  }
  if (job.cancelled) throw new Cancelled();
  kind = which; session = m.session; threshold = m.threshold; lineMark = m.lineMark;
}

// A photo or scan of one line has grey paper. The model learned lines on pure white and wrongly flagged 98 of
// 5,675 real photographed lines (2 with this check), so such a line gets no verdict. Same rule as lines.on_white_paper.
function onWhitePaper(cv, gray) {
  const n = normalizeTextHeight(cv, gray); let white = 0; for (const v of n.data) if (v >= 254) white++;
  const share = white / n.data.length; n.delete(); return share >= 0.25;
}

// ---- Checking pages ---------------------------------------------------------------------
function findLines(cv, cnv, job) {
  const rgba = cv.matFromImageData(cnv.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, cnv.width, cnv.height)), gray = new cv.Mat();
  cv.cvtColor(rgba, gray, cv.COLOR_RGBA2GRAY); rgba.delete();
  const oneLine = kind === "line";
  if (oneLine && gray.cols / gray.rows > 250) { gray.delete(); throw new Error("This image is too long and thin to be a line of handwriting."); }
  let lo = 255, hi = 0; for (const v of gray.data) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const blank = hi - lo < 25; job.photoLine = !blank && oneLine && !onWhitePaper(cv, gray);
  const soft = MODELS.page.softness, how = soft && !blank && !oneLine ? pageSoftness(cv, gray, soft.coefficients) : null; job.tooSoft = how !== null && how > soft.line;
  const lines = blank || job.photoLine || job.tooSoft ? [] : oneLine ? [gray.clone()] : pageLines(cv, gray);          // blank paper has no lines
  gray.delete(); return lines;
}

// getCanvas(i) gives page i; count pages in total. Returns [{ name, canvas, results, score }].
async function scorePages(job, count, getCanvas, which = "page") {
  await useModel(job, which); shown = 0;
  const cv = await getCv(), t0 = performance.now(), pages = []; let winDone = 0, winTotal = 0, avgMp = 3.7;
  const spent = () => performance.now() - t0, stop = () => { if (job.cancelled) throw new Cancelled(); };
  const name = i => count > 1 ? `page ${i + 1} of ${count}` : "the page";
  try {
    for (let i = 0; i < count; i++) {
      const canvas = await getCanvas(i); stop(); if (i === 0) showPage({ canvas, results: [] });
      avgMp = canvas.width * canvas.height / 1e6; const step = avgMp * speed.mp, perPage = i ? winTotal / i : 70;
      await progress(`Finding the lines on ${name(i)}`, spent(), step * (count - i) + (winTotal + perPage * (count - i)) * speed.win, step); stop();
      const t = performance.now(), lines = findLines(cv, canvas, job); learn("mp", (performance.now() - t) / avgMp);
      winTotal += lines.reduce((a, l) => a + windowsIn(l.cols), 0); pages.push({ name: `Page ${i + 1}`, canvas, lines, results: [], tooSoft: job.tooSoft });
    }
    for (const [i, p] of pages.entries()) for (const [k, ln] of p.lines.entries()) {
      const n = windowsIn(ln.cols), t = performance.now();
      await progress(`Checking line ${k + 1} of ${p.lines.length} on ${name(i)}`, spent(), (winTotal - winDone) * speed.win, n * speed.win); stop();
      const r = await scoreLine(cv, ln, stop); learn("win", (performance.now() - t) / n); r.corners = ln.corners; p.results.push(r); winDone += n; stop();
    }
  } finally { pages.forEach(p => { (p.lines || []).forEach(l => l.delete()); delete p.lines; }); }
  const enough = pages.filter(p => p.results.length >= (which === "page" ? MIN_LINES : 1));   // too little handwriting: no score
  enough.forEach(p => { p.score = p.results.reduce((a, r) => a + r.score, 0) / p.results.length; if (which === "page") p.sharp = pageSharpness(p.results); });
  const soft = p => which === "page" && p.score >= threshold && p.sharp !== null && p.sharp < MODELS.page.minSharp, found = enough.filter(p => !soft(p));
  job.blurred = pages.filter(p => p.tooSoft || enough.includes(p) && soft(p)).map(p => p.name); last = { sharp: enough.map(p => p.sharp) };   // a flag on a blurred page is withheld
  job.short = !enough.length && pages.some(p => p.results.length);
  return found;
}

async function checkImage(job, file) {
  const labelled = await saysAiMade(file), url = URL.createObjectURL(file), img = new Image(); img.src = url;
  try { await img.decode(); } catch { throw new Error("This browser can't open that image. Save it as a JPG or PNG and try again."); } finally { URL.revokeObjectURL(url); }
  if (img.naturalWidth * img.naturalHeight > MAX_IMAGE_PX) throw new Error("This image is too large to check here. Resize it to under 60 megapixels.");
  const c = document.createElement("canvas"); c.width = img.naturalWidth; c.height = img.naturalHeight;
  const ctx = c.getContext("2d", { willReadFrequently: true }); ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, c.width, c.height); ctx.drawImage(img, 0, 0);   // white behind transparent ink
  if (job.cancelled) throw new Cancelled();
  if (labelled === "yes") { showPage({ canvas: c, results: [] }); return showLabel(file.name); }
  const pages = await scorePages(job, 1, async () => c, c.width / c.height > 4 && c.height <= 200 ? "line" : "page");   // short and wide = already one line
  if (job.photoLine) {
    headline(file.name, "Can't judge a photo of one line", "mid", "The paper isn't pure white, so this is a photo or scan. On those, the line check wrongly flags some real writers.", "Use the original digital file if there is one. Otherwise compare the writing with other work by the same person.");
    $("meter").hidden = true; reasons([]); return facts([]);
  }
  showScores(file.name, pages, null, job, labelled ? ["Part of this file is labelled as AI-generated, another part is not. The label doesn't say which part."] : []);
}

async function checkPdf(job, file) {
  await progress("Opening the PDF", 0, null);
  const lib = await getPdf(), task = lib.getDocument({ data: new Uint8Array(await file.arrayBuffer()), isEvalSupported: false,
    standardFontDataUrl: PDFJS + "standard_fonts/", cMapUrl: PDFJS + "cmaps/", cMapPacked: true });
  try {
    let doc; try { doc = await orCancel(job, task.promise); } catch (e) { if (e instanceof Cancelled) throw e; throw new Error(e.name === "PasswordException" ? "This PDF has a password. Remove the password and try again." : "This file could not be read as a PDF. It may be damaged."); }
    const N = doc.numPages, R = Math.min(N, MAX_READ_PAGES), t0 = performance.now(), read = [];
    const info = (await doc.getMetadata().catch(() => null))?.info || {}, tool = [info.Creator, info.Producer].filter(v => typeof v === "string" && v.trim()).map(v => v.trim().slice(0, 80)).filter(v => !/^(anonymous|unspecified|unknown)$/i.test(v));
    showPage({ canvas: await renderPage(job, await doc.getPage(1), 110), results: [] });
    for (let i = 1; i <= R; i++) {
      const ms = performance.now() - t0; await progress(`Checking the text on page ${i} of ${R}`, ms, i > 1 ? ms / (i - 1) * (R - i + 1) : null);
      if (job.cancelled) throw new Cancelled();
      read.push({ i, ...await orCancel(job, readPage(lib, await doc.getPage(i))) });
    }
    const faked = !!fakedWobble(read.flatMap(p => p.tilts)), fontPages = read.filter(p => isFontPage(p, faked));
    if (fontPages.length) return showFonts(file.name, fontPages, N, tool);
    // Anything weaker is shown as a note beside the stroke check, never as the verdict.
    const notes = [], small = read.reduce((a, p) => a + p.hand, 0), named = tool.find(t => AI_TOOL.test(t));
    if (small) notes.push(`${small} characters use a handwriting font, for example a heading, a worksheet question or a signature. That says nothing about the rest of the page.`);
    if (named) notes.push(`The file says it was made with ${named}. That can describe the PDF and not the writing in it.`);
    if (await saysAiMade(file)) notes.push("A picture inside this PDF is labelled as AI-generated. The label doesn't say which picture.");
    const n = Math.min(N, MAX_SCORED_PAGES), typed = read.reduce((a, p) => a + [...p.used.values()].reduce((x, y) => x + y, 0), 0);
    showScores(file.name, await scorePages(job, n, async i => renderPage(job, await doc.getPage(i + 1))), { N, typed }, job, notes);
  } finally { job.render?.cancel(); task.destroy(); }
}

// ---- Showing things -----------------------------------------------------------------------
// Pages have no "unclear" band: a real page may score right up to the threshold (highest so far 0.63).
const levelOf = s => s >= threshold ? "ai" : kind === "line" && s >= threshold / 2 ? "mid" : "";
const lineLevel = s => kind === "line" ? levelOf(s) : s >= lineMark ? "ai" : "";
const wordFor = s => ({ ai: "Looks generated", mid: "Unclear", "": "Nothing found" })[lineLevel(s)];
const FEW = 6, MAX_IMAGE_PX = 60e6, MAX_BYTES = 150e6; let current = null;
function setState(st) {
  document.body.className = st; $("start").hidden = st !== "idle"; $("work").hidden = st !== "busy"; $("result").hidden = st !== "done";
  if (st !== "idle") { const p = document.querySelector(".panel"), y = p.getBoundingClientRect().top; if (y < 0 || y > innerHeight - 120) requestAnimationFrame(() => p.scrollIntoView({ block: "start" })); }
  $("drop").hidden = st !== "idle"; $("page").hidden = st === "idle"; if (st !== "done") { $("linesBox").hidden = true; $("tabs").hidden = true; }
}
function showPage(p) {
  const box = $("page"), ns = "http://www.w3.org/2000/svg", svg = document.createElementNS(ns, "svg"); current = p;
  svg.setAttribute("viewBox", `0 0 ${p.canvas.width} ${p.canvas.height}`); svg.setAttribute("aria-hidden", "true");
  p.results.forEach((r, i) => { if (!r.corners) return; const g = document.createElementNS(ns, "polygon"); g.setAttribute("points", r.corners.map(c => c.map(v => v.toFixed(1)).join(",")).join(" ")); g.setAttribute("class", lineLevel(r.score)); g.dataset.i = i; g.onclick = () => pick(i, true); svg.append(g); });
  box.replaceChildren(p.canvas, svg);
}
function pick(i, jump) {
  if (jump && ![...$("lines").children].some(e => +e.dataset.i === i)) drawLines(true);
  document.querySelectorAll("#page polygon, .ln").forEach(e => e.classList.toggle("on", +e.dataset.i === i));
  if (jump) [...$("lines").children].find(e => +e.dataset.i === i)?.scrollIntoView({ block: "center" });
}
function drawLines(all) {
  const rs = current.results, order = rs.map((r, i) => i); if (!all) order.sort((a, b) => rs[b].score - rs[a].score); const list = all ? order : order.slice(0, FEW);
  $("linesTitle").textContent = all || rs.length <= FEW ? (rs.length === 1 ? "The line that was checked" : "Every line, top to bottom") : `The ${FEW} highest-scoring lines`;
  if (rs.length <= FEW) list.sort((a, b) => a - b);
  $("lines").replaceChildren(...list.map(i => {
    const d = document.createElement("div"), a = document.createElement("span"), b = document.createElement("span"); d.className = "ln"; d.dataset.i = i;
    a.textContent = `Line ${i + 1}`; b.textContent = `${wordFor(rs[i].score)}, ${rs[i].score.toFixed(2)}`; b.className = lineLevel(rs[i].score);
    d.append(a, drawLine(rs[i]), b); d.onmouseenter = () => pick(i); return d;
  }));
  $("more").hidden = rs.length <= FEW; $("more").textContent = all ? `Show only the ${FEW} highest` : `Show all ${rs.length} lines`; $("more").onclick = () => drawLines(!all); $("linesBox").hidden = false;
}
function facts(rows) { $("facts").replaceChildren(...rows.flatMap(([k, v]) => { const t = document.createElement("dt"), d = document.createElement("dd"); t.textContent = k; d.textContent = v; return [t, d]; })); }
function headline(name, text, cls, why, advice) {
  setState("done"); $("rname").textContent = name; $("vlabel").textContent = text; $("vlabel").className = "verdict " + cls; $("vtext").textContent = why; $("advice").textContent = advice; $("vlabel").focus({ preventScroll: true });
}
const span = ps => { const out = []; for (const p of ps) { const l = out[out.length - 1]; if (l && l[1] === p - 1) l[1] = p; else out.push([p, p]); } return out.map(([a, b]) => a === b ? a : `${a} to ${b}`).join(", "); };

const reasons = (list, soft) => $("why").replaceChildren(...list.map(t => { const li = document.createElement("li"); li.textContent = t; if (soft) li.className = "soft"; return li; }));
// Three levels of evidence about who made pages that are typed in a handwriting font.
function showFonts(name, fontPages, N, tool) {
  const fonts = new Set(), pages = fontPages.map(p => p.i), chars = fontPages.reduce((a, p) => a + p.hand, 0), all = pages.length === N;
  fontPages.forEach(p => { for (const f of p.used.keys()) if (isHandFont(f)) fonts.add(f.replace(/^[A-Z]{6}\+/, "")); });
  const wobble = fakedWobble(fontPages.flatMap(p => p.tilts)), named = tool.find(t => AI_TOOL.test(t)), code = tool.find(t => CODE_TOOL.test(t)), these = all ? "this" : "the text on these pages";
  const why = [`Not handwritten: ${chars.toLocaleString("en")} characters are typed in the font ${[...fonts].join(", ")}. Real ink is stored as strokes or pictures.`];
  if (named) why.push(`The file names the tool that made it: ${named}.`);
  if (wobble) why.push(`Faked to look human: ${wobble.lines.toLocaleString("en")} pieces of text are tilted by different tiny amounts, across a range of ${wobble.range.toFixed(1)}°. Word processors keep typed lines level, so a program added this.`);
  if (code) why.push(`Saved with ${code}, a programming library. Scripts use it, but so do ordinary export buttons, so this alone proves nothing.`);
  if (named) headline(name, "Made with an AI tool", "ai", `The file itself says so, and the handwriting is a font.`, "A person could still have edited it afterwards, so talk to the writer before deciding anything.");
  else if (wobble) headline(name, "Likely made by AI or a script", "ai", `Nobody wrote ${these} by hand, and it was not typed in a normal word processor.`, "AI assistants such as Claude and ChatGPT can make files like this by running a script. The file can't show which AI it was, or rule out a person who used a script or a text-to-handwriting website.");
  else headline(name, "Typed in a handwriting font", "ai", `Nobody wrote ${these} by hand. Nothing in the file shows whether a person or an AI typed it.`, "Anyone can pick a handwriting font in Word, so ask the writer how they made it.");
  $("meter").hidden = true; reasons(why);
  facts([["Found on", N === 1 ? "The only page" : all ? `All ${N} pages` : `Page ${span(pages)} of ${N}`], ...(all ? [] : [["Other pages", "Not judged"]]), ["Made with", tool.length ? [...new Set(tool)].join(", ") : "Not recorded in the file"]]);
}
function showLabel(name) {
  headline(name, "Labelled as AI-generated", "ai", "The file carries the standard label that AI image generators add.", "The label could have been added or copied by someone, so treat it as strong evidence, not proof.");
  $("meter").hidden = true; reasons(["Label found: trained algorithmic media (IPTC and Content Credentials)."]); facts([]);
}
function showScores(name, pages, pdf, job, notes = []) {
  if (!pages.length && job.blurred?.length) {
    headline(name, "Too blurred to judge", "mid", "The strokes are not sharp enough. On blurred pictures the detector wrongly flagged real writers, so it gives no verdict. This is not a hint in either direction.", "Take a sharper photo in good light, or use the original file.");
    $("meter").hidden = true; reasons(notes, true); return facts([]);
  }
  if (job.blurred?.length) notes = [...notes, `Too blurred to judge, so not counted: ${job.blurred.join(", ").toLowerCase()}.`];
  if (!pages.length && job.short) {
    headline(name, "Too little handwriting to judge", "mid", "The page check needs at least 4 lines of handwriting.", "Try a page with more writing on it.");
    $("meter").hidden = true; reasons(notes, true); return facts([]);
  }
  if (!pages.length) {
    headline(name, "No handwriting found", "mid", "The page looks blank, or the writing is too faint or blurred to separate into lines.", "Try a sharper photo in even light.");
    $("meter").hidden = true; reasons(notes, true); return facts([]);
  }
  const top = pages.reduce((a, p) => p.score > a.score ? p : a), lv = levelOf(top.score), single = kind === "line";
  headline(name, { ai: "Likely AI-generated", mid: "Unclear", "": single ? "No AI signs found" : "No evidence either way" }[lv], lv,
    { ai: "The strokes look like the ones AI handwriting models produce.", mid: "Some strokes look generated, but not enough to flag it.",
      "": single ? "The strokes in this line look like real ink to the model. Some AI models still get past it." : "This does not mean a person wrote it. In two blind tests on 148 AI images from the internet, the detector caught 5, and none made with ChatGPT or Gemini." }[lv],
    lv === "ai" ? "Treat this as a reason to talk to the writer, not as proof." : single ? "Compare it with other writing by the same person." : pdf ? "Compare it with other writing by the same person." : "If it was sent as a PDF, check the original PDF. Otherwise compare it with other writing by the same person.");
  $("meter").hidden = false; reasons(notes, true); $("meter").style.setProperty("--h", (single ? threshold * 50 : threshold * 100) + "%"); $("meter").style.setProperty("--t", threshold * 100 + "%"); $("vmark").style.left = `clamp(2px, ${top.score * 100}%, calc(100% - 2px))`;
  const rows = [["Score", `${top.score.toFixed(3)} (flagged from ${threshold.toFixed(3)})`], ["Lines checked", pages.reduce((a, p) => a + p.results.length, 0)]];
  if (pdf) { if (pdf.N > 1) rows.push(["Pages checked", pdf.N > pages.length ? `${job.blurred?.length ? "" : "First "}${pages.length} of ${pdf.N}` : `All ${pdf.N}`], ["Highest page", top.name]); if (!notes.length) rows.push(["Fonts", "No known handwriting font"]); if (pdf.typed > 50) rows.push(["Note", "Typed text on the page was scored too"]); }
  facts(rows);
  const open = p => { showPage(p); drawLines(false); [...$("tabs").children].forEach((b, i) => b.setAttribute("aria-pressed", pages[i] === p)); };
  $("tabs").hidden = pages.length < 2; $("tabs").replaceChildren(...pages.map(p => { const b = document.createElement("button"); b.textContent = `${p.name}: ${p.score.toFixed(2)}`; b.onclick = () => open(p); return b; }));
  open(top);
}

let job = null, last = null;
async function handle(file) {
  if (!file || job) return;
  const me = job = { cancelled: false }; me.aborted = new Promise((_, no) => { me.abort = () => no(new Cancelled()); }); me.aborted.catch(() => {}); shown = 0; $("fill").style.transition = "none"; $("fill").style.transform = "scaleX(0)"; $("page").replaceChildren(); $("wname").textContent = file.name; setState("busy");
  try {
    if (file.size > MAX_BYTES) throw new Error("This file is too large to check here. The limit is 150 MB.");
    await ((file.type === "application/pdf" || /\.pdf$/i.test(file.name)) ? checkPdf : checkImage)(me, file); }
  catch (e) {
    if (e instanceof Cancelled || me.cancelled) { setState("idle"); $("file").focus({ preventScroll: true }); }
    else { console.error(e); headline(file.name, "This file could not be checked", "mid", e.message, "Nothing was uploaded. You can try another file."); $("meter").hidden = true; reasons([]); facts([]); $("page").hidden = !$("page").childElementCount; $("drop").hidden = !$("page").hidden; }
  } finally { job = null; $("file").value = ""; $("cancel").disabled = false; }
}

$("file").addEventListener("change", e => handle(e.target.files[0]));
$("cancel").onclick = () => { if (job) { job.cancelled = true; $("cancel").disabled = true; job.abort(); } };
$("again").onclick = () => { setState("idle"); $("file").focus(); window.scrollTo(0, 0); };
$("samples").onclick = async e => {
  const b = e.target.closest("button"); if (!b || job) return;
  const r = await fetch(b.dataset.src).catch(() => null); if (!r || !r.ok) return;
  handle(new File([await r.blob()], b.dataset.src.split("/").pop(), { type: /pdf$/.test(b.dataset.src) ? "application/pdf" : "image/png" }));
};
["dragenter", "dragover"].forEach(t => addEventListener(t, e => { e.preventDefault(); $("drop").classList.add("over"); }));
["dragleave", "drop"].forEach(t => addEventListener(t, e => { e.preventDefault(); if (t === "drop" || !e.relatedTarget) $("drop").classList.remove("over"); }));
addEventListener("drop", e => handle(e.dataTransfer.files[0]));
window.hwsdDemo = { handle, ready: () => !!MODELS.page.session, last: () => last };   // used by tests
