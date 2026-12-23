"use strict";
// Port of hwsd.preprocess.pipeline + hwsd.detector.infer (Python) to the browser.
// Every constant matches the Python package so scores agree with `hwsd-detect`.
const MODEL_URL = "../src/hwsd/weights/detector_mix.onnx";
const META_URL = "../src/hwsd/weights/detector_mix.json";
const CROP_W = 256, H = 64, INK_THRESHOLD = 0.6;
let session = null, threshold = 0.5, cvReady = null;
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
      if (c && c.Mat) return c;
      // Emscripten modules are "thenable" and resolve to themselves, so `await`
      // on them never finishes. Register a callback once instead and keep polling.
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

function binarize(cv, gray) {                 // returns CV_8U: ink 0, paper 255
  const g = new cv.Mat(); cv.medianBlur(gray, g, 3);
  const k = Math.max(31, Math.floor(Math.min(g.rows, g.cols) / 40) | 1);
  const bg = new cv.Mat(), kk = rect(cv, k, k);
  cv.morphologyEx(g, bg, cv.MORPH_CLOSE, kk); kk.delete(); cv.medianBlur(bg, bg, 21);
  const ink = new cv.Mat(g.rows, g.cols, cv.CV_8U), gd = g.data, bd = bg.data, id = ink.data;
  for (let i = 0; i < gd.length; i++) id[i] = (Math.fround(gd[i]) / Math.max(bd[i], 1)) < INK_THRESHOLD ? 1 : 0;
  g.delete(); bg.delete();
  removeRules(cv, ink); dropJunk(cv, ink); dropBindingHoles(cv, ink);
  const out = new cv.Mat(ink.rows, ink.cols, cv.CV_8U), od = out.data;
  for (let i = 0; i < id.length; i++) od[i] = id[i] ? 0 : 255;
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

function cropToInk(cv, m, pad = 4) {
  let y0 = Infinity, y1 = -1, x0 = Infinity, x1 = -1; const w = m.cols, d = m.data;
  for (let y = 0; y < m.rows; y++) for (let x = 0; x < w; x++) if (d[y*w + x] < 128) { if (y < y0) y0 = y; if (y > y1) y1 = y; if (x < x0) x0 = x; if (x > x1) x1 = x; }
  if (y1 < 0) { const o = m.clone(); o.box = [0, 0, m.cols, m.rows]; return o; }
  const a = Math.max(y0 - pad, 0), b = Math.min(y1 + pad + 1, m.rows), c = Math.max(x0 - pad, 0), e = Math.min(x1 + pad + 1, m.cols);
  const r = m.roi(new cv.Rect(c, a, e - c, b - a)), o = r.clone(); r.delete(); o.box = [c, a, e - c, b - a]; return o;
}

function splitLines(cv, binary, minGap = 3, minHeight = 8) {
  const w = binary.cols, h = binary.rows, d = binary.data, thr = Math.max(1, Math.floor(0.01 * w));
  const isText = new Array(h);
  for (let y = 0; y < h; y++) { let c = 0; for (let x = 0; x < w; x++) if (d[y*w + x] < 128) c++; isText[y] = c > thr; }
  const spans = []; let start = null, gap = 0;
  for (let y = 0; y < h; y++) {
    if (isText[y]) { if (start === null) start = y; gap = 0; }
    else if (start !== null) { gap++; if (gap >= minGap) { const end = y - gap + 1; if (end - start >= minHeight) spans.push([start, end]); start = null; gap = 0; } }
  }
  if (start !== null && h - start >= minHeight) spans.push([start, h]);
  let lines = spans.map(([a, b]) => { const r = binary.roi(new cv.Rect(0, a, w, b - a)); const c = cropToInk(cv, r); c.box[1] += a; r.delete(); return c; });
  if (lines.length) {
    const hs = lines.map(l => l.rows).sort((p, q) => p - q), n = hs.length;
    const med = n % 2 ? hs[(n - 1) / 2] : (hs[n/2 - 1] + hs[n/2]) / 2;
    const kept = [];
    for (const l of lines) { if (l.rows >= 0.5 * med && l.cols / l.rows < 60) kept.push(l); else l.delete(); }
    lines = kept;
  }
  return lines;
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

function preprocessPhoto(cv, gray) {
  const [bin, angle] = deskew(cv, binarize(cv, gray));
  const cx = bin.cols / 2, cy = bin.rows / 2, ls = splitLines(cv, bin); bin.delete();
  return ls.map(l => { const n = normalizeHeight(cv, l); n.corners = pageCorners(l.box, angle, cx, cy); l.delete(); return n; });
}

function normalizeTextHeight(cv, arr, pad = 4) { // lines.normalize_text_height
  const w = arr.cols, d = arr.data; let r0 = -1, r1 = -1;
  for (let y = 0; y < arr.rows; y++) { for (let x = 0; x < w; x++) if (d[y*w + x] < 160) { if (r0 < 0) r0 = y; r1 = y; break; } }
  if (r0 < 0) return arr.clone();
  const y0 = Math.max(r0 - pad, 0), y1 = Math.min(r1 + pad + 1, arr.rows);
  const c = arr.roi(new cv.Rect(0, y0, w, y1 - y0)), nw = Math.max(1, pyRound(c.cols * H / c.rows)), out = new cv.Mat();
  cv.resize(c, out, new cv.Size(nw, H), 0, 0, cv.INTER_AREA); c.delete(); return out;
}

const windowsIn = w => w <= CROP_W ? 1 : Math.ceil((w - CROP_W) / (CROP_W / 2)) + 1;

async function scoreLine(cv, raw) {
  const line = normalizeTextHeight(cv, raw), lw = line.cols, W = Math.max(lw, CROP_W);
  const padded = new Uint8Array(H * W).fill(255);
  for (let y = 0; y < H; y++) padded.set(line.data.subarray(y*lw, y*lw + lw), y*W);
  const xs = []; for (let x = 0; x <= W - CROP_W; x += CROP_W / 2) xs.push(x);
  if (xs[xs.length - 1] !== W - CROP_W) xs.push(W - CROP_W);
  const batch = new Float32Array(xs.length * H * CROP_W);
  xs.forEach((x0, k) => { for (let y = 0; y < H; y++) for (let x = 0; x < CROP_W; x++) batch[k*H*CROP_W + y*CROP_W + x] = padded[y*W + x0 + x] / 255; });
  const out = await session.run({ windows: new ort.Tensor("float32", batch, [xs.length, 1, H, CROP_W]) });
  const logit = out.logit.data, cam = out.cam.data, [ , ch, cw] = out.cam.dims;
  let mean = 0; for (const l of logit) mean += 1 / (1 + Math.exp(-l)); mean /= logit.length;
  // Heatmap: each window's CAM resized (bilinear) to 256x64, overlapping windows averaged.
  const heat = new Float32Array(H * W), cnt = new Float32Array(H * W);
  xs.forEach((x0, k) => {
    const src = cv.matFromArray(ch, cw, cv.CV_32F, Array.from(cam.subarray(k*ch*cw, (k+1)*ch*cw))), dst = new cv.Mat();
    cv.resize(src, dst, new cv.Size(CROP_W, H), 0, 0, cv.INTER_LINEAR);
    for (let y = 0; y < H; y++) for (let x = 0; x < CROP_W; x++) { heat[y*W + x0 + x] += dst.data32F[y*CROP_W + x]; cnt[y*W + x0 + x] += 1; }
    src.delete(); dst.delete();
  });
  let mx = 0; for (let i = 0; i < heat.length; i++) { heat[i] /= Math.max(cnt[i], 1); if (i % W < lw && heat[i] > mx) mx = heat[i]; }
  const img = new Uint8Array(line.data); line.delete();
  return { score: mean, img, heat, lw, W, mx };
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
  "markerfelt", "chalkduster", "snellroundhand", "freestylescript", "mistral", "journal", "handwriting", "handwritten"];
const fontKey = n => n.replace(/^[A-Z]{6}\+/, "").toLowerCase().replace(/[^a-z0-9]/g, "");
const isHandFont = n => { const k = fontKey(n); return HAND_FONTS.some(f => k.includes(f)); };

let pdfLib = null;
async function getPdf() {
  if (!pdfLib) { pdfLib = await import(PDFJS + "pdf.min.mjs"); pdfLib.GlobalWorkerOptions.workerSrc = PDFJS + "pdf.worker.min.mjs"; }
  return pdfLib;
}

// What the page draws as visible text: characters per font, and the tilt in degrees of every piece
// of text in a handwriting font. Invisible text (mode 3, the OCR layer scanners add) is skipped.
const mul = (m, n) => [m[0]*n[0] + m[2]*n[1], m[1]*n[0] + m[3]*n[1], m[0]*n[2] + m[2]*n[3], m[1]*n[2] + m[3]*n[3], m[0]*n[4] + m[2]*n[5] + m[4], m[1]*n[4] + m[3]*n[5] + m[5]];
const six = a => a.length === 6 ? a : a[0];
async function readText(lib, page) {
  const ops = await page.getOperatorList(), O = lib.OPS, used = new Map(), tilts = [], stack = [], ID = [1, 0, 0, 1, 0, 0];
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
    else if (fn === O.setFont) st.font = a[0];
    else if (fn === O.setGState) { for (const [k, v] of a[0]) if (k === "Font") st.font = v[0]; }
    else if (fn === O.setTextRenderingMode) st.mode = a[0];
    else if (fn === O.showText && st.font && st.mode !== 3 && st.mode !== 7) {
      const n = a[0].filter(g => g && typeof g === "object" && (g.unicode || "").trim()).length;
      if (!n) return;
      const nm = nameOf(st.font), m = mul(st.ctm, tm); used.set(nm, (used.get(nm) || 0) + n);
      if (isHandFont(nm)) tilts.push(Math.atan2(m[1], m[0]) * 180 / Math.PI);
    }
  });
  return { used, tilts };
}

// Programs that fake handwriting tilt each line by a different random fraction of a degree.
// Word processors place typed text perfectly level, or all at one angle.
function fakedWobble(tilts) {
  const small = tilts.filter(t => Math.abs(t) < 5); if (small.length < 6 || small.length < 0.8 * tilts.length) return null;
  const kinds = new Set(small.map(t => t.toFixed(2))).size, moved = small.filter(t => Math.abs(t) > 0.03).length;
  return kinds >= Math.min(12, 0.5 * small.length) && moved >= 0.6 * small.length ? { lines: small.length, min: small.reduce((a, b) => Math.min(a, b)), max: small.reduce((a, b) => Math.max(a, b)) } : null;
}
// Only the "made with" fields are read. Titles and authors can hold a person's name (Claude Monet).
const AI_TOOL = /chatgpt|openai|\bclaude\b|anthropic|\bgemini\b|copilot|midjourney|dall[-\u00b7 ]?e|stable diffusion/i;
const CODE_TOOL = /reportlab|pymupdf|fpdf|jspdf|pdfmake|weasyprint|\bborb\b|matplotlib/i;
// Standard label (IPTC, also used in C2PA Content Credentials) that image generators write into files.
const AI_LABEL = "digitalsourcetype/trainedAlgorithmicMedia";
async function saysAiMade(file) { return new TextDecoder("latin1").decode(await file.arrayBuffer()).includes(AI_LABEL); }

async function renderPage(page, dpi = PDF_DPI) {
  // A page can claim to be any size, so cap the pixels: a hostile PDF must not eat all the memory.
  const one = page.getViewport({ scale: 1 }), scale = Math.min(dpi / 72, Math.sqrt(MAX_PAGE_PX / (one.width * one.height)));
  const vp = page.getViewport({ scale }), c = document.createElement("canvas");
  c.width = Math.floor(vp.width); c.height = Math.floor(vp.height);
  const ctx = c.getContext("2d"); ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, c.width, c.height);
  await page.render({ canvasContext: ctx, viewport: vp }).promise; return c;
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

// ---- Model: starts downloading at once; a file chosen early waits for it -----------------
let dl = { got: 0, total: 44.8e6, t0: 0 }, loadError = null;
async function download(url) {
  const res = await fetch(url); if (!res.ok) throw new Error("the model could not be downloaded");
  const parts = [], rd = res.body.getReader(); dl.t0 = performance.now();
  if (!res.headers.get("content-encoding")) dl.total = +res.headers.get("content-length") || dl.total;
  for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); dl.got += value.length; }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}
const ready = (async () => {
  ort.env.wasm.numThreads = 1; ort.env.wasm.wasmPaths = new URL("vendor/ort/", document.baseURI).href;
  const [meta, bytes] = await Promise.all([fetch(META_URL).then(r => r.json()), download(MODEL_URL), getCv()]);
  threshold = meta.threshold_1pct_fpr_from_val;
  session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
})().catch(e => { loadError = e; console.error(e); });
async function waitForModel(job) {
  while (!session) {
    if (loadError) throw new Error("The detector did not load: " + loadError.message + ". Check your connection and reload the page.");
    if (job.cancelled) throw new Cancelled();
    const ms = performance.now() - dl.t0, left = dl.got ? Math.max(0, dl.total - dl.got) * ms / dl.got : null;
    await progress(`Downloading the detector, first visit only: ${Math.min(dl.got, dl.total) / 1e6 | 0} of ${Math.round(dl.total / 1e6)} MB`, ms, left);
    await new Promise(r => setTimeout(r, 200));
  }
}

// ---- Checking pages ---------------------------------------------------------------------
function findLines(cv, cnv) {
  const rgba = cv.matFromImageData(cnv.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, cnv.width, cnv.height)), gray = new cv.Mat();
  cv.cvtColor(rgba, gray, cv.COLOR_RGBA2GRAY); rgba.delete();
  let lines = [];
  if (!(gray.cols / gray.rows > 4 && gray.rows <= 200)) lines = preprocessPhoto(cv, gray);   // short and wide = already one line
  if (!lines.length) lines = [gray.clone()];
  gray.delete(); return lines;
}

// getCanvas(i) gives page i; count pages in total. Returns [{ name, canvas, results, score }].
async function scorePages(job, count, getCanvas) {
  await waitForModel(job); shown = 0;
  const cv = await getCv(), t0 = performance.now(), pages = []; let winDone = 0, winTotal = 0, avgMp = 3.7;
  const spent = () => performance.now() - t0, stop = () => { if (job.cancelled) throw new Cancelled(); };
  const name = i => count > 1 ? `page ${i + 1} of ${count}` : "the page";
  try {
    for (let i = 0; i < count; i++) {
      const canvas = await getCanvas(i); stop(); if (i === 0) showPage({ canvas, results: [] });
      avgMp = canvas.width * canvas.height / 1e6; const step = avgMp * speed.mp, perPage = i ? winTotal / i : 70;
      await progress(`Finding the lines on ${name(i)}`, spent(), step * (count - i) + (winTotal + perPage * (count - i)) * speed.win, step); stop();
      const t = performance.now(), lines = findLines(cv, canvas); learn("mp", (performance.now() - t) / avgMp);
      winTotal += lines.reduce((a, l) => a + windowsIn(l.cols), 0); pages.push({ name: `Page ${i + 1}`, canvas, lines, results: [] });
    }
    for (const [i, p] of pages.entries()) for (const [k, ln] of p.lines.entries()) {
      const n = windowsIn(ln.cols), t = performance.now();
      await progress(`Checking line ${k + 1} of ${p.lines.length} on ${name(i)}`, spent(), (winTotal - winDone) * speed.win, n * speed.win); stop();
      const r = await scoreLine(cv, ln); learn("win", (performance.now() - t) / n); r.corners = ln.corners; p.results.push(r); winDone += n;
    }
  } finally { pages.forEach(p => { (p.lines || []).forEach(l => l.delete()); delete p.lines; }); }
  pages.forEach(p => p.score = p.results.reduce((a, r) => a + r.score, 0) / p.results.length);
  return pages;
}

async function checkImage(job, file) {
  const labelled = await saysAiMade(file), url = URL.createObjectURL(file), img = new Image(); img.src = url;
  try { await img.decode(); } catch { throw new Error("This browser can't open that image. Save it as a JPG or PNG and try again."); } finally { URL.revokeObjectURL(url); }
  if (img.naturalWidth * img.naturalHeight > MAX_IMAGE_PX) throw new Error("This image is too large to check here. Resize it to under 60 megapixels.");
  const c = document.createElement("canvas"); c.width = img.naturalWidth; c.height = img.naturalHeight; c.getContext("2d", { willReadFrequently: true }).drawImage(img, 0, 0);
  if (labelled) { showPage({ canvas: c, results: [] }); return showLabel(file.name); }
  showScores(file.name, await scorePages(job, 1, async () => c), null);
}

async function checkPdf(job, file) {
  await progress("Opening the PDF", 0, null);
  const lib = await getPdf(), task = lib.getDocument({ data: new Uint8Array(await file.arrayBuffer()), isEvalSupported: false,
    standardFontDataUrl: PDFJS + "standard_fonts/", cMapUrl: PDFJS + "cmaps/", cMapPacked: true });
  try {
    let doc; try { doc = await task.promise; } catch (e) { throw new Error(e.name === "PasswordException" ? "This PDF has a password. Remove the password and try again." : "This file could not be read as a PDF. It may be damaged."); }
    const N = doc.numPages, R = Math.min(N, MAX_READ_PAGES), hand = new Map(), tilts = [], t0 = performance.now(); let typed = 0;
    const info = (await doc.getMetadata().catch(() => null))?.info || {}, tool = [info.Creator, info.Producer].filter(v => typeof v === "string" && v.trim()).map(v => v.trim().slice(0, 80)).filter(v => !/^(anonymous|unspecified|unknown)$/i.test(v));
    showPage({ canvas: await renderPage(await doc.getPage(1), 110), results: [] });
    for (let i = 1; i <= R; i++) {
      const ms = performance.now() - t0; await progress(`Checking the text on page ${i} of ${R}`, ms, i > 1 ? ms / (i - 1) * (R - i + 1) : null);
      if (job.cancelled) throw new Cancelled();
      const pg = await doc.getPage(i), text = await readText(lib, pg); for (const t of text.tilts) tilts.push(t);
      for (const [name, n] of text.used) {
        typed += n; if (!isHandFont(name)) continue;
        const nm = name.replace(/^[A-Z]{6}\+/, ""), h = hand.get(nm) || { chars: 0, pages: [] }; h.chars += n; if (!h.pages.includes(i)) h.pages.push(i); hand.set(nm, h);
      }
    }
    if (hand.size) return showFonts(file.name, hand, N, fakedWobble(tilts), tool);
    if (tool.some(t => AI_TOOL.test(t)) || await saysAiMade(file)) return showLabel(file.name, tool.find(t => AI_TOOL.test(t)));
    const n = Math.min(N, MAX_SCORED_PAGES);
    showScores(file.name, await scorePages(job, n, async i => renderPage(await doc.getPage(i + 1))), { N, typed });
  } finally { task.destroy(); }
}

// ---- Showing things -----------------------------------------------------------------------
const levelOf = s => s >= threshold ? "ai" : s >= threshold / 2 ? "mid" : "";
const wordFor = s => ({ ai: "Looks generated", mid: "Unclear", "": "Nothing found" })[levelOf(s)];
const FEW = 6, MAX_IMAGE_PX = 60e6, MAX_BYTES = 150e6; let current = null;
function setState(st) {
  document.body.className = st; $("start").hidden = st !== "idle"; $("work").hidden = st !== "busy"; $("result").hidden = st !== "done";
  $("drop").hidden = st !== "idle"; $("page").hidden = st === "idle"; if (st !== "done") { $("linesBox").hidden = true; $("tabs").hidden = true; }
}
function showPage(p) {
  const box = $("page"), ns = "http://www.w3.org/2000/svg", svg = document.createElementNS(ns, "svg"); current = p;
  svg.setAttribute("viewBox", `0 0 ${p.canvas.width} ${p.canvas.height}`); svg.setAttribute("aria-hidden", "true");
  p.results.forEach((r, i) => { if (!r.corners) return; const g = document.createElementNS(ns, "polygon"); g.setAttribute("points", r.corners.map(c => c.map(v => v.toFixed(1)).join(",")).join(" ")); g.setAttribute("class", levelOf(r.score)); g.dataset.i = i; g.onclick = () => pick(i, true); svg.append(g); });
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
    a.textContent = `Line ${i + 1}`; b.textContent = `${wordFor(rs[i].score)}, ${rs[i].score.toFixed(2)}`; b.className = levelOf(rs[i].score);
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
// Three levels of evidence about who made a page that is typed in a handwriting font.
function showFonts(name, hand, N, wobble, tool) {
  const fonts = [...hand.keys()], pages = [...new Set([...hand.values()].flatMap(h => h.pages))].sort((a, b) => a - b), chars = [...hand.values()].reduce((a, h) => a + h.chars, 0);
  const named = tool.find(t => AI_TOOL.test(t)), code = tool.find(t => CODE_TOOL.test(t)), deg = v => Math.abs(v).toFixed(1) + "°";
  const why = [`Not handwritten: ${chars.toLocaleString("en")} characters are typed in the font ${fonts.join(", ")}. Real ink is stored as strokes or pictures.`];
  if (named) why.push(`The file names the tool that made it: ${named}.`);
  if (wobble) why.push(`Faked to look human: ${wobble.lines.toLocaleString("en")} pieces of text are each tilted by a different tiny amount, from ${deg(wobble.min)} one way to ${deg(wobble.max)} the other. Word processors keep typed lines level, so a program added this.`);
  if (code) why.push(`Built by code: the file was made with ${code}, a programming library, not a word processor.`);
  if (named) headline(name, "Made with an AI tool", "ai", "The file itself says so, and the handwriting is a font.", "A person could still have edited it afterwards, so talk to the writer before deciding anything.");
  else if (wobble || code) headline(name, "Likely made by AI or a script", "ai", "Nobody wrote this by hand, and nobody typed it the normal way.", "AI assistants such as Claude and ChatGPT make files like this by running a script. The file can't show which AI it was, or rule out a person who wrote their own script.");
  else headline(name, "Typed in a handwriting font", "ai", "Nobody wrote this by hand. Nothing in the file shows whether a person or an AI typed it.", "Anyone can pick a handwriting font in Word, so ask the writer how they made it.");
  $("meter").hidden = true; reasons(why);
  facts([["Found on", N === 1 ? "The only page" : pages.length === N ? `All ${N} pages` : `Page ${span(pages)} of ${N}`], ["Made with", tool.length ? [...new Set(tool)].join(", ") : "Not recorded in the file"]]);
}
function showLabel(name, tool) {
  headline(name, tool ? "Made with an AI tool" : "Labelled as AI-generated", "ai", tool ? "The file itself names the tool that made it." : "The file carries the standard label that AI image generators add.", "The label could have been added or copied by someone, so treat it as strong evidence, not proof.");
  $("meter").hidden = true; reasons([tool ? `Made with: ${tool}` : "Label found: trained algorithmic media (IPTC and Content Credentials)."]); facts([]);
}
function showScores(name, pages, pdf) {
  const top = pages.reduce((a, p) => p.score > a.score ? p : a), lv = levelOf(top.score), single = pages.length === 1 && !top.results[0].corners;
  headline(name, { ai: "Likely AI-generated", mid: "Unclear", "": "Nothing suspicious found" }[lv], lv,
    { ai: "The strokes look like the ones AI handwriting models produce.", mid: "Some strokes look generated, but not enough to flag it.",
      "": single ? "The strokes in this line look like real ink to the model. Some AI models still get past it." : "This does not mean a person wrote it. On full pages the stroke check misses almost all AI handwriting." }[lv],
    lv === "ai" ? "Treat this as a reason to talk to the writer, not as proof." : single ? "Compare it with other writing by the same person." : pdf ? "For a stronger check, crop a clean image of a single line and check that." : "For a stronger check, use the original PDF, or crop a clean image of a single line.");
  $("meter").hidden = false; reasons([]); $("meter").style.setProperty("--h", threshold * 50 + "%"); $("meter").style.setProperty("--t", threshold * 100 + "%"); $("vmark").style.left = `clamp(2px, ${top.score * 100}%, calc(100% - 2px))`;
  const rows = [["Score", `${top.score.toFixed(3)} (flagged from ${threshold.toFixed(3)})`], ["Lines checked", pages.reduce((a, p) => a + p.results.length, 0)]];
  if (pdf) { if (pdf.N > 1) rows.push(["Pages checked", pdf.N > pages.length ? `First ${pages.length} of ${pdf.N}` : `All ${pdf.N}`], ["Highest page", top.name]); rows.push(["Fonts", "No known handwriting font"]); if (pdf.typed > 50) rows.push(["Note", "Typed text on the page was scored too"]); }
  facts(rows);
  const open = p => { showPage(p); drawLines(false); [...$("tabs").children].forEach((b, i) => b.setAttribute("aria-pressed", pages[i] === p)); };
  $("tabs").hidden = pages.length < 2; $("tabs").replaceChildren(...pages.map(p => { const b = document.createElement("button"); b.textContent = `${p.name}: ${p.score.toFixed(2)}`; b.onclick = () => open(p); return b; }));
  open(top);
}

let job = null;
async function handle(file) {
  if (!file || job) return;
  const me = job = { cancelled: false }; shown = 0; $("fill").style.transition = "none"; $("fill").style.transform = "scaleX(0)"; $("page").replaceChildren(); $("wname").textContent = file.name; setState("busy");
  try {
    if (file.size > MAX_BYTES) throw new Error("This file is too large to check here. The limit is 150 MB.");
    await ((file.type === "application/pdf" || /\.pdf$/i.test(file.name)) ? checkPdf : checkImage)(me, file); }
  catch (e) {
    if (e instanceof Cancelled) setState("idle");
    else { console.error(e); headline(file.name, "This file could not be checked", "mid", e.message, "Nothing was uploaded. You can try another file."); $("meter").hidden = true; reasons([]); facts([]); $("page").hidden = !$("page").childElementCount; $("drop").hidden = !$("page").hidden; }
  } finally { job = null; $("file").value = ""; $("cancel").disabled = false; }
}

$("file").addEventListener("change", e => handle(e.target.files[0]));
$("cancel").onclick = () => { if (job) { job.cancelled = true; $("cancel").disabled = true; } };
$("again").onclick = () => { setState("idle"); $("file").focus(); window.scrollTo(0, 0); };
$("samples").onclick = async e => {
  const b = e.target.closest("button"); if (!b || job) return;
  const r = await fetch(b.dataset.src).catch(() => null); if (!r || !r.ok) return;
  handle(new File([await r.blob()], b.dataset.src.split("/").pop(), { type: /pdf$/.test(b.dataset.src) ? "application/pdf" : "image/png" }));
};
["dragenter", "dragover"].forEach(t => addEventListener(t, e => { e.preventDefault(); $("drop").classList.add("over"); }));
["dragleave", "drop"].forEach(t => addEventListener(t, e => { e.preventDefault(); if (t === "drop" || !e.relatedTarget) $("drop").classList.remove("over"); }));
addEventListener("drop", e => handle(e.dataTransfer.files[0]));
window.hwsdDemo = { handle, ready: () => !!session };   // used by tests
