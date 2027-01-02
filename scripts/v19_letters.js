// V19 task 58: scripts/v19_letters.py for the browser.  pageCheck(cv, gray) -> { value: number or null, pieces }
// cv: the opencv.js of demo/vendor; gray: cv.Mat CV_8UC1, the whole page as it came (not changed, not freed). Flagged: value >= LIMIT.
// Steps and names as in the Python file. Check against Python, in Chromium:  python scripts/v19_letters_study.py browser   (it runs: node scripts/v19_letters.js DIR)
const v19Letters = (() => {
  const SIDE = 1800, LEAST = 80, CAP = 400, FLOOR = .02, NEAR = 5, G = 32, SPAN = 2.4, R = Math.fround;
  const C = { MEAN: [-0.2979, -0.0769, -0.5062], SPREAD: [0.2447, 0.2586, 0.0955], WEIGHT: [-0.4413, -0.4413, -0.3531], BIAS: -0.153, LIMIT: 2.26 };   // CONSTANTS
  const even = x => { const f = Math.floor(x), d = x - f; return d > .5 ? f + 1 : d < .5 ? f : f % 2 ? f + 1 : f; };
  const pct = (s, q) => { const p = (s.length - 1) * q / 100, i = Math.floor(p); return s[i] + (s[Math.min(i + 1, s.length - 1)] - s[i]) * (p - i); };
  const sorted = a => Float64Array.from(a).sort(), median = a => pct(sorted(a), 50);
  const box = (cv, w, h) => cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(w, h));
  const morph = (cv, m, op, w, h) => { const o = new cv.Mat(), k = box(cv, w, h); cv.morphologyEx(m, o, op, k); k.delete(); return o; };
  const grow = (cv, m, w, h) => { const o = new cv.Mat(), k = box(cv, w, h); cv.dilate(m, o, k); k.delete(); return o; };

  function flat(cv, gray) {                                     // share of the paper's light, 0 to 1: flatten_illumination(medianBlur(gray, 3))
    const g = new cv.Mat(); cv.medianBlur(gray, g, 3); const k = Math.max(31, Math.floor(Math.min(g.rows, g.cols) / 40) | 1), bg = morph(cv, g, cv.MORPH_CLOSE, k, k); cv.medianBlur(bg, bg, 21);
    const a = g.data, b = bg.data, f = new Float32Array(a.length); for (let i = 0; i < f.length; i++) f[i] = Math.min(a[i] / Math.max(b[i], 1), 1);
    g.delete(); bg.delete(); return f;
  }
  function evenInk(cv, gray) {
    const f = flat(cv, gray), cut = R(.93); let m = 0; for (const v of f) if (v < cut) m++;
    if (m < 500) return null;
    const ink = new Float32Array(m); let j = 0; for (const v of f) if (v < cut) ink[j++] = v;
    const dark = R(pct(ink.sort(), 10)); if (dark > .88) return null;
    const g = new cv.Mat(gray.rows, gray.cols, cv.CV_8U), d = g.data, w = R(1 - dark); for (let i = 0; i < f.length; i++) d[i] = R(Math.min(Math.max(R(R(f[i] - dark) / w), 0), 1) * 255);
    return g;
  }
  function parts(cv, ink) { const lab = new cv.Mat(), st = new cv.Mat(), ce = new cv.Mat(), n = cv.connectedComponentsWithStats(ink, lab, st, ce, 8, cv.CV_32S), out = { n, lab: lab.data32S.slice(), st: st.data32S.slice(), ce: ce.data64F.slice() }; lab.delete(); st.delete(); ce.delete(); return out; }
  function inkOf(cv, g) {                                       // 1 = ink, without rules, specks and marks on the edge
    const f = flat(cv, g), m = new cv.Mat(g.rows, g.cols, cv.CV_8U), w = g.cols, h = g.rows, d = m.data; for (let i = 0; i < f.length; i++) d[i] = f[i] < .6 ? 1 : 0;
    const n = Math.max(40, Math.floor(w / 20)), a = morph(cv, m, cv.MORPH_OPEN, n, 1), b = morph(cv, m, cv.MORPH_OPEN, 1, n); { const x = m.data, p = a.data, q = b.data; for (let i = 0; i < x.length; i++) if (p[i] | q[i]) x[i] = 0; } a.delete(); b.delete();
    const c = parts(cv, m), s = c.st, x = m.data; for (let i = 0; i < x.length; i++) if (x[i]) { const k = 5 * c.lab[i]; x[i] = s[k + 4] >= 15 && s[k] > 2 && s[k + 1] > 2 && s[k] + s[k + 2] < w - 3 && s[k + 1] + s[k + 3] < h - 3 ? 1 : 0; }
    return m;
  }
  function binary(cv, g) {                                      // binarize(): inkOf() without what looks like binding holes; 255 = ink
    const m = inkOf(cv, g), { n, lab, st, ce } = parts(cv, m), w = m.cols, h = m.rows, cand = [], band = [], count = new Map(), drop = new Uint8Array(n);
    for (let i = 1; i < n; i++) { const x = ce[2 * i]; cand[i] = st[5 * i + 2] < .05 * w && st[5 * i + 3] < .05 * h && (x < .15 * w || x > .85 * w); band[i] = Math.floor(x / (.025 * w)); if (cand[i]) count.set(band[i], (count.get(band[i]) || 0) + 1); }
    for (const [b, c] of count) if (c >= 12) for (let i = 1; i < n; i++) if (cand[i] && Math.abs(band[i] - b) <= 1) drop[i] = 1;
    const d = m.data; for (let i = 0; i < d.length; i++) d[i] = d[i] && !drop[lab[i]] ? 255 : 0; return m;
  }
  function skew(cv, ink) {
    if (cv.countNonZero(ink) < 50) return 0;
    const s = Math.min(1, 600 / ink.cols), small = new cv.Mat(), rot = new cv.Mat(); cv.resize(ink, small, new cv.Size(0, 0), s, s, cv.INTER_AREA); const w = small.cols, h = small.rows; let best = 0, top = -1;
    for (let k = 0; k <= 40; k++) {
      const M = cv.getRotationMatrix2D(new cv.Point(w / 2, h / 2), -10 + .5 * k, 1); cv.warpAffine(small, rot, M, new cv.Size(w, h)); M.delete(); const d = rot.data, r = new Float64Array(h); let mean = 0, v = 0;
      for (let y = 0; y < h; y++) { let t = 0; for (let x = y * w; x < (y + 1) * w; x++) t += d[x]; r[y] = t; mean += t / h; } for (const t of r) v += (t - mean) ** 2 / h; if (v > top) { top = v; best = -10 + .5 * k; }
    }
    small.delete(); rot.delete(); return best;
  }
  function paperLines(cv, g) {
    const side = Math.max(g.rows, g.cols), t = Math.max(3, even(side / 600)), n = Math.max(25, Math.floor(side / 45)), out = new Uint8Array(g.rows * g.cols);
    for (const cut of [238, 205, 165]) {
      const m = new cv.Mat(g.rows, g.cols, cv.CV_8U); { const a = g.data, d = m.data; for (let i = 0; i < d.length; i++) d[i] = a[i] < cut ? 1 : 0; }
      for (const up of [0, 1]) {
        const K = (a, b) => up ? [b, a] : [a, b], thin = morph(cv, m, cv.MORPH_OPEN, ...K(1, t + 2)); { const a = m.data, d = thin.data; for (let i = 0; i < d.length; i++) d[i] = a[i] & (1 - d[i]); }
        const wide = grow(cv, thin, ...K(1, 3)), w2 = morph(cv, wide, cv.MORPH_CLOSE, ...K(4 * t + 1, 1)), o = morph(cv, w2, cv.MORPH_OPEN, ...K(n, 1)), a = o.data, b = thin.data; for (let i = 0; i < out.length; i++) out[i] |= a[i] & b[i];
        for (const x of [thin, wide, w2, o]) x.delete();
      }
      m.delete();
    }
    return out;
  }
  function withoutGrid(cv, g) {                                 // changes g
    const line = paperLines(cv, g), side = Math.max(g.rows, g.cols); let sum = 0; for (const v of line) sum += v;
    if (sum < 18 * side * Math.max(2, side / 1500)) return;
    const m = new cv.Mat(g.rows, g.cols, cv.CV_8U); m.data.set(line); const near = grow(cv, m, 5, 5), a = g.data, b = near.data, on = [], dark = []; for (let i = 0; i < a.length; i++) { if (line[i]) on.push(a[i]); if (a[i] < 160 && !b[i]) dark.push(a[i]); }
    near.delete();
    if (dark.length >= 300) {
      const level = pct(sorted(on), 25), ink = pct(sorted(dark), 25);
      if (level - ink > 45) { const T = Uint8Array.from({ length: 256 }, (_, i) => Math.min(Math.max((i - ink * .5) / (level - 4 - ink * .5) * 255, 0), 255)), d = g.data; for (let i = 0; i < d.length; i++) d[i] = T[d[i]]; }
      else { const o = grow(cv, m, 3, 3), e = o.data, d = g.data; for (let i = 0; i < d.length; i++) if (e[i]) d[i] = 255; o.delete(); }
    }
    m.delete();
  }
  function levelled(cv, gray) {
    const s = SIDE / Math.max(gray.rows, gray.cols), small = new cv.Mat(); if (s < 1) cv.resize(gray, small, new cv.Size(0, 0), s, s, cv.INTER_AREA); else gray.copyTo(small);
    const g = Math.min(small.rows, small.cols) < 60 ? null : evenInk(cv, small); small.delete(); if (!g) return null;
    withoutGrid(cv, g); const b = binary(cv, g), a = skew(cv, b); b.delete(); if (Math.abs(a) < .3) return g;
    const M = cv.getRotationMatrix2D(new cv.Point(g.cols / 2, g.rows / 2), a, 1), o = new cv.Mat(); cv.warpAffine(g, o, M, new cv.Size(g.cols, g.rows), cv.INTER_LINEAR, cv.BORDER_CONSTANT, new cv.Scalar(255)); M.delete(); g.delete(); return o;
  }
  function canon(cv, p, w, h) {                                 // p: Float32Array of ink in one box
    let m = 0, mx = 0, my = 0, a = 0, b = 0, c = 0; for (let y = 0, i = 0; y < h; y++) for (let x = 0; x < w; x++, i++) { const v = p[i]; m += v; mx += v * x; my += v * y; } mx /= m; my /= m;
    for (let y = 0, i = 0; y < h; y++) for (let x = 0; x < w; x++, i++) { const v = p[i], u = x - mx, t = y - my; a += v * u * u; b += v * u * t; c += v * t * t; } a /= m; b /= m; c /= m;
    const sy = Math.sqrt(c), k = b / sy, sx = Math.sqrt(Math.max(a - k * k, 1e-3)); if (sx < .3 * sy) return null;
    const s = 2 * SPAN / G, q = new cv.Mat(h, w, cv.CV_32F), z = new cv.Size(0, 0); q.data32F.set(p); cv.GaussianBlur(q, q, z, Math.max(.4, .5 * Math.max(sy, sx) * s));
    const M = cv.matFromArray(2, 3, cv.CV_32F, [sx * s, k * s, mx - SPAN * (sx + k), 0, sy * s, my - SPAN * sy]), o = new cv.Mat(); cv.warpAffine(q, o, M, new cv.Size(G, G), cv.INTER_LINEAR | cv.WARP_INVERSE_MAP); cv.GaussianBlur(o, o, z, 1);
    const v = Float32Array.from(o.data32F); q.delete(); M.delete(); o.delete(); let n = 0; for (const t of v) n += t * t; n = Math.sqrt(n); for (let i = 0; i < v.length; i++) v[i] /= n;
    return { v, s: [Math.log(sy), Math.log(sx), k / sy] };
  }
  function pieces(cv, g) {
    const ink = inkOf(cv, g), { n, lab, st } = parts(cv, ink), W = g.cols, Hh = g.rows, gd = g.data.slice(), out = []; ink.delete(); const hs = i => st[5 * i + 3], med = a => median(a.map(hs)); let ids = []; for (let i = 1; i < n; i++) if (hs(i) >= 7 && hs(i) < .12 * Hh) ids.push(i);
    if (ids.length < 5) return out;
    let H = med(ids); ids = ids.filter(i => hs(i) > .5 * H && hs(i) < 3 * H); H = med(ids); ids = ids.filter(i => st[5 * i + 2] > .2 * H && st[5 * i + 2] < 2.2 * H);
    if (ids.length > CAP) { const all = ids, L = all.length - 1; ids = Array.from({ length: CAP }, (_, i) => all[Math.floor(i * (L / (CAP - 1)))]); ids[CAP - 1] = all[L]; }
    for (const i of ids) {
      const [x, y, w, h] = st.subarray(5 * i, 5 * i + 4), x0 = Math.max(x - 2, 0), y0 = Math.max(y - 2, 0), x1 = Math.min(x + w + 2, W), y1 = Math.min(y + h + 2, Hh), bw = x1 - x0, bh = y1 - y0, p = new Float32Array(bw * bh);
      for (let r = y0; r < y1; r++) for (let c = x0; c < x1; c++) { const l = lab[r * W + c]; let on = l === i; if (!on && !l) for (let a = Math.max(r - 1, y0); a <= Math.min(r + 1, y1 - 1) && !on; a++) for (let b = Math.max(c - 1, x0); b <= Math.min(c + 1, x1 - 1); b++) if (lab[a * W + b] === i) { on = true; break; } if (on) p[(r - y0) * bw + c - x0] = 1 - gd[r * W + c] / 255; }
      const q = canon(cv, p, bw, bh); if (q) out.push(q);
    }
    return out;
  }
  function slopes(v, N = G) { const dx = new Float32Array(N * N), dy = new Float32Array(N * N); for (let y = 0, i = 0; y < N; y++) for (let x = 0; x < N; x++, i++) { const l = x ? i - 1 : i, r = x < N - 1 ? i + 1 : i, u = y ? i - N : i, d = y < N - 1 ? i + N : i; dx[i] = (v[r] - v[l]) / (r - l); dy[i] = (v[d] - v[u]) / (d - u) * N; } return [dx, dy]; }
  function differences(P) {                                     // Float64Array n x n
    const n = P.length, N = G * G, B = [], E = [], U = new Float64Array(n * n).fill(99), A = new Float64Array(n * n);
    for (const { v } of P) {
      const [dx, dy] = slopes(v), xx = slopes(dx)[0], yy = slopes(dy)[1], T = Array.from({ length: 8 }, () => new Float64Array(N)); let e = 0;
      for (let y = 0, i = 0; y < G; y++) for (let x = 0; x < G; x++, i++) { const X = (x - 15.5) / 8, Y = (y - 15.5) / 8; T[0][i] = v[i]; T[1][i] = dx[i]; T[2][i] = dy[i]; T[3][i] = dx[i] * X; T[4][i] = dx[i] * Y; T[5][i] = dy[i] * X; T[6][i] = dy[i] * Y; T[7][i] = xx[i] + yy[i]; e += dx[i] * dx[i] + dy[i] * dy[i]; }
      for (let k = 0; k < 8; k++) for (let again = 0; again < 2; again++) { const t = T[k]; for (let j = 0; j < k; j++) { const q = T[j]; let s = 0; for (let i = 0; i < N; i++) s += t[i] * q[i]; for (let i = 0; i < N; i++) t[i] -= s * q[i]; } let s = 0; for (let i = 0; i < N; i++) s += t[i] * t[i]; s = 1 / Math.sqrt(s); for (let i = 0; i < N; i++) t[i] *= s; }
      const Q = new Float32Array(8 * N); T.forEach((t, k) => Q.set(t, k * N)); B.push(Q); E.push(e / 2);
    }
    const apart = (a, b) => Math.abs(a[0] - b[0]) > .5 || Math.abs(a[1] - b[1]) > .6 || Math.abs(a[2] - b[2]) > .6, d = new Float64Array(N);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j && !apart(P[i].s, P[j].s)) {
      const a = P[i].v, b = P[j].v, Q = B[i]; let t = 0; for (let k = 0; k < N; k++) { d[k] = b[k] - a[k]; t += d[k] * d[k]; }
      for (let q = 0; q < 8; q++) { const o = q * N; let s0 = 0, s1 = 0, s2 = 0, s3 = 0; for (let k = 0; k < N; k += 4) { s0 += d[k] * Q[o + k]; s1 += d[k + 1] * Q[o + k + 1]; s2 += d[k + 2] * Q[o + k + 2]; s3 += d[k + 3] * Q[o + k + 3]; } const s = s0 + s1 + s2 + s3; t -= s * s; } A[i * n + j] = t;
    }
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j && !apart(P[i].s, P[j].s)) U[i * n + j] = Math.sqrt(Math.max((A[i * n + j] + A[j * n + i]) / 2, 0) / ((E[i] + E[j]) / 2));
    return U;
  }
  function pageCheck(cv, gray) {
    const g = levelled(cv, gray); if (!g) return { value: null, pieces: 0 };
    const P = pieces(cv, g), n = P.length; g.delete(); if (n < LEAST) return { value: null, pieces: n };
    const U = differences(P), a = [], gap = []; for (let i = 0; i < n; i++) { const r = U.slice(i * n, (i + 1) * n).sort(), f = v => Math.log(Math.max(v, FLOOR)); a.push(f(r[0])); gap.push(f(r[0]) - f(r[NEAR])); }
    const s = sorted(a), half = a.map((v, i) => [v, i]).sort((p, q) => p[0] - q[0] || p[1] - q[1]).slice(0, Math.max(10, n >> 1)).map(p => gap[p[1]]), f = [pct(s, 10), pct(s, 25), median(half)];
    return { value: f.reduce((t, x, k) => t + C.WEIGHT[k] * (x - C.MEAN[k]) / C.SPREAD[k], C.BIAS), pieces: n };
  }
  return { pageCheck, constants: C };
})();
if (typeof module !== "undefined") {
  module.exports = v19Letters;
  if (require.main === module) (async () => {                   // DIR/pages.json: [{file, w, h}], grey bytes as files -> DIR/browser.json: [{value, pieces, ms}]
    const fs = require("fs"), path = require("path"), D = path.resolve(process.argv[2]), root = path.resolve(__dirname, ".."), { chromium } = require("playwright"), b = await chromium.launch(), t = await b.newPage(); t.on("pageerror", e => console.log("PAGE ERROR", e.message));
    await t.goto("about:blank"); for (const f of ["demo/vendor/opencv/opencv.js", "scripts/v19_letters.js"]) await t.addScriptTag({ content: fs.readFileSync(path.join(root, f), "utf8").replace("const v19Letters =", "window.v19Letters =") });
    await t.evaluate(async () => { for (let i = 0; i < 600 && !(window.cv && cv.Mat); i++) { if (window.cv && typeof cv.then === "function" && !window.asked) { window.asked = 1; cv.then(m => { delete m.then; window.cv = m; }); } await new Promise(r => setTimeout(r, 100)); } if (cv.then) cv.then = undefined; });
    const out = []; for (const p of JSON.parse(fs.readFileSync(path.join(D, "pages.json")))) out.push(await t.evaluate(({ a, w, h }) => { const raw = atob(a), m = new cv.Mat(h, w, cv.CV_8U), d = m.data; for (let i = 0; i < d.length; i++) d[i] = raw.charCodeAt(i); const t0 = performance.now(), r = v19Letters.pageCheck(cv, m); r.ms = performance.now() - t0; m.delete(); return r; }, { a: fs.readFileSync(path.join(D, p.file)).toString("base64"), w: p.w, h: p.h }));
    fs.writeFileSync(path.join(D, "browser.json"), JSON.stringify(out)); await b.close();
  })().catch(e => { console.error(e); process.exit(1); });
}
