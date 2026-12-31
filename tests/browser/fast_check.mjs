// node tests/browser/fast_check.mjs    (from the repo root; needs Playwright)   the quick versions of OpenCV's box filters in demo/app.js against OpenCV itself, on random and awkward pictures
import { createRequire } from 'module'; import http from 'http'; import fs from 'fs'; import path from 'path';
const { chromium } = createRequire(import.meta.url)('playwright'), R = process.cwd(), mt = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.wasm': 'application/wasm', '.css': 'text/css' };
const s = http.createServer((q, r) => { const f = path.join(R, decodeURIComponent(q.url.split('?')[0])); fs.readFile(f, (e, d) => { r.writeHead(e ? 404 : 200, { 'content-type': mt[path.extname(f)] || 'application/octet-stream' }); r.end(d); }); }).listen(8266);
const b = await chromium.launch(), g = await b.newPage(); await g.goto('http://localhost:8266/demo/index.html'); await g.waitForFunction(() => window.cv?.Mat && typeof removeRules === 'function', null, { timeout: 120000 });
const bad = await g.evaluate(async () => {
  const cv = await getCv(), bad = []; let seed = 7, tried = 0; const rnd = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648, int = (a, z) => a + Math.floor(rnd() * (z - a + 1));
  const eq = (a, c) => a.length === c.length && a.every((v, i) => v === c[i]);
  const oldRules = ink => { const L = Math.max(40, Math.floor(ink.cols / 20)), hor = new cv.Mat(), ver = new cv.Mat(); let k = rect(cv, L, 1); cv.morphologyEx(ink, hor, cv.MORPH_OPEN, k); k.delete(); k = rect(cv, 1, L); cv.morphologyEx(ink, ver, cv.MORPH_OPEN, k); k.delete(); const a = Uint8Array.from(ink.data), h = hor.data, v = ver.data; for (let i = 0; i < a.length; i++) if (h[i] | v[i]) a[i] = 0; hor.delete(); ver.delete(); return a; };
  for (let t = 0; t < 400; t++) {             // long runs of every length around the limit, at and away from the edges, odd and even boxes (wide pictures make the box longer than 40)
    const w = t % 4 ? int(1, 130) : int(800, 1100), h = int(1, 130), m = new cv.Mat(h, w, cv.CV_8U), d = m.data; d.fill(rnd() < .1 ? 1 : 0);
    for (let i = 0; i < 14; i++) { const n = int(15, 60), x = rnd() < .3 ? 0 : int(0, w - 1), y = rnd() < .3 ? 0 : int(0, h - 1), end = rnd() < .2; if (i % 2) for (let q = 0; q < n; q++) { const X = end ? w - 1 - q : x + q; if (X >= 0 && X < w) d[y*w + X] = 1; } else for (let q = 0; q < n; q++) { const Y = end ? h - 1 - q : y + q; if (Y >= 0 && Y < h) d[Y*w + x] = 1; } }
    for (let i = 0; i < w * h * .02; i++) d[int(0, w*h - 1)] ^= 1;
    const want = oldRules(m); removeRules(cv, m); if (!eq(want, m.data)) bad.push(`removeRules ${w}x${h} #${t}`); m.delete(); tried++;
  }
  for (let t = 0; t < 300; t++) {             // closing, also with a box larger than the picture
    const w = int(1, 150), h = int(1, 150), k = 2 * int(1, 40) + 1, m = new cv.Mat(h, w, cv.CV_8U), d = m.data, flat = rnd() < .3; for (let i = 0; i < d.length; i++) d[i] = flat ? (rnd() < .1 ? int(0, 255) : 200) : int(0, 255);
    const out = new cv.Mat(), e = rect(cv, k, k); cv.morphologyEx(m, out, cv.MORPH_CLOSE, e); e.delete(); const mine = boxExtreme(boxExtreme(Uint8Array.from(m.data), w, h, k, true), w, h, k, false); if (!eq(mine, out.data)) bad.push(`boxExtreme ${w}x${h} k=${k} #${t}`); m.delete(); out.delete(); tried++;
  }
  return { tried, bad };
});
await b.close(); s.close(); console.log(`${bad.tried} pictures, ${bad.bad.length} differ`, bad.bad.slice(0, 10)); process.exit(bad.bad.length ? 1 : 0);
