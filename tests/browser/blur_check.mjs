// node tests/browser/blur_check.mjs DIR   (from the repo root, after blur_make.py DIR; needs Playwright)
// The demo must give the same answer as the Python package on every picture, also for blurred ones.
import { createRequire } from 'module'; import http from 'http'; import fs from 'fs'; import path from 'path';
const { chromium } = createRequire(import.meta.url)('playwright'), R = process.cwd(), D = path.resolve(process.argv[2]), want = JSON.parse(fs.readFileSync(path.join(D, 'expected.json')));
const mt = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.wasm': 'application/wasm', '.css': 'text/css' };
const srv = http.createServer((q, r) => { const u = decodeURIComponent(q.url.split('?')[0]), f = u.startsWith('/_t/') ? path.join(D, u.slice(4)) : path.join(R, u); fs.readFile(f, (e, d) => { r.writeHead(e ? 404 : 200, { 'content-type': mt[path.extname(f)] || 'application/octet-stream' }); r.end(d); }); }).listen(8252);
const b = await chromium.launch(), todo = Object.entries(want), tabs = +(process.env.TABS || 2);      // about 10 seconds a page and tab
const open = async () => { const g = await b.newPage(); g.on('pageerror', e => { bad++; console.log('PAGE ERROR', e.message); }); await g.goto('http://localhost:8252/demo/index.html'); await g.waitForFunction(() => window.hwsdDemo?.ready(), null, { timeout: 120000 }); return g; };
let bad = 0, far = 0, n = 0;
const run = async g => { for (let q; (q = todo.shift());) {
  const [f, w] = q;
  const got = await g.evaluate(async f => {
    const r = await fetch('/_t/' + f), t = f.endsWith('.pdf') ? 'application/pdf' : 'image/png'; await window.hwsdDemo.handle(new File([await r.blob()], f, { type: t }));
    const s = [...document.querySelectorAll('#facts dd')][0]?.textContent; return { label: document.getElementById('vlabel').textContent, score: parseFloat(s), sharp: window.hwsdDemo.last()?.sharp[0] ?? null, why: document.getElementById('why').textContent, meter: !document.getElementById('meter').hidden, lines: !document.getElementById('linesBox').hidden };
  }, f);
  const blurred = w.label === 'Too blurred to judge', ok = got.label === w.label && (w.score == null || Math.abs(got.score - w.score) < .02) && (w.sharp == null || Math.abs(got.sharp - w.sharp) < .01) && (!w.note || got.why.includes(w.note)) && !(blurred && (got.meter || got.lines));
  if (w.sharp != null) far = Math.max(far, Math.abs(got.sharp - w.sharp)); n++; if (!ok) { bad++; console.log('DIFFERENT', f, w, got); }
} };
const all = await Promise.all(Array.from({ length: tabs }, open)); await Promise.all(all.map(run)); const g = all[0];
console.log(`${n - bad} of ${n} files give the same answer in the browser; largest sharpness difference ${far.toFixed(4)}`);
if (process.argv[3]) { await g.evaluate(async () => { const r = await fetch('/_t/drawn_3.png'); await window.hwsdDemo.handle(new File([await r.blob()], 'photo.png', { type: 'image/png' })); }); await g.screenshot({ path: process.argv[3] }); }
await b.close(); srv.close(); process.exit(bad ? 1 : 0);
