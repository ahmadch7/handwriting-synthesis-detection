// node tests/browser/lines_check.mjs DIR [OLD_APP_JS] [OUT.json]    (from the repo root, after lines_make.py DIR ...; needs Playwright)
// Does the browser cut the same lines as Python, for V9's options and for each new step?  OLD_APP_JS: an earlier demo/app.js; V9's lines must be byte for byte the same.
import { createRequire } from 'module'; import http from 'http'; import fs from 'fs'; import path from 'path';
const { chromium } = createRequire(import.meta.url)('playwright'), R = process.cwd(), D = path.resolve(process.argv[2]), OLD = process.argv[3] && process.argv[3] !== '-' ? path.resolve(process.argv[3]) : null, names = JSON.parse(fs.readFileSync(path.join(D, 'pages.json')));
const mt = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.wasm': 'application/wasm', '.css': 'text/css' };
const serve = (port, app) => http.createServer((q, r) => { const u = decodeURIComponent(q.url.split('?')[0]), f = u.startsWith('/_t/') ? path.join(D, u.slice(4)) : app && u.endsWith('/demo/app.js') ? app : path.join(R, u); fs.readFile(f, (e, d) => { r.writeHead(e ? 404 : 200, { 'content-type': mt[path.extname(f)] || 'application/octet-stream' }); r.end(d); }); }).listen(port);
const srv = [serve(8262, null), OLD ? serve(8263, OLD) : null], b = await chromium.launch(), tabs = +(process.env.TABS || 3), todo = [...names], rows = [];
const open = async port => { const g = await b.newPage(); g.on('pageerror', e => console.log('PAGE ERROR', e.message)); await g.goto(`http://localhost:${port}/demo/index.html`); await g.waitForFunction(() => window.cv?.Mat && typeof pageLines === 'function', null, { timeout: 120000 }); return g; };
const cut = (g, n, ways) => g.evaluate(async ([n, ways]) => {
  const cv = await getCv(), im = await createImageBitmap(await (await fetch(`/_t/${n}.png`)).blob()), c = new OffscreenCanvas(im.width, im.height), x = c.getContext('2d'); x.drawImage(im, 0, 0);
  const rgba = cv.matFromImageData(x.getImageData(0, 0, c.width, c.height)), gray = new cv.Mat(); cv.cvtColor(rgba, gray, cv.COLOR_RGBA2GRAY); rgba.delete(); const out = {};
  for (const [k, o] of Object.entries(ways)) { const t = performance.now(), ls = o ? pageLines(cv, gray, 96, o) : pageLines(cv, gray); out[k] = { ms: performance.now() - t, lines: ls.map(l => { let s = ''; const d = l.data; for (let i = 0; i < d.length; i += 8192) s += String.fromCharCode(...d.subarray(i, i + 8192)); const w = l.cols; l.delete(); return [w, btoa(s)]; }) }; }
  gray.delete(); return out;
}, [n, ways]);
const WAYS = { v9: {}, rescue: { rescue: true }, level: { level: true }, holes: { realHoles: true }, paper: { paper: true }, v18: { rescue: true, level: true, realHoles: true, paper: true } };
const diff = ([w1, a], [w2, c]) => { const p = Buffer.from(a, 'base64'), q = Buffer.from(c, 'base64'); let s = 0, n = 0; for (let y = 0; y < 64; y++) for (let x = 0; x < w1; x++) { s += Math.abs(p[y*w1 + x] - q[y*w2 + Math.min(w2 - 1, Math.round(x * w2 / w1))]); n++; } return s / n; };
await Promise.all(Array.from({ length: tabs }, async () => {
  const g = await open(8262), o = OLD ? await open(8263) : null;
  for (let n; (n = todo.shift());) {
    const want = JSON.parse(fs.readFileSync(path.join(D, n + '.json'))).lines, got = await cut(g, n, WAYS), old = o ? await cut(o, n, { v9: null }) : null, r = { page: n, form: n.replace(/_\d+$/, '') };
    for (const k in WAYS) { const a = want[k], c = got[k].lines, same = a.length === c.length; r[k] = { py: a.length, js: c.length, same, width: same ? Math.max(0, ...a.map((l, i) => Math.abs(l[0] - c[i][0]) / l[0])) : null, diff: same ? a.map((l, i) => diff(l, c[i])) : [], ms: got[k].ms }; }
    if (old) r.v9.asBefore = JSON.stringify(old.v9.lines) === JSON.stringify(got.v9.lines); rows.push(r); if (process.env.SHOW) for (const k in WAYS) if (!r[k].same) console.log(n, k, r[k].py, r[k].js);
  }
}));
await b.close(); srv.forEach(s => s?.close()); const pc = (v, q) => { const s = [...v].sort((x, y) => x - y); return s.length ? +s[Math.min(s.length - 1, Math.floor(q * s.length))].toFixed(3) : null; }, sum = { pages: rows.length, ways: {}, by_form: {} };
for (const k in WAYS) { const d = rows.flatMap(r => r[k].diff); sum.ways[k] = { same_number_of_lines: rows.filter(r => r[k].same).length, off_by_more_than_one: rows.filter(r => Math.abs(r[k].py - r[k].js) > 1).length, grey_levels_apart_50_95_99_max: [pc(d, .5), pc(d, .95), pc(d, .99), pc(d, 1)], width_apart_95: pc(rows.filter(r => r[k].same).map(r => r[k].width), .95), ms_50_95: [pc(rows.map(r => r[k].ms), .5), pc(rows.map(r => r[k].ms), .95)] }; }
for (const f of new Set(rows.map(r => r.form))) sum.by_form[f] = Object.fromEntries(Object.keys(WAYS).map(k => [k, `${rows.filter(r => r.form === f && r[k].same).length}/${rows.filter(r => r.form === f).length}`]));
if (OLD) sum.v9_lines_byte_for_byte_as_before = `${rows.filter(r => r.v9.asBefore).length}/${rows.length}`;
const v = sum.ways.v18; sum.rule = { '1 same number of lines on 98% of pages': v.same_number_of_lines >= .98 * rows.length, '2 lines at most 3 grey levels apart, 95% of lines': v.grey_levels_apart_50_95_99_max[1] <= 3, ...(OLD ? { "3 V9's lines unchanged on every page": rows.every(r => r.v9.asBefore) } : {}) };
console.log(JSON.stringify(sum, null, 1)); if (process.argv[4]) fs.writeFileSync(process.argv[4], JSON.stringify(sum, null, 1) + '\n'); process.exit(Object.values(sum.rule).every(Boolean) ? 0 : 1);
