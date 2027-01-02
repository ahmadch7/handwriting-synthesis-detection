// node tests/browser/same_answer.mjs DIR OLD_APP_JS [OUT.json]    (from the repo root; needs Playwright. DIR: pictures (.png) to check)
// Does demo/app.js still give the same lines (byte for byte) and the same answer as an older app.js, and how long do both take?
// PART=lines or PART=answers does one half. TABS=4 is quicker but spoils the timing: for that use one tab, RUNS=2, and run nothing else.
// WAYS=as_set leaves out the lines with the second try switched on; EVERY=4 takes every fourth picture.
import { createRequire } from 'module'; import http from 'http'; import fs from 'fs'; import path from 'path';
const { chromium } = createRequire(import.meta.url)('playwright'), R = process.cwd(), D = path.resolve(process.argv[2]), OLD = path.resolve(process.argv[3]), { PART } = process.env, RUNS = +(process.env.RUNS || 1), TABS = +(process.env.TABS || 1), WAYS = (process.env.WAYS || 'as_set,second_try').split(','), EVERY = +(process.env.EVERY || 1);
const mt = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.wasm': 'application/wasm', '.css': 'text/css' };
const serve = (port, app) => http.createServer((q, r) => { const u = decodeURIComponent(q.url.split('?')[0]), f = u.startsWith('/_t/') ? path.join(D, u.slice(4)) : app && u.endsWith('/demo/app.js') ? app : path.join(R, u); fs.readFile(f, (e, d) => { r.writeHead(e ? 404 : 200, { 'content-type': mt[path.extname(f)] || 'application/octet-stream' }); r.end(d); }); }).listen(port);
const pages = fs.readdirSync(D).filter(f => f.endsWith('.png')).sort().filter((_, i) => i % EVERY === 0).map(f => '/_t/' + f), samples = fs.readdirSync(path.join(R, 'demo/samples')).map(f => '/demo/samples/' + f);
const srv = [serve(8271, null), serve(8272, OLD)], b = await chromium.launch(), rows = []; let errors = 0;
const open = async port => { const g = await b.newPage(); g.on('pageerror', e => { errors++; console.log('PAGE ERROR', e.message); }); await g.goto(`http://localhost:${port}/demo/index.html`); await g.waitForFunction(() => window.hwsdDemo?.ready(), null, { timeout: 180000 }); return g; };
const lines = (g, url, runs) => g.evaluate(async ([url, runs, ways]) => {     // with V9's settings as loaded, then with the second try switched on
  const cv = await getCv(), im = await createImageBitmap(await (await fetch(url)).blob()), c = new OffscreenCanvas(im.width, im.height), x = c.getContext('2d'); x.drawImage(im, 0, 0);
  const rgba = cv.matFromImageData(x.getImageData(0, 0, c.width, c.height)), gray = new cv.Mat(); cv.cvtColor(rgba, gray, cv.COLOR_RGBA2GRAY); rgba.delete(); const before = Uint8Array.from(gray.data), out = {}, was = MODELS.page.rescue;
  const hash = async a => [...new Uint8Array(await crypto.subtle.digest('SHA-256', a))].join('.');
  for (const [k, on] of [['as_set', was], ['second_try', true]].filter(([k]) => ways.includes(k))) {
    MODELS.page.rescue = on; let ms = Infinity, sig; for (let i = 0; i < runs; i++) { const t = performance.now(), ls = pageLines(cv, gray); ms = Math.min(ms, performance.now() - t); sig = []; for (const l of ls) { sig.push([l.cols, l.rows, await hash(Uint8Array.from(l.data)), (l.corners || []).flat().join()]); l.delete(); } }
    out[k] = { ms, n: sig.length, sig: JSON.stringify(sig) };
  }
  MODELS.page.rescue = was; const d = gray.data; out.same_page = before.every((v, i) => v === d[i]); out.rescue_set = was; gray.delete(); return out;
}, [url, runs, WAYS]);
const answer = (g, url) => g.evaluate(async url => {
  const f = new File([await (await fetch(url)).blob()], url.split('/').pop(), { type: url.endsWith('.pdf') ? 'application/pdf' : 'image/png' }), t = performance.now(), text = id => document.getElementById(id).textContent;
  await window.hwsdDemo.handle(f); const ms = performance.now() - t, rs = document.getElementById('linesBox').hidden ? [] : current.results;
  return { ms, label: text('vlabel'), sig: JSON.stringify([text('vlabel'), text('vtext'), text('advice'), text('facts'), text('why'), window.hwsdDemo.last(), rs.map(r => [r.score, r.corners])]) };
}, url);
const todo = [...(PART === 'answers' ? [] : pages.map(u => ['lines', u])), ...(PART === 'lines' ? [] : [...samples, ...pages].map(u => ['answers', u]))];
await Promise.all(Array.from({ length: TABS }, async () => { const neu = await open(8271), old = await open(8272);
  for (let q; (q = todo.shift());) { const [part, u] = q, f = part === 'lines' ? g => lines(g, u, RUNS) : g => answer(g, u), a = await f(old), c = await f(neu);
    const same = part === 'answers' ? a.sig === c.sig : WAYS.every(k => a[k].sig === c[k].sig) && c.same_page; if (!same) console.log('NOT THE SAME', part, u); rows.push({ part, u, same, a, c }); } }));
await b.close(); srv.forEach(s => s.close());
const at = (v, q) => { const s = [...v].sort((x, y) => x - y); return Math.round(s[Math.min(s.length - 1, Math.floor(q * s.length))]); }, time = (o, c) => ({ old_ms_50_95_max: [.5, .95, 1].map(q => at(o, q)), new_ms_50_95_max: [.5, .95, 1].map(q => at(c, q)), median_ratio: +(at(c, .5) / at(o, .5)).toFixed(3), slowest_ratio: +(at(c, 1) / at(o, 1)).toFixed(3), worst_page_ratio: +Math.max(...o.map((v, i) => c[i] / v)).toFixed(3) });
const L = rows.filter(r => r.part === 'lines'), A = rows.filter(r => r.part === 'answers'), sum = { tabs: TABS, runs: RUNS, page_errors: errors };
if (L.length) { sum.lines = { pages: L.length, page_untouched: L.filter(r => r.c.same_page).length, second_try_in_settings_file: L[0].c.rescue_set }; for (const k of WAYS) sum.lines[k] = { same: L.filter(r => r.a[k].sig === r.c[k].sig).length, pages_with_lines: L.filter(r => r.c[k].n).length, ...time(L.map(r => r.a[k].ms), L.map(r => r.c[k].ms)) }; }
if (A.length) { const P = A.filter(r => r.u.startsWith('/_t/')), v = {}; A.forEach(r => { v[r.c.label] = (v[r.c.label] || 0) + 1; }); sum.answers = { files: A.length, same: A.filter(r => r.same).length, verdicts: v, flagged: A.filter(r => r.c.label === 'Likely AI-generated').map(r => r.u.split('/').pop()), pages: P.length, ...(P.length ? time(P.map(r => r.a.ms), P.map(r => r.c.ms)) : {}) }; }
console.log(JSON.stringify(sum, null, 1)); if (process.argv[4]) fs.writeFileSync(process.argv[4], JSON.stringify(sum, null, 1) + '\n'); process.exit(rows.every(r => r.same) && !errors ? 0 : 1);
