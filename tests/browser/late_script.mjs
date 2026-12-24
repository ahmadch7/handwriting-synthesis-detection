// node tests/browser/late_script.mjs 6000   (from the repo root; needs Chrome)
// app.js arrives late, after OpenCV has finished. Up to 0.5.0 this froze the tab for good.
import p from 'puppeteer-core' /* npm i puppeteer-core */; import http from 'http'; import fs from 'fs'; import path from 'path';
const R=process.argv[3]||process.cwd(),mt={'.html':'text/html','.js':'text/javascript','.mjs':'text/javascript','.json':'application/json','.wasm':'application/wasm','.css':'text/css'};
http.createServer((q,r)=>{const f=path.join(R,decodeURIComponent(q.url.split('?')[0]));const go=()=>fs.readFile(f,(e,d)=>{r.writeHead(e?404:200,{'content-type':mt[path.extname(f)]||'application/octet-stream'});r.end(d)});f.endsWith('/app.js')?setTimeout(go,+process.argv[2]):go()}).listen(8251);
const b=await p.launch({executablePath:'/usr/bin/google-chrome',args:['--no-sandbox'],protocolTimeout:25000}),g=await b.newPage();
g.goto('http://localhost:8251/demo/index.html').catch(()=>{});
const t=Date.now();let ok=false;while(Date.now()-t<30000){try{ok=await g.evaluate(()=>!!window.hwsdDemo?.ready())}catch(e){console.log('FROZEN:',e.message.slice(0,80));break}if(ok)break;await new Promise(r=>setTimeout(r,300))}
console.log('app.js delay',process.argv[2],'ms -> ready',ok,((Date.now()-t)/1000).toFixed(1)+'s');b.process().kill('SIGKILL');process.exit(ok?0:1);
