"""Task 45: one reader with as many lines as V18 (192,000), seed 101, judged like the others.   PYTHONPATH=src:scripts python scripts/v18_nonsense_long.py -> results/v18_nonsense_long.json
Trained with: import v18_nonsense as N; N.Q.LINES = 192000; N.train('letters', 101, 3)
The 0.525 on its own training lines comes from the first 800 lines of letters_0.npz, scored apart."""
import sys,json,numpy as np; sys.path[:0]=['src','scripts']; import v18_nonsense as N; Q=N.Q
_,M=Q.load('judge_letters'); v=np.array([m['version'] for m in M]); old=json.load(open('results/v18_nonsense.json')); out={}
def val(name,b,n):
    k=(v=='clean 0')|(v==b); s=np.asarray([json.loads((N.DIR/'scores'/f).read_text())['scores']['judge_letters|end'] for f in name]); assert s.shape[1]==len(M); L=[{'number':m['number'],'hand':m['hand'],'label':int(m['version']==b)} for m,q in zip(M,k) if q]; return N.paired(s[:,k],L,n)
print('check against the published 60,000-line value:',val(['letters_1.json','letters_2.json','letters_3.json'],'nonsense 0.3',20)['each seed'],old['letters']['its own question']['each seed'],flush=True)
for b in ('nonsense 0.1','nonsense 0.3','nonsense 0.6','human 0.3'): out[b]=val(['letters_101.json'],b,300); print(b,out[b]['value'],out[b]['range_90'],flush=True)
g=json.loads((N.DIR/'scores'/'letters_101.json').read_text()); json.dump({'lines':192000,'seeds':[101],'against clean lines':out,'own training lines (800 of them)':.525,'loss, start and end':[g['loss'][0],g['loss'][-1]]},open('results/v18_nonsense_long.json','w'),indent=1); print(g['loss'][-1])
