"""Task 41: the word reader with 192,000 lines (seed 101).   PYTHONPATH=src:scripts python scripts/v18_words_or_strokes_long.py. Trained with Q.LINES = 192000; Q.train("a2", 101, 3)"""
import json,sys,numpy as np; sys.path[:0]=['src','scripts']; import v18_words_or_strokes as Q
old=json.load(open('results/v18_words_or_strokes.json')); G={s:json.loads((Q.DIR/'scores'/f'a2_{s}.json').read_text())['scores'] for s in (1,2,3,101)}; print({k:len(v) for k,v in G[101].items()})
k=[x for x in G[1] if x.endswith('|end')]
k.sort(key=lambda x: not x.startswith('judge')); print(k)
_,M=Q.load(k[0].split('|')[0]); y=lambda m:int(m['text']=='A'); print('check',[Q.ranged(np.array([G[s][k[0]]]),M,lambda m:True,y)['value'] for s in (1,2,3)],old['a2']['lines']['each seed'])
r={'lines':192000,'seeds':[101]}
for x in k: _,m=Q.load(x.split('|')[0]); r[x]=Q.ranged(np.array([G[101][x]]),m,lambda m:True,y); print(x,r[x]['value'],r[x]['range_90'])
json.dump(r,open('results/v18_words_or_strokes_long.json','w'),indent=1)
