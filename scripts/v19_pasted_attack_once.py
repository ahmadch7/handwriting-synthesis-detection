"""Found afterwards: pasted pages sent by chat ONCE, and bent by 6%.   python scripts/v19_pasted_attack_once.py FOLDER_WITH_pastes58.jsonl"""
import sys,json,cv2,numpy as np; sys.path[:0]=["scripts","src"]; cv2.setNumThreads(1)
import v19_pasted_attack as A, v19_letters as L, v19_letters_study as T, v18_degrade as G
from concurrent.futures import ProcessPoolExecutor
def one(w):
    o=[]
    for k in (1,3,10):
        for ch in ("exact","bend 4","bend 6"):
            g=T.pasted(w,k,ch,15,58); g=np.clip(g[0] if isinstance(g,tuple) else g,0,255).astype(np.uint8); r=np.random.default_rng([61,int(w[1:]),k,len(ch)])
            for c,q in (("as is",g),("chat once",G.degrade(g,r))):
                if ch=="bend 6" or c=="chat once": o.append((k,ch,c,L.page_check(q)["value"]))
    return o
ws=sorted({json.loads(x)["person"] for x in open(sys.argv[1]+"/pastes58.jsonl") if '"k"' in x}); C={}
with ProcessPoolExecutor(3) as e:
    for o in e.map(one,ws):
        for k,ch,c,v in o: q=C.setdefault(f"{k} copies, {ch}, {c}",[0,0]); q[0]+=1; q[1]+=v is not None and v>=2.26
print(len(ws)); json.dump(C,open(sys.argv[1]+"/once58.json","w"),indent=1); [print(k,v) for k,v in C.items()]
