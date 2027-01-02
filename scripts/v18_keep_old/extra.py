"""Thought of AFTER the first table: two readers at the same price as one. python extra.py SEED ..."""
import sys,numpy as np,table as T
def ev(readers,add):
    D=[T.load(r) for r in readers]; d=D[0]; hit=np.zeros(len(d["s"]),bool); any_answer=np.isfinite(d["s"])
    for x in D: hit|=np.nan_to_num(x["s"],nan=-99.)>=T.limits(x)[0]+add
    t=d["part"]=="test"; cp=np.isin(d["form"],("raw","photo")); c={k:100*hit[t&cp&(d["kind"]==k)].mean() for k in T.OLDK+T.NEWK}; fa=int(hit[t&np.isin(d["kind"],T.REAL)&any_answer].sum())
    return fa,np.mean([c[k] for k in T.OLDK]),np.mean([c[k] for k in T.NEWK])
def auc(n,k):
    d=T.load(n); t=(d["part"]=="test")&np.isfinite(d["s"]); a=d["s"][t&(d["kind"]==k)]; r=d["s"][t&np.isin(d["kind"],T.REAL)]; return float((a[:,None]>r[None]).mean())
if __name__=="__main__":
    seeds=sys.argv[1:]; print("seed arm: false alarms of 630, OLD, NEW | limits raised by x until no more false alarms than base: x, false alarms, OLD, NEW")
    for s in seeds:
        b=ev([f"base_{s}"],0.); print(s,"base",[round(float(v),1) for v in b])
        for a in ("old reader","two","two-none"):
            R=T.arms(s)[a]; x=next((x for x in np.arange(0,12,.1) if ev(R,x)[0]<=b[0]),None); print(s,f"{a:10}",[round(float(v),1) for v in ev(R,0.)],"|",None if x is None else (round(float(x),1),*[round(float(v),1) for v in ev(R,x)]))
    print("\nshare of pairs (artificial, real) in the right order, mean of seeds"); print(f"{'':11}"+"".join(f"{k:>8}" for k in T.OLDK+T.NEWK))
    for a in ("old reader","base","none","more","teacher","small","short"): print(f"{a:11}"+"".join(f"{np.mean([auc(T.arms(s)[a][0],k) for s in seeds]):8.3f}" for k in T.OLDK+T.NEWK))
    d=T.load("oldreader_0"); m=(d["part"]=="test")&np.isin(d["kind"],T.REAL)&(np.nan_to_num(d["s"],nan=-99)>=T.limits(d)[0]); print("\nold reader's false alarms: different pages",len(set(d["who"][m])),"forms",sorted(d["form"][m].tolist()))
    for s in seeds: x=T.load(f"base_{s}"); m=(x["part"]=="test")&np.isin(x["kind"],T.REAL)&(np.nan_to_num(x["s"],nan=-99)>=T.limits(x)[0]); print("base",s,"different pages",len(set(x["who"][m])),"also flagged by the old reader",len(set(x["who"][m])&set(d["who"][(d["part"]=="test")&(np.nan_to_num(d["s"],nan=-99)>=T.limits(d)[0])])))
