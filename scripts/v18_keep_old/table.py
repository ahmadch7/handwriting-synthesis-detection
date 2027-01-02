"""The table of the rule. python table.py SEED ... """
import sys,os,json; S=os.environ["KEEP_OLD"]; import numpy as np
OLDK,NEWK=("font","pasted","mono"),("redraw","smooth"); REAL=("human","cremma")
def load(n): z=np.load(S+f"/scores/{n}.npz"); return {k:z[k] for k in z.files}
def limits(d): v=d["s"][(d["part"]=="limit")&np.isin(d["kind"],REAL)]; v=v[np.isfinite(v)]; return v.max()+.5,np.quantile(v,.99)
def measure(readers,which=0):
    """Flagged if one of the readers is over its own limit; catch per kind (clean and photo), false alarms per real set (all forms)."""
    D=[load(r) for r in readers]; d=D[0]; hit=np.zeros(len(d["s"]),bool)
    for x in D: hit|=np.nan_to_num(x["s"],nan=-99.)>=limits(x)[which]
    t=d["part"]=="test"; cp=np.isin(d["form"],("raw","photo")); r={k:100*hit[t&cp&(d["kind"]==k)].mean() for k in OLDK+NEWK}
    for k in REAL:
        m=t&(d["kind"]==k)&np.isfinite(d["s"]); r["fa_"+k]=100*hit[m].mean(); r["n_"+k]=(int(hit[m].sum()),int(m.sum()))
    r["OLD"]=np.mean([r[k] for k in OLDK]); r["NEW"]=np.mean([r[k] for k in NEWK]); return r
def arms(seed): return {"old reader":["oldreader_0"],**{a:[f"{a}_{seed}"] for a in("base","none","more","teacher","small","short")},"two":["oldreader_0",f"base_{seed}"],"two-none":["oldreader_0",f"none_{seed}"]}
if __name__=="__main__":
    seeds=sys.argv[1:]
    for which,name in((0,"limit = highest + 0.5"),(1,"limit = 1% of the limit pages")):
        print("\n"+name); print(f"{'':11}"+"".join(f"{k:>9}" for k in OLDK+("OLD",)+NEWK+("NEW","fa_human","fa_cremma"))+"   OLD by seed | NEW by seed")
        for a in arms(0):
            R=[measure(arms(s)[a],which) for s in seeds if all(os.path.exists(S+f"/scores/{n}.npz") for n in arms(s)[a])]
            if R: print(f"{a:11}"+"".join(f"{np.mean([r[k] for r in R]):9.1f}" for k in OLDK+("OLD",)+NEWK+("NEW","fa_human","fa_cremma")),"  ",[round(r["OLD"]) for r in R],[round(r["NEW"]) for r in R],[r["n_human"][0] for r in R],[r["n_cremma"][0] for r in R],R[0]["n_human"][1],R[0]["n_cremma"][1])
