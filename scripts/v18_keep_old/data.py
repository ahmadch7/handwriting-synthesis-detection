import os,sys; S=os.environ["KEEP_OLD"]; os.chdir(S+"/run"); sys.path[:0]=[os.path.dirname(os.path.abspath(__file__))]
import numpy as np,glob,csv,pickle; from concurrent.futures import ProcessPoolExecutor
def people():
    W=sorted(os.path.basename(f)[:5] for f in glob.glob("../csafe/*.png")); W=[W[i] for i in np.random.default_rng(54).permutation(len(W))]; return dict(old=W[:90],new=W[90:210],limit=W[210:325],test=W[325:])
def cremma():
    r=list(csv.DictReader(open("../cremma/repo/public_metadata.csv",encoding="utf-8"))); at={os.path.basename(f):f for f in glob.glob("../cremma/repo/data/*/*.png")}; teen={x["writer_name"] for x in r if "teen" in x["extra_comment"]}; P=sorted({x["writer_name"] for x in r}-teen); P=[P[i] for i in np.random.default_rng(54).permutation(len(P))]; n=len(P)//3; h={p:("train" if i<n else "limit" if i<2*n else "test") for i,p in enumerate(P)}; return [(at[x["filename"]],h[x["writer_name"]],P.index(x["writer_name"])) for x in r if x["writer_name"] in set(P) and x["filename"] in at]
def fonts(): p=np.random.default_rng(54).permutation(81).tolist(); return p[:45],p[45:]
def writing(f):
    """A CREMMA page without its printed form: from the first to the last marked line, everything else painted as paper."""
    import cv2,re; g=cv2.imread(f,0); t=open(f[:-4]+".xml",encoding="utf-8").read(); P=[np.array([int(float(v)) for v in q.split()]).reshape(-1,2) for b in re.findall(r"<TextLine\b.*?</TextLine>",t,re.S) for q in re.findall(r'<Polygon POINTS="([^"]+)"',b)[:1]]
    if not P: return None
    m=np.zeros_like(g); [cv2.fillPoly(m,[q.astype(np.int32)],255) for q in P]; h=int(np.median([np.ptp(q[:,1]) for q in P])); m=cv2.dilate(m,np.ones((max(3,h//10)|1,)*2,np.uint8)); y,x=np.where(m>0); c=(slice(max(0,y.min()-h//2),y.max()+h//2),slice(max(0,x.min()-h//2),x.max()+h//2)); return np.where(m>0,g,np.uint8(np.percentile(g[c],75)))[c]
def job(j):
    import cv2; cv2.setNumThreads(1); import gen as G
    part,k,a,s,sh=j; out=[]
    try: g=writing(a) if k=="cremma" else G.page(k,a,s,sh)
    except Exception as e: return [(part,k,str(a),s,"",-1,type(e).__name__)]
    if g is None: return [(part,k,str(a),s,"",-2,None)]
    for f in ("raw","chat","photo"):
        try: n,L=G.lines(G.form(g,f,k,os.path.basename(str(a)),s),who=f"{k}|{os.path.basename(str(a))}|{s}|{f}")
        except Exception as e: n,L=-1,type(e).__name__
        out.append((part,k,str(a),s,f,n,L))
    return out
def jobs(which):
    P=people(); A,B=fonts(); J=[(p,"human",w,0,None) for p in P for w in P[p]]
    J+=[("old","font",f,s,P["old"][(i*3+s)%90]) for i,f in enumerate(A) for s in range(3)]+[("old","pasted",w,s,None) for w in P["old"] for s in range(2)]
    J+=[("new",k,w,0,None) for k in("redraw","smooth") for w in P["new"]]+[("test",k,w,0,None) for k in("redraw","smooth","pasted") for w in P["test"][:110]]
    J+=[("test",k,f,s,P["test"][(i*2+s)%150]) for k in("font","mono") for i,f in enumerate(B) for s in(0,1)]
    return J if which=="csafe" else [(p,"cremma",f,0,None) for f,p,_ in cremma()]
if __name__=="__main__":
    J=jobs(sys.argv[1]); from collections import Counter; print(len(J),Counter((j[0],j[1]) for j in J),flush=True); O=[]
    with ProcessPoolExecutor(4) as ex:
        for i,o in enumerate(ex.map(job,J,chunksize=4)): O+=o; i%200==0 and print(i,flush=True)
    pickle.dump(O,open(f"../pages_{sys.argv[1]}.pkl","wb")); print("read (4 lines or more) of pages x forms:",{k:(sum(1 for o in O if (o[0],o[1])==k and o[5]>=4),sum(1 for o in O if (o[0],o[1])==k)) for k in sorted({(o[0],o[1]) for o in O})}, "errors",Counter(o[6] for o in O if o[5]==-1))
