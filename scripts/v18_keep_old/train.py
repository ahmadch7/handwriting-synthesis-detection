"""python train.py ARM SEED LINES THREADS -> models/ARM_SEED.pt"""
import sys,os,pickle,time,copy; S=os.environ["KEEP_OLD"]; sys.path[:0]=[os.path.dirname(os.path.abspath(__file__))]; import numpy as np,torch,torch.nn.functional as F
from net import v9,Net; from read import width
def load():
    X=np.load(S+"/lines.npy",mmap_mode="r"); M=pickle.load(open(S+"/meta.pkl","rb")); return [o[:6]+(X[o[6][0]:o[6][1]] if o[6] else [],) for f in("csafe","cremma") for o in M[f]]
def pools(O):
    """{group: [ [lines of one page x form] ]}: a page is drawn first, then a line of it."""
    P={}
    for part,k,a,s,f,n,L in O:
        if part in("old","new","train") and n>=1 and len(L): P.setdefault((part,k),[]).append([(l,width(l)) for l in L])
    return P
def draw(P,g,r):
    q=P[g]; pg=q[r.integers(len(q))]; l,w=pg[r.integers(len(pg))]; x=r.integers(0,w-255); c=l[:,x:x+256].astype(np.float32)/255
    if r.random()<.5: c=1-(1-c)*r.uniform(.7,1.25)          # ink a little paler or darker, the same on both sides
    return np.clip(c,0,1)
ARMS={"oldreader":(1.,1e-4,1.,0),"base":(.2,2e-4,1.,0),"none":(0.,2e-4,1.,0),"more":(.5,2e-4,1.,0),"teacher":(.2,2e-4,1.,1),"small":(.2,5e-5,1.,0),"short":(.2,2e-4,.25,0)}          # share of older AI, rate, share of the lines, teacher
def main(arm,seed,lines,threads):
    torch.set_num_threads(threads); torch.manual_seed(seed); share,rate,cut,teach=ARMS[arm]; r=np.random.default_rng([54,seed]); P=pools(load()); bs=64; steps=int(lines*cut)//bs; n=v9()
    if arm!="oldreader": n.load_state_dict(torch.load(S+f"/models/oldreader_0.pt"))
    T=copy.deepcopy(n).eval().to(memory_format=torch.channels_last) if teach else None; n=n.to(memory_format=torch.channels_last); opt=torch.optim.AdamW(n.parameters(),rate,weight_decay=1e-4); avg=[p.detach().clone() for p in n.parameters()]; t=time.time()
    for i in range(steps):
        k=int(4*i/steps); lr=rate*.5*(1+np.cos(np.pi*k/4))
        for g in opt.param_groups: g["lr"]=lr
        G=[("train","cremma") if r.random()<.3 else ("old" if arm=="oldreader" or r.random()<.43 else "new","human") for _ in range(bs//2)]+[("old",("font","pasted")[r.integers(2)]) if r.random()<share else ("new",("redraw","smooth")[r.integers(2)]) for _ in range(bs//2)]
        x=torch.from_numpy(np.stack([draw(P,g,r) for g in G])[:,None]).to(memory_format=torch.channels_last); y=torch.zeros(bs); y[bs//2:]=1
        with torch.autocast("cpu",torch.bfloat16): z=n(x)
        z=z.float(); loss=F.binary_cross_entropy_with_logits(z,y)
        if teach:
            m=torch.tensor([g[0]=="old" or g[1] in("human","cremma") for g in G])
            with torch.no_grad(),torch.autocast("cpu",torch.bfloat16): q=T(x[m])
            loss=loss+F.binary_cross_entropy_with_logits(z[m],torch.sigmoid(q.float()))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); d=min(.998,(1+i)/(10+i))
        with torch.no_grad():
            for a,p in zip(avg,n.parameters()): a.lerp_(p,1-d)
    with torch.no_grad():
        for a,p in zip(avg,n.parameters()): p.copy_(a)
    os.makedirs(S+"/models",exist_ok=True); torch.save(n.state_dict(),S+f"/models/{arm}_{seed}.pt"); print(arm,seed,steps,"steps",round(time.time()-t),"s, last loss",round(float(loss),3),flush=True)
if __name__=="__main__": main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))
