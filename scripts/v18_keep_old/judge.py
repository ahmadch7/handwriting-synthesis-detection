"""python judge.py NAME ... -> scores/NAME.npz: one score per page x form (limit and test pages), nan = no answer"""
import sys,os,pickle; S=os.environ["KEEP_OLD"]; sys.path[:0]=[os.path.dirname(os.path.abspath(__file__))]; import numpy as np,torch
from net import v9; from read import line_logits
def pages():
    X=np.load(S+"/lines.npy",mmap_mode="r"); M=pickle.load(open(S+"/meta.pkl","rb")); O=[o[:6]+(X[o[6][0]:o[6][1]] if o[6] else [],) for f in("csafe","cremma") for o in M[f]]; return [o for o in O if o[0] in("limit","test") and o[5]!=-2 and o[5]!=-1]
if __name__=="__main__":
    torch.set_num_threads(int(os.environ.get("T","1"))); O=pages(); os.makedirs(S+"/scores",exist_ok=True)
    for name in sys.argv[1:]:
        n=v9(); name=="v9" or n.load_state_dict(torch.load(S+f"/models/{name}.pt")); n=n.eval().to(memory_format=torch.channels_last); ok=[o for o in O if o[5]>=4]; z=np.concatenate([line_logits(n,np.concatenate([o[6] for o in ok[i:i+60]])) for i in range(0,len(ok),60)]); c=np.cumsum([0]+[len(o[6]) for o in ok]); s={id(o):z[a:b].mean() for o,a,b in zip(ok,c,c[1:])}
        np.savez(S+f"/scores/{name}.npz",s=np.array([s.get(id(o),np.nan) for o in O]),part=[o[0] for o in O],kind=[o[1] for o in O],who=[o[2] for o in O],form=[o[4] for o in O])
