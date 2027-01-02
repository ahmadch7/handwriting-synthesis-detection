"""One file with all lines, shared by all processes: lines.npy, and meta.pkl with the same rows in the same order."""
import pickle,numpy as np; M={};A=[];at=0
for f in("csafe","cremma"):
    O=pickle.load(open(f"pages_{f}.pkl","rb")); m=[]
    for o in O:
        n=len(o[6]) if o[6] is not None and not isinstance(o[6],str) else 0
        if n: A.append(o[6])
        m.append(o[:6]+((at,at+n) if n else None,)); at+=n
    M[f]=m
    del O
L=np.lib.format.open_memmap("lines.npy",mode="w+",dtype=np.uint8,shape=(at,64,640)); i=0
while A: a=A.pop(0); L[i:i+len(a)]=a; i+=len(a)
L.flush(); pickle.dump(M,open("meta.pkl","wb")); print(at,"lines")
