"""After the run, exploratory: which evaluation writers fall outside the human range, and does it depend on the split? (docs/v18_csafe_results.md)"""
import sys,json,numpy as np,cv2; sys.path.insert(0,'scripts')
import v18_csafe_study as v
from concurrent.futures import ProcessPoolExecutor
def f(j): cv2.setNumThreads(1); return v.measure(cv2.imread(f'data/csafe/{j[0]}_s{j[1]:02d}_pLND_r01.png',0))
if __name__=='__main__':
    sp=json.load(open(v.LIST))['split']; J=[(w,s) for k in sp for w in sp[k] for s in (1,2,3)]
    with ProcessPoolExecutor(4) as ex: F=dict(zip(J,ex.map(f,J,chunksize=4)))
    G=lambda ws: np.array([[F[w,s] for s in (1,2,3)] for w in ws])
    P=G(sp['fit']).reshape(-1,12); mu=P.mean(0); C=np.cov(P.T); C=.9*C+.1*np.diag(np.diag(C)); Ci=np.linalg.inv(C)
    D=lambda X: np.sqrt(np.einsum('...i,ij,...j',X-mu,Ci,X-mu))
    cal=np.sort(D(G(sp['cal'])).ravel()); lim=cal[min(int(np.ceil(.95*46)),45)-1]; print('limit',lim,'cal top',cal[-6:].round(1),'fit outside',(D(P)>lim).sum(),'/90')
    e=D(G(sp['eval']))
    for w,d in zip(sp['eval'],e): 
        z=(G([w])[0].mean(0)-mu)/P.std(0); i=np.argsort(-abs(z))[:2]; print(w,d.round(1),(d>lim).sum(),[(v.NAMES[k],round(float(z[k]),1)) for k in i])
    # how the share inside grows with the number of reference writers (all 60 writers, random splits, exploratory)
    A=G(sp['fit']+sp['cal']+sp['eval']); r=np.random.default_rng(1)
    for n in (10,20,30,40):
        o=[]
        for _ in range(300):
            p=r.permutation(60); X=A[p[:n]].reshape(-1,12); m=X.mean(0); c=np.cov(X.T); c=.9*c+.1*np.diag(np.diag(c)); ci=np.linalg.inv(c)
            q=lambda Y: np.sqrt(np.einsum('...i,ij,...j',Y-m,ci,Y-m)); k=np.sort(q(A[p[n:n+10]]).ravel()); o.append((q(A[p[n+10:]])<=k[min(int(np.ceil(.95*31)),30)-1]).mean())
        print(n,'reference writers: inside',np.mean(o).round(3),'5-95% of splits',np.percentile(o,[5,95]).round(2))
