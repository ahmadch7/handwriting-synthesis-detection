# How often does noise alone reach the 10-point rule, and how often does a true gain reach it? Simulated page scores, no real data.
# Group sizes 24, 62, 54, 108 from the brief. ASSUMED: 425 real practice pages, two readers per arm, reader noise as below.
import numpy as np
rng=np.random.default_rng(18); G=[24,62,54,108]
def run(gain, nreal, reader_sd, B=3000, forms=3):
    out=[]; aw=[]
    for _ in range(B):
        d=[]
        # page difficulty shared by all readers and forms; run A judges groups 0,1; run B judges 2,3
        diff=[rng.standard_normal(n) for n in G]; real=rng.standard_normal(nreal)
        for arm in (0,1):
            c=np.zeros(4)
            for run_,gs in enumerate(((0,1),(2,3))):
                for rd in range(2):
                    for f in range(forms):
                        r=real*.7+.7*rng.standard_normal(nreal); lim=np.sort(r)[-max(1,int(round(.01*nreal)))-0]
                        for g in gs:
                            base=SHIFT[g]+rng.normal(0,reader_sd)*1.0/np.sqrt(1)
                            s=base+(GA if arm else 0)+diff[g]*.7+.7*rng.standard_normal(G[g]); c[g]+=(s>lim).mean()/(2*forms)
            d.append(c.mean())
        out.append(d[1]-d[0])
    return np.array(out)
SHIFT=[2.,1.6,1.5,1.7]
for nreal in (200,425):
  for sd in (.2,.4):
    for GA in (0,.3,.5):
        x=run(GA,nreal,sd,B=600); print(nreal,sd,"shift",GA,"mean gain %.1f sd %.1f P(>=10) %.2f"%(100*x.mean(),100*x.std(),(x>=.10).mean()))
