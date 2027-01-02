import numpy as np,torch
def width(l): 
    """Written part of a padded line."""
    c=np.flatnonzero((l<160).any(0)); return min(640,max(256,int(c[-1])+8 if len(c) else 256))
@torch.no_grad()
def line_logits(net,L,bs=256):
    """Mean logit of a line over windows of 256 with a step of 128, as the product does (but on logits, as V18)."""
    W,o=[],[]
    for i,l in enumerate(L):
        w=width(l); xs=list(range(0,w-255,128)); xs+=[w-256] if xs[-1]!=w-256 else []
        for x in xs: W.append(l[:,x:x+256]); o.append(i)
    if not W: return np.zeros(0)
    W=np.array(W); o=np.array(o); r=[]
    for i in range(0,len(W),bs):
        with torch.autocast("cpu",torch.bfloat16): r.append(net(torch.from_numpy(W[i:i+bs,None].astype(np.float32)/255).to(memory_format=torch.channels_last)).float().numpy())
    r=np.concatenate(r); return np.bincount(o,r,len(L))/np.bincount(o,minlength=len(L))
