import numpy as np, onnx, torch, torch.nn as nn, torch.nn.functional as F
from onnx import numpy_helper
class Block(nn.Module):
    def __init__(s,a,b,st):
        super().__init__(); s.c1=nn.Conv2d(a,b,3,st,1); s.c2=nn.Conv2d(b,b,3,1,1); s.d=nn.Conv2d(a,b,1,st) if (st>1 or a!=b) else None
    def forward(s,x): return F.relu(s.c2(F.relu(s.c1(x)))+(s.d(x) if s.d is not None else x))
class Net(nn.Module):
    """ResNet-18 as in V9's public file: batch normalisation is folded into the convolutions."""
    def __init__(s):
        super().__init__(); s.stem=nn.Conv2d(1,64,7,2,3); s.b=nn.ModuleList([Block(a,b,st) for a,b,st in((64,64,1),(64,64,1),(64,128,2),(128,128,1),(128,256,2),(256,256,1),(256,512,2),(512,512,1))]); s.fc=nn.Linear(512,1)
    def forward(s,x): 
        x=F.max_pool2d(F.relu(s.stem(x)),3,2,1)
        for b in s.b: x=b(x)
        return s.fc(x.mean((2,3))).squeeze(1)
def v9(path=str(__import__("pathlib").Path(__file__).resolve().parents[2]/"src/hwsd/weights/detector_pages.onnx")):
    I={i.name:torch.from_numpy(numpy_helper.to_array(i).copy()) for i in onnx.load(path).graph.initializer}; K=[k for k in I if k.startswith("onnx::Conv")]; n=Net(); order=[n.stem]
    for b in n.b: order+=[b.c1,b.c2]+([b.d] if b.d is not None else [])
    sd=[I[k] for k in K]; assert len(sd)==2*len(order)
    with torch.no_grad():
        for m,w,b in zip(order,sd[::2],sd[1::2]): assert m.weight.shape==w.shape,(m,w.shape); m.weight.copy_(w); m.bias.copy_(b)
        n.fc.weight.copy_(I["net.fc.weight"]); n.fc.bias.copy_(I["net.fc.bias"])
    return n
if __name__=="__main__":
    import onnxruntime as ort,time
    x=np.random.default_rng(0).random((8,1,64,256),np.float32); n=v9().eval(); a=ort.InferenceSession(str(__import__("pathlib").Path(__file__).resolve().parents[2]/"src/hwsd/weights/detector_pages.onnx")).run(None,{"windows":x})[0].ravel(); b=n(torch.from_numpy(x)).detach().numpy(); print("same as the file:",np.abs(a-b).max())
    torch.set_num_threads(4)
    for bf in (False,True):
        m=v9().to(memory_format=torch.channels_last); o=torch.optim.AdamW(m.parameters(),1e-5); X=torch.rand(64,1,64,256).to(memory_format=torch.channels_last); y=torch.randint(0,2,(64,)).float(); t=None
        for i in range(8):
            if i==2: t=time.time()
            with torch.autocast("cpu",torch.bfloat16,enabled=bf): l=F.binary_cross_entropy_with_logits(m(X).float(),y)
            o.zero_grad(); l.backward(); o.step()
        print("bf16" if bf else "fp32",round(6*64/(time.time()-t)),"lines a second, training",flush=True)
