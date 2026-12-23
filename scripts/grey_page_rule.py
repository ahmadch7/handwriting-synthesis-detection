"""Page rule: score a page's lines on GREY pixels and average over >= 4 lines (shipped model, no retraining).

python scripts/grey_page_rule.py
Threshold: lowest page score that flags no GNHK *train* page with >= MIN_LINES lines (never set on test data).
Rule fixed before running (Dec 22, 2026): use it only if 0 real test pages are flagged and > 50% of fake pages caught.
Caveat: page scores of the real test sets had been looked at in aggregate before this rule was written.
V6 (added Dec 23, 2026, before any V6 page result): `grey_page_rule.py v6` applies the identical
procedure and rule to V6. It is a second test beside scripts/v6_gate.py, not a replacement for it.
V7 (added Dec 23, 2026, before V7 was trained): same again, but the threshold uses only the half of the
GNHK train pages that V7 never trained on (outputs/m11/calib_pages.txt).
Fake pages: 40 per generator, 10 test lines each at 2x on white, cut and scored like an upload."""
import json,random,sys
from pathlib import Path
import cv2,numpy as np,pandas as pd
from hwsd.detector.infer import Detector
from hwsd.preprocess.pipeline import preprocess_photo_grey
MODEL=sys.argv[1] if len(sys.argv)>1 else "v1"; MIN_LINES=4
CSV,CKPT,MET,OUT={"v1":("greyscores_v1_v3b_v4","checkpoints/detector_mix.pt","outputs/m5/mix_metrics.json","results/grey_page_rule.json"),
                  "v6":("greyscores_v1_v6","checkpoints/detector_v6.pt","outputs/m10/metrics.json","results/grey_page_rule_v6.json"),
                  "v7":("greyscores_v7","checkpoints/detector_v7.pt","outputs/m11/metrics.json","results/grey_page_rule_v7.json")}[MODEL]
d=pd.read_csv(f"outputs/grey/{CSV}.csv")
pg=lambda s:(lambda g:g[g["size"]>=MIN_LINES])(d[d["set"]==s].groupby("item")[MODEL].agg(["mean","size"]))
cal=pg("calib_gnhk_train")["mean"]
if MODEL=="v7": cal=cal[cal.index.isin(Path("outputs/m11/calib_pages.txt").read_text().split("\n"))]
 T=float(np.ceil(cal.max()*1000+1)/1000)
out={"min_lines":MIN_LINES,"threshold":T,"calibration_pages":len(cal),"calibration_top5":[round(x,3) for x in sorted(cal)[-5:]],"real":{},"fake":{}}
for s in ["gnhk_test","cvl","imgur5k","friends","ahmad_photos"]:
    p=pg(s)["mean"]; out["real"][s]={"pages":len(p),"flagged":int((p>=T).sum()),"max":round(float(p.max()),3)}
print(json.dumps(out,indent=1),flush=True)
D=Detector(CKPT,MET)
for k,dr in {"onedm":"data/m5_mix/test/fake","fonts_unseen":"data/m5_fontB/test/fake","constant":"data/m5_constant/test/fake","vatr":"data/m6_vatr/test/fake","real_iam_pages":"data/m5_mix/test/real"}.items():
    fs=random.Random("grey-page").sample(sorted(Path(dr).glob("*.png")),400); sc=[]
    for i in range(40):
        ims=[cv2.resize(cv2.imread(str(f),0),None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC) for f in fs[i*10:i*10+10]]
        W=max(m.shape[1] for m in ims)+300; P=np.full((300+190*10,W),255,np.uint8)
        for j,m in enumerate(ims): P[150+190*j:150+190*j+128,150:150+m.shape[1]]=m
        ls=preprocess_photo_grey(P); sc.append(np.mean([D.score_line(x).score for x in ls]) if len(ls)>=MIN_LINES else 0)
    out["fake" if k!="real_iam_pages" else "real"][k]={"pages":40,"flagged":int((np.array(sc)>=T).sum()),"median":round(float(np.median(sc)),3),"max":round(float(max(sc)),3)}
    print(k,out["fake" if k!="real_iam_pages" else "real"][k],flush=True)
Path(OUT).write_text(json.dumps(out,indent=1)); print("DONE",flush=True)