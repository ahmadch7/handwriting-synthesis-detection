"""Do fakes still get caught when they arrive as a PAGE instead of a clean line crop?

python scripts/page_path_eval.py

Catch rates on line crops skip the photo cleanup; false alarms on real pages were measured with it.
Here the same test lines are put on a white page (at 1x, 2x and 3x size) and scored through
preprocess_photo, exactly like an uploaded page. Writes results/page_path.json."""
import json,random
from pathlib import Path
import cv2,numpy as np
from hwsd.detector.infer import Detector
from hwsd.preprocess.pipeline import preprocess_photo
D=Detector("checkpoints/detector_mix.pt","outputs/m5/mix_metrics.json"); T=D.threshold
sets={"onedm":"data/m5_mix/test/fake","fonts_unseen":"data/m5_fontB/test/fake","constant":"data/m5_constant/test/fake","vatr":"data/m6_vatr/test/fake","real_iam":"data/m5_mix/test/real"}
out={"threshold":T,"n_per_set":200,"flagged_share":{}}
for k,d in sets.items():
    fs=random.Random("page-path").sample(sorted(Path(d).glob("*.png")),200); r={"line_crop":[]}
    for f in fs:
        im=cv2.imread(str(f),0); r["line_crop"].append(D.score_line(im).score)
        for s in (1,2,3):
            b=cv2.resize(im,None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC) if s>1 else im
            b=cv2.copyMakeBorder(b,200,200,200,200,cv2.BORDER_CONSTANT,value=255)
            ls=preprocess_photo(b); r.setdefault(f"page_{s}x",[]).append(float(np.mean([D.score_line(x).score for x in ls])) if ls else np.nan)
    out["flagged_share"][k]={m:round(float(np.mean(np.array(v)>=T)),3) for m,v in r.items()}
    print(k,out["flagged_share"][k],flush=True)
Path("results/page_path.json").write_text(json.dumps(out,indent=1))