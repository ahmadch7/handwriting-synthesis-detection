import os,sys,json,zipfile,random,time; sys.path[:0]=["scripts","src"]
import v18_csafe_fetch as F
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
out=Path(os.environ["KEEP_OLD"])/"csafe"; info={m.filename.split("/")[-1]:m for m in zipfile.ZipFile(F.Tail(*F.ZIPS[1])).infolist()}
W=sorted(n[:5] for n in info if n.endswith("_s01_pLND_r01.png")); print(len(W),"writers",flush=True); random.Random(54).shuffle(W)
def one(w):
    for k in range(4):
        try: F.page((F.ZIPS[1][0],info[f"{w}_s01_pLND_r01.png"],out/f"{w}.png")); return 1
        except Exception as e: time.sleep(5*(k+1))
    return 0
with ThreadPoolExecutor(3) as ex: print(sum(ex.map(one,W)),"fetched",flush=True)
