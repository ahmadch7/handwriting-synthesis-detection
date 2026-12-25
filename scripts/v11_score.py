"""Score cached lines with one or more models on the GPU. python scripts/v11_score.py cache_name out.csv name=checkpoint.pt [name=...]
The same steps as Detector.score_line: windows of 256 px with half overlap, mean of their probabilities."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from hwsd.detector.infer import Detector
from hwsd.detector.model import build_detector

LOG = Path("outputs/v11")


def score(cache, models, batch=1024):
    """models: {name: .pt file}. Returns the cache's table with one score column per model."""
    d = pd.read_csv(LOG / f"cache_{cache}.csv", low_memory=False, dtype={"item": str}); raw = np.memmap(LOG / f"cache_{cache}.bin", np.uint8, "r")
    rows = d.index[d.line >= 0].to_numpy(); pos, ln = d.pos.to_numpy(), d.len.to_numpy(); dev = "cuda" if torch.cuda.is_available() else "cpu"; nets = {}
    for k, f in models.items():
        nets[k] = build_detector(pretrained=False).to(dev).eval(); nets[k].load_state_dict(torch.load(f, map_location=dev, weights_only=True))
    out = {k: np.full(len(d), np.nan) for k in nets}

    def windows(i):
        g = cv2.imdecode(np.array(raw[int(pos[i]):int(pos[i] + ln[i])]), 0); p, xs = Detector._windows(None, g)
        return i, np.stack([p[:, x:x + 256] for x in xs])

    @torch.no_grad()
    def run(part):
        x = torch.from_numpy(np.concatenate([w for _, w in part])).to(dev, torch.float32).div_(255)[:, None]; at = np.cumsum([0] + [len(w) for _, w in part])
        for k, net in nets.items():
            p = torch.sigmoid(net(x)).squeeze(1).cpu().numpy()
            for (i, _), a, b in zip(part, at, at[1:]):
                out[k][i] = p[a:b].mean()
    with ThreadPoolExecutor(8) as ex:
        part, n = [], 0
        for s in range(0, len(rows), 2000):
            for i, w in ex.map(windows, rows[s:s + 2000]):
                part.append((i, w)); n += len(w)
                if n >= batch:
                    run(part); part, n = [], 0
        if part:
            run(part)
    for k in nets:
        d[k] = out[k]
    return d.drop(columns=["pos", "len"])


if __name__ == "__main__":
    models = dict(a.split("=", 1) for a in sys.argv[3:]); d = score(sys.argv[1], models); d.to_csv(sys.argv[2], index=False); print(sys.argv[2], len(d), "rows", flush=True)
