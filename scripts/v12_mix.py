"""V12 = a weighted average of the weights of V10 and V11 (V11 was trained starting from V10, so points between them work).

python scripts/v12_mix.py choose      pick the mix, without any test page -> outputs/v12/choice.json, checkpoints/detector_v12.pt
python scripts/v12_mix.py judge       the pass rule

Why: V11 no longer calls printed text AI (0 of 602 pages) but became suspicious of real writers and failed its rule. V10 is
careful with real writers but calls computer fonts AI. Averaging a model with its fine-tuned version often keeps both.

HOW THE MIX IS CHOSEN, written down on Dec 25, 2026 before any mix was scored
  Mixes 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8 (share of V11). Threshold of each = highest calibration page score + 0.5 in log-odds.
  The mix that catches most AI validation pages at its own threshold wins; a tie goes to the one closest to 0.5. AI validation
  pages = the lines in data/v11/val/fake put back together into their pages (4 lines or more). No test page is used.

PASS RULE, committed at the same time: V11's rule (v11_eval.py), word for word, with V12 in the place of V11. The test pages have
judged V11 and older models before, so (a) to (d) are weaker evidence than for a first look. Blind test 3 has judged nothing."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from hwsd.detector.infer import Detector
from hwsd.detector.lines import normalize_text_height
from hwsd.detector.model import build_detector

LOG, OLD = Path("outputs/v12"), Path("outputs/v11")
MIXES = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


def mixed(a):
    """Weights (1 - a) * V10 + a * V11, the running statistics of the batch norms included."""
    x, y = (torch.load(f"checkpoints/detector_{v}.pt", map_location="cpu", weights_only=True) for v in ("v10", "v11"))
    return {k: (1 - a) * x[k] + a * y[k] if x[k].is_floating_point() else y[k] for k in x}


def windows(g):
    p, xs = Detector._windows(None, g); return np.stack([p[:, x:x + 256] for x in xs])


@torch.no_grad()
def run(nets, items, load, dev, batch=768):
    """Mean window probability of every line under every net; the lines are read only once."""
    out = {k: np.full(len(items), np.nan) for k in nets}

    def flush(part):
        x = torch.from_numpy(np.concatenate([w for _, w in part])); at = np.cumsum([0] + [len(w) for _, w in part])
        for k, net in nets.items():
            p = np.concatenate([torch.sigmoid(net(b.to(dev, torch.float32).div_(255)[:, None])).squeeze(1).cpu().numpy() for b in x.split(batch)])
            for (i, _), a, b in zip(part, at, at[1:]):
                out[k][i] = p[a:b].mean()
    with ThreadPoolExecutor(8) as ex:
        part, n = [], 0
        for s in range(0, len(items), 1500):
            for i, w in enumerate(ex.map(lambda it: windows(load(it)), items[s:s + 1500]), s):
                part.append((i, w)); n += len(w)
                if n >= batch:
                    flush(part); part, n = [], 0
        if part:
            flush(part)
    return out


def choose():
    import v11_eval as e
    LOG.mkdir(parents=True, exist_ok=True); dev = "cuda" if torch.cuda.is_available() else "cpu"; nets = {}
    for a in (0.0, *MIXES, 1.0):                                         # V10 and V11 themselves are only shown, not candidates
        nets[a] = build_detector(pretrained=False).to(dev).eval(); nets[a].load_state_dict(mixed(a))
    drop = json.loads((OLD / "not_handwriting.json").read_text()); parts = []
    for c in ("base", "tail1", "tail2", "new"):
        d = pd.read_csv(OLD / f"cache_{c}.csv", low_memory=False, dtype={"item": str}); d = d[d.set.isin(e.CAL) & (d.line >= 0)].reset_index(drop=True); d = d[~pd.Series([i in drop.get(s, {}) for s, i in zip(d.set, d.item)], index=d.index)].reset_index(drop=True)
        if len(d):
            raw = np.memmap(OLD / f"cache_{c}.bin", np.uint8, "r"); s = run(nets, list(zip(d.pos.astype(int), d.len.astype(int))), lambda q, raw=raw: cv2.imdecode(np.array(raw[q[0]:q[0] + q[1]]), 0), dev); parts.append(pd.concat([d[["set", "item"]], pd.DataFrame(s)], axis=1)); print(c, len(d), "calibration lines", flush=True)
    cal = pd.concat(parts); g = cal.groupby(["set", "item"]); top = g.mean()[g.size() >= 4]
    fs = sorted(Path("data/v11/val/fake").glob("*.png")); s = pd.DataFrame(run(nets, fs, lambda p: normalize_text_height(cv2.imread(str(p), 0)), dev)); s["page"] = [p.stem.rsplit("_", 1)[0] for p in fs]
    g = s.groupby("page"); ai = g.mean()[g.size() >= 4]; print(len(top), "calibration pages,", len(ai), "AI validation pages", flush=True); table = {}
    for a in nets:
        m = float(top[a].max()); thr = float(1 / (1 + np.exp(-(np.log(m / (1 - m)) + 0.5)))); kinds = ai[a].groupby(ai.index.str.split("_").str[0]); table[a] = {"calibration_max": round(m, 4), "highest_page": " ".join(top[a].idxmax()), "threshold": thr, "ai_validation_caught": int((ai[a] >= thr).sum()), "of": len(ai), "by_kind": {k: f"{int((x >= thr).sum())}/{len(x)}" for k, x in kinds}}
        print(a, table[a], flush=True)
    best = max(MIXES, key=lambda a: (table[a]["ai_validation_caught"], -abs(a - 0.5))); torch.save(mixed(best), "checkpoints/detector_v12.pt"); (LOG / "choice.json").write_text(json.dumps({"share_of_v11": best, "table": {str(k): v for k, v in table.items()}}, indent=1)); print("CHOSEN", best, flush=True)


def judge():
    import v11_eval as e
    e.MODELS = {"v12": "checkpoints/detector_v12.pt", "v11": "checkpoints/detector_v11.pt", "v10": "checkpoints/detector_v10.pt", "v9": "checkpoints/detector_v9.pt"}; e.main("v12")


if __name__ == "__main__":
    {"choose": choose, "judge": judge}[sys.argv[1]]()
