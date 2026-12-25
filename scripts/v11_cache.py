"""Cut the calibration and test pages into lines ONCE, so that a model is scored on all of them in minutes.

python scripts/v11_cache.py            the sets V9 and V10 were judged on -> outputs/v11/cache_base.{bin,csv}

The sets are defined where they always were (v8_eval, v9_eval, v10_eval). A stand-in for the model keeps every line it is
shown instead of scoring it. scripts/v11_score.py reads the cache; it must give V10's old scores again."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import pandas as pd

import v8_eval as e
import v10_eval as t
from hwsd.detector.lines import normalize_text_height
from hwsd.preprocess import page_lines

LOG = Path("outputs/v11")


class Store:
    """Keeps lines, at the size the model sees them, in one file: PNG after PNG. "Score" is the line's number."""
    def __init__(self, path):
        self.f, self.at = open(path, "wb"), []

    def score_line(self, line):
        b = cv2.imencode(".png", normalize_text_height(line))[1].tobytes()
        self.at.append((self.f.tell(), len(b))); self.f.write(b)
        return SimpleNamespace(score=len(self.at) - 1)


def finish(store, csv):
    """Put file position and length of each line next to its row."""
    store.f.close(); d = pd.read_csv(csv, low_memory=False, dtype={"item": str})
    d = d[~(d.set.isin(["kit_fake", "kit_real"]) & (d.line != -1) & d.w.isna())]      # v8_eval writes one mean per kit line; ours are kept line by line
    ok = d.line >= 0; at = pd.DataFrame(store.at, columns=["pos", "len"]).loc[d[ok].idx.astype(int)]
    d.loc[ok, "pos"], d.loc[ok, "len"] = at.pos.to_numpy(), at.len.to_numpy(); d.drop(columns="idx").to_csv(csv, index=False)
    print("cached", int(ok.sum()), "lines,", round(Path(store.f.name).stat().st_size / 1e6), "MB", flush=True)


def kit(add):
    """The printed kit, photographed the first time (pages 17-20): lines kept apart instead of averaged."""
    man = pd.read_csv("data/v6_photo/manifest.csv", keep_default_na=False); rect = {(k["page"], k["row"]): k["rect"] for k in json.loads(Path("outputs/v6_kit/key.json").read_text())["lines"]}
    for lab in ("fake", "real"):
        def crop(m):
            pg = cv2.imread(f"data/v6_photo/pages/{m.phone}_{Path(m.photo).stem}.png", 0); x, y, w, h = rect[(m.page, m.row)]
            return pg[max(y - 30, 0):y + h + 30, max(x - 60, 0):x + w + 60]
        add(f"kit_{lab}", [(f"{m.kind}-{m.page}-{m.row}", lambda m=m: crop(m)) for _, m in man[(man.split == "test") & (man.label == lab)].iterrows()])


def cache(name, extra, threads=14):
    cv2.setNumThreads(1); LOG.mkdir(parents=True, exist_ok=True); store = Store(LOG / f"cache_{name}.bin")
    e.Detector = lambda: store; e.page_lines = lambda img: page_lines(img, rescue=True); e.ThreadPoolExecutor = lambda n: ThreadPoolExecutor(threads)
    return store, LOG / f"cache_{name}.csv", extra


def main():
    def extra(add, cvl, read):
        kit(add); t.extra(add, cvl, read)
    store, csv, extra = cache("base", extra); e.score({"idx": ()}, csv, extra, t.GENS); finish(store, csv); (LOG / "cache_base.done").write_text("ok")


if __name__ == "__main__":
    sys.exit(main())
