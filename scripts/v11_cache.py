"""Cut the calibration and test pages into lines ONCE, so that a model is scored on all of them in minutes.

python scripts/v11_cache.py            the sets V9 and V10 were judged on -> outputs/v11/cache_base.{bin,csv}
python scripts/v11_cache.py new        V11's new sets: printed pages, computer fonts, new image-model pages -> cache_new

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


SCRIPTY = ("webding", "wingding", "symbol", "marlett", "holomdl", "segmdl", "segoeicons", "seguisym", "seguiemj", "seguihis", "segoepr", "segoesc", "segoescb", "segoeprb", "inkfree", "comic", "gabriola", "mvboli", "script", "hand", "brush",
           "bradhitc", "lhandw", "freescpt", "kunstler", "mistral", "pristina", "vladimir", "vivaldi", "edwardian", "itcedscr", "palscri", "rage", "tempsitc", "papyrus", "chiller", "jokerman", "ravie", "curlz", "harlow", "magnetob", "matura",
           "parchm", "oldengl", "viner", "juice", "gigi", "forte", "alger", "itcblkad", "mtcorsva", "monbaiti", "outlook", "mtextra", "bssym", "refspcl", "sansserifcollection", "simsunextb", "micross_")


def windows_fonts():
    """A typed page in every ordinary font installed on this PC: what a teacher's own documents look like."""
    import random

    import v8_build as b
    from v11_build import printed_page, words
    ws = words("test")
    for f in sorted(f for f in Path("C:/Windows/Fonts").glob("*.tt[fc]") if not any(k in f.stem.lower() for k in SCRIPTY)):
        r = random.Random(f"v11-win-{f.name.lower()}")
        try:
            yield f.stem.lower(), b.capture(printed_page([str(f)], ws, r), r)
        except (OSError, ValueError) as err:
            print("   font skipped", f.name, str(err)[:50], flush=True)


def new():
    """cache_new: calibration and test pages that V10 never had."""
    from v11_build import font_pages, printed
    from v10_build import grey
    cv2.setNumThreads(1); L = json.loads((LOG / "lists.json").read_text()); store = Store(LOG / "cache_new.bin"); rows = []
    ai = lambda keep: [(p, lambda p=p: grey(p)) for k in ("test", "unseen") for p in L[k] if keep(k, L["info"][p])]; own = lambda q: q["source"].startswith("own")
    sets = {"cal_printed": [(n, lambda p=p: grey(p)) for n, p in printed("cal")], "printed_test": [(n, lambda p=p: grey(p)) for n, p in printed("test")],
            "cal_fonts": ((n, lambda g=g: g) for n, g in font_pages("cal")), "fonts_test": ((n, lambda g=g: g) for n, g in font_pages("test")), "fonts_windows": ((n, lambda g=g: g) for n, g in windows_fonts()),
            "ai_new": ai(lambda k, q: k == "test" and not own(q)), "ai_unseen": ai(lambda k, q: k == "unseen"), "ai_own": ai(lambda k, q: k == "test" and own(q))}
    for name, items in sets.items():
        def work(it):
            try:
                g = it[1](); return it[0], None if g is None else page_lines(g, rescue=True)
            except cv2.error as err:
                print("OpenCV error in", name, str(err)[:80], flush=True); return it[0], None
        n, todo = 0, iter(items)
        with ThreadPoolExecutor(12) as ex:
            while batch := [x for _, x in zip(range(48), todo)]:
                for item, ls in ex.map(work, batch):
                    n += 1
                    if not ls:
                        rows.append({"set": name, "item": item, "line": -2 if ls is None else -1}); continue
                    for i, ln in enumerate(ls):
                        rows.append({"set": name, "item": item, "line": i, "w": ln.shape[1], "idx": store.score_line(ln).score})
        print(f"{name}: {n} pages", flush=True)
    pd.DataFrame(rows).to_csv(LOG / "cache_new.csv", index=False); finish(store, LOG / "cache_new.csv"); (LOG / "cache_new.done").write_text("ok")


def main():
    if "new" in sys.argv:
        return new()

    def extra(add, cvl, read):
        kit(add); t.extra(add, cvl, read)
    store, csv, extra = cache("base", extra); e.score({"idx": ()}, csv, extra, t.GENS); finish(store, csv); (LOG / "cache_base.done").write_text("ok")


if __name__ == "__main__":
    sys.exit(main())
