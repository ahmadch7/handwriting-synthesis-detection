"""Cut the calibration and test pages into lines ONCE, so that a model is scored on all of them in minutes.

python scripts/v11_cache.py            the sets V9 and V10 were judged on -> outputs/v11/cache_base.{bin,csv}
python scripts/v11_cache.py tail1|tail2   the last of those sets, cut in separate processes; then "rebuild" closes cache_base
python scripts/v11_cache.py new        V11's new sets: printed pages, computer fonts, new image-model pages -> cache_new

The sets are defined where they always were (v8_eval, v9_eval, v10_eval). A stand-in for the model keeps every line it is
shown instead of scoring it. scripts/v11_score.py reads the cache; it must give V10's old scores again."""
import csv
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


def cut_sets(name, sets, threads=12, at_once=48):
    """sets: {set name: [(item, loader)]} -> outputs/v11/cache_<name>.{bin,csv}"""
    cv2.setNumThreads(1); LOG.mkdir(parents=True, exist_ok=True); store = Store(LOG / f"cache_{name}.bin"); rows = []
    for s, items in sets.items():
        def work(it):
            try:
                g = it[1](); return it[0], None if g is None else page_lines(g, rescue=True)
            except Exception as err:                                     # counted as unreadable, does not stop the run
                print("error in", s, type(err).__name__, str(err)[:80], flush=True); return it[0], None
        n, todo = 0, iter(items)
        with ThreadPoolExecutor(threads) as ex:
            while batch := [x for _, x in zip(range(at_once), todo)]:
                for item, ls in ex.map(work, batch):
                    n += 1
                    if not ls:
                        rows.append({"set": s, "item": item, "line": -2 if ls is None else -1}); continue
                    for i, ln in enumerate(ls):
                        rows.append({"set": s, "item": item, "line": i, "w": ln.shape[1], "idx": store.score_line(ln).score})
        print(f"{s}: {n} pages", flush=True)
    csv = LOG / f"cache_{name}.csv"; pd.DataFrame(rows).to_csv(csv, index=False); finish(store, csv); (LOG / f"cache_{name}.done").write_text("ok")


def new():
    """Calibration and test pages that V10 never had."""
    from v11_build import IMAGE, font_pages, printed
    from v10_build import grey
    L = json.loads((LOG / "lists.json").read_text()); own = lambda q: q["source"].startswith("own")
    ai = lambda keep: [(p, lambda p=p: grey(p)) for k in ("test", "unseen") for p in L[k] if keep(k, L["info"][p])]; real = lambda k: [(n, lambda p=p: grey(p)) for n, p in printed(k)]; drawn = lambda it: ((n, lambda g=g: g) for n, g in it)
    with open("data/real_scripts/manifest.csv", encoding="utf-8-sig", newline="") as f:      # real handwriting in Arabic, Chinese, Russian, Hindi, ...
        hand = [q for q in csv.DictReader(f)]
    other = lambda k: [(q["file"], lambda q=q: grey(Path("data/real_scripts") / q["file"].replace("\\", "/"))) for q in hand if q["split"] == k]
    cut_sets("new", {"cal_scripts": other("cal"), "scripts_test": other("test"), "cal_printed": real("cal"), "printed_test": real("test"), "cal_fonts": drawn(font_pages("cal")), "fonts_test": drawn(font_pages("test")), "fonts_windows": drawn(windows_fonts()),
                     "ai_new": ai(lambda k, q: k == "test" and not own(q) and q["family"] in IMAGE), "ai_script": ai(lambda k, q: k == "test" and not own(q) and q["family"] not in IMAGE), "ai_unseen": ai(lambda k, q: k == "unseen"), "ai_own": ai(lambda k, q: k == "test" and own(q))})


TAIL = {"tail1": ("cal_imgur", "cal_gnhk", "gnhk_test"), "tail2": ("imgur_test", "cal_cvl", "cvl_test", "lab_records", "exam_essays", "school_notebooks", "ahmad", "friends")}


def tail(name):
    """The sets v8_eval.score() reads last, in a process of their own: Python cuts pages on about 3 cores per process."""
    read = lambda f: set((e.LOG / f).read_text().split("\n")); half = set(Path("outputs/m11/calib_pages.txt").read_text().split("\n")); assert len(half) == 258
    cvl = lambda ws: [(p.name, lambda p=p: cv2.imread(str(p), 0)) for w in sorted(ws) for p in sorted(e.CVL.glob(f"{w}-*.tif"))]; cal = read("imgur_calib.txt")
    sets = {"cal_gnhk": lambda: e.gnhk("train-*.parquet", half), "gnhk_test": lambda: e.gnhk("test-*.parquet"), "cal_imgur": lambda: [x for x in e.folder("data/imgur5k/images_train") if x[0] in cal], "cal_cvl": lambda: cvl(read("cvl_calib.txt")),
            "cvl_test": lambda: cvl(read("cvl_test.txt")), "imgur_test": lambda: e.folder("data/imgur5k/images"), "lab_records": lambda: e.folder("data/labrecords/pages"), "exam_essays": lambda: e.folder("data/ewcce/pages"),
            "school_notebooks": lambda: e.folder("data/school_en/images"), "ahmad": lambda: e.folder("data/raw_photos"), "friends": lambda: [(f"f{i}", x[1]) for i, x in enumerate(x for x in e.folder("data/friends") if "pages" in Path(x[0]).parts)]}
    cut_sets(name, {s: sets[s]() for s in TAIL[name]}, threads=6, at_once=16)


def rebuild(name="base"):
    """cache_base after its process was stopped: v8_eval saves the table after every set, and each PNG in the file starts with the same 8 bytes."""
    raw = (LOG / f"cache_{name}.bin").read_bytes(); at, i = [], raw.find(b"\x89PNG\r\n\x1a\n")
    while i >= 0:
        at.append(i); i = raw.find(b"\x89PNG\r\n\x1a\n", i + 8)
    d = pd.read_csv(LOG / f"cache_{name}.csv", low_memory=False, dtype={"item": str}); d = d[~d.set.isin(sum(TAIL.values(), ()))]
    d = d[~(d.set.isin(["kit_fake", "kit_real"]) & (d.line != -1) & d.w.isna())]; ok = d.line >= 0; n = d[ok].idx.astype(int).to_numpy(); assert len(n) and n.max() + 1 < len(at) and (n[1:] - n[:-1] == 1).all()
    d.loc[ok, "pos"] = [at[k] for k in n]; d.loc[ok, "len"] = [at[k + 1] - at[k] for k in n]; d.drop(columns="idx").to_csv(LOG / f"cache_{name}.csv", index=False); print("rebuilt", len(n), "lines,", d.set.nunique(), "sets"); (LOG / f"cache_{name}.done").write_text("ok")


def main():
    if len(sys.argv) > 1:
        return {"new": new, "rebuild": rebuild}.get(sys.argv[1], lambda: tail(sys.argv[1]))()

    def extra(add, cvl, read):
        kit(add); t.extra(add, cvl, read)
    store, csv, extra = cache("base", extra); e.score({"idx": ()}, csv, extra, t.GENS); finish(store, csv); (LOG / "cache_base.done").write_text("ok")


if __name__ == "__main__":
    sys.exit(main())
