"""V10 training data = V9's data + what the blind internet test showed was missing.

python scripts/v10_build.py      (after the collectors; needs data/ai_pages, data/ai_strokes, data/real_web, data/v6_photo_b)

  fake  pages from general image models (ChatGPT and others). Gemini / Nano Banana pages are NEVER trained on: they
        are the test for "a tool it has not seen". Lines from two pen-stroke generators (text2ink, a stroke diffusion
        model); a third one (the Graves RNN of sjvasquez) is test-only.
  real  new pages from the web, the kit photographed a second time, and real tablet handwriting (pen coordinates of real
        writers) drawn by the same renderer as the pen-stroke fakes, so that clean digital ink is not "AI" by itself.
  both  "recaptures": the same page at the size, blur and JPEG quality of a picture sent by chat. Without them small
        soft pages would be mostly AI and the model would learn size instead of writing. And lines cut by the new
        rescue path (faint, tilted, crowded pages), from both classes.
Nothing that looks like a picture of a test set or of either blind internet test may be trained on. The check compares
small pictures of the writing itself and only prints counts; a repost that was cropped a lot can still slip through.
Real web photos are used only if V9 already used them: V9 had thrown out reposts of its test pictures."""
import csv
import json
import random
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import v8_build as b
from hwsd.detector.infer import as_uint8
from hwsd.preprocess import page_lines

OUT, LOG = Path("data/v10"), Path("outputs/v10")
AI, WEB, STROKES, KITB = Path("data/ai_pages"), Path("data/real_web"), Path("data/ai_strokes"), Path("data/v6_photo_b")
HELD_OUT = ("gemini", "nano", "banana", "imagen", "imagefx", "whisk", "google", "notebooklm")      # Google's image models: test only
CAP = 45      # training pages per tool
UNKNOWN = ("", "unknown", "other", "mixed", "ai", "various")      # could be Google's: neither trained on nor tested
CAL_ONLY = ("notes_bank", "humynlabs")      # real pages whose rights are unclear: they may help set the threshold but are not trained on
EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
cut = lambda img: [ln for ln in page_lines(img, rescue=True) if ln.shape[1] >= b.MIN_W]


def grey(p):
    """Like the app (white behind transparent ink, phone rotation applied), and file names in any language."""
    raw = np.fromfile(str(p), np.uint8); m = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED) if len(raw) else None
    if m is None:
        return None
    if m.ndim == 3 and m.shape[2] == 4:
        return cv2.cvtColor(as_uint8(m), cv2.COLOR_BGR2GRAY)
    return cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)


def print_of(p):
    """A small picture of the writing: cropped to the ink, light removed, unit length. The dot product of two is their likeness."""
    g = grey(p) if not isinstance(p, np.ndarray) else p
    if g is None or min(g.shape) < 20:
        return None
    k = 400 / max(g.shape); g = cv2.resize(g, (max(8, round(g.shape[1] * k)), max(8, round(g.shape[0] * k))), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = np.clip(cv2.GaussianBlur(g, (0, 0), 12) - g, 0, None); m = d > max(12, 0.35 * np.percentile(d, 99.5)); ys, xs = np.where(m)
    if len(xs) < 30:
        return None
    (x0, x1), (y0, y1) = (np.percentile(v, (1, 99)).astype(int) for v in (xs, ys))
    t = cv2.resize(d[y0:y1 + 1, x0:x1 + 1], (48, 48), interpolation=cv2.INTER_AREA); t = t - cv2.GaussianBlur(t, (0, 0), 6); n = np.linalg.norm(t)
    return (t / n).ravel() if n > 0 else None


def prints(ps):
    ps = list(ps)
    with ThreadPoolExecutor(4) as ex:
        got = [(p, h) for p, h in zip(ps, ex.map(print_of, ps)) if h is not None]
    return [p for p, _ in got], np.array([h for _, h in got], np.float32).reshape(-1, 48 * 48)


def look_alikes(ps, others, limit=0.8):
    """The pictures in ps that show the same writing as one in others."""
    a, A = prints(ps); _, B = prints(others)
    return {p for p, v in zip(a, (A @ B.T).max(1)) if v > limit} if len(A) and len(B) else set()


def recapture(g, r):
    """What chat apps and web uploads do to a picture: smaller, softer, JPEG. Same odds for both classes."""
    s = min(1.0, r.uniform(900, 1700) / max(g.shape)); g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    if r.random() < 0.5:
        g = cv2.GaussianBlur(g, (0, 0), r.uniform(0.3, 0.9))
    if r.random() < 0.3:
        g = np.clip(g.astype(np.float32) * r.uniform(0.75, 1.05) + r.uniform(-10, 10), 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, r.randint(55, 95)])[1], 0)


def pages(items, out, tag, per_page, raw, soft, seed):
    """items: (id, path). Each page `raw` times as it is and `soft` times recaptured (raw < 1: that share of pages raw,
    the others recaptured once); at most per_page lines each time."""
    def work(it):
        n, p = it; r = random.Random(f"{seed}-{n}"); k = 0
        try:
            g = grey(p)
            if g is None:
                return 0
            how = [False] * raw + [True] * soft if raw >= 1 or soft else [r.random() >= raw]
            for v, s in enumerate(how):
                ls = cut(recapture(g, r) if s else g)
                for j, ln in r.sample(list(enumerate(ls)), min(per_page, len(ls))):
                    cv2.imwrite(str(out / f"{tag}_{n}_{v}_{j:02d}.png"), ln); k += 1
        except cv2.error as e:
            print("   OpenCV error on one page:", str(e)[:70], flush=True)
        return k
    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(work, items))
    print(f"  {tag}: {len(items)} pages -> {sum(got)} lines ({sum(1 for g in got if not g)} pages gave none)", flush=True)
    return sum(got)


def ai_pages():
    """(tool, path) of every AI page, from Ahmad's own accounts and from the web."""
    out = [("chatgpt", p) for p in sorted((AI / "chatgpt").iterdir())] + [("gemini", p) for p in sorted((AI / "gemini").iterdir())]
    with open(AI / "web/manifest.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            p = AI / "web" / r["file"].replace("\\", "/")
            if p.exists() and "DOUBT" not in r["why_ai"]:                  # the collector was not sure these are AI
                out.append((r["tool"].strip().lower(), p))
    return out


def held(tool):
    return any(h in tool for h in HELD_OUT)


def split_lists():
    """Decide once who goes where and write it down: outputs/v10/lists.json. A second run reads the file."""
    if (LOG / "lists.json").exists():
        print("using the split that is already written down", flush=True); return json.loads((LOG / "lists.json").read_text())
    files = lambda d: sorted(p for p in Path(d).rglob("*") if p.suffix.lower() in EXT)
    blind = [p for d in ("data/blind/items", "data/blind2/items") for p in files(d)]; assert len(blind) > 200, "blind sets missing"
    listed = ai_pages(); tool = {str(p): t for t, p in listed}; count = lambda ps: {t: sum(tool[str(p)] == t for p in ps) for t in sorted({tool[str(p)] for p in ps})}
    ai = [p for t, p in listed if p.suffix.lower() in EXT and t not in UNKNOWN and grey(p) is not None]; print("AI pages listed", count([p for _, p in listed]), "\n  readable, tool known", count(ai))
    man = pd.read_csv(WEB / "manifest.csv", keep_default_na=False, encoding="utf-8-sig", dtype=str); man["p"] = [WEB / f.replace("\\", "/") for f in man.file]
    man = man[[p.suffix.lower() in EXT and p.exists() for p in man.p]]; web = {s: list(man[man.split == s].p) for s in ("train", "test")}

    def uniq(ps):                                                       # no picture twice within a group
        ps, H = prints(ps); keep = []
        for i in range(len(ps)):
            if not keep or (H[keep] @ H[i]).max() <= 0.8:
                keep.append(i)
        return [ps[i] for i in keep]
    def drop(ps, others, why):
        bad = look_alikes(ps, others); print(f"  dropped {len(bad)} of {len(ps)}: {why}", flush=True); return [p for p in ps if p not in bad]
    google = uniq([p for p in ai if held(tool[str(p)])]); train_ai = uniq([p for p in ai if not held(tool[str(p)])]); web = {s: uniq(L) for s, L in web.items()}
    old_test = [p for d in ("data/imgur5k/images", "data/imgur5k/images_val", "data/labrecords/pages", "data/labrecords2/pages", "data/ewcce/pages", "data/school_en/images", "data/friends", "data/raw_photos") for p in files(d)]
    im_used = [Path(f"data/imgur5k/images_train/{i}.jpg") for i in sorted(set().union(*v9_photos().values()))]
    google = drop(google, blind, "Google page in a blind set"); web["test"] = drop(web["test"], blind + im_used, "new real test page in a blind set or in V9's training photos")
    train_ai = drop(train_ai, blind + google, "AI training page looks like a blind or Google page")
    web["train"] = drop(web["train"], blind + web["test"] + old_test, "new real training page looks like a test or blind page")
    both = look_alikes(train_ai, web["train"] + web["test"]) ; print("  AI pages that are also in the real set:", len(both)); train_ai = [p for p in train_ai if p not in both]
    web["train"] = drop(web["train"], [p for p in ai], "real page that is also in the AI set"); web["test"] = drop(web["test"], [p for p in ai], "real test page that is also in the AI set")
    r = random.Random("v10"); by = {}
    for p in train_ai:
        by.setdefault(tool[str(p)], []).append(p)
    L = {"ai_train": [], "ai_val": [], "ai_test_seen": []}      # per tool 75% train, 10% val, 15% test. Pages of one source sit on both sides, so ai_test_seen is optimistic
    for t, ps in sorted(by.items()):
        r.shuffle(ps); n = len(ps); a, c = round(0.75 * n), round(0.85 * n); a0 = min(a, CAP)      # half of the web pages are Flux: no tool may dominate
        L["ai_train"] += ps[:a0]; L["ai_val"] += ps[a:c]; L["ai_test_seen"] += ps[c:]
    who = {str(p): f"{q}|{w}" if w.strip() else str(p) for p, q, w in zip(man.p, man.source, man.writer if "writer" in man else [""] * len(man))}      # one writer, one role
    groups = sorted({who[str(p)] for p in web["train"]}); r.shuffle(groups); n = len(groups); role = {g: "web_train" if i < 0.5 * n else "web_val" if i < 0.57 * n else "web_cal" for i, g in enumerate(groups)}
    L.update(web_train=[], web_val=[], web_cal=[], web_test=web["test"], ai_test_new=google)
    for p in web["train"]:
        L["web_cal" if any(c in p.as_posix().lower() for c in CAL_ONLY) else role[who[str(p)]]].append(p)
    print("AI training pages per tool", count(L["ai_train"]))
    # Lines V9 already holds from web photos that look like a new test or blind picture
    L["v9_drop"] = sorted(look_alikes(im_used, blind + web["test"])); print("  V9 training photos to remove:", len(L["v9_drop"]))
    L = {k: [Path(p).as_posix() for p in v] for k, v in L.items()}; L["tools"] = {Path(k).as_posix(): v for k, v in tool.items()}
    LOG.mkdir(parents=True, exist_ok=True); (LOG / "lists.json").write_text(json.dumps(L, indent=1)); print({k: len(v) for k, v in L.items()}, flush=True)
    return L


def v9_photos():
    """The IMGUR5K training photos whose lines are in V9's data, per split."""
    return {s: {p.name.split("_", 1)[1].rsplit("_", 1)[0] for t in ("imgur", "im2") for p in Path(f"data/v9/{s}/real").glob(f"{t}_*.png")} for s in ("train", "val")}


def main():
    L = split_lists(); num = lambda k: [(f"{i:04d}", p) for i, p in enumerate(L[k])]
    shutil.rmtree(OUT, ignore_errors=True); shutil.copytree("data/v9", OUT)
    man = pd.read_csv(KITB / "manifest.csv", keep_default_na=False); assert (man.markers >= 3).all()
    rect = {(k["page"], k["row"]): k["rect"] for k in json.loads(Path("outputs/v6_kit/key.json").read_text())["lines"]}
    gone = {Path(p).stem for p in L["v9_drop"]}; photos = v9_photos(); photos["train"] -= photos["val"]
    for s in ("train", "val"):
        for p in list((OUT / s / "real").glob("im*.png")):
            if p.name.split("_", 1)[1].rsplit("_", 1)[0] in gone:
                p.unlink()
    for split in ("train", "val"):
        print(split, flush=True); real, fake, tr = OUT / split / "real", OUT / split / "fake", split == "train"; r = random.Random(f"v10-{split}")
        pages(num(f"ai_{split}"), fake, "img", 14, 2 if tr else 1, 4 if tr else 2, f"v10-img-{split}")
        pages(num(f"web_{split}"), real, "web", 4, 1, 2, f"v10-web-{split}")
        q = [Path(f"data/imgur5k/images_train/{i}.jpg") for i in sorted(photos[split] - gone)]      # softer copies of web photos it already knows
        pages([(p.stem, p) for p in r.sample(q, min(len(q), 1000 if tr else 70))], real, "im10", 4, 0, 1, f"v10-im-{split}")
        for _, m in man[man.split == split].iterrows():
            page = cv2.imread(str(KITB / f"pages/{m.phone}_{Path(m.photo).stem}.png"), 0); x, y, w, h = rect[(m.page, m.row)]
            for j, ln in enumerate(b.page_lines(page[max(y - 30, 0):y + h + 30, max(x - 60, 0):x + w + 60])):
                if ln.shape[1] >= b.MIN_W:
                    for d in range(3 if tr else 1):
                        cv2.imwrite(str(OUT / split / m.label / f"kitb{m.page:02d}{m.row:02d}_{j}_d{d}.png"), ln)
        st = sorted(Path("data/m15_strokes/train/fake").glob("*.png")); random.Random("v10-st").shuffle(st); c = int(0.9 * len(st))
        b.via_pages(st[:c] if tr else st[c:], fake, "stroke", f"v10-stroke-{split}")
        ink = sorted(Path("data/m15_strokes/real_train/real").glob("*.png")); ws = sorted({writer(p) for p in ink}); random.Random("v10-ink").shuffle(ws); vw = set(ws[:max(1, len(ws) // 10)])
        b.via_pages([p for p in ink if (writer(p) in vw) != tr], real, "ink", f"v10-ink-{split}")
        # Faint, crowded, tilted pages for the rescue path, the same recipe for both classes.
        for lab, src in (("real", [f"data/m5_mix/{split}/real"]), ("fake", [f"data/m5_mix/{split}/fake", f"data/m6_vatr/{split}/fake", f"data/m13_diffbrush/{split}/fake"])):
            fs = [p for d in src for p in sorted(Path(d).glob("*.png"))]; random.Random("v10-hard").shuffle(fs); hard(fs[:2000 if tr else 200], OUT / split / lab, f"v10-hard-{split}-{lab}")
        # Same number of lines in both classes: top up the smaller one from pages it already has.
        n = {k: len(list((OUT / split / k).iterdir())) for k in ("real", "fake")}; print("  before balancing", n)
        if n["real"] > n["fake"]:
            fs = [p for d in ("m5_mix", "m6_vatr", "m13_diffbrush") for p in sorted(Path(f"data/{d}/{split}/fake").glob("*.png"))]
            for k in range(4):
                short = len(list(real.iterdir())) - len(list(fake.iterdir()))
                if short > 40:
                    b.via_pages(random.Random(f"v10-t{k}").sample(fs, min(short, len(fs))), fake, f"t10{k}", f"v10-top{k}-{split}")
        else:
            pages([(p.stem, p) for p in r.sample(q, min(len(q), max(1, (n["fake"] - n["real"]) // 5)))], real, "im11", 8, 1 / 3, 0, f"v10-im11-{split}")
    for s in ("train", "val", "test"):
        print(s, {lab: len(list((OUT / s / lab).iterdir())) for lab in ("real", "fake")}, flush=True)
    cal = {Path(f).stem for q in ("outputs/m12/imgur_calib.txt", "outputs/m13/imgur_calib2.txt", "outputs/m11/calib_pages.txt") for f in Path(q).read_text().split("\n") if f}
    names = {p.name.split("_", 1)[-1].rsplit("_", 1)[0] for s in ("train", "val") for p in (OUT / s / "real").iterdir()}; names |= {n.rsplit("_", 1)[0] for n in names}
    assert not cal & names, f"calibration pages in training: {sorted(cal & names)[:5]}"


def hard(files, out, seed):
    """Lines on faint, tight or tilted pages, kept only when the rescue path had to read them."""
    r = random.Random(seed); jobs = []
    while files:
        k = r.randint(6, 12); jobs.append((len(jobs), files[:k], r.randrange(1 << 30))); files = files[k:]

    def work(job):
        i, fs, sd = job; q = random.Random(sd); kind = q.choice(("faint", "tilt", "tight")); old = b.GAP
        ims = [cv2.imread(str(f), 0) for f in fs]
        page = b.compose(ims, q) if kind != "tight" else tight(ims, q)
        if kind == "faint":
            page = (255 - (255 - page.astype(np.float32)) * q.uniform(0.22, 0.42)).astype(np.uint8)
        page = b.capture(page, q)
        if kind == "tilt":
            h, w = page.shape; a = q.choice((-1, 1)) * q.uniform(12, 35); m = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0); c, n = abs(m[0, 0]), abs(m[0, 1])
            W, H = int(h * n + w * c), int(h * c + w * n); m[0, 2] += W / 2 - w / 2; m[1, 2] += H / 2 - h / 2
            page = cv2.warpAffine(page, m, (W, H), flags=cv2.INTER_LINEAR, borderValue=int(np.percentile(page, 80)))
        if len(b.page_lines(page)) >= 4:
            return 0, 0, kind
        ls = cut(page)
        if len(ls) < 4:
            return 0, 1, kind
        for j, ln in enumerate(ls):
            cv2.imwrite(str(out / f"hard_{i:04d}_{j:02d}.png"), ln)
        return len(ls), 1, kind
    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(work, jobs))
    print(f"  {seed}: {len(jobs)} pages, {sum(g[1] for g in got)} needed the rescue path -> {sum(g[0] for g in got)} lines", flush=True)


def tight(ims, r):
    """Lines so close that no empty row is left between them."""
    s = r.uniform(1.3, 2.4); ims = [cv2.resize(m, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC) for m in ims]; m = r.randint(60, 160)
    step = int(np.median([i.shape[0] for i in ims]) * r.uniform(0.62, 0.8)); W = max(i.shape[1] for i in ims) + 2 * m + 60; H = 2 * m + step * len(ims) + max(i.shape[0] for i in ims)
    page = np.full((H, W), 255, np.uint8)
    for k, im in enumerate(ims):
        y, x = m + k * step, m + r.randint(0, 60); h, w = im.shape; page[y:y + h, x:x + w] = np.minimum(page[y:y + h, x:x + w], im)
    return page


def writer(p):
    """<dataset>_w<id>_...png -> dataset and writer."""
    return "_".join(p.name.split("_w")[0:1]) + "_w" + p.name.split("_w", 1)[1].split("_")[0]


def strokes():
    """Pen-stroke lines at the 64 px height every other generator folder has: data/m15_strokes/{train,test}/fake (AI) and
    data/m15_strokes/{real_train,real_test}/real (real people on tablets, same renderer)."""
    m = pd.read_csv(STROKES / "manifest.csv", keep_default_na=False, dtype=str); held_w = {p.stem.split("_w")[1].split("_")[0] for p in (STROKES / "real_ink/test").rglob("*.png")}
    # text2ink lines without smoothing have stair steps no pen makes; others copy a tablet writer who is in the test
    skip = {f for f, t in zip(m.file, m["style"]) if "own_smooth=0" in t or ("brush:" in t and t.split("brush:")[1].split(";")[0] in held_w)}; print("  AI strokes skipped", sum(f.startswith("train2/") for f in skip))
    for s, src, lab, least in (("train", "train2", "fake", 1000), ("test", "train/sjvasquez", "fake", 400), ("real_train", "real_ink/train", "real", 800), ("real_test", "real_ink/test", "real", 400)):
        out = Path(f"data/m15_strokes/{s}/{lab}"); shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True); n = 0
        for p in sorted((STROKES / src).rglob("*.png")):
            g = None if p.relative_to(STROKES).as_posix() in skip else grey(p)
            if g is None:
                continue
            ys, xs = np.where(g < 200)
            if len(xs) < 50:
                continue
            g = g[max(ys.min() - 4, 0):ys.max() + 5, max(xs.min() - 4, 0):xs.max() + 5]; g = cv2.resize(g, (max(1, round(g.shape[1] * 64 / g.shape[0])), 64), interpolation=cv2.INTER_AREA)
            if g.shape[1] >= 128:
                cv2.imwrite(str(out / f"{p.parent.name}_{p.stem}.png"), g); n += 1
        print("strokes", s, n, flush=True); assert n >= least, "too few pen-stroke lines"
    a, c = ({writer(p) for p in Path(f"data/m15_strokes/real_{s}/real").iterdir()} for s in ("train", "test")); assert not a & c, "a tablet writer is in training and test"


if __name__ == "__main__":
    strokes(); main()
