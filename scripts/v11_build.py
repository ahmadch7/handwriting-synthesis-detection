"""V11 training data = V10's data + printed text ("not AI") + many more pages from image models.

python scripts/v11_build.py fonts     fetch computer fonts (needs a clone of google/fonts in third_party/gfonts)
python scripts/v11_build.py           build data/v11 (needs data/v10, data/ai_pages/web3, data/printed)

Why: V10 called 12 of 50 ordinary computer fonts "AI", and it had learned image models from only 72 pages.
  real  (means "not AI handwriting" from now on) + pages rendered in computer fonts and real printed or odd pages
        (scans, receipts, forms, screenshots, sheet music, charts).
  fake  + new pages from image models, Google's included, and from "text to handwriting" tools. The 38 Google pages that
        tested V10 (Ahmad's first 5 Gemini pages among them) stay test pages. Of his 10 newest ChatGPT and Gemini pages 6
        train and 4 test. A few tools are never trained on (UNSEEN), so "a tool it does not know" can still be tested.
Left out: pictures of boards (white on black) and AI pages in Arabic, Chinese, Japanese and other non-Latin scripts. There is
no real handwriting in those scripts in the training data, so the model would learn "Arabic = AI". Real pages in other
scripts are in the calibration and the test instead (data/real_scripts).
Who goes where: by source. A data set, repository or website gives pages to training or to the test, not to both.
Nothing that looks like a picture in a blind set or in a test set may be trained on; only counts are printed."""
import csv
import json
import random
import re
import shutil
import subprocess
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import v8_build as b
from v10_build import AI, EXT, UNKNOWN, cut, grey, look_alikes, prints, recapture

OUT, LOG = Path("data/v11"), Path("outputs/v11")
WEB3, PRINTED, GF = AI / "web3", Path("data/printed"), Path("third_party/gfonts")
FAMILY = (("openai", ("gpt", "openai", "chatgpt", "dall")), ("google", ("gemini", "nano", "banana", "imagen", "google", "whisk")), ("flux", ("flux", "kontext")),
          ("seedream", ("seedream", "seededit", "jimeng", "doubao")), ("qwen", ("qwen",)), ("zimage", ("z-image", "zimage", "z_image")), ("midjourney", ("midjourney",)),
          ("sd", ("sdxl", "stable diffusion", "sd3", "sd 3", "lora")), ("ideogram", ("ideogram",)), ("recraft", ("recraft",)), ("grok", ("grok", "aurora")), ("firefly", ("firefly", "adobe")), ("hunyuan", ("hunyuan",)),
          ("other-image", ("hidream", "glm-image", "kolors", "reve", "kling", "luma", "minimax", "muse image", "mai-image", "fibo", "krea", "magic hour", "carat", "ovis", "longcat", "leonardo", "kandinsky", "playground", "dreamina", "chroma")))
IMAGE = {f for f, _ in FAMILY}      # everything else is a "text to handwriting" tool: a script, a font or a pen-stroke model
UNSEEN = ("midjourney", "ideogram", "recraft", "grok", "firefly", "hunyuan")      # tested, never trained on
CAP_TOOL, CAP_SOURCE = 90, 45      # training pages
NOT_IN_TRAINING = ("liberation", "dejavu", "carlito", "gelasio", "caladea", "opensans", "arimo", "tinos", "cousine", "roboto", "lato", "notosans", "notoserif", "couriernew", "courierprime")      # fonts of the old check, their twins, and very common ones: test only


def family(tool):
    t = tool.lower(); return next((f for f, keys in FAMILY if any(k in t for k in keys)), re.sub(r"[^a-z0-9]+", "-", t).strip("-"))


# ---- computer fonts ---------------------------------------------------------------------------

def fetch(names, threads=24):
    """Files of the google/fonts repository, over plain HTTPS: a partial clone would fetch them one by one."""
    import requests
    ses = requests.Session()

    def one(n):
        f = GF / n
        if f.exists() and f.stat().st_size:
            return True
        for _ in range(3):
            try:
                r = ses.get("https://raw.githubusercontent.com/google/fonts/main/" + requests.utils.quote(n), timeout=30)
                if r.ok:
                    f.parent.mkdir(parents=True, exist_ok=True); f.write_bytes(r.content); return True
            except requests.RequestException:
                pass
        return False
    with ThreadPoolExecutor(threads) as ex:
        got = list(ex.map(one, names))
    print(f"  fonts: {sum(got)} of {len(names)} files here", flush=True); return {n for n, g in zip(names, got) if g}


def fonts():
    """{family: [files]} of the serif, sans-serif and monospaced families of google/fonts."""
    if not (LOG / "fonts.json").exists():
        names = subprocess.run(["git", "-C", str(GF), "ls-tree", "-r", "--name-only", "HEAD"], check=True, capture_output=True, text=True, encoding="utf-8").stdout.split("\n")
        metas = sorted(fetch([n for n in names if n.endswith("/METADATA.pb") and n.split("/")[0] in ("ofl", "apache", "ufl")])); by, fams = {}, {}
        for n in names:
            if n.lower().endswith(".ttf"):
                by.setdefault(n.rsplit("/", 1)[0], []).append(n)
        for m in metas:
            t = (GF / m).read_text(encoding="utf-8"); cat = set(re.findall(r'^category: "(\w+)"', t, re.M)); d = m.rsplit("/", 1)[0]
            if not cat or not cat <= {"SANS_SERIF", "SERIF", "MONOSPACE"} or 'subsets: "latin"' not in t or "handwrit" in t.lower() or d not in by:
                continue
            reg = [f for f in by[d] if "Italic" not in f and ("Regular" in f or "[" in f)]; it = [f for f in by[d] if "Italic" in f]; bold = [f for f in by[d] if f.endswith("-Bold.ttf")]
            if reg:
                fams[d.split("/")[1]] = reg[:1] + it[:1] + bold[:1]
        r = random.Random("v11-fonts"); keep = sorted(fams); r.shuffle(keep); keep = sorted(set(keep[:760]) | {f for f in fams if any(f.startswith(n) for n in NOT_IN_TRAINING)})
        ok = fetch([f for k in keep for f in fams[k]]); LOG.mkdir(parents=True, exist_ok=True)
        (LOG / "fonts.json").write_text(json.dumps({k: [f for f in fams[k] if f in ok] for k in keep if fams[k][0] in ok}, indent=0))
    return {k: [str(GF / f) for f in v] for k, v in json.loads((LOG / "fonts.json").read_text()).items()}


def design(files):
    """First word of the family's name without digits, so all widths and scripts of a design stay together (Cascadia Mono and Cascadia Code)."""
    t = (Path(files[0]).parent / "METADATA.pb").read_text(encoding="utf-8"); return re.sub(r"\d+$", "", re.search(r'^name: "([^"]+)"', t, re.M).group(1).split()[0].lower())


def font_split():
    """train / cal / test by design (60 / 15 / 25 %); the well-known designs are always test. Noto's 200 script versions share their Latin letters: only three are kept."""
    out = {"train": {}, "cal": {}, "test": {}}; same = {}
    for k, v in fonts().items():
        g = design(v)
        if g == "noto" and k not in ("notosans", "notoserif", "notosansmono"):
            continue
        known = g == "noto" or any(k.startswith(n) for n in NOT_IN_TRAINING); u = zlib.crc32(f"v11-{g}".encode()) / 2**32
        s = "test" if known or u >= 0.75 else "train" if u < 0.6 else "cal"; out[s][k] = v; same.setdefault(g, set()).add(s)
    for g in [g for g, s in same.items() if len(s) > 1]:                 # "roboto" is known, "roboto slab" too; anything still mixed goes to the test
        for s in ("train", "cal"):
            for k in [k for k, v in out[s].items() if design(v) == g]:
                out["test"][k] = out[s].pop(k)
    return out


BOOKS = {"train": (1342, 84, 2701), "cal": (1661,), "test": (11, 98)}      # Project Gutenberg, public domain
OTHER = {"ru": "Сегодня на уроке физики мы изучали закон сохранения энергии и решали задачи о движении тел по наклонной плоскости с трением и без него", "el": "Η ενέργεια δεν χάνεται ποτέ αλλά αλλάζει μορφή και οι μαθητές μελετούν τα παραδείγματα του βιβλίου με προσοχή",
         "es": "Lea el texto con atención y responda a las preguntas de la página siguiente usando sus propias palabras y oraciones completas", "fr": "Lisez le texte avec attention puis répondez aux questions de la page suivante avec vos propres mots en phrases complètes",
         "vi": "Hôm nay chúng ta học về dòng điện và hiệu điện thế trong mạch điện một chiều với hai nguồn mắc nối tiếp"}


def words(split):
    import urllib.request
    out = []
    for n in BOOKS[split]:
        f = LOG / f"pg{n}.txt"
        if not f.exists():
            f.write_bytes(urllib.request.urlopen(f"https://www.gutenberg.org/cache/epub/{n}/pg{n}.txt", timeout=60).read())
        out += f.read_text(encoding="utf-8", errors="ignore").split()[400:60000]
    return out


def printed_page(files, ws, r):
    """A typed page: text, headings, lists, questions with blanks, a table, sums or code, in one computer font."""
    W, H = r.choice(((1240, 1754), (1275, 1650), (1654, 2339), (1100, 1500), (1600, 1200))); size = r.randint(19, 46); m = r.randint(60, 200); paper = r.choice((255, 255, 255, r.randint(228, 254)))
    im = Image.new("L", (W, H), paper); d = ImageDraw.Draw(im); reg = files[0]; ink = r.choice((0, 0, r.randint(0, 100))); lead = r.uniform(1.15, 1.9); y = m; full = W - 2 * m; at = r.randrange(len(ws) - 5000)
    load = lambda f, s: ImageFont.truetype(f, s)
    body = load(r.choice(files) if r.random() < 0.3 else reg, size)

    def take(n):
        nonlocal at
        t = ws[at:at + n]; at += n; return t

    def flow(tokens, ft, x, width, align=False):
        nonlocal y
        line = []
        for t in tokens + [None]:
            if t is None or (line and d.textlength(" ".join(line + [t]), font=ft) > width):
                if y > H - m - size:
                    return
                if align and t is not None and len(line) > 3:
                    gap = (width - sum(d.textlength(q, font=ft) for q in line)) / (len(line) - 1); cx = x
                    for q in line:
                        d.text((cx, y), q, font=ft, fill=ink); cx += d.textlength(q, font=ft) + gap
                else:
                    d.text((x, y), " ".join(line), font=ft, fill=ink)
                y += round(ft.size * lead); line = []
            if t is not None:
                line.append(t)
    just = r.random() < 0.4; foreign = r.random() < 0.12
    while y < H - m - 2 * size:
        k = r.random()
        if k < 0.14:
            flow([w.capitalize() for w in take(r.randint(2, 6))], load(files[-1], round(size * r.uniform(1.2, 1.9))), m, full)
        elif k < 0.62:
            t = take(r.randint(40, 130))
            if foreign:
                t = OTHER[r.choice(sorted(OTHER))].split() * r.randint(1, 3); r.shuffle(t)
            flow(t, body, m, full, just)
        elif k < 0.74:
            for i in range(r.randint(3, 7)):
                flow([r.choice((f"{i + 1}.", "-", "\u2022", f"{chr(97 + i)})"))] + take(r.randint(4, 16)), body, m + size, full - size)
        elif k < 0.84:
            for i in range(r.randint(2, 5)):
                flow([f"{i + 1})"] + take(r.randint(6, 14)) + ["?"], body, m, full); d.line((m, y + size, W - m, y + size), fill=ink, width=2); y += round(size * 1.8)
        elif k < 0.92:
            cols = r.randint(3, 5); cw = full // cols; small = load(reg, max(15, round(size * 0.85)))
            for _ in range(r.randint(3, 6)):
                if y > H - m - 2 * size:
                    break
                for c in range(cols):
                    d.rectangle((m + c * cw, y, m + c * cw + cw, y + round(size * 1.7)), outline=ink); d.text((m + c * cw + 8, y + 5), r.choice((str(r.randint(1, 9999)), f"{r.uniform(0, 99):.2f}", take(1)[0][:12])), font=small, fill=ink)
                y += round(size * 1.7)
            y += size
        else:
            for _ in range(r.randint(2, 6)):
                flow([r.choice((f"{r.randint(2, 99)} x {r.randint(2, 99)} = {r.randint(2, 999)}", f"f(x) = {r.randint(2, 9)}x^2 - {r.randint(1, 9)}x + {r.randint(1, 20)}", f"for (int i = 0; i < {r.randint(3, 99)}; i++) sum += a[i];", f"V = I R = {r.randint(1, 9)} A * {r.randint(1, 99)} ohm"))], body, m, full)
        y += round(size * r.uniform(0.3, 1.1))
    return np.array(im)


def font_pages(split, per_family=1):
    """(name, page) for every family of a split, each page scanned, photographed or left clean at random."""
    ws = words(split)
    for k, files in sorted(font_split()[split].items()):
        for v in range(per_family):
            r = random.Random(f"v11-{split}-{k}-{v}")
            try:
                yield f"{k}_{v}", b.capture(printed_page(files, ws, r), r)
            except OSError as e:
                print("   font skipped", k, str(e)[:50], flush=True)


# ---- pages from image models -------------------------------------------------------------------

def new_ai():
    """[{path, tool, family, source}] from the four collectors' manifests."""
    out = []
    for man in sorted(WEB3.glob("*/manifest.csv")):
        with open(man, encoding="utf-8-sig", newline="") as f:
            for q in csv.DictReader(f):
                p = man.parent / q["file"].replace("\\", "/")
                p = p if p.exists() else man.parent / Path(q["file"].replace("\\", "/")).name
                t = (q.get("tool") or "").strip().lower()
                if p.exists() and p.suffix.lower() in EXT and t not in UNKNOWN and "DOUBT" not in (q.get("why_ai") or ""):
                    out.append({"path": p.as_posix(), "tool": t, "family": family(t), "source": (q.get("source") or man.parent.name).strip().lower()})
    return out


def split_ai():
    """Who goes where, decided once and written down (outputs/v11/lists.json)."""
    if (LOG / "lists.json").exists():
        print("using the split that is already written down", flush=True); return json.loads((LOG / "lists.json").read_text())
    old = json.loads(Path("outputs/v10/lists.json").read_text()); files = lambda d: sorted(p for p in Path(d).rglob("*") if p.suffix.lower() in EXT)
    blind = {d: files(f"data/{d}/items") for d in ("blind", "blind2", "blind3")}; assert len(blind["blind"]) + len(blind["blind2"]) > 280, "blind sets missing"
    if len(blind["blind3"]) < 50:
        print("  blind set 3 is not finished: its maker compares it with our pages before freezing it, and blind_check() looks again", flush=True)
    new = new_ai(); print("new AI pages listed", len(new), flush=True); f = LOG / "ai_drop.json"      # {path: why}, made by looking at every page before the split
    drop = json.loads(f.read_text()); print("  taken out by eye:", {w: sum(v == w for v in drop.values()) for w in sorted(set(drop.values()))}); new = [q for q in new if q["path"] not in drop]
    with ThreadPoolExecutor(6) as ex:                                    # chalkboards and dark scenes: the app reads dark ink on light paper
        light = list(ex.map(lambda q: (g := grey(Path(q["path"]))) is not None and np.median(g) >= 90, new))
    print("  dark pictures left out", light.count(False), flush=True); new = [q for q, ok in zip(new, light) if ok]; ps, H = prints(Path(q["path"]) for q in new); info = {q["path"]: q for q in new}; keep = []
    for i in range(len(ps)):                                             # no picture twice
        if not keep or (H[keep] @ H[i]).max() <= 0.8:
            keep.append(i)
    ps = [ps[i] for i in keep]; print("  different and readable", len(ps), flush=True); own = [Path(q["path"]) for q in new if q["source"].startswith("own")]; ps = [p for p in ps if p not in own]
    seen_before = [Path(p) for k in ("ai_test_new", "ai_test_seen", "ai_train", "ai_val") for p in old[k]] + files(AI / "gemini") + files(AI / "chatgpt")
    for why, others in [(f"in {k}", v) for k, v in blind.items()] + [("already in V10's lists or Ahmad's own pages", seen_before), ("in the real web pages", [Path(p) for k in ("web_train", "web_val", "web_cal", "web_test") for p in old[k]])]:
        bad = look_alikes(ps, others) if others else set(); print(f"  dropped {len(bad)} of {len(ps)}: {why}", flush=True); ps = [p for p in ps if p not in bad]
    L = {k: [] for k in ("train", "val", "test", "unseen")}; groups = {}
    for p in ps:
        q = info[p.as_posix()]
        L["unseen"].append(p.as_posix()) if q["family"] in UNSEEN else groups.setdefault(q["source"] if q["family"] in IMAGE else "tool " + q["family"], []).append(p.as_posix())      # many repositories copy the same script: those are dealt out by tool
    with open(AI / "web/manifest.csv", encoding="utf-8-sig", newline="") as f:
        where = {(AI / "web" / q["file"].replace("\\", "/")).as_posix(): q["source"].strip().lower() for q in csv.DictReader(f)}
    google = {where[p] for p in old["ai_test_new"] if p in where}; r = random.Random("v11-split"); n = sum(map(len, groups.values())); tools, deal = {}, []
    for image in (True, False):                                          # image models and "text to handwriting" tools are dealt out separately, big sources first
        order = sorted(s for s in groups if (sum(info[p]["family"] in IMAGE for p in groups[s]) * 2 >= len(groups[s])) == image); r.shuffle(order); order.sort(key=lambda s: -len(groups[s])); deal += [(s, i % 4 == 2) for i, s in enumerate(order)]
    for s, test in deal:                                                 # every fourth source is a test source, and so is every source of the old Google test pages
        role = "test" if test or s in google else "train"; pages = groups[s]; r.shuffle(pages)
        if role == "test":
            L["test"] += pages; continue
        c = max(1, len(pages) // 12) if len(pages) >= 6 else 0; L["val"] += pages[:c]
        for p in pages[c:c + CAP_SOURCE]:
            f = info[p]["family"]
            if tools.get(f, 0) < CAP_TOOL:
                tools[f] = tools.get(f, 0) + 1; L["train"].append(p)
    for p in own:                                                        # Ahmad's own pages: his manifest says which train and which test
        L["test" if info[p.as_posix()]["source"].endswith("test") else "train"].append(p.as_posix())
    count = lambda k: {f: sum(info[p]["family"] == f for p in L[k]) for f in sorted({info[p]["family"] for p in L[k]})}
    print("sources", len(deal), "with", n, "pages"); [print(" ", k, len(L[k]), count(k), "sources", len({info[p]["source"] for p in L[k]}), flush=True) for k in L]
    img = lambda k: sum(info[p]["family"] in IMAGE and not info[p]["source"].startswith("own") for p in L[k]); print("  image-model pages: train", img("train"), "val", img("val"), "test", img("test"), "unseen tools", img("unseen"), flush=True)
    assert img("train") >= 12 and img("test") >= 5 and L["val"], "too few new pages"
    L["info"] = {p: info[p] for k in ("train", "val", "test", "unseen") for p in L[k]}; (LOG / "lists.json").write_text(json.dumps(L, indent=1)); return L


def printed(split):
    """Real printed and odd pages: [(id, path)]."""
    with open(PRINTED / "manifest.csv", encoding="utf-8-sig", newline="") as f:
        rows = [q for q in csv.DictReader(f) if q["split"] == split]
    return [(Path(q["file"].replace("\\", "/")).stem, PRINTED / q["file"].replace("\\", "/")) for q in rows if (PRINTED / q["file"].replace("\\", "/")).exists()]


def printed_train():
    """Printed training pages that do not look like a calibration, test or blind picture."""
    pics = lambda d: [p for p in Path(d).rglob("*") if p.suffix.lower() in EXT]; pr = printed("train")
    bad = look_alikes([p for _, p in pr], [p for d in ("blind", "blind2", "blind3") for p in pics(f"data/{d}/items")] + [p for s in ("cal", "test") for _, p in printed(s)])
    print("  printed training pages dropped as look-alikes:", len(bad), flush=True); return [q for q in pr if q[1] not in bad]


def blind_check():
    """After blind set 3 is frozen: how many of its pictures look like something V11 trained on? Prints numbers and writes the names for the tester to leave out."""
    L = json.loads((LOG / "lists.json").read_text()); items = sorted(p for p in Path("data/blind3/items").iterdir() if p.is_file()); old = json.loads(Path("outputs/v10/lists.json").read_text())
    seen = [Path(p) for p in L["train"] + L["val"] + old["ai_train"] + old["ai_val"] + old["web_train"] + old["web_val"]] + [p for _, p in printed("train")]
    bad = sorted(p.name for p in look_alikes(items, seen)); Path("data/blind3/look_alikes.json").write_text(json.dumps(bad)); print("blind set 3:", len(items), "pictures,", len(bad), "look like a training picture")


def lines_of(items, out, tag, per_page, copies, seed):
    """items: (id, path or page). First copy as it is, the others as sent by chat; at most per_page lines of each."""
    def work(it):
        n, p = it; r = random.Random(f"{seed}-{n}"); k = 0
        try:
            g = p if isinstance(p, np.ndarray) else grey(p)
            for v in range(copies if g is not None else 0):
                ls = cut(recapture(g, r) if v else g)
                for j, ln in r.sample(list(enumerate(ls)), min(per_page, len(ls))):
                    cv2.imwrite(str(out / f"{tag}_{n}_{v}_{j:02d}.png"), ln); k += 1
        except Exception as e:                                           # one odd file must not stop the build
            print("   error on one page:", type(e).__name__, str(e)[:70], flush=True)
        return k
    with ThreadPoolExecutor(12) as ex:
        got = list(ex.map(work, items))
    print(f"  {tag}: {len(got)} pages -> {sum(got)} lines ({sum(1 for g in got if not g)} pages gave none)", flush=True); return sum(got)


def main():
    cv2.setNumThreads(1); L = split_ai(); num = lambda k: [(f"{i:04d}", Path(p)) for i, p in enumerate(L[k])]; shutil.rmtree(OUT, ignore_errors=True)
    old = sorted(Path("data/v10").rglob("*.png")); assert len(old) > 38000, "data/v10 is missing"
    for s in ("train", "val", "test"):
        for lab in ("real", "fake"):
            (OUT / s / lab).mkdir(parents=True)
    with ThreadPoolExecutor(12) as ex:                                   # links, not copies
        list(ex.map(lambda p: (OUT / p.relative_to("data/v10")).hardlink_to(p.resolve()), old))
    print("lines from V10", len(old), flush=True)
    for split in ("train", "val"):
        print(split, flush=True); real, fake, tr = OUT / split / "real", OUT / split / "fake", split == "train"
        lines_of(num(split), fake, "img11", 12, 4 if tr else 2, f"v11-img-{split}")
        pr = printed_train(); random.Random("v11-pr").shuffle(pr); c = max(12, len(pr) // 12); lines_of(pr[c:] if tr else pr[:c], real, "prn", 5, 2 if tr else 1, f"v11-prn-{split}")
        fp = list(font_pages("train", 1)); random.Random("v11-fp").shuffle(fp); c = len(fp) // 12; lines_of(fp[c:] if tr else fp[:c], real, "font", 7, 1, f"v11-font-{split}")
        n = {k: len(list((OUT / split / k).iterdir())) for k in ("real", "fake")}; print("  before balancing", n, flush=True); short = abs(n["real"] - n["fake"])
        if n["real"] > n["fake"]:
            fs = [p for d in ("m5_mix", "m6_vatr", "m13_diffbrush") for p in sorted(Path(f"data/{d}/{split}/fake").glob("*.png"))]
            if short > 40:
                b.via_pages(random.Random("v11-t").sample(fs, min(short, len(fs))), fake, "t11", f"v11-top-{split}")
        elif short > 40:                                                 # too few real lines: V10's own real pages once more, as sent by chat
            q = [(p.stem, p) for p in (Path(x) for x in json.loads(Path("outputs/v10/lists.json").read_text())["web_train" if tr else "web_val"])]; lines_of(q, real, "web11", min(14, short // (2 * max(1, len(q))) + 1), 2, f"v11-web-{split}")
    for s in ("train", "val", "test"):
        print(s, {lab: len(list((OUT / s / lab).iterdir())) for lab in ("real", "fake")}, flush=True)
    a = set(L["train"]) | set(L["val"]); assert not a & (set(L["test"]) | set(L["unseen"])), "an AI page is in training and in the test"


if __name__ == "__main__":
    if "fonts" in sys.argv:
        s = font_split(); [words(k) for k in BOOKS]; print({k: len(v) for k, v in s.items()}, "font families")
    elif "split" in sys.argv:
        split_ai()
    elif "blind_check" in sys.argv:
        blind_check()
    else:
        main()
