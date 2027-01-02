"""SMHD, 315 pages by university students (RMIT, CC BY-NC 4.0).   Plan: docs/v18_smhd_plan.md

ON HOLD SINCE JANUARY 2, 2027: SMHD IS PART OF V18'S OWN PASS RULE (point g, from V17). No page of it in a training list, no text of it on an AI page, no text of it in the repository,
until the owner decides again. `list`, `words` and `jobs` therefore refuse to work.

python scripts/v18_smhd.py unpack SMHD-forms.rar DIR      the seven university folders; the essays of high school students stay in the archive (needs bsdtar)
python scripts/v18_smhd.py judge DIR                      V9 on all pages, once, before training    -> results/v18_smhd.json
python scripts/v18_smhd.py list DIR                       split and numbers of every page, no text  -> data/v18_smhd_pages.json
python scripts/v18_smhd.py words DIR OUT.json             the typed lines, for scripts/v18_words.py (keep this file out of the repository)
python scripts/v18_smhd.py jobs DIR OUT.json              what the drawing tools may write: pieces of 25 to 60 words of these texts (keep out of the repository too)
python scripts/v18_smhd.py same DIR PICTURES_DIR          which pages are also in another folder, for example the blind test"""
import hashlib, json, multiprocessing, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
MD5, FOLDERS = "a195ee57a11bd71ec58fb9f6accc35b9", ("Biology-0089-0159", "English-0160-0243", "Enviornmental Science-0261-0284", "Mathematics-0056-0088", "Notes Based-0500-0530", "Physics-0244-0260", "summary-based-0001-0055")
OUT, PAGES, T0 = Path("results/v18_smhd.json"), Path("data/v18_smhd_pages.json"), 0.6733651922293105


def unpack(rar, out):
    if hashlib.md5(Path(rar).read_bytes()).hexdigest() != MD5: raise SystemExit("this is not the archive of the record: checksum differs")
    Path(out).mkdir(parents=True, exist_ok=True); subprocess.run(["bsdtar", "-xf", str(Path(rar).resolve()), "-C", str(out), *[f"SMHD-forms/{f}" for f in FOLDERS]], check=True)
    if list(Path(out).rglob("*ssay*")): raise SystemExit("the essay folder was unpacked: delete it")
    print(len(files(out)), "pages")


def files(d): return sorted(p for f in FOLDERS for p in (Path(d) / "SMHD-forms" / f).glob("*.jp*g"))
def lines(p): return [l.strip() for l in p.with_suffix(".txt").read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
def start(): import v18_pencil as P; P.start(); globals()["P"] = P


def one(p):
    from v18_blur_trial import form_of
    g = cv2.imread(str(p), 0); r = {"page": p.stem, "folder": p.parent.name.split("-0")[0], "size": list(g.shape), "ink": P.ink(g), "marked": len(lines(p))}
    for form in ("as it is", "chat"): r[form] = P.answer(form_of(g, "chat", p.stem, "smhd") if form == "chat" else g, False)          # lines, score, sharpness
    return r


def judge(d):
    assert not OUT.exists(), "judged already"
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn"), initializer=start) as ex: R = list(ex.map(one, files(d), chunksize=2))
    Path("outputs/v18").mkdir(parents=True, exist_ok=True); Path("outputs/v18/smhd.json").write_text(json.dumps(R)); res = {"pages": len(R)}; flag = lambda a, check: a[1] is not None and a[1] >= T0 and not (check and a[2] is not None and a[2] < .24)
    for form in ("as it is", "chat"):
        v = [r[form] for r in R]; n = sum(a[1] is not None for a in v); f = {c: sum(flag(a, c) for a in v) for c in (False, True)}; res[form] = {"answered": n, "flagged without blur check": f[False], "flagged as the site answers": f[True], "highest scores": sorted((round(a[1], 3) for a in v if a[1] is not None), reverse=True)[:5], "good": f[True] <= .01 * n}
        res[form]["by folder: pages, answered, flagged"] = {k: [len(w), sum(r[form][1] is not None for r in w), sum(flag(r[form], True) for r in w)] for k in dict.fromkeys(r["folder"] for r in R) for w in [[r for r in R if r["folder"] == k]]}
    res["pale ink (over 0.55): pages, of them with an answer"] = [sum((r["ink"] or 1) > .55 for r in R), sum((r["ink"] or 1) > .55 and r["as it is"][1] is not None for r in R)]; res["lines found of lines marked"] = [sum(r["as it is"][0] for r in R), sum(r["marked"] for r in R)]; OUT.write_text(json.dumps(res, indent=1) + "\n"); print(json.dumps(res, indent=1))


def listing(d):
    F = files(d); r = np.random.default_rng(36); out = []
    for f in FOLDERS:
        v = [p for p in F if p.parent.name == f]; practice = {v[i] for i in r.permutation(len(v))[:round(len(v) / 5)]}
        for p in v: t = lines(p); out.append({"page": p.stem, "folder": f.split("-0")[0], "split": "practice" if p in practice else "train", "lines": len(t), "words": sum(len(l.replace("#", " ").split()) for l in t), "crossed out": sum(l.count("#") for l in t), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()[:16]})
    PAGES.write_text("[\n" + ",\n".join(json.dumps(x) for x in out) + "\n]\n"); print(len(out), {s: sum(x["split"] == s for x in out) for s in ("train", "practice")}, sum(x["words"] for x in out), "words", sum(x["crossed out"] for x in out), "crossed out")


def words(d, out): Path(out).write_text(json.dumps([{"id": f"smhd-{p.stem}", "side": "real", "lines": lines(p)} for p in files(d)], ensure_ascii=False, indent=1), encoding="utf-8"); print(len(files(d)), "pages")


def jobs(d, out=None, least=25, most=60):
    """Pieces of whole neighbouring lines, as the students broke them, mistakes and all. Left out: pages in which somebody tells about themselves (I, my, me), prayers, poems and stories.
    "crossed": how many crossed-out places the piece has on the real page; the collection does not say which word. A page gives at most two pieces; they stay in its part (train or practice)."""
    import re
    split = {x["page"]: x for x in json.loads(PAGES.read_text())}; res, left = [], []
    for p in files(d):
        T = lines(p); whole = " ".join(T)
        if re.search(r"\b(I|I'm|I've|Iam|my|me|mine|myself)\b", whole) or re.search(r"\b(poem|lord|prayer|once upon)\b", whole, re.I) or "\ufffd" in whole: left.append(p.stem); continue
        at, n = 0, 0
        while at < len(T) and n < 2:
            piece, words = [], 0
            while at < len(T) and not (words >= 45 and len(piece) >= 5):
                clean = re.sub(r"\s+([,.;:!?)])", r"\1", re.sub(r"([(])\s+", r"\1", re.sub(r"\s+", " ", T[at].replace("#", " ")).strip())); w = len(clean.split())
                if words + w > most and len(piece) >= 5: break
                piece.append((clean, T[at].count("#"))); words += w; at += 1
            good = [c for c, _ in piece if c]
            if len(good) >= 5 and least <= words <= most: res.append({"id": f"S{p.stem}{'ab'[n]}", "page": p.stem, "split": split[p.stem]["split"], "level": "college", "subject": split[p.stem]["folder"], "language": "en", "text": "\n".join(good), "crossed": sum(k for _, k in piece), "source": "SMHD, RMIT, CC BY-NC 4.0"}); n += 1
    print(len(res), "pieces", {s: sum(x["split"] == s for x in res) for s in ("train", "practice")}, "from", len({x["page"] for x in res}), "pages;", len(left), "pages left out (about the writer, poems, prayers)")
    if out: Path(out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def small(p):
    """The written part only, at one size, so that margins, size and saving again do not matter."""
    g = cv2.imread(str(p), 0)
    if g is None: return None
    k = 900 / max(g.shape); g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA); g = 255. - np.minimum(g / max(float(np.percentile(g, 80)), 1) * 255, 255); ink = (g > 45).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(ink); ok = [s for s in st[1:] if s[4] >= 8 and s[0] > 4 and s[1] > 4 and s[0] + s[2] < g.shape[1] - 4 and s[1] + s[3] < g.shape[0] - 4]
    if len(ok) < 20: return None
    a = np.array(ok); x0, y0, x1, y1 = a[:, 0].min(), a[:, 1].min(), (a[:, 0] + a[:, 2]).max(), (a[:, 1] + a[:, 3]).max(); s = cv2.GaussianBlur(cv2.resize(g[y0:y1, x0:x1].astype(np.float32), (120, 160), interpolation=cv2.INTER_AREA), (0, 0), 1.5); s = (s - s.mean()) / (s.std() + 1e-6); return s.ravel() / s.size ** .5


def same(d, other):
    """Prints the nearest page for every picture, and the likeness of the two nearest; the same page stands far above the second."""
    F = files(d); S = [small(p) for p in F]; ok = [i for i, s in enumerate(S) if s is not None]; A = np.stack([S[i] for i in ok]); print(len(F) - len(ok), "pages could not be compared")
    for q in sorted(Path(other).rglob("*")):
        if q.suffix.lower() in (".jpg", ".jpeg", ".png"):
            s = small(q)
            if s is None: print(q.name, "cannot be compared"); continue
            c = A @ s; o = np.argsort(-c)[:2]; print(q.name, "SAME" if c[o[0]] > .6 and c[o[0]] > 1.5 * c[o[1]] else "no match", F[ok[o[0]]].parent.name, F[ok[o[0]]].stem, c[o].round(2).tolist())


HOLD = "SMHD is part of V18's pass rule (point g): not for training and not for AI texts until the owner decides again."


if __name__ == "__main__":
    if sys.argv[1] in ("list", "words", "jobs"): raise SystemExit(HOLD)
    {"unpack": unpack, "judge": judge, "list": listing, "words": words, "jobs": jobs, "same": same}[sys.argv[1]](*sys.argv[2:])
