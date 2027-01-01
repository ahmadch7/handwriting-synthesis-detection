"""SMHD, 315 pages by university students (RMIT, CC BY-NC 4.0), made ready for training.   Plan: docs/v18_smhd_plan.md

python scripts/v18_smhd.py unpack SMHD-forms.rar DIR      the seven university folders; the essays of high school students stay in the archive (needs bsdtar)
python scripts/v18_smhd.py judge DIR                      V9 on all pages, once, before training    -> results/v18_smhd.json
python scripts/v18_smhd.py list DIR                       split and numbers of every page, no text  -> data/v18_smhd_pages.json
python scripts/v18_smhd.py words DIR OUT.json             the typed lines, for scripts/v18_words.py (keep this file out of the repository)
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


def small(p): g = cv2.imread(str(p), 0); return None if g is None else (lambda s: (s - s.mean()) / (s.std() + 1e-6))(cv2.resize(cv2.GaussianBlur(g, (0, 0), max(g.shape) / 200), (48, 64), interpolation=cv2.INTER_AREA).astype(np.float32))


def same(d, other):
    F = files(d); A = np.stack([small(p).ravel() for p in F]) / (48 * 64) ** .5
    for q in sorted(Path(other).rglob("*")):
        if q.suffix.lower() in (".jpg", ".jpeg", ".png") and (s := small(q)) is not None:
            c = A @ (s.ravel() / (48 * 64) ** .5); i = int(np.argmax(c))
            if c[i] > .9: print(q.name, "=", F[i].parent.name, F[i].stem, round(float(c[i]), 3))


if __name__ == "__main__": {"unpack": unpack, "judge": judge, "list": listing, "words": words, "same": same}[sys.argv[1]](*sys.argv[2:])
