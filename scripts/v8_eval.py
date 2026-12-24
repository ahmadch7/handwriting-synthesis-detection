"""Score V8 (and V7 for comparison) on whole pages and apply the pass rule.

python scripts/v8_eval.py

PASS RULE, fixed on Dec 24, 2026 before V8 was trained. Only V8 is judged. Everything goes through the app's own
page code (v8_build.page_lines). A page score is the mean of its lines; pages with fewer than 4 lines get no verdict.

  Threshold, from calibration pages only (GNHK 258, IMGUR5K 1,500, CVL 70 writers; none trained on, none removed):
    page  the highest calibration page score, plus 0.5 in log-odds. The test has more real pages than the
          calibration, so even a perfect model would be expected to put about one of them above the calibration maximum.
    line  the lowest score that flags at most 0.1% of calibration lines and no calibration page
          (1.0 if no observed score does both; added after code review, before any V8 score existed).
  PAGE RULE  V8 may judge full pages only if ALL hold
    (a) 0 real test pages flagged, old and new sets together
    (b) more than half of the 160 clean AI pages caught (40 per generator)
    (c) more than half of the same 160 pages caught after a simulated print and phone photo. The camera is
        simulated with other code than the training pages but the same kind of effects, so (c) is weak evidence
        about real phones. Only the printed kit (24 AI lines, one phone) tests that.
  LINE RULE  as for V6 and V7: 0 real pages, at most 0.1% of real lines, more than half of the printed kit fakes on
    pages 17-20, now with the lines found by the app.

Real test sets. Old (they have judged ten models): GNHK test, IMGUR5K test, 140 CVL writers, friends, Ahmad.
New (never scored by any model before): lab records of 65 engineering students, 200 exam essays, school notebooks.
A pass on the old sets alone would be weak evidence, so the new sets are listed separately."""
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from hwsd.detector.infer import Detector, as_uint8
from v8_build import CVL, LOG, page_lines

MODELS = {"v8": ("checkpoints/detector_v8.pt", "outputs/m12/metrics.json"),
          "v7": ("checkpoints/detector_v7.pt", "outputs/m11/metrics.json")}
CSV = LOG / "scores.csv"
CAL, OLD, NEW = ["cal_gnhk", "cal_imgur", "cal_cvl"], ["gnhk_test", "imgur_test", "cvl_test", "friends", "ahmad"], ["lab_records", "exam_essays", "school_notebooks"]


def grey(p):
    """Like the app: transparent pages are put on white; phone rotation is applied."""
    m = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if m is not None and m.ndim == 3 and m.shape[2] == 4:
        return cv2.cvtColor(as_uint8(m), cv2.COLOR_BGR2GRAY)
    return cv2.imread(str(p), 0)


def folder(d, pats=("*.png", "*.jpg", "*.jpeg", "*.JPG", "*.PNG")):
    return [(str(p.relative_to(d)), lambda p=p: grey(p)) for p in sorted({q for pat in pats for q in Path(d).rglob(pat)})]


def gnhk(glob, only=None):
    for f in sorted(Path("data/gnhk").glob(glob)):
        for _, r in pd.read_parquet(f).iterrows():
            if only is None or r["filename"] in only:
                yield r["filename"], lambda b=r["image"]["bytes"]: cv2.imdecode(np.frombuffer(b, np.uint8), 0)


def fake_pages(gens=None):
    src = Path("scripts/sim_rephoto.py").read_text(encoding="utf-8"); g = {}
    exec(src[:src.index("def grey_lines(img):")], g)
    for k, d in (gens or {"onedm": "data/m5_mix/test/fake", "fonts_unseen": "data/m5_fontB/test/fake", "constant": "data/m5_constant/test/fake",
                 "vatr": "data/m6_vatr/test/fake", "iam_real": "data/m5_mix/test/real"}).items():
        fs = random.Random("grey-page").sample(sorted(Path(d).glob("*.png")), 400)      # the pages V6 and V7 were scored on
        for i in range(40):
            ims = [cv2.resize(cv2.imread(str(f), 0), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC) for f in fs[i * 10:i * 10 + 10]]
            P = np.full((300 + 190 * 10, max(m.shape[1] for m in ims) + 300), 255, np.uint8)
            for j, m in enumerate(ims):
                P[150 + 190 * j:278 + 190 * j, 150:150 + m.shape[1]] = m
            yield f"clean_{k}", i, P
            yield f"photo_{k}", i, g["photograph"](P, random.Random(f"v8-{k}-{i}"))[0]


def score(models=None, csv=CSV, extra=lambda add, cvl, read: None, gens=None):
    D = {k: Detector(*v) for k, v in (models or MODELS).items()}; rows, t0 = [], time.time()

    def add(name, items):
        n = 0
        with ThreadPoolExecutor(4) as ex:
            def cut(it):
                try:
                    img = it[1]()
                    return it[0], None if img is None else page_lines(img)
                except cv2.error as e:
                    print("OpenCV error in", name, str(e)[:80], flush=True); return it[0], None
            todo = iter(items)
            while batch := [x for _, x in zip(range(32), todo)]:      # a few pages at a time, to keep memory flat
                for item, ls in ex.map(cut, batch):
                    if ls is None:
                        rows.append({"set": name, "item": item, "line": -2}); continue      # unreadable: counted by judge()
                    n += 1
                    for i, ln in enumerate(ls):
                        rows.append({"set": name, "item": item, "line": i, "w": ln.shape[1], **{k: d.score_line(ln).score for k, d in D.items()}})
                    if not ls:
                        rows.append({"set": name, "item": item, "line": -1})
        print(f"{name}: {n} pages, {len(rows)} rows, {time.time() - t0:.0f} s", flush=True)
        pd.DataFrame(rows).to_csv(csv, index=False)

    read = lambda f: set((LOG / f).read_text().split("\n"))
    cvl = lambda ws: [(p.name, lambda p=p: cv2.imread(str(p), 0)) for w in sorted(ws) for p in sorted(CVL.glob(f"{w}-*.tif"))]
    half = set(Path("outputs/m11/calib_pages.txt").read_text().split("\n")); assert len(half) == 258
    cal = read("imgur_calib.txt")
    fakes = {}
    for s, i, p in fake_pages(gens):
        fakes.setdefault(s, []).append((str(i), lambda p=p: p))
    for s, it in fakes.items():
        add(s, it)
    extra(add, cvl, read)
    add("cal_gnhk", gnhk("train-*.parquet", half))
    add("cal_imgur", [x for x in folder("data/imgur5k/images_train") if x[0] in cal])
    add("cal_cvl", cvl(read("cvl_calib.txt")))
    add("lab_records", folder("data/labrecords/pages")); add("exam_essays", folder("data/ewcce/pages")); add("school_notebooks", folder("data/school_en/images"))
    add("gnhk_test", gnhk("test-*.parquet")); add("cvl_test", cvl(read("cvl_test.txt")))
    add("imgur_test", folder("data/imgur5k/images")); add("ahmad", folder("data/raw_photos"))
    add("friends", [(f"f{i}", x[1]) for i, x in enumerate(x for x in folder("data/friends") if "pages" in Path(x[0]).parts)])

    man = pd.read_csv("data/v6_photo/manifest.csv", keep_default_na=False)
    rect = {(k["page"], k["row"]): k["rect"] for k in json.loads(Path("outputs/v6_kit/key.json").read_text())["lines"]}
    for _, m in man[man.split == "test"].iterrows():
        page = cv2.imread(f"data/v6_photo/pages/{m.phone}_{Path(m.photo).stem}.png", 0); x, y, w, h = rect[(m.page, m.row)]
        ls = page_lines(page[max(y - 30, 0):y + h + 30, max(x - 60, 0):x + w + 60])
        rows.append({"set": f"kit_{m.label}", "item": f"{m.kind}-{m.page}-{m.row}", "line": 0 if ls else -1,
                     **({k: float(np.mean([d.score_line(q).score for q in ls])) for k, d in D.items()} if ls else {})})
    pd.DataFrame(rows).to_csv(csv, index=False)


def judge(models=None, csv=CSV, name="v8", cal_sets=CAL, old=OLD, new=NEW, need_more=None, gens=("onedm", "fonts_unseen", "constant", "vatr"), report=(), rule=None):
    MODELS, CAL, OLD, NEW = models or globals()["MODELS"], cal_sets, old, new
    df = pd.read_csv(csv, low_memory=False, dtype={"item": str})
    # A missing or empty set must never look like "0 real pages flagged".
    for s, need in {"cal_gnhk": 258, "cal_imgur": 1400, "cal_cvl": 300, "gnhk_test": 172, "cvl_test": 600, "imgur_test": 819, "friends": 12, "ahmad": 34,
                    "lab_records": 200, "exam_essays": 200, "school_notebooks": 90, "kit_fake": 24, "kit_real": 24, **(need_more or {})}.items():
        assert df[(df.set == s) & (df.line != -2)].item.nunique() >= need, f"{s}: too few pages scored"
    assert not df[df.line >= 0][list(MODELS)].isna().any().any()
    out = {"rule": rule or __doc__.split("PASS RULE, ")[1], "unreadable": {s: int(n) for s, n in df[df.line == -2].set.value_counts().items()}, "models": {}}
    for k in MODELS:
        d = df[df.line >= 0]; pg = d.groupby(["set", "item"])[k].agg(["mean", "size"]).reset_index(); big = pg[pg["size"] >= 4]
        cal = big[big.set.isin(CAL)]["mean"].max(); odds = np.exp(np.log(cal / (1 - cal)) + 0.5); tp = float(odds / (1 + odds))
        cl = d[d.set.isin(CAL)][k].to_numpy(); cp = pg[pg.set.isin(CAL)]["mean"].max()
        ok = [t for t in np.append(np.unique(cl), 1.0) if (cl >= t).mean() <= 0.001 and t > cp]; tl = float(ok[0]) if ok else None
        r = {"page_threshold": tp, "calibration_page_max": float(cal), "calibration_pages": int(big.set.isin(CAL).sum()), "line_threshold": tl, "real_pages": {}, "real_lines": {}, "ai_pages": {}}
        for s in CAL + NEW + OLD + ["clean_iam_real", "photo_iam_real"]:
            q = big[big.set == s]["mean"]; r["real_pages"][s] = {"judged": len(q), "of": int(df[df.set == s].item.nunique()), "flagged": int((q >= tp).sum()), "max": round(float(q.max()), 3) if len(q) else None}
            z = d[d.set == s][k]; r["real_lines"][s] = f"{int((z >= tl).sum()) if tl else '-'}/{len(z)}"
        for s in gens + tuple(report):
            r["ai_pages"][s] = {c: f"{int((big[big.set == f'{c}_{s}']['mean'] >= tp).sum())}/40" for c in ("clean", "photo")}
        got = {c: sum(int(v[c].split("/")[0]) for g, v in r["ai_pages"].items() if g in gens) for c in ("clean", "photo")}
        bad = {n: sum(r["real_pages"][s]["flagged"] for s in g) for n, g in (("new", NEW), ("old", OLD))}
        n = {m: sum(r["real_pages"][s]["judged"] for s in g) for m, g in (("new", NEW), ("old", OLD))}
        r["page_rule"] = {"real_flagged": bad, "real_judged": n, "ai_clean": f"{got['clean']}/160", "ai_photo": f"{got['photo']}/160",
                          "passes": sum(bad.values()) == 0 and min(got.values()) > 80}
        if tl:
            t = d[d.set.isin(OLD + NEW)]; pf = int((pg[pg.set.isin(OLD + NEW)]["mean"] >= tl).sum()); lf = int((t[k] >= tl).sum())
            kit = {lab: (int((d[d.set == f"kit_{lab}"][k] >= tl).sum()), int((df.set == f"kit_{lab}").sum())) for lab in ("fake", "real")}
            r["line_rule"] = {"real_pages_flagged": pf, "real_lines_flagged": f"{lf}/{len(t)}", "kit_fakes": "%d/%d" % kit["fake"], "kit_real": "%d/%d" % kit["real"],
                              "passes": pf == 0 and lf <= 0.001 * len(t) and kit["fake"][0] > 0.5 * kit["fake"][1]}
        out["models"][k] = r
    v = out["models"][name]
    out["result"] = f"{name.upper()} page rule: {'PASS' if v['page_rule']['passes'] else 'FAIL'}. Line rule: {'PASS' if v.get('line_rule', {}).get('passes') else 'FAIL'}."
    Path(f"results/{name}_pages.json").write_text(json.dumps(out, indent=1)); print(json.dumps({m: {a: b for a, b in x.items()} for m, x in out["models"].items()}, indent=1)); print(out["result"])


if __name__ == "__main__":
    import sys
    if "judge" not in sys.argv:
        score()
    judge()
