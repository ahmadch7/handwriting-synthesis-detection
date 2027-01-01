"""Task AB, part 2: a limit that knows how soft the page is, on real scores and untouched pages.   Rules: docs/v18_limit_plan.md

python scripts/v18_soft_fetch.py               the pages
python scripts/v18_soft_limit.py pages         cut them in every softness -> outputs/v18/soft_limit
python scripts/v18_soft_limit.py judge         -> results/v18_soft_limit.json

For the PC:   from v18_soft_limit import learn, decide
    f = learn(sharpness, score, goal=.01, person=...)          human pages only: page_sharpness of each page, its score (a logit), who wrote it
    decide(f, sharpness, score)          -> 1 flagged, 0 not flagged, nan too blurred to judge.   table(f) gives the limit as a small table"""
import json, multiprocessing, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
import v18_blur_trial as T  # noqa: E402

DIR, OUT = Path("outputs/v18/soft_limit"), Path("results/v18_soft_limit.json"); PEOPLE_NEEDED = 30


# ---- the limit
def learn(sharp, score, goal=.05, person=None, needed=PEOPLE_NEEDED):
    """A smooth centre and spread of the human scores over softness, one tail for all, never lower for a softer page."""
    sharp, score = np.asarray(sharp, float), np.asarray(score, float); ok = np.isfinite(sharp) & np.isfinite(score); person = np.arange(len(sharp)) if person is None else np.asarray(person); sharp, score, person = sharp[ok], score[ok], person[ok]
    softest = np.sort([sharp[person == p].min() for p in np.unique(person)])
    if len(softest) < needed: raise ValueError(f"{len(softest)} people, {needed} are needed")
    x = -sharp; c = np.polyfit(x, score, 2); e = score - np.polyval(c, x); d = np.polyfit(x, np.abs(e), 1); sd = lambda a: np.maximum(np.polyval(d, a), .1 * np.abs(e).mean()); z = np.sort(e / sd(x))[::-1]; g = np.linspace(x.min(), x.max(), 60)
    return {"sharpness": (-g).tolist(), "limit": np.maximum.accumulate(np.polyval(c, g) + z[int(goal * len(z))] * sd(g)).tolist(), "no verdict under": float(softest[needed - 1]), "goal": goal}


def decide(f, sharp, score):
    sharp, score = np.asarray(sharp, float), np.asarray(score, float); lim = np.interp(-sharp, -np.array(f["sharpness"]), f["limit"]); return np.where(~np.isfinite(score) | ~np.isfinite(sharp) | (sharp < f["no verdict under"]), np.nan, (score > lim).astype(float))


def table(f, steps=8): i = np.linspace(0, len(f["limit"]) - 1, steps).astype(int); return [{"sharpness": round(f["sharpness"][k], 3), "limit": round(f["limit"][k], 3)} for k in i]


# ---- new pages
def sources(w):
    """Another text of this writer, and a page put together from the second copy of their letter."""
    import v18_letters as L
    import v18_letters_make as M
    from v18_letters_truth import align
    s = lambda x, h: cv2.resize(x, None, fx=T.SIZE / max(h.shape), fy=T.SIZE / max(h.shape), interpolation=cv2.INTER_AREA); out = {}; a = cv2.imread(f"data/csafe_new/{w}_s01_pWOZ_r01.png", 0); b = cv2.imread(f"data/csafe_new/{w}_s01_pLND_r02.png", 0)
    if a is not None: out["human"] = s(a, a)
    try:
        d = L.page_numbers(b, detail=True)[1]; got = align(d["p"]); ang = L.estimate_skew_deg(L.binarize(L.even_ink(b))); h, k = b.shape; g = b if abs(ang) < .3 else cv2.warpAffine(b, cv2.getRotationMatrix2D((k / 2, h / 2), ang, 1), (k, h), borderValue=255); p = M.scan_pasted_page(g, d, got, M.TEXTS[0], seed=T.seed(w, "new"))
        if p is not None: sheet, _ = T.paper_and_ink(s(b, b)); q = (255. - s(p, b))[:sheet.shape[0], :sheet.shape[1]]; sheet[:q.shape[0], :q.shape[1]] *= 1 - q / 255; out["pasted"] = np.clip(sheet, 0, 255).astype(np.uint8)
    except (TypeError, ValueError, IndexError, KeyError, AttributeError): pass
    return out


def cut(g, name):
    """Windows of up to six lines in each of the seven softnesses, as sent by chat; number of lines, height of a line on the page, paleness of the ink."""
    from hwsd.detector.lines import normalize_text_height
    from hwsd.preprocess.pipeline import page_lines
    from v18_train import soften
    X, n, more = np.full((len(T.BLURS), T.KEEP, 64, 256), 255, np.uint8), np.zeros(len(T.BLURS), int), []
    for c, px in enumerate(T.BLURS):
        y = T.form_of(soften(g, max(g.shape) / 1024, px.split()[1]) if isinstance(px, str) else T.blur(g, px), "chat", name, "new"); box = {}; L = page_lines(y, rescue=True, where=box); n[c] = len(L); r = np.random.default_rng(T.seed(name, "new places"))
        for e, i in enumerate(sorted(r.permutation(len(L))[:T.KEEP])): x = normalize_text_height(L[i]); at = int(r.random() * max(x.shape[1] - 256, 0)); x = x[:, at:at + 256]; X[c, e, :, :x.shape[1]] = x
        if c == 0: more = [float(np.median([box[id(l)][3] for l in L]) * 1024 / max(y.shape)) if L else np.nan, float(np.median([255 - np.percentile(l, 2) for l in L])) if L else np.nan]
    return X, n, np.array(more)


def one(w):
    cv2.setNumThreads(1); f = DIR / "new" / f"{w}.npz"
    if f.exists(): return "there"
    import torch
    torch.set_num_threads(1); net = T.v9().eval(); out = {}
    from v18_photo import photo
    for k, g in (sources(w) if not w.startswith("b_") else {"bongabdo": shrink(w)}).items():
        for look in (T.LOOKS if k != "bongabdo" else ("as it is",)):
            X, n, more = cut(photo(g, np.random.default_rng(T.seed(w, "photo new"))) if look == "phone" else g, f"{w}{k}{look}"); m = (np.arange(T.KEEP) < np.minimum(n, T.KEEP)[:, None]) & (n >= 4)[:, None]; out |= {f"{k}|{look}|F": T.numbers_of(net, X[m]), f"{k}|{look}|m": m, f"{k}|{look}|s": softness(X, m), f"{k}|{look}|more": more}
    np.savez(f.with_suffix(".part.npz"), **out); os.replace(f.with_suffix(".part.npz"), f); return "made, " + ", ".join(sorted({k.split("|")[0] for k in out}))


def shrink(w): g = cv2.imread(sorted(map(str, Path("data/bongabdo/pages").glob("*")))[int(w[2:])], 0); return cv2.resize(g, None, fx=T.SIZE / max(g.shape), fy=T.SIZE / max(g.shape), interpolation=cv2.INTER_AREA)


def softness(X, m):
    """page_sharpness of the windows the reader sees, for each softness; nan without an answer."""
    from hwsd.detector.lines import page_sharpness
    return np.array([np.nan if not q.any() or (v := page_sharpness(list(x[q]))) is None else v for x, q in zip(X, m)], float)


def old(w):
    """The same number for the 95 limit people, from the windows of the blur trial: looks x softnesses."""
    z = np.load(T.DIR / "test" / f"{w}.npz"); d = T.FORMS.index("chat"); return np.array([softness(z["X"][0, l, :, d], (np.arange(T.KEEP) < np.minimum(z["n"][0, l, :, d], T.KEEP)[:, None]) & (z["n"][0, l, :, d] >= 4)[:, None]) for l in range(2)])


def pages():
    import zipfile
    import io, zipfile
    (DIR / "new").mkdir(parents=True, exist_ok=True); b = Path("data/bongabdo/pages"); b.mkdir(exist_ok=True)
    if not list(b.glob("*")):          # an archive inside an archive
        z = zipfile.ZipFile("data/bongabdo/bongabdo.zip"); z = zipfile.ZipFile(io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith(".zip")))))
        for i, m in enumerate(sorted(m for m in z.namelist() if m.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff")))): (b / f"{i:04d}{Path(m).suffix.lower()}").write_bytes(z.read(m))
    W = T.people()["test"] + [f"b_{i}" for i in range(len(list(b.glob("*"))))]
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn")) as ex: r = list(ex.map(one, W, chunksize=2))
    from collections import Counter
    print(Counter(r))


# ---- judging
ARMS = ("today", "real", "both", "match", "control")


def reader(a):
    """Scores of one reader on the new pages: {(person, kind, look): seven logits}, nan without an answer."""
    import torch
    torch.set_num_threads(1); arm, sd = a; out = {}
    if arm == "V9 untouched":
        import onnx
        from onnx import numpy_helper
        I = {i.name: numpy_helper.to_array(i) for i in onnx.load("src/hwsd/weights/detector_pages.onnx").graph.initializer}; h = lambda F: 1 / (1 + np.exp(-(F[:, -1024:-512].astype(np.float64) @ I["net.fc.weight"][0] + I["net.fc.bias"][0])))
    else: h = T.head(arm, sd)
    for f in sorted((DIR / "new").glob("*.npz")):
        z = np.load(f)
        for k in {x.rsplit("|", 1)[0] for x in z.files}:
            m = z[f"{k}|m"]; s = np.zeros(m.shape); s[m] = h(z[f"{k}|F"]) if m.any() else 0; c = m.sum(1); out[(f.stem, *k.split("|"))] = np.where(c > 0, logit(s.sum(1) / np.maximum(c, 1)), np.nan)
    return out


def logit(p): p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


def rate(v): v = v[~np.isnan(v)]; return float(v.mean()) if len(v) else float("nan")


def judge():
    assert not OUT.exists(), "judged already"
    J = [(a, s) for a in ARMS for s in T.SEEDS] + [("V9 untouched", 0)]; lim = sorted(w for w in T.people()["limit"] if (T.DIR / "test" / f"{w}.npz").exists()); ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(4, mp_context=ctx) as ex: So = np.array(list(ex.map(old, lim))); N = dict(zip(J, ex.map(reader, J)))
    soft, more = {}, {}
    for f in sorted((DIR / "new").glob("*.npz")):
        z = np.load(f)
        for k in {x.rsplit("|", 1)[0] for x in z.files}: soft[(f.stem, *k.split("|"))], more[(f.stem, *k.split("|"))] = z[f"{k}|s"], z[f"{k}|more"]
    Z = np.load("results/v18_blur_trial_scores.npz"); keys = {k: {l: [q for q in soft if q[1:] == (k, l)] for l in ls} for k, ls in (("human", T.LOOKS), ("pasted", T.LOOKS), ("bongabdo", ("as it is",)))}; soft07 = float(np.nanmedian(So[:, :, T.BLURS.index(.7)])); who = np.repeat(np.arange(len(lim)), 2 * len(T.BLURS)); name = [str(b) for b in T.BLURS]; res = {"pages": {k: {l: len(v) for l, v in d.items()} for k, d in keys.items()}, "people behind the limit": len(lim), "sharpness that counts as soft": round(soft07, 3), "readers": {}}; r = np.random.default_rng(0)
    res["pages with 4 lines"] = {f"{k}, {l}": {n: int(sum(np.isfinite(soft[q][i]) for q in v)) for i, n in enumerate(name)} for k, d in keys.items() for l, v in d.items()}
    for arm in (*ARMS, "V9 untouched"):
        R = []
        for sd in (T.SEEDS if arm != "V9 untouched" else (0,)):
            so = logit(Z[arm.replace(" ", "_")][sd][:len(lim), 0, :, :, T.FORMS.index("chat")].astype(float)); so[~np.isfinite(So)] = np.nan; f = learn(So.ravel(), so.ravel(), .05, who); u = np.sort(so[:, :, 0][np.isfinite(so[:, :, 0])])[::-1]; one_ = u[int(.05 * len(u))]; new = N[arm, sd]
            A = lambda s, q: np.where(np.isfinite(q), (q > one_).astype(float), np.nan); B = lambda s, q: np.where(np.isfinite(q) & ~((q > one_) & (s < soft07)), (q > one_).astype(float), np.nan); S_ = lambda s, q: decide(f, s, q); R.append((f, one_, {w: {(k, l): np.array([g(soft[q], new[q]) for q in v]).reshape(len(v), len(T.BLURS)) for k, d in keys.items() for l, v in d.items()} for w, g in (("one limit", A), ("one limit, no flag when soft", B), ("knows softness", S_))}, {(k, l): np.array([new[q] for q in v]).reshape(len(v), len(T.BLURS)) for k, d in keys.items() for l, v in d.items()}))
        flag = lambda w, k, l, i: float(np.mean([rate(x[2][w][k, l][:, i]) for x in R])); answered = {(k, l): np.array([np.isfinite(soft[q]) for q in v]).reshape(len(v), len(T.BLURS)) for k, d in keys.items() for l, v in d.items()}
        caught = lambda w, i: float(np.mean([sum(np.nansum(x[2][w]["pasted", l][:, i]) for l in T.LOOKS) / max(sum(answered["pasted", l][:, i].sum() for l in T.LOOKS), 1) for x in R])); verdicts = lambda w, i: float(np.mean([sum((~np.isnan(x[2][w]["human", l][:, i])).sum() for l in T.LOOKS) / max(sum(answered["human", l][:, i].sum() for l in T.LOOKS), 1) for x in R]))
        out = {w: {"human flagged": {l: {n: round(flag(w, "human", l, i), 3) for i, n in enumerate(name)} for l in T.LOOKS}, "human pages with 4 lines that get a verdict": {n: round(verdicts(w, i), 3) for i, n in enumerate(name)}, "pasted caught, of those with 4 lines": {n: round(caught(w, i), 3) for i, n in enumerate(name)}, "Bongabdo flagged": {n: round(flag(w, "bongabdo", "as it is", i), 3) for i, n in enumerate(name)}} for w in R[0][2]}
        # the same false-alarm rate: where would ONE limit on the new unblurred pages catch as many people wrongly as the soft limit does?
        same = []
        for x in R: h = np.concatenate([x[3]["human", l][:, 0] for l in T.LOOKS]); h = np.sort(h[np.isfinite(h)])[::-1]; q = rate(np.concatenate([x[2]["knows softness"]["human", l][:, 0] for l in T.LOOKS])); p = np.concatenate([x[3]["pasted", l][:, 0] for l in T.LOOKS]); same.append(rate(np.where(np.isfinite(p), (p > h[min(int(round(q * len(h))), len(h) - 1)]).astype(float), np.nan)))
        k = out["knows softness"]; need = [n for n in name if n != "2.0"]; rules = {"1 human pages at most 7%, every softness and kind": all(k["human flagged"][l][n] <= .07 for l in T.LOOKS for n in need), "2 at least 80% keep a verdict at 0.7 px": k["human pages with 4 lines that get a verdict"]["0.7"] >= .8, "3 sharp pasted pages at most 3 points less than with one limit": k["pasted caught, of those with 4 lines"]["0.0"] >= out["one limit"]["pasted caught, of those with 4 lines"]["0.0"] - .03, "4 at 1 px at least half as often as sharp": k["pasted caught, of those with 4 lines"]["1.0"] >= .5 * k["pasted caught, of those with 4 lines"]["0.0"]}
        # pages that are soft by themselves against pages made soft, at the same measured softness
        own, made, lost, fields = [], [], [], []
        for x in R:
            W = [(soft[q][i], x[2]["knows softness"]["human", l][j, i], i) for l in T.LOOKS for j, q in enumerate(keys["human"][l]) for i in range(len(T.BLURS) - 2) if np.isfinite(soft[q][i]) and soft[q][i] < soft07]; a_ = np.array([v for _, v, i in W if i == 0], float); b_ = np.array([v for _, v, i in W if i > 0], float); own.append((rate(a_), np.isnan(a_).mean() if len(a_) else np.nan, len(a_))); made.append((rate(b_), np.isnan(b_).mean() if len(b_) else np.nan, len(b_)))
        pale, small = ([v for l in T.LOOKS for v in [more[q][c] for q in keys["human"][l]]] for c in (1, 0)); qp, qs = np.nanpercentile(pale, 25), np.nanpercentile(small, 25); part = lambda c, lim_: round(float(np.mean([rate(np.array([x[2]["knows softness"]["human", l][j, 0] for l in T.LOOKS for j, q in enumerate(keys["human"][l]) if more[q][c] <= lim_])) for x in R])), 3); o, m = np.nanmean(own, 0), np.nanmean(made, 0); res["readers"][arm] = {"rules": rules, "passes": all(rules.values()), "sharp pasted at the same false-alarm rate, one limit would catch": round(float(np.mean(same)), 3), "soft by themselves: flagged, without a verdict, pages": np.round(o, 3).tolist(), "made soft, the same measured softness": np.round(m, 3).tolist(), "proved wrong": None if o[2] < 30 else bool(o[0] >= m[0] + .05 or o[1] >= 2 * max(m[1], .01)), "flagged unblurred: palest quarter, smallest writing": [part(1, qp), part(0, qs)], "no verdict under sharpness": [round(x[0]["no verdict under"], 3) for x in R], "the limit of seed 0": table(R[0][0])} | out
    OUT.write_text(json.dumps(res, indent=1) + "\n"); print(json.dumps({a: {k: v for k, v in x.items() if k in ("rules", "passes", "proved wrong")} for a, x in res["readers"].items()}, indent=1))


if __name__ == "__main__":
    {"pages": pages, "judge": lambda: judge()}[sys.argv[1]]()
