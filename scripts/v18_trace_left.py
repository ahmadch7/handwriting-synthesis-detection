"""Task Q, part c: how much of a decoder's trace is left on 64-pixel grey lines?   Rules: docs/v18_trace_plan.md

python scripts/v18_trace_left.py            our own four decoders (scripts/v18_decoder_trial.py train NAME first) -> results/v18_trace_left.json
Forms: raw | recapture (as sent by chat) | jpeg75 | degrade. And: does a reader of copies call a softly blurred HUMAN page a copy?"""
import json, multiprocessing, random, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
import v18_decoder_trial as D  # noqa: E402

FORMS, SOFT, OUT = ("raw", "recapture", "jpeg75", "degrade"), (.4, .7, 1.), Path("results/v18_trace_left.json")          # blur in pixels of a 1,024-pixel page; 1 is about 3 pixels of a 300 dpi page


def treat(g, form, seed):
    if form == "recapture": from v10_build import recapture; h = recapture(g, random.Random(seed))
    elif form == "jpeg75": h = cv2.imdecode(cv2.imencode(".jpg", g, [1, 75])[1], 0)
    elif form == "degrade": from v18_degrade import degrade; h = degrade(g, np.random.default_rng(seed))
    else: h = g
    return cv2.resize(h, g.shape[::-1], interpolation=cv2.INTER_AREA) if h.shape != g.shape else h


def job(a):
    imgs, form, seed = a; cv2.setNumThreads(1); return D.cut(([treat(g, form, seed) for g in imgs], "clean", seed))


def main():
    import jax, jax.numpy as jnp
    from sklearn.metrics import roc_auc_score
    assert not OUT.exists(), "measured already"
    W, names = D.people(), list(D.DECODERS); prob = jax.jit(D.reader); res = {"people": {"train": len(W["train"]), "test": len(W["test"])}}
    pages = {k: [[g] + [D.redraw(n, g) for n in names] + ([cv2.GaussianBlur(g, (0, 0), s) for s in SOFT] if k == "test" else []) for g in map(D.page, W[k])] for k in ("train", "test")}
    for form in FORMS:
        with ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("spawn")) as ex: S = {k: list(ex.map(job, [(p, form, 7000 + 2 * i + (k == "test")) for i, p in enumerate(pages[k])])) for k in pages}
        X, T = np.concatenate(S["train"]), np.concatenate(S["test"]); who = np.repeat(np.arange(len(S["test"])), [len(s) for s in S["test"]]); ink = T[:, 0] < 200; r = {"grey levels between page and copy, on the ink": {n: round(float(np.abs(T[:, 0].astype(int) - T[:, 1 + i])[ink].mean()), 2) for i, n in enumerate(names)}}
        part = np.random.default_rng(5).integers(1, 5, len(X)); p, l = D.fit(np.concatenate([X[:, 0], X[np.arange(len(X)), part]]), np.r_[np.zeros(len(X)), np.ones(len(X))], 0)      # all four known: the best case
        s = np.stack([np.concatenate([np.asarray(prob(p, jnp.asarray(1 - T[i:i + 256, j][..., None].astype(np.float32) / 255))) for i in range(0, len(T), 256)]) for j in range(T.shape[1])], 1); P = np.array([s[who == q].mean(0) for q in np.unique(who)]); y = np.r_[np.zeros(len(P)), np.ones(len(P))]; lim = np.sort(P[:, 0])[::-1][int(.05 * len(P))]
        r |= {"auc per page, decoder known": {n: round(float(roc_auc_score(y, np.r_[P[:, 0], P[:, 1 + i]])), 3) for i, n in enumerate(names)}, "caught at 5% false alarms": {n: round(float((P[:, 1 + i] > lim).mean()), 3) for i, n in enumerate(names)}, "HUMAN pages called copies when blurred": {f"{b} px": round(float((P[:, 5 + i] > lim).mean()), 3) for i, b in enumerate(SOFT)}, "windows": [len(X), len(T)]}
        res[form] = r; print(form, json.dumps(r), flush=True)
    m = {f: float(np.mean(list(res[f]["auc per page, decoder known"].values()))) for f in FORMS}; res["reading"] = {"trace left after recapture (mean AUC at least 0.80)": m["recapture"] >= .8, "after degrade": m["degrade"] >= .8, "a reader of copies is a blur meter (more than 20% of humans flagged at 0.7 px, recapture)": res["recapture"]["HUMAN pages called copies when blurred"]["0.7 px"] > .2}
    OUT.write_text(json.dumps(res, indent=1, default=lambda v: v.item()) + "\n"); print(json.dumps(res["reading"], default=lambda v: v.item()))


if __name__ == "__main__":
    main()
