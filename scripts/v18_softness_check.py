"""Task Q, part c, second look: is there more in a decoder copy than softness?   Rules: docs/v18_trace_plan.md, last part      -> results/v18_softness.json
Two readers: human pages as they are against copies; and human pages blurred by 0 to 1.2 pixels, at random, against copies. Judged against sharp AND blurred human pages.

With copies of real decoders:   python scripts/v18_softness_check.py --real OUT NAME [NAME ...]     OUT: the folder of v18_decoder_copies.py copies; one page a person if possible
-> results/v18_softness_real.json. A third of the pages are the test."""
import json, multiprocessing, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
import v18_decoder_trial as D  # noqa: E402
from v18_trace_left import treat  # noqa: E402

LEVELS, OUT = (0., .4, .7, 1.), Path("results/v18_softness.json")


def cut(a):
    """As in the trial, but rows are split at the valleys of the ink, so that touching rows are read too. The places come from the sharp human page."""
    from hwsd.preprocess.pipeline import _valley_spans, binarize, flatten_illumination
    cv2.setNumThreads(1); imgs, form, seed = a; imgs = [treat(g, form, seed) for g in imgs]; r = np.random.default_rng(seed); ink = (binarize(imgs[0]) < 128).astype(np.uint8); spans, out = _valley_spans(ink.sum(1).astype(float))[0], []
    pics = [(flatten_illumination(cv2.medianBlur(g, 3)) * 255).astype(np.uint8) for g in imgs]
    for y0, y1 in spans:
        ys, xs = np.where(ink[y0:y1] > 0)
        if len(xs) < 40 or not 10 <= np.ptp(ys) + 1 <= 110: continue
        t, e = max(y0 + ys.min() - 3, 0), min(y0 + ys.max() + 4, ink.shape[0]); w = int(e - t); lo, hi = np.percentile(xs, (1, 99)).astype(int); n = max(1, int((hi - lo) // (3 * w)))
        for i in r.permutation(n)[:3]:
            x = lo + i * 3 * w
            if x + 3 * w <= ink.shape[1]: out.append([cv2.resize(p[t:e, x:x + 3 * w], (192, 64), interpolation=cv2.INTER_CUBIC) for p in pics])
    return np.array(out, np.uint8) if out else np.zeros((0, len(imgs), 64, 192), np.uint8)


def main():
    import jax, jax.numpy as jnp
    from sklearn.metrics import roc_auc_score
    assert "--real" in sys.argv or not OUT.exists(), "measured already"
    real_, out = "--real" in sys.argv, OUT
    W, names, r, res = D.people(), list(D.DECODERS), np.random.default_rng(11), {}; prob = jax.jit(D.reader); soft = lambda g, s: cv2.GaussianBlur(g, (0, 0), s) if s else g
    pages = None if real_ else {"train": [[g, soft(g, float(r.uniform(0, 1.2)))] + [D.redraw(n, g) for n in names] for g in map(D.page, W["train"])], "test": [[soft(g, s) for s in LEVELS] + [D.redraw(n, g) for n in names] for g in map(D.page, W["test"])]}
    if real_:
        root, names = Path(sys.argv[2]), sys.argv[3:]; out = Path("results/v18_softness_real.json"); assert not out.exists(), "measured already"
        fs = [f for f in sorted((root / "human").glob("*.png")) if all((root / n / f.name).exists() for n in names)]; fs = [fs[i] for i in np.random.default_rng(3).permutation(len(fs))]; k = len(fs) // 3; rd = lambda n, f: cv2.imread(str(root / n / f.name), 0); assert k >= 20, "too few pages"
        pages = {"train": [[g := rd("human", f), soft(g, float(r.uniform(0, 1.2)))] + [rd(n, f) for n in names] for f in fs[k:]], "test": [[soft(rd("human", f), s) for s in LEVELS] + [rd(n, f) for n in names] for f in fs[:k]]}
    for form in ("raw", "recapture"):
        with ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("spawn")) as ex: S = {k: list(ex.map(cut, [(p, form, 9000 + 2 * i + (k == "test")) for i, p in enumerate(pages[k])])) for k in pages}
        X, T = np.concatenate(S["train"]), np.concatenate(S["test"]); who = np.repeat(np.arange(len(S["test"])), [len(s) for s in S["test"]]); part = np.random.default_rng(5).integers(2, 2 + len(names), len(X)); fake = X[np.arange(len(X)), part]; res[form] = {"people read": {"train": sum(len(s) > 0 for s in S["train"]), "test": len(np.unique(who))}}
        for name, real in (("trained on sharp human pages", X[:, 0]), ("trained on blurred human pages too", X[:, 1])):
            Z = []
            for seed in (0, 1):
                p, _ = D.fit(np.concatenate([real, fake]), np.r_[np.zeros(len(X)), np.ones(len(X))], seed); s = np.stack([np.concatenate([np.asarray(prob(p, jnp.asarray(1 - T[i:i + 256, j][..., None].astype(np.float32) / 255))) for i in range(0, len(T), 256)]) for j in range(T.shape[1])], 1); assert np.isfinite(s).all(); Z.append(np.array([s[who == q].mean(0) for q in np.unique(who)]))
            auc = lambda z, a, b: roc_auc_score(np.r_[np.zeros(len(z)), np.ones(len(z))], np.r_[z[:, a], z[:, b]]); lim = [np.sort(z[:, 0])[::-1][int(.05 * len(z))] for z in Z]
            t = {f"copies against human pages blurred by {l} px": {"mean auc": round(float(np.mean([auc(z, i, 4 + k) for z in Z for k in range(len(names))])), 3), **{n: round(float(np.mean([auc(z, i, 4 + k) for z in Z])), 3) for k, n in enumerate(names)}} for i, l in enumerate(LEVELS)}
            t |= {"flagged when 5% of sharp human pages are": {**{f"human, blurred {l} px": round(float(np.mean([(z[:, i] > m).mean() for z, m in zip(Z, lim)])), 3) for i, l in enumerate(LEVELS)}, **{f"copy, {n}": round(float(np.mean([(z[:, 4 + k] > m).mean() for z, m in zip(Z, lim)])), 3) for k, n in enumerate(names)}}, "worst mean auc over the blurs": min(v["mean auc"] for v in list(t.values()))}
            res[form][name] = t; print(form, name, json.dumps(t), flush=True)
    b = res["recapture"]["trained on blurred human pages too"]["worst mean auc over the blurs"]; res["reading"] = {"more than softness is left as sent by chat (at least 0.70 against every blur)": b >= .7}; out.write_text(json.dumps(res, indent=1, default=lambda v: v.item()) + "\n"); print(res["reading"])


if __name__ == "__main__":
    main()
