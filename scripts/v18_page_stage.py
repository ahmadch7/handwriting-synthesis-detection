"""Task R: a second stage that reads the whole page: line features in reading order, with height, gaps and slant.   Rules: docs/v18_page_stage_plan.md

python scripts/v18_page_stage.py features UJI_FILE FONTS_TRAIN FONTS_TEST     pages and their line features -> outputs/v18/page_stage/*.npz
python scripts/v18_page_stage.py run                                          page stage against the plain average -> results/v18_page_stage.json
Features: the 512 numbers in front of V9's last layer. Processor only (onnxruntime, jax)."""
import json, multiprocessing, random, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
DIR, OUT, MODEL, KINDS = Path("outputs/v18/page_stage"), Path("results/v18_page_stage.json"), "src/hwsd/weights/detector_pages.onnx", ("copy", "pasted ink", "pasted pen", "font")
NET, NG, LINES = None, 5, 12


def network():
    """V9 with one more output: the 512 numbers of every window."""
    import onnx, onnxruntime as ort
    m = onnx.load(MODEL); m.graph.output.append(onnx.helper.make_tensor_value_info("/Flatten_output_0", onnx.TensorProto.FLOAT, [None, 512])); o = ort.SessionOptions(); o.intra_op_num_threads = 1; return ort.InferenceSession(m.SerializeToString(), o, providers=["CPUExecutionProvider"])


def slant(line):
    """Shear, in pixels to the right per pixel up, that makes the strokes most upright."""
    ink = (255 - line).astype(np.float32); ink[ink < 60] = 0; h, w = ink.shape; best = (-1, 0.)
    for s in np.arange(-.6, 1.01, .1): c = cv2.warpAffine(ink, np.float32([[1, s, -s * h / 2], [0, 1, 0]]), (w, h)).sum(0); best = max(best, (float(((c[1:] - c[:-1]) ** 2).sum()), float(s)))
    return best[1]


def geometry(boxes, slants):
    """Five numbers a line, each compared with the page's own median: page size, margins and the number of lines cannot be read from them."""
    b = np.asarray(boxes, float); x, y, w, h = b.T; H, mid = np.median(h), y + h / 2; pitch = np.diff(mid) if len(b) > 1 else np.array([H]); P = np.median(pitch) if np.median(pitch) > 0 else H; gap = np.r_[pitch / P - 1, 0.]          # the last line has no next one: like the median
    return np.clip(np.stack([np.log(h / H), np.log(w / np.median(w)), (x - np.median(x)) / H, gap, np.asarray(slants) - np.median(slants)], 1), -3, 3).astype(np.float32)


def read_page(g):
    """(512 numbers a line, V9's score a line, geometry), in reading order; None with fewer than 4 lines."""
    global NET
    from hwsd.detector.lines import normalize_text_height
    from hwsd.preprocess.pipeline import page_lines
    cv2.setNumThreads(1); NET = NET or network(); at = {}; L = page_lines(g, rescue=True, where=at)
    if len(L) < 4: return None
    L.sort(key=lambda l: at[id(l)][1]); F, S = [], []
    for l in L:
        n = normalize_text_height(l); W = max(n.shape[1], 256); p = np.full((64, W), 255, np.uint8); p[:, :n.shape[1]] = n; xs = sorted({*range(0, W - 255, 128), W - 256}); z, f = NET.run(["logit", "/Flatten_output_0"], {"windows": np.stack([p[:, x:x + 256] for x in xs]).astype(np.float32)[:, None] / 255}); F.append(f.mean(0)); S.append(float((1 / (1 + np.exp(-z))).mean()))
    return np.array(F, np.float32), np.array(S, np.float32), geometry([at[id(l)] for l in L], [slant(l) for l in L])


# ---- pages: human ones and four kinds made here
def picture(j):
    import v18_letters_make as M, v18_letters_truth as T
    kind, who, i, a = j; r = np.random.default_rng([31, i, len(kind)])
    if kind == "human": g = cv2.imread(f"data/csafe/{who}_s01_pLND_r01.png", 0)
    elif kind == "copy": g = cv2.imread(f"outputs/v18/page_stage/copies/{who}.png", 0)
    elif kind == "pasted ink": from v18_letters_study import make; sys.argv = ["x", "eval", a[0], a[1]]; g = make("pasted scan", who, i)
    elif kind == "pasted pen": g = M.pasted_page(M.uji(a[0])[who], M.TEXTS[i % 2], variants=1 + i % 2, jitter=.05 * (i % 3), unique=.2 * (i % 2), seed=i)
    else: f = sorted(Path(a[1]).glob("*.ttf")); g = M.font_page(f[i % len(f)], M.TEXTS[i % 2], tilt=.4 * (i % 2), seed=i)
    if g is None: return None
    s = 1024 / max(g.shape); return cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)          # every page the same size


def one(j):
    from v10_build import recapture
    g = picture(j); return [None, None] if g is None else [read_page(g), read_page(recapture(g, random.Random(f"{j[1]}-{j[2]}")))]          # as it is, and as sent by chat; page and copy get the same


def features():
    import v18_decoder_trial as D, v18_letters_make as M
    P, U = D.people(), sorted(M.uji(sys.argv[2])); (DIR / "copies").mkdir(parents=True, exist_ok=True)
    for i, w in enumerate(P["train"] + P["test"]):                                  # three decoders for training people, the fourth only for test people
        names = list(D.DECODERS); n = names[i % 3] if w in P["train"] else names[3]; f = DIR / "copies" / f"{w}.png"
        if not f.exists(): cv2.imwrite(str(f), D.redraw(n, D.page(w)))
    for part, fonts, pens in (("train", sys.argv[3], [u for u in U if u.startswith("trn")]), ("test", sys.argv[4], [u for u in U if u.startswith("tst")])):
        ws, a = P[part], (sys.argv[2], fonts); n = len(ws); J = [("human", w, i, a) for i, w in enumerate(ws)] + [("copy", w, i, a) for i, w in enumerate(ws)] + [("pasted ink", w, i, a) for i, w in enumerate(ws)] + [("pasted pen", pens[i % len(pens)], i, a) for i in range(n)] + [("font", "font", i, a) for i in range(n)]
        with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn")) as ex: R = list(ex.map(one, J, chunksize=4))
        rows = [(j[0], j[1], v, x) for j, xs in zip(J, R) for v, x in enumerate(xs) if x is not None]
        np.savez_compressed(DIR / f"{part}.npz", kind=[r[0] for r in rows], who=[r[1] for r in rows], view=[r[2] for r in rows], n=[len(r[3][0]) for r in rows], **{k: np.concatenate([r[3][c] for r in rows]) for c, k in enumerate("FSG")}); print(part, len(rows), "readings of", len(J), "pages")


def load(part):
    with np.load(DIR / f"{part}.npz") as z: d = {k: z[k] for k in z.files}          # once: every z[...] reads the whole table again
    e = np.r_[0, np.cumsum(d["n"])]; return [{"kind": str(k), "who": str(w), "view": int(v), "F": d["F"][a:b], "S": d["S"][a:b], "G": d["G"][a:b]} for k, w, v, a, b in zip(d["kind"], d["who"], d["view"], e, e[1:])]


# ---- the two rivals
def init(seed):
    r = np.random.default_rng([4, seed]); n = lambda *s: (r.standard_normal(s) / np.sqrt(s[0])).astype(np.float32); return {"line": n(512, 32), "geo": n(NG, 8), "mix": n(120, 32), "b0": np.zeros(32, np.float32), "b1": np.zeros(32, np.float32), "att": n(32, 1), "out": n(64, 1), "o": np.zeros((), np.float32)}


def stage(p, F, G, m, drop=None):
    """F: batch x lines x 512, G: batch x lines x 5, m: which lines are there. Softmax and mean over lines: the same lines twice give the same answer."""
    import jax, jax.numpy as jnp
    F = F if drop is None else F * drop; h = jnp.concatenate([jax.nn.silu(F @ p["line"] + p["b0"]), G @ p["geo"]], -1) * m[..., None]; near = lambda s: jnp.where((jnp.roll(m, s, 1) * m)[..., None] > 0, jnp.roll(h, s, 1), h)          # a missing neighbour is replaced by the line itself
    up, dn = near(1), near(-1); up, dn = up.at[:, 0].set(h[:, 0]), dn.at[:, -1].set(h[:, -1]); q = jax.nn.silu(jnp.concatenate([h, up, dn], -1) @ p["mix"] + p["b1"]) * m[..., None]
    a = jax.nn.softmax(jnp.where(m > 0, (q @ p["att"])[..., 0], -1e9), 1)[..., None]; return (jnp.concatenate([(q * a).sum(1), q.sum(1) / m.sum(1, keepdims=True)], -1) @ p["out"])[:, 0] + p["o"]


def pack(pages, r=None):
    """Batch of pages; in training a run of 4 to 12 neighbouring lines, its length drawn without looking at the class."""
    F, G, m = np.zeros((len(pages), LINES if r is not None else max(len(x["F"]) for x in pages), 512), np.float32), None, None; G, m = np.zeros((*F.shape[:2], NG), np.float32), np.zeros(F.shape[:2], np.float32)
    for i, x in enumerate(pages):
        n = len(x["F"]); k = n if r is None else min(n, int(r.integers(4, LINES + 1))); a = 0 if r is None else int(r.integers(0, n - k + 1)); F[i, :k], G[i, :k], m[i, :k] = x["F"][a:a + k], x["G"][a:a + k], 1
    return F, G, m


def train_stage(real, fake, seed, steps=1200, geometry_on=True):
    import jax, jax.numpy as jnp, optax
    p = jax.tree.map(jnp.asarray, init(seed)); o = optax.adamw(optax.cosine_decay_schedule(1e-3, steps), weight_decay=.05); s = o.init(p); r = np.random.default_rng([8, seed]); kinds = sorted(fake); y = jnp.asarray(np.r_[np.zeros(32), np.ones(32)], jnp.float32); on = float(geometry_on)
    @jax.jit
    def step(p, s, F, G, m, d): l, g = jax.value_and_grad(lambda p: optax.sigmoid_binary_cross_entropy(stage(p, F, G * on, m, d), y).mean())(p); u, s = o.update(g, s, p); return optax.apply_updates(p, u), s, l
    for _ in range(steps):
        b = [real[i] for i in r.integers(0, len(real), 32)] + [(k := fake[kinds[int(r.integers(len(kinds)))]])[int(r.integers(len(k)))] for _ in range(32)]; F, G, m = pack(b, r); p, s, _ = step(p, s, F, G, m, (r.random((64, 1, 512)) > .3).astype(np.float32) / .7)
    return lambda pages: np.concatenate([np.asarray(stage(p, *(lambda F, G, m: (F, G * on, m))(*pack([x])))) for x in pages])


def train_average(real, fake, seed):
    """The rival: a line reader on the same 512 numbers and pages, every kind and page with the same weight, plain average over the lines."""
    from sklearn.linear_model import LogisticRegression
    X, y, w = [], [], []
    for lab, groups in ((0, [real]), (1, [fake[k] for k in sorted(fake)])):
        for g in groups:
            for x in g: X.append(x["F"]); y += [lab] * len(x["F"]); w += [1 / len(x["F"]) / len(g) / len(groups)] * len(x["F"])
    w = np.array(w) * len(y) / 2; m = LogisticRegression(C=.01, max_iter=2000, random_state=seed).fit(np.concatenate(X), y, sample_weight=w); return lambda pages: np.array([m.predict_proba(x["F"])[:, 1].mean() for x in pages])


def scaled(train, *sets):
    A = np.concatenate([x["F"] for x in train]); m, s = A.mean(0), A.std(0) + 1e-3; return [[{**x, "F": np.clip((x["F"] - m) / s, -6, 6)} for x in g] for g in sets]


def run():
    from sklearn.metrics import roc_auc_score
    assert not OUT.exists(), "judged already"
    tr, te = load("train"), load("test"); tr, te = scaled(tr, tr, te); real, hum = [x for x in tr if x["kind"] == "human"], [x for x in te if x["kind"] == "human"]; res = {"readings": {p: {k: sum(x["kind"] == k for x in g) for k in ("human", *KINDS)} for p, g in (("train", tr), ("test", te))}}; Z = {}
    for left in ("none", *KINDS):
        fake = {k: [x for x in tr if x["kind"] == k] for k in KINDS if k != left}; res[f"left out: {left}"] = {}
        for name, make in (("plain average", lambda s: train_average(real, fake, s)), ("page stage", lambda s: train_stage(real, fake, s)), ("page stage, no geometry", lambda s: train_stage(real, fake, s, geometry_on=False))):
            f = [make(s) for s in (0, 1)]; h = [q(hum) for q in f]; t = {}
            for k in KINDS if left == "none" else (left,):
                xs = [x for x in te if x["kind"] == k]; v = [q(xs) for q in f]; Z[left, name, k] = (h, v, [x["who"] for x in xs]); t[k] = {"auc": round(float(np.mean([roc_auc_score(np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[a, b]) for a, b in zip(h, v)])), 3), "caught at 5% false alarms": round(float(np.mean([(b > np.sort(a)[::-1][int(.05 * len(a))]).mean() for a, b in zip(h, v)])), 3)}
            res[f"left out: {left}"][name] = t; print(left, name, t, flush=True)
    who = np.array([x["who"] for x in hum]); ppl = sorted(set(who)); r = np.random.default_rng(0)
    def gain(k, hi, ki):
        c = lambda n: np.mean([(b[ki] > np.sort(a[hi])[::-1][int(.05 * len(hi))]).mean() for a, b in zip(*Z[k, n, k][:2])]); return c("page stage") - c("plain average")
    full = {k: gain(k, np.arange(len(hum)), np.arange(len(Z[k, "page stage", k][2]))) for k in KINDS}; B = []
    for _ in range(1000):
        hi = np.concatenate([np.flatnonzero(who == p) for p in r.choice(ppl, len(ppl))]); q = []
        for k in KINDS: g = np.array(Z[k, "page stage", k][2]); u = sorted(set(g)); q.append(gain(k, hi, np.concatenate([np.flatnonzero(g == p) for p in r.choice(u, len(u))]) if len(u) > 1 else r.integers(0, len(g), len(g))))
        B.append(np.mean(q))
    lo, hi = np.percentile(B, [5, 95]); avg = float(np.mean(list(full.values()))); res["gain of the page stage on kinds left out, 5% false alarms"] = {**{k: round(float(v), 3) for k, v in full.items()}, "average": round(avg, 3), "range_90": [round(float(lo), 3), round(float(hi), 3)]}
    res["reading"] = {"1 at least 5 points on average": avg >= .05, "2 range above 0": lo > 0, "3 no kind more than 3 points worse": min(full.values()) >= -.03}; res["answer"] = "worth a run on the PC" if all(res["reading"].values()) else "the plain average is as good: stop"
    text = json.dumps(res, indent=1, default=lambda v: v.item()); OUT.write_text(text + "\n"); print(text)


if __name__ == "__main__":
    features() if sys.argv[1] == "features" else run()
