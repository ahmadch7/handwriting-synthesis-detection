"""Task P, a small trial on open human pages: does the trace of ONE decoder teach a reader to see ANOTHER decoder?   Rules: docs/v18_unseen_plan.md

python scripts/v18_decoder_trial.py train NAME     trains one small autoencoder from nothing on human pages -> outputs/v18/decoders/NAME.npz
python scripts/v18_decoder_trial.py run            readers, judged on the decoders they never saw -> results/v18_decoder_trial.json
Processor only (jax, optax). No outside weights. Every "fake" is a human page that went through an autoencoder: same text, paper and pen on both sides."""
import json, multiprocessing, sys, time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import cv2, numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
DIR, OUT = Path("outputs/v18/decoders"), Path("results/v18_decoder_trial.json")
DECODERS = {"nearest": ("nearest", 8, 3), "transposed": ("transposed", 8, 4), "shuffle": ("shuffle", 8, 3), "bilinear": ("bilinear", 8, 5)}          # how it enlarges, latent channels, kernel


def people():
    a = json.loads(Path("results/v18_csafe_writers.json").read_text())["split"]; b = json.loads(Path("results/v18_letters_writers.json").read_text())["split"]; c = json.loads(Path("results/v18_print_writers.json").read_text())["split"]["print_version_2"]
    return {"decoder": sum(a.values(), []), "train": b["eval"], "test": b["cal"] + c[:40]}          # nobody is in two lists


def page(w, size=1024):
    g = cv2.imread(f"data/csafe/{w}_s01_pLND_r01.png", 0); s = size / max(g.shape); g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA); return g[:g.shape[0] // 8 * 8, :g.shape[1] // 8 * 8]


# ---- small convolutional nets, written out
def conv(x, k, stride=1, pad="SAME"):
    import jax; return jax.lax.conv_general_dilated(x, k, (stride, stride), pad, dimension_numbers=("NHWC", "HWIO", "NHWC"))


def new(rng, *shape):
    return (rng.standard_normal(shape) * np.sqrt(2 / np.prod(shape[:3]))).astype(np.float32)


def ae_init(name, seed=0):
    r = np.random.default_rng([seed, list(DECODERS).index(name)]); up, z, k = DECODERS[name]; c = [1, 16, 32, 32]; p = {f"e{i}": new(r, 3, 3, c[i], c[i + 1]) for i in range(3)} | {"ez": new(r, 3, 3, 32, z), "d0": new(r, 3, 3, z, 32)}; d = [32, 32, 16, 16]
    for i in range(3): p[f"u{i}"] = new(r, k, k, d[i], d[i + 1] * (4 if up == "shuffle" else 1)); p[f"m{i}"] = new(r, 3, 3, d[i + 1], d[i + 1])
    p["out"] = new(r, 3, 3, 16, 1); return p | {f"b_{n}": np.zeros(v.shape[-1], np.float32) for n, v in p.items()}


def ae(p, x, up):
    import jax, jax.numpy as jnp
    f = lambda h, n, s=1: conv(h, p[n], s) + p["b_" + n]; act = jax.nn.silu; h = x
    for i in range(3): h = act(f(h, f"e{i}", 2))
    h = act(f(f(h, "ez"), "d0"))
    for i in range(3):
        B, H, W, C = h.shape
        if up == "nearest": h = act(f(jnp.repeat(jnp.repeat(h, 2, 1), 2, 2), f"u{i}"))
        elif up == "bilinear": h = act(f(jax.image.resize(h, (B, 2 * H, 2 * W, C), "bilinear"), f"u{i}"))
        elif up == "transposed": h = act(jax.lax.conv_transpose(h, p[f"u{i}"], (2, 2), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")) + p[f"b_u{i}"])
        else: q = f(h, f"u{i}"); c = q.shape[-1] // 4; h = act(q.reshape(B, H, W, 2, 2, c).transpose(0, 1, 3, 2, 4, 5).reshape(B, 2 * H, 2 * W, c))
        h = act(f(h, f"m{i}"))
    return f(h, "out")


def train(name, steps=2000, batch=12, crop=128):
    import jax, jax.numpy as jnp, optax
    up, r = DECODERS[name][0], np.random.default_rng(1); P = [1 - page(w).astype(np.float32) / 255 for w in people()["decoder"]]; p = jax.tree.map(jnp.asarray, ae_init(name)); o = optax.adam(optax.cosine_decay_schedule(2e-3, steps)); s = o.init(p)
    def loss(p, x): e = ae(p, x, up) - x; return jnp.abs(e).mean() + 4 * (jnp.abs(e) * (x > .15)).mean()
    @jax.jit
    def step(p, s, x): l, g = jax.value_and_grad(loss)(p, x); u, s = o.update(g, s, p); return optax.apply_updates(p, u), s, l
    t = time.time()
    for i in range(steps):
        x = []
        while len(x) < batch:
            g = P[r.integers(len(P))]; y, a = r.integers(0, g.shape[0] - crop), r.integers(0, g.shape[1] - crop); c = g[y:y + crop, a:a + crop]
            if (c > .15).mean() > .01 or r.random() < .1: x.append(c[::1, ::1])
        p, s, l = step(p, s, jnp.asarray(np.stack(x)[..., None]))
        if i % 500 == 499: print(name, i + 1, "loss", round(float(l), 4), round(time.time() - t), "s", flush=True)
    DIR.mkdir(parents=True, exist_ok=True); np.savez(DIR / f"{name}.npz", **{k: np.asarray(v) for k, v in p.items()})


def redraw(name, g):
    import jax, jax.numpy as jnp
    p = dict(np.load(DIR / f"{name}.npz")); x = jnp.asarray(1 - g.astype(np.float32)[None, ..., None] / 255); return np.clip(np.round(255 * (1 - np.asarray(ae(p, x, DECODERS[name][0]))[0, ..., 0])), 0, 255).astype(np.uint8)


# ---- lines: the same places on the human page and on its copies
def cut(job):
    """64-pixel windows of a page and of its copies, cut at the lines of the HUMAN page, so that the cutter says nothing. form: clean, or through degrade()."""
    from v18_degrade import apply, draw
    from hwsd.preprocess.pipeline import binarize, flatten_illumination, split_lines
    cv2.setNumThreads(1); imgs, form, seed = job; r = np.random.default_rng(seed); out = []; b = binarize(imgs[0]); rows = (b < 128).sum(1) > max(1, int(.01 * b.shape[1])); e = np.flatnonzero(np.diff(np.r_[0, rows.astype(int), 0])); spans = [(max(a - 3, 0), c + 3) for a, c in zip(e[::2], e[1::2]) if 12 <= c - a <= 90]
    d = draw(r) if form == "degraded" else None; pics = []
    for g in imgs:
        if d: h = apply(g, d, np.random.default_rng(seed + 1)); g = cv2.resize(h, g.shape[::-1], interpolation=cv2.INTER_AREA)
        pics.append((flatten_illumination(cv2.medianBlur(g, 3)) * 255).astype(np.uint8))
    for a, c in spans:
        xs = np.flatnonzero((b[a:c] < 128).any(0))
        if len(xs) < 40: continue
        w = c - a; n = max(1, int((xs[-1] - xs[0]) // (3 * w)))
        for i in r.permutation(n)[:3]: x = xs[0] + i * 3 * w; out.append([cv2.resize(p[a:c, x:x + 3 * w], (192, 64), interpolation=cv2.INTER_CUBIC) for p in pics if x + 3 * w <= p.shape[1]])
    out = [o for o in out if len(o) == len(imgs)]; return np.array(out, np.uint8) if out else np.zeros((0, len(imgs), 64, 192), np.uint8)


def reader_init(seed):
    r = np.random.default_rng([9, seed]); c = [1, 24, 32, 48, 64]; p = {f"c{i}": new(r, 5 if i == 0 else 3, 5 if i == 0 else 3, c[i], c[i + 1]) for i in range(4)}; return p | {f"b{i}": np.zeros(c[i + 1], np.float32) for i in range(4)} | {f"g{i}": np.ones(c[i + 1], np.float32) for i in range(4)} | {"w": np.zeros(64, np.float32), "w0": np.zeros((), np.float32)}


def reader(p, x):
    import jax, jax.numpy as jnp
    h = x
    for i in range(4): h = conv(h, p[f"c{i}"], 2 if i else 1); h = (h - h.mean((1, 2, 3), keepdims=True)) / jnp.sqrt(h.var((1, 2, 3), keepdims=True) + 1e-4) * p[f"g{i}"] + p[f"b{i}"]; h = jax.nn.relu(h)
    return h.mean((1, 2)) @ p["w"] + p["w0"]


def fit(X, y, seed, steps=700, batch=32, width=96):
    import jax, jax.numpy as jnp, optax
    p = jax.tree.map(jnp.asarray, reader_init(seed)); o = optax.adamw(optax.cosine_decay_schedule(2e-3, steps), weight_decay=1e-3); s = o.init(p); r = np.random.default_rng([3, seed]); A, B = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    @jax.jit
    def step(p, s, x, t): l, g = jax.value_and_grad(lambda p: optax.sigmoid_binary_cross_entropy(reader(p, x), t).mean())(p); u, s = o.update(g, s, p); return optax.apply_updates(p, u), s, l
    for i in range(steps): k = np.r_[r.choice(A, batch // 2), r.choice(B, batch // 2)]; a = r.integers(0, X.shape[2] - width + 1); p, s, l = step(p, s, jnp.asarray(1 - X[k][:, :, a:a + width, None].astype(np.float32) / 255), jnp.asarray(y[k].astype(np.float32)))
    return p, float(l)


def run():
    import jax, jax.numpy as jnp
    assert not OUT.exists(), "judged already"
    W, names = people(), list(DECODERS); out = {"people": {k: len(v) for k, v in W.items()}}; copies = {k: [[g] + [redraw(n, g) for n in names] for g in map(page, W[k])] for k in ("train", "test")}
    out["how close the copies are (mean grey levels apart)"] = {n: round(float(np.mean([np.abs(p[0].astype(float) - p[1 + i]).mean() for p in copies["test"]])), 2) for i, n in enumerate(names)}
    from sklearn.metrics import roc_auc_score
    prob = jax.jit(reader)
    for form in ("clean", "degraded"):
        with ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("spawn")) as ex: S = {k: list(ex.map(cut, [(p, form, 100 * i + (k == "test")) for i, p in enumerate(copies[k])])) for k in copies}
        X = np.concatenate(S["train"]); who = np.repeat(np.arange(len(S["test"])), [len(s) for s in S["test"]]); T = np.concatenate(S["test"]); res = {}
        for know in [[n] for n in names] + [[m for m in names if m != n] for n in names]:
            ks = [names.index(n) + 1 for n in know]; Z = []
            for seed in (0, 1):
                part = np.random.default_rng(seed).integers(0, len(ks), len(X)); fake = X[np.arange(len(X)), np.array(ks)[part]]; p, l = fit(np.concatenate([X[:, 0], fake]), np.r_[np.zeros(len(X)), np.ones(len(X))], seed); s = np.stack([np.concatenate([np.asarray(prob(p, jnp.asarray(1 - T[i:i + 256, j][..., None].astype(np.float32) / 255))) for i in range(0, len(T), 256)]) for j in range(T.shape[1])], 1)
                assert np.isfinite(s).all(), "the reader broke down"
                Z.append(np.array([s[who == q].mean(0) for q in np.unique(who)]))
            res[" + ".join(know)] = {n: round(float(np.mean([roc_auc_score(np.r_[np.zeros(len(z)), np.ones(len(z))], np.r_[z[:, 0], z[:, names.index(n) + 1]]) for z in Z])), 3) for n in names} | {"last loss": round(l, 3)}
            print(form, know, res[" + ".join(know)], flush=True)
        un = lambda size: [v[n] for k, v in res.items() for n in names if len(k.split(" + ")) == size and n not in k.split(" + ")]
        out[form] = {"auc per page": res, "unseen, one decoder known": round(float(np.mean(un(1))), 3), "unseen, three known": round(float(np.mean(un(3))), 3), "worst unseen, three known": min(un(3)), "windows": {"train": len(X), "test": len(T)}}
    d = out["degraded"]; out["reading"] = {"the idea survives here (worst unseen decoder at least 0.80 after degrade, three known)": d["worst unseen, three known"] >= .8, "more decoders help (at least 0.05)": d["unseen, three known"] - d["unseen, one decoder known"] >= .05}
    text = json.dumps(out, indent=1, default=lambda v: v.item()); OUT.write_text(text + "\n"); print(text)


if __name__ == "__main__":
    train(sys.argv[2]) if sys.argv[1] == "train" else run()
