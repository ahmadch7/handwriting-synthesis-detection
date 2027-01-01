"""Task Y (24): does random blur cure "soft means AI", what does it cost, and does it open a door?   Rules: docs/v18_blur_trial_plan.md

python scripts/v18_blur_trial.py pages             human pages, decoder copies and pasted letters of the same people on the same paper -> outputs/v18/blur_trial/pages
python scripts/v18_blur_trial.py look              how soft they are, training people only. Chooses the softness of the artificial pages
python scripts/v18_blur_trial.py lists             training pages with that softness, cut by scripts/v18_train.py      tests: test pages in every blur and form
python scripts/v18_blur_trial.py spread            what softness alone tells a reader, in each arm
python scripts/v18_blur_trial.py features ARM SEED  the windows of one reader, from the real training script, as V9 sees them      deep ARM: V9's last stages trained too
python scripts/v18_blur_trial.py judge             -> results/v18_blur_trial.json
Open scans (CSAFE), processor only, no outside weights. Nothing here is an image tool: the trial picks an arm, it proves nothing about V18."""
import csv, json, multiprocessing, os, sys, zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
DIR, OUT = Path("outputs/v18/blur_trial"), Path("results/v18_blur_trial.json"); KINDS, LOOKS = ("human", "copy", "pasted"), ("scan", "phone"); SIZE = 1600
seed = lambda *a: zlib.crc32("|".join(map(str, a)).encode())
blur = lambda g, px: cv2.GaussianBlur(g, (0, 0), px * max(g.shape) / 1024) if px > .05 else g          # px: pixels of a page with 1,024


def people():
    """120 to train, 95 for the limit, 200 to judge. Nobody twice, nobody who trained a decoder."""
    from v18_decoder_trial import people as old
    dec = set(old()["decoder"]); w = sorted({f.name.split("_")[0] for f in Path("data/csafe").glob("*_s01_pLND_r01.png")} - dec); w = [w[i] for i in np.random.default_rng(24).permutation(len(w))]; return {"train": w[:120], "limit": w[120:215], "test": w[215:]}


# ---- pages
def paper_and_ink(g):
    """The empty sheet (ink filled from around it, grain from its own empty places) and where the ink was."""
    ink = cv2.dilate((cv2.medianBlur(g, 41).astype(int) - g > 18).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0; base = cv2.medianBlur(g, 41).astype(np.float32); grain = (g - base)[~ink]; r = np.random.default_rng(seed("grain", g.shape)); out = g.astype(np.float32); out[ink] = base[ink] + r.choice(grain, int(ink.sum())); return out, ink


def scans(job):
    """Three pages of one person, on the same sheet: written, through a decoder, and put together from their own single letters."""
    w, i = job; cv2.setNumThreads(1); d = DIR / "pages"; f = [d / f"{w}_{k}.png" for k in KINDS]
    if all(x.exists() for x in f): return "there"
    from v18_decoder_trial import DECODERS, redraw
    from v18_letters_study import make
    full = cv2.imread(f"data/csafe/{w}_s01_pLND_r01.png", 0); s = SIZE / max(full.shape); small = lambda x: cv2.resize(x, None, fx=s, fy=s, interpolation=cv2.INTER_AREA); g = small(full); sheet, _ = paper_and_ink(g)
    try: p = make("pasted scan", w, i)
    except Exception as e: return f"no letters ({type(e).__name__})"
    if p is None: return "no letters"
    q = 255. - small(p); q = q[:g.shape[0], :g.shape[1]]; m = sheet.copy(); m[:q.shape[0], :q.shape[1]] *= 1 - q / 255
    hh, ww = (x // 8 * 8 for x in g.shape); c = redraw(list(DECODERS)[i % 4], g[:hh, :ww])
    for x, y in zip(f, (g[:hh, :ww], c, np.clip(m, 0, 255).astype(np.uint8)[:hh, :ww])): cv2.imwrite(str(x), y)
    return "made"


def pages():
    (DIR / "pages").mkdir(parents=True, exist_ok=True); W = sum(people().values(), [])
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn")) as ex: r = list(ex.map(scans, [(w, i) for i, w in enumerate(W)], chunksize=4))
    from collections import Counter
    print(Counter(r))


# ---- how soft
def as_seen(w, kind, look):
    g = cv2.imread(str(DIR / "pages" / f"{w}_{kind}.png"), 0)
    if g is None or look == "scan": return g
    from v18_photo import photo
    return photo(g, np.random.default_rng(seed(w, "photo")))          # the same desk, light and camera for the three pages of a person


def form_of(g, form, *who):
    import random

    from v10_build import recapture
    return recapture(g, random.Random(seed(*who, form))) if form == "chat" else cv2.imdecode(cv2.imencode(".jpg", g, [1, 75])[1], 0) if form == "jpeg75" else g


def soft_lines(job):
    """Sharpness of the normalised lines of one training page at each blur, raw and as sent by chat."""
    from hwsd.detector.lines import normalize_text_height, stroke_sharpness
    from hwsd.preprocess.pipeline import page_lines
    w, kind, look = job; cv2.setNumThreads(1); g = as_seen(w, kind, look); out = []
    for b in GRID:
        x = blur(g, b) if look == "scan" else as_soft_photo(w, kind, b); v = []
        for f in ("raw", "chat", "chat 2"): v += [s for l in page_lines(form_of(x, "chat" if f != "raw" else f, w, kind, look, f), rescue=True)[:8] if (s := stroke_sharpness(normalize_text_height(l))) is not None]
        out.append(v)
    return out


GRID = (0, .35, .7, 1., 1.4, 2.)


def as_soft_photo(w, kind, b):
    """An image tool is soft before it is photographed or drawn as a photo; the softness of the artificial pages comes first."""
    from v18_photo import photo
    return photo(blur(cv2.imread(str(DIR / "pages" / f"{w}_{kind}.png"), 0), b), np.random.default_rng(seed(w, "photo")))


def look():
    """How many artificial pages must be softened, and by how much, so that they stand to the human ones as the PC's FLUX.1 lines do to its real ones: softest tenth 0.08 / 0.16, median 0.30 / 0.37, an AI line
    softer than a real one in 62 of 100 pairs. The human pages stay as they are: their softest tenth is 0.16 by itself."""
    f = DIR / "softness_raw.json"; W = [w for w in people()["train"] if (DIR / "pages" / f"{w}_pasted.png").exists()][:24]; J = [(w, k, l) for w in W for k in KINDS for l in LOOKS]
    if not f.exists():
        with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn")) as ex: f.write_text(json.dumps(list(ex.map(soft_lines, J, chunksize=1))))
    R = dict(zip(J, json.loads(f.read_text()))); G = {(side, i): np.array([s for (w, k, l), v in R.items() if (k == "human") == (side == "human") for s in v[i]]) for side in ("human", "ai") for i in range(len(GRID))}; q = lambda v: [round(float(np.percentile(v, 10)), 3), round(float(np.median(v)), 3)]
    h = G["human", 0]; res = {"lines at each blur, softest tenth under and median": {f"{s}, {GRID[i]} px": q(v) for (s, i), v in G.items()}, "kinds unblurred": {f"{k} {l}": q([s for (w, a, b), v in R.items() if (a, b) == (k, l) for s in v[0]]) for k in KINDS for l in LOOKS}}; goal = (.08 / .16 * np.percentile(h, 10), .30 / .37 * np.median(h), .62); best = (9,)
    for share in np.arange(0, 1.01, .05):
        for top in (.7, 1., 1.4, 2.):
            n = 1 + GRID.index(top); w = np.array([0.] + [1.] * (n - 2) + [.5]); w = share * w / w.sum(); w[0] = 1 - share; v, c = np.concatenate([G["ai", i] for i in range(n)]), np.concatenate([np.full(len(G["ai", i]), w[i] / len(G["ai", i])) for i in range(n)]); o = np.argsort(v); got = v[o][np.searchsorted(np.cumsum(c[o]), (.1, .5))]; softer = float((c * (v[:, None] < h[None]).mean(1)).sum()); e = abs(got[0] - goal[0]) / .05 + abs(got[1] - goal[1]) / .05 + abs(softer - goal[2]) / .05; best = min(best, (round(float(e), 3), round(float(share), 2), top, *np.round(got, 3).tolist(), round(softer, 3)))
    res["goal: softest tenth, median, AI softer"], res["chosen for ai: error, share of pages softened, up to px, softest tenth, median, AI softer"] = np.round(goal, 3).tolist(), best; print(json.dumps(res, indent=1)); (DIR / "softness.json").write_text(json.dumps(res, indent=1))


# ---- training lines, cut by the real script
def train_page(job):
    """One training page as a file. AI pages are softened the way their tool would: before they are photographed."""
    w, kind, look, soft, share, top = job; f = DIR / "train" / f"{w}_{kind}_{look}{'_soft' if soft else ''}.png"; r = np.random.default_rng(seed(f.name, "softness")); b = float(r.uniform(0, top)) if soft and r.random() < share else 0.
    g = (blur(cv2.imread(str(DIR / "pages" / f"{w}_{kind}.png"), 0), b) if look == "scan" else as_soft_photo(w, kind, b)); cv2.imwrite(str(f), g); fam = "human " + look if kind == "human" else kind + ("" if soft else " sharp"); return [str(f), "real" if kind == "human" else "ai", fam, "csafe" if kind == "human" else look, w, "page", look]


def one_window(f):
    """Keep a 400-pixel piece of a line, the same place in the sharp and the softened picture: ten times less work for the simulated camera."""
    s = Path(str(f)[:-4] + "s.png"); a, b = cv2.imread(str(f), 0), cv2.imread(str(s), 0); n = a.shape[1]
    if n > 400: x = int(np.random.default_rng(seed(f.name)).integers(0, n - 399)); cv2.imwrite(str(f), a[:, x:x + 400]); cv2.imwrite(str(s), b[:, x:x + 400])


def lists():
    import v18_train as V
    S = json.loads((DIR / "softness.json").read_text())["chosen for ai: error, share of pages softened, up to px, softest tenth, median, AI softer"]; P = people(); ok = {k: [w for w in v if all((DIR / "pages" / f"{w}_{x}.png").exists() for x in KINDS)] for k, v in P.items()}; (DIR / "train").mkdir(exist_ok=True); print({k: len(v) for k, v in ok.items()})
    J = [(w, k, l, soft, S[1], S[2]) for w in ok["train"] for l in LOOKS for k, soft in (("human", False), ("copy", True), ("copy", False), ("pasted", True), ("pasted", False))]; ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(4, mp_context=ctx) as ex: rows = list(ex.map(train_page, J, chunksize=8))
    for name, rr in (("list", rows), ("others", [[str(DIR / "pages" / f"{w}_human.png"), "real", "human", "csafe", w, "page", "scan"] for w in ok["limit"] + ok["test"]])): csv.writer(open(DIR / f"{name}.csv", "w", newline="")).writerows([V.COLUMNS, *rr])
    V.main(["cut", str(DIR / "list.csv"), str(DIR / "lines"), "--workers", "4", "--not-in", str(DIR / "others.csv")])
    with ProcessPoolExecutor(4, mp_context=ctx) as ex: list(ex.map(one_window, [f for f in sorted((DIR / "lines/lines").glob("*.png")) if not f.stem.endswith("s")], chunksize=100))


# ---- test pages
BLURS, FORMS, KEEP = (0., .4, .7, 1., 2., "1 disc", "1 small"), ("raw", "chat", "jpeg75"), 6          # the last two: as soft as 1 pixel, but out of focus, or made small and large again


def test_page(w):
    """All pictures of one person: 64 x 256 windows of up to six lines, and how many lines were found."""
    from hwsd.detector.lines import normalize_text_height
    from hwsd.preprocess.pipeline import page_lines
    cv2.setNumThreads(1); f = DIR / "test" / f"{w}.npz"
    if f.exists(): return
    X, n = np.full((len(KINDS), 2, len(BLURS), len(FORMS), KEEP, 64, 256), 255, np.uint8), np.zeros((len(KINDS), 2, len(BLURS), len(FORMS)), int)
    for a, k in enumerate(KINDS):
        if k != "human" and w in people()["limit"]: continue
        for b, l in enumerate(LOOKS):
            g = as_seen(w, k, l)
            for c, px in enumerate(BLURS):
                if isinstance(px, str): from v18_train import soften; s = soften(g, max(g.shape) / 1024, px.split()[1])
                else: s = blur(g, px)
                for d, form in enumerate(FORMS):
                    if isinstance(px, str) and form != "chat": continue
                    L = page_lines(form_of(s, form, w, k, l, "test"), rescue=True); n[a, b, c, d] = len(L); r = np.random.default_rng(seed(w, k, l, "places"))
                    for e, i in enumerate(sorted(r.permutation(len(L))[:KEEP])): x = normalize_text_height(L[i])[:, :]; at = int(r.random() * max(x.shape[1] - 256, 0)); x = x[:, at:at + 256]; X[a, b, c, d, e, :, :x.shape[1]] = x
    np.savez(f.with_suffix(".part.npz"), X=X, n=n); os.replace(f.with_suffix(".part.npz"), f)


def tests():
    (DIR / "test").mkdir(exist_ok=True); P = people(); W = [w for w in P["limit"] + P["test"] if all((DIR / "pages" / f"{w}_{x}.png").exists() for x in KINDS)]
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn")) as ex: list(ex.map(test_page, W))
    print(len(W), "people")


# ---- readers
ARMS = {"control": {}, "today": {}, "few pages": {}, "stronger loss": {"res_aug": .6, "res_low": .2}, "real": {"blur": "real"}, "both": {"blur": "both"}, "match": {"blur": "match"}}; SEEDS, STEPS, BATCH = (0, 1, 2, 3), 750, 32


def v9(train_last=False):
    """V9 from its public ONNX file, as a PyTorch network (batch normalisation is folded in). Its layers are fixed, or all but the last two stages."""
    import onnx, torch, torch.nn as nn
    from onnx import numpy_helper

    class Block(nn.Module):
        def __init__(s, a, b, st): super().__init__(); s.c1, s.c2, s.d = nn.Conv2d(a, b, 3, st, 1), nn.Conv2d(b, b, 3, 1, 1), nn.Conv2d(a, b, 1, st) if st > 1 else None
        def forward(s, x): return torch.relu(s.c2(torch.relu(s.c1(x))) + (s.d(x) if s.d is not None else x))

    class Net(nn.Module):
        def __init__(s): super().__init__(); s.stem = nn.Conv2d(1, 64, 7, 2, 3); s.b = nn.ModuleList([Block(64, 64, 1), Block(64, 64, 1), Block(64, 128, 2), Block(128, 128, 1), Block(128, 256, 2), Block(256, 256, 1), Block(256, 512, 2), Block(512, 512, 1)]); s.fc = nn.Linear(512, 1)

        def forward(s, x, features=False):
            with torch.no_grad():
                h = nn.functional.max_pool2d(torch.relu(s.stem(x)), 3, 2, 1); out = []
                for i, m in enumerate(s.b[:4]): h = m(h); out += [h.mean((2, 3)), h.std((2, 3))] if i % 2 else []
            for i, m in enumerate(s.b[4:]): h = m(h); out += [h.mean((2, 3)), h.std((2, 3))] if i % 2 else []
            return torch.cat(out, 1) if features else s.fc(h.mean((2, 3)))
    I = {i.name: torch.from_numpy(numpy_helper.to_array(i).copy()) for i in onnx.load("src/hwsd/weights/detector_pages.onnx").graph.initializer}; c = [I[k] for k in I if k.startswith("onnx::Conv")]; n = Net(); order = [n.stem] + [m for b in n.b for m in ((b.c1, b.c2) if b.d is None else (b.c1, b.c2, b.d))]; assert len(c) == 2 * len(order)
    for m, w, q in zip(order, c[::2], c[1::2]): assert m.weight.shape == w.shape; m.weight.data, m.bias.data = w, q
    n.fc.weight.data, n.fc.bias.data = I["net.fc.weight"], I["net.fc.bias"]; [p.requires_grad_(train_last) for p in n.parameters()]; return n


def numbers_of(net, X):
    """1,920 numbers of each window (uint8, 64 x 256)."""
    import torch
    with torch.no_grad(): return np.concatenate([net(torch.from_numpy(x[:, None].astype(np.float32) / 255), True).numpy().astype(np.float16) for x in np.array_split(X, max(1, len(X) // 64))]) if len(X) else np.zeros((0, 1920), np.float16)


def chosen(arm, left=""):
    """The pages an arm trains on. control: AI pages as sharp as they came; few pages: 119 of the softened ones."""
    import v18_train as V
    P = [p for p in V.load(DIR / "lines")[0] if p["side"] == "real" or p["family"].endswith(" sharp") == (arm == "control")]; P = [p for p in P if not left or not p["family"].startswith(left)]; ai = [p for p in P if p["side"] == "ai"]; few = {ai[i]["key"] for i in np.random.default_rng(119).permutation(len(ai))[:119]}
    return [p for p in P if p["side"] == "real" or arm != "few pages" or p["key"] in few]


def batches(arm, sd, steps=STEPS, left=""):
    import v18_train as V
    a = ARMS[arm]; d = V.Draw(chosen(arm, left), sd, steps, BATCH, "family"); return V.Batches(d, DIR / "lines", a.get("blur", "off"), .3, sorted(d.family_share["ai"]), a.get("res_aug", .3), a.get("res_low", .4))


def store(arm, sd, left=""): return DIR / "features" / f"{arm}{' without ' + left if left else ''}_{sd}.npz".replace(" ", "_")


def features(arm, sd, left=""):
    """The windows one reader learns from, as V9 sees them."""
    import torch
    f = store(arm, sd, left)
    if f.exists(): return
    torch.set_num_threads(1); net, B, F, Y, K = v9().eval(), batches(arm, int(sd), left=left), [], [], []
    for s in range(STEPS): x, y, k = B[s]; F.append(numbers_of(net, np.round(x[:, 0] * 255).astype(np.uint8))); Y.append(y); K += [B.families[i] if i >= 0 else "human" for i in k]
    f.parent.mkdir(exist_ok=True); np.savez(f.with_suffix(".part.npz"), F=np.concatenate(F), y=np.concatenate(Y), k=np.array(K)); os.replace(f.with_suffix(".part.npz"), f)


def head(arm, sd, left=""):
    """A small reader on top of V9's features. Gives a function: features -> score between 0 and 1. A kind left out: its windows are dropped; for "match" the windows were made without it from the start,
    because the partners of dropped lines would stay behind."""
    import torch, torch.nn as nn
    z = np.load(store(arm, sd, left if arm == "match" else "")); use = np.array([not (left and k.startswith(left)) for k in z["k"]]); X, y = z["F"][use].astype(np.float32), z["y"][use]; m, s = X.mean(0), X.std(0) + 1e-3; X, y = torch.from_numpy((X - m) / s), torch.from_numpy(y); w = torch.where(y > 0, (y == 0).sum() / (y > 0).sum(), 1.)
    torch.manual_seed(int(sd)); n = nn.Sequential(nn.Dropout(.2), nn.Linear(X.shape[1], 256), nn.ReLU(), nn.Dropout(.3), nn.Linear(256, 1)); A = torch.optim.swa_utils; avg = A.AveragedModel(n, multi_avg_fn=A.get_ema_multi_avg_fn(.99)); o = torch.optim.AdamW(n.parameters(), 1e-3, weight_decay=1e-2); T = 10 * -(-len(X) // 256); sc = torch.optim.lr_scheduler.CosineAnnealingLR(o, T)
    for _ in range(10):
        for i in torch.randperm(len(X)).split(256): loss = (w[i] * nn.functional.binary_cross_entropy_with_logits(n(X[i])[:, 0], y[i], reduction="none")).mean(); o.zero_grad(); loss.backward(); o.step(); sc.step(); avg.update_parameters(n)
    avg.eval(); assert torch.isfinite(loss)
    def score(F):
        with torch.no_grad(): return torch.sigmoid(avg((torch.from_numpy(F.astype(np.float32)) - torch.from_numpy(m)) / torch.from_numpy(s))[:, 0]).numpy()
    return score


def deep(arm, sd=7, steps=1600):
    """Only reported: V9 with its last two stages trained as well, one reader an arm."""
    import torch
    torch.set_num_threads(1); torch.manual_seed(int(sd)); f = DIR / "deep" / f"{arm}_{sd}.pt"; f.parent.mkdir(exist_ok=True); steps = int(steps)
    if f.exists(): return
    net = v9(True); B = batches(arm, int(sd), steps); ps = [p for m in [*net.b[4:], net.fc] for p in m.parameters()]; A = torch.optim.swa_utils; avg = A.AveragedModel(net, multi_avg_fn=A.get_ema_multi_avg_fn(.99)); o = torch.optim.AdamW(ps, 2e-4, weight_decay=1e-4); sc = torch.optim.lr_scheduler.CosineAnnealingLR(o, steps); L = []
    for s in range(steps):
        x, y, _ = B[s]; loss = torch.nn.functional.binary_cross_entropy_with_logits(net(torch.from_numpy(x))[:, 0], torch.from_numpy(y)); o.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(ps, 5.); o.step(); sc.step(); avg.update_parameters(net); L.append(float(loss.detach()))
        if s % 100 == 99: print(arm, s + 1, round(float(np.mean(L[-100:])), 3), flush=True)
    torch.save(avg.module.state_dict(), f)


def spread():
    """What a reader could learn from softness alone: the chance that an AI window is softer than a human one, after all treatment, over 60 batches (0.5 = nothing). By kind of picture too."""
    import v18_train as V
    from hwsd.detector.lines import stroke_sharpness
    out = {}
    for arm, a in ARMS.items():
        d = V.Draw(chosen(arm), 0, 60, BATCH, "family"); B = V.Batches(d, DIR / "lines", a.get("blur", "off"), .3, sorted(d.family_share["ai"]), a.get("res_aug", .3), a.get("res_low", .4)); S = []
        for s in range(60): x, y, _ = B[s]; S += [(stroke_sharpness((w[0] * 255).astype(np.uint8)), v, q[3]["kind"]) for w, v, q in zip(x, y, d.batch(s))]
        def soft(k): h, f = (np.array([s for s, v, kind in S if s is not None and v == side and (k is None or kind == k)]) for side in (0, 1)); return {"AI softer than human": round(float((f[:, None] < h[None]).mean()), 3), "human, softest tenth and median": np.percentile(h, (10, 50)).round(3).tolist(), "AI": np.percentile(f, (10, 50)).round(3).tolist()}
        fine = [[V.fine_detail(w[0] * 255) for w, v in zip(B[s][0], B[s][1]) if v == side] for side in (0, 1) for s in range(20)]; fh, ff = np.concatenate(fine[:20]), np.concatenate(fine[20:])
        out[arm] = {"all": soft(None), "scan": soft("scan")["AI softer than human"], "phone": soft("phone")["AI softer than human"], "by fine detail, a measure the matching does not use": round(float((ff[:, None] < fh[None]).mean()), 3)}
        if arm == "match": out[arm]["pairs"] = V.match_report(B)
        print(arm, out[arm], flush=True)
    (DIR / "spread.json").write_text(json.dumps(out, indent=1))


# ---- judging
def test_features(w):
    """V9's numbers of every test window of one person."""
    import torch
    torch.set_num_threads(1); f = DIR / "test_features" / f"{w}.npz"
    if f.exists(): return
    z = np.load(DIR / "test" / f"{w}.npz"); m = (np.arange(KEEP) < np.minimum(z["n"], KEEP)[..., None]) & (z["n"] >= 4)[..., None]; np.savez(f.with_suffix(".part.npz"), F=numbers_of(v9().eval(), z["X"][m]), m=m); os.replace(f.with_suffix(".part.npz"), f)


def pages_of(scores):
    """Scores of one reader: person x kind x look x blur x form; nan = fewer than 4 lines, no answer. scores: person -> score of every window"""
    R = []
    for p in sorted((DIR / "test_features").glob("*.npz")):
        m = np.load(p)["m"]; s = np.zeros(m.shape); s[m] = scores(p); c = m.sum(-1); R.append(np.where(c > 0, s.sum(-1) / np.maximum(c, 1), np.nan))
    return np.array(R)


def read_head(a):
    import torch
    torch.set_num_threads(1); arm, left, sd = a; h = head(arm, sd, left); return pages_of(lambda p: h(np.load(p)["F"]))


def read_v9(_):
    """V9 itself, untouched: its own last layer on its own numbers."""
    import onnx
    from onnx import numpy_helper
    I = {i.name: numpy_helper.to_array(i) for i in onnx.load("src/hwsd/weights/detector_pages.onnx").graph.initializer}; return pages_of(lambda p: 1 / (1 + np.exp(-(np.load(p)["F"][:, -1024:-512].astype(np.float64) @ I["net.fc.weight"][0] + I["net.fc.bias"][0]))))


def read_deep(arm):
    import torch
    torch.set_num_threads(1); n = v9(); n.load_state_dict(torch.load(DIR / "deep" / f"{arm}.pt", weights_only=True)); n.eval()
    def scores(p):
        X = np.load(DIR / "test" / p.name)["X"][np.load(p)["m"]]
        with torch.no_grad(): return np.concatenate([torch.sigmoid(n(torch.from_numpy(x[:, None].astype(np.float32) / 255))[:, 0]).numpy() for x in np.array_split(X, max(1, len(X) // 64))]) if len(X) else np.zeros(0)
    return pages_of(scores)


def share(s, lim): s = s[~np.isnan(s)]; return float((s > lim).mean()) if len(s) else float("nan")


def numbers(Z, lim_p, test_p, form, mixed=False):
    """Averages over the seeds: human pages flagged and artificial pages caught, in percent of the answered ones, at a limit of 5% on the limit people's pages (unblurred, or a mix of blurs)."""
    out = {}; d = FORMS.index(form)
    for key in [("human", l, b) for l in (*LOOKS, "all") for b in BLURS] + [(k, "all", b) for k in KINDS[1:] for b in BLURS]: out[key] = []
    for z in Z:
        h = z[lim_p][:, 0, :, :4 if mixed else 1, d].ravel(); h = np.sort(h[~np.isnan(h)])[::-1]; lim = h[int(.05 * len(h))]
        for (k, l, b), v in out.items(): x = z[test_p][:, KINDS.index(k), :, BLURS.index(b), d]; v.append(share((x if l == "all" else x[:, LOOKS.index(l)]).ravel(), lim))
    return {k: float(np.nanmean(v)) for k, v in out.items()}


def verdict(N, T, few=False):
    ai = lambda M, b: np.mean([M[k, "all", b] for k in KINDS[1:]]); mean = lambda M: np.mean([ai(M, b) for b in BLURS[:4]]); q = {"human flagged at 1 px": N["human", "all", 1.], "human flagged at 2 px": N["human", "all", 2.], "AI caught, mean of 0 to 1 px": mean(N), "less than today": mean(T) - mean(N), "AI caught sharp": ai(N, 0.), "sharp, less than today": ai(T, 0.) - ai(N, 0.), "lost at 1 px against sharp": ai(N, 0.) - ai(N, 1.), "lost when out of focus": ai(N, 0.) - ai(N, "1 disc"), "lost when made small and large again": ai(N, 0.) - ai(N, "1 small")}
    return q, {"cured": q["human flagged at 1 px"] <= .08 and (few or not q["human flagged at 2 px"] > .10), "price": q["less than today"] <= .05 and q["sharp, less than today"] <= .05, "door": max(q["lost at 1 px against sharp"], q["lost when out of focus"], q["lost when made small and large again"]) <= .10}


FLOOR, ENOUGH = .30, 30


def rules(N, T, C, few, kinds):
    """The second reading, fixed by the PC on January 1, 01:20 and 01:51, before anybody had seen a number. N, T, C: numbers of the arm, of "today" and of "control"; few: too few answered human pages at 2 px;
    kinds: those the control catches well enough. None = not decided."""
    ai = lambda M, b: np.mean([M[k, "all", b] for k in kinds]); mean = lambda M: np.mean([ai(M, b) for b in BLURS[:4]]); out = {"cured at 1 px": N["human", "all", 1.] <= .08, "cured at 2 px": None if few else N["human", "all", 2.] <= .10}
    return out | ({"price": None, "door": None} if not kinds else {"price": ai(N, 0.) >= ai(T, 0.) - .05 and mean(N) >= mean(C) - .05, "door": ai(N, 0.) - min(ai(N, b) for b in (1., "1 disc", "1 small")) <= .10})


def second_reading(M, answered, matched, need=3):
    """M: arm -> the numbers of each seed. Every rule in the mean and in at least 3 of 4 seeds; the arm without pasted letters judged on pasted letters alone."""
    avg = lambda L: {k: float(np.nanmean([n[k] for n in L])) if any(n[k] == n[k] for n in L) else float("nan") for k in L[0]}; C, T = avg(M["control"]), avg(M["today"]); kinds = [k for k in KINDS[1:] if C[k, "all", 0.] >= FLOOR]; few = answered < ENOUGH; out = {"kinds that can decide (control catches at least 30% of the sharp pages)": kinds, "human pages with an answer at 2 px": answered, "arms": {}}
    def ok(arm, kinds, T, t):
        m = rules(avg(M[arm]), T, C, few, kinds); s = [rules(n, x, c, few, kinds) for n, x, c in zip(M[arm], M[t], M["control"])]; return {k: None if v is None else bool(v and sum(bool(q[k]) for q in s) >= need) for k, v in m.items()}
    for arm in ("real", "both", "match"):
        a = ok(arm, kinds, T, "today"); left = f"{arm} without pasted"; a["holds for pasted letters it never saw"] = None
        if "pasted" in kinds and left in M: q = ok(left, ["pasted"], avg(M["today without pasted"]), "today without pasted"); a["holds for pasted letters it never saw"] = all(q[k] is not False for k in ("cured at 1 px", "cured at 2 px", "door"))
        if arm == "match": a["really matched"] = bool(matched)
        a["passes"] = all(v is not False for v in a.values()) and bool(kinds); out["arms"][arm] = a
    out["chosen"] = next((a for a, v in out["arms"].items() if v["passes"]), "none"); return out


def judge():
    assert not OUT.exists(), "judged already"
    (DIR / "test_features").mkdir(exist_ok=True); ctx = multiprocessing.get_context("spawn"); names = [f.stem for f in sorted((DIR / "test").glob("*.npz"))]; J = [(a, "", s) for a in ARMS for s in SEEDS] + [(a, "pasted", s) for a in ("today", "real", "both", "match") for s in SEEDS]; done = [f.stem for f in sorted((DIR / "deep").glob("*.pt"))]; S = {}
    with ProcessPoolExecutor(4, mp_context=ctx) as ex:
        list(ex.map(test_features, names)); [S.setdefault(a + (f" without {l}" if l else ""), []).append(z) for (a, l, _), z in zip(J, ex.map(read_head, J))]; [S.setdefault(f"{a[:-2]} with V9's last stages trained", []).append(z) for a, z in zip(done, ex.map(read_deep, done))]; S["V9 untouched"] = list(ex.map(read_v9, [0]))
    who = names; P = people(); A, B = (np.array([i for i, w in enumerate(who) if w in P[k]]) for k in ("limit", "test"))
    z = S["today"][0]; d = FORMS.index("chat"); answered = int((~np.isnan(z[B][:, 0, :, BLURS.index(2.), d])).sum()); few = answered < ENOUGH; res = {"people": {"limit": len(A), "test": len(B)}, "pages with an answer of " + str(len(B)): {f"{k}, {l}": {str(b): int((~np.isnan(z[B][:, a, c, e, d])).sum()) for e, b in enumerate(BLURS)} for a, k in enumerate(KINDS) for c, l in enumerate(LOOKS)}, "softness": json.loads((DIR / "softness.json").read_text()), "what softness alone tells in training": json.loads((DIR / "spread.json").read_text()), "arms": {}}; r = np.random.default_rng(0); draws = [(r.choice(A, len(A)), r.choice(B, len(B))) for _ in range(400)]; flat = lambda N: {" ".join(map(str, k)) + " px": round(v, 3) for k, v in N.items() if v == v}
    for arm, Z in S.items():
        base = S["today" + arm[len(arm.split(" with")[0]):]] if arm != "V9 untouched" else S["today"]; N, T = numbers(Z, A, B, "chat"), numbers(base, A, B, "chat"); q, ok = verdict(N, T, few); boot = [verdict(numbers(Z, a, b, "chat"), numbers(base, a, b, "chat"))[0] for a, b in draws]
        res["arms"][arm] = {"readers": len(Z), "rules": {k: bool(v) for k, v in ok.items()}, "numbers, 90% range over people": {k: [round(float(v), 3), *np.nanpercentile([x[k] for x in boot], (5, 95)).round(3).tolist()] for k, v in q.items()}, "each seed passes": [[k for k, v in verdict(numbers([y], A, B, "chat"), numbers([x], A, B, "chat"), few)[1].items() if v] for y, x in zip(Z, base)],
                             "as sent by chat": flat(N), "raw": flat(numbers(Z, A, B, "raw")), "jpeg 75": flat(numbers(Z, A, B, "jpeg75")), "limit from a mix of blurs, as sent by chat (only reported)": flat(numbers(Z, A, B, "chat", True))}
    t = res["arms"]; built = t["today"]["numbers, 90% range over people"]["human flagged at 1 px"][0]; good = [a for a in ("real", "both", "match") if all(t[a]["rules"].values())]; res["reading"] = {"the mistake was rebuilt (today's recipe flags at least 15% at 1 px)": built >= .15, "arms that pass all three": good, "proposed": (good or ["no blur switch"])[0] if built >= .15 else "nothing: the mistake was not rebuilt"}
    w = res["what softness alone tells in training"]["match"]; both = (w["all"]["AI softer than human"], w["by fine detail, a measure the matching does not use"]); res["second reading, fixed before any number was seen"] = second_reading({a: [numbers([y], A, B, "chat") for y in Z] for a, Z in S.items()}, answered, all(.45 <= x <= .55 for x in both))
    first, two = res["reading"]["proposed"], res["second reading, fixed before any number was seen"]["chosen"]; res["both readings"] = f"the same: {first}" if first == two or (first.startswith("no") and two == "none") else f"they differ (first: {first}; second: {two}), so nothing is proposed"
    np.savez_compressed(OUT.with_name("v18_blur_trial_scores.npz"), axes=np.array("seed x person (first the limit people, then the test people, no names) x kind x look x blur x form"), people=np.array([len(A), len(B)]), **{k.replace(" ", "_").replace("'", ""): np.array(Z)[:, np.r_[A, B]].astype(np.float16) for k, Z in S.items()})
    OUT.write_text(json.dumps(res, indent=1, default=lambda v: v.item()) + "\n"); print(json.dumps(res["reading"])); print(json.dumps(res["second reading, fixed before any number was seen"], indent=1)); print(res["both readings"])
    for a, v in t.items(): print(a, v["rules"], {k: x[0] for k, x in v["numbers, 90% range over people"].items()})


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
