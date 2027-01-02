"""Task AR (41): does a reader of 64-pixel lines use the WORDS?   Rule: docs/v18_words_or_strokes_plan.md

python scripts/v18_words_or_strokes.py texts HUMAN_TEXTS.json      200 texts a class and their split (stays out of the repository)
python scripts/v18_words_or_strokes.py draw UJIPENCHARS2.txt       all lines as pictures
python scripts/v18_words_or_strokes.py train RUN SEED              RUN: a1 a2 b strong weak signs
python scripts/v18_words_or_strokes.py judge                       -> results/v18_words_or_strokes.json"""
import json, re, sys, zlib
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
DIR, OUT = Path("outputs/v18/words_or_strokes"), Path("results/v18_words_or_strokes.json"); RUNS = {"a1": ("written", None), "a2": ("words", None), "b": ("words", None), "strong": ("words", 1.), "weak": ("words", .35), "signs": ("written", .35)}
SEEDS, LINES, BATCH, LEARN, PAIRS, W = (1, 2, 3), 60000, 64, 150, 12000, 256
num = lambda *a: zlib.crc32("|".join(map(str, a)).encode()); SIGNS = set("!\"$%'(),-.0123456789:;<>?@")


def texts(human):
    """{"A": [...], "B": [...]}: text, genre, part (learn or judge). B: as many as A, half study and half ordinary, one passage a document as long as there are enough."""
    r = np.random.default_rng(41); A = [{"text": x["text"], "genre": x["subject"]} for x in json.loads(Path("data/v18_student_texts.json").read_text(encoding="utf-8")) if x["language"] == "en" and not x["worked"]]; H = json.loads(Path(human).read_text(encoding="utf-8")); B = []
    for g in ("study", "ordinary"):
        v = [x for x in H if x["genre"] == g]; v = [v[i] for i in r.permutation(len(v))]; seen, first, rest = set(), [], []
        for x in v: (rest if x["author_or_doc"] in seen else first).append(x); seen.add(x["author_or_doc"])
        B += [{"text": x["text"], "genre": g} for x in (first + rest)[:len(A) // 2 + (g == "study") * (len(A) % 2)]]
    out = {}
    for k, v in (("A", A), ("B", B)): v = [v[i] for i in r.permutation(len(v))]; out[k] = [{**x, "part": "learn" if i < LEARN else "judge"} for i, x in enumerate(v)]
    DIR.mkdir(parents=True, exist_ok=True); (DIR / "texts.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); print({k: (len(v), sum(x["part"] == "judge" for x in v)) for k, v in out.items()})


def form(t, how):
    t = re.sub(r"\s+", " ", t.replace("~~", " ")).strip()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", " ", re.sub(r"(?<=[A-Za-z])'(?=[A-Za-z])", "", t).lower())).strip() if how == "words" else re.sub(r"\s+", " ", "".join(c if c.isascii() and (c.isalpha() or c in SIGNS) else " " for c in t)).strip()


def broken(t, r):
    """Lines of 26 to 44 characters, broken anew; the last one only if it is long enough."""
    out, cur, goal = [], "", r.integers(26, 45)
    for w in t.split():
        if cur and len(cur) + 1 + len(w) > goal: out.append(cur); cur, goal = w, r.integers(26, 45)
        else: cur = (cur + " " + w).strip()
    return [x for x in out + [cur] if 20 <= len(x) <= 46]


def style(r):
    """Everything about a line that is not its words and not its strokes: drawn from one distribution for both classes."""
    return {"scale": r.uniform(7.5, 10.5), "pen": r.uniform(.28, .6), "slant": r.normal(0, .12), "gap": r.uniform(.5, 1.3), "space": r.uniform(3.2, 5.2), "uneven": r.uniform(.05, .25), "ink": r.uniform(120, 225), "blur": r.uniform(0, .9), "noise": r.uniform(0, 6), "drift": r.normal(0, .01), "small": r.uniform(.6, 1.)}


def line(hand, text, st, r, ai=None):
    """One line as a 64-pixel strip. ai: None = the ordinary pen of runs a and b; 0..1 = how far the strokes are machine-like (0 = the human pen of run c)."""
    import v18_letters_make as M
    s = st["scale"]; page = np.zeros((int(50 * s), int((len(text) * 9 + 30) * s)), np.float32); k = 3.2 / np.median([np.ptp(np.concatenate(v)[:, 1]) for c in "aeonus" for v in hand[c]]); x = 8 * s; y = 20 * s; shape = k * np.array([[1, st["slant"]], [0, 1]]); human = .5 if ai is None else 1 - ai
    for c in text:
        if c == " ": x += r.normal(st["space"], .4) * s; continue
        v = hand.get(c) or hand.get(c.lower())
        if not v: continue
        v = v[0 if human < .01 else int(r.integers(len(v)))]; v = [np.asarray(q, float) for q in v]
        if human > .01: v = M.bend(v, r, .09 * human); v = [q + cv2.GaussianBlur(r.normal(0, 1, (len(q), 2)), (1, 3), .7) * .07 * human if len(q) > 2 else q for q in v]          # the hand varies and trembles
        if human < .99: v = [q * human + (1 - human) * np.stack([np.convolve(np.pad(q[:, d], 2, "edge"), [.1, .2, .4, .2, .1], "valid") for d in (0, 1)], 1) if len(q) > 4 else q for q in v]          # the machine's strokes are smooth
        im, o = M.draw(v, s, pen=st["pen"] * float(np.exp(r.normal(0, .16 * human))), warp=shape); im = im * float(np.clip(1 - abs(r.normal(0, .22 * human)), .4, 1)); yy, xx = int(y + o[1] + r.normal(0, st["uneven"]) * s + st["drift"] * x), int(x); h, w = im.shape
        if yy < 0 or yy + h > page.shape[0] or xx + w > page.shape[1]: raise ValueError(f"no room for {c!r}")          # a letter left out would change the words
        np.maximum(page[yy:yy + h, xx:xx + w], im, out=page[yy:yy + h, xx:xx + w]); x += w - 24 + r.normal(st["gap"], .2) * s
    from hwsd.detector.lines import normalize_text_height
    g = 255 - st["ink"] * page[:, :int(min(x + 6 * s, page.shape[1]))]; g = cv2.resize(g, None, fx=st["small"], fy=st["small"], interpolation=cv2.INTER_AREA); g = cv2.GaussianBlur(g, (0, 0), st["blur"]) if st["blur"] > .2 else g; return normalize_text_height(np.clip(g + r.normal(0, st["noise"], g.shape), 0, 255).astype(np.uint8))


def hands(path):
    import v18_letters_make as M
    U = {k: {c: v for c, v in h.items() if c.isascii()} for k, h in M.uji(path).items()}; n = sorted(U); o = np.random.default_rng(42).permutation(len(n)); return U, [n[i] for i in o[:42]], [n[i] for i in o[42:]]


def rows(part, how, T, r):
    """[(class, text number, line)], and for every A line the B lines of the same length."""
    L = {k: [(i, l) for i, x in enumerate(T[k]) if x["part"] == part for l in broken(form(x["text"], how), r)] for k in "AB"}; near = {n: [j for j, (_, l) in enumerate(L["B"]) if abs(len(l) - n) <= 1] for n in range(18, 48)}; return L, near


def cell(job):
    """One group of pictures: saved as one file, so that a stop loses little."""
    name, path, how, part, ai, mixed, n, block = job; f = DIR / "pictures" / f"{name}_{block}.npz"
    if f.exists(): return
    cv2.setNumThreads(1); U, new, test = hands(path); T = json.loads((DIR / "texts.json").read_text()); r = np.random.default_rng(num(name, block))
    if mixed:          # the control: the texts of both classes are shuffled into the two places, which stay as different as in the other runs if the code treats them differently
        a = np.random.default_rng(43)
        for p in ("learn", "judge"): v = [x for k in "AB" for x in T[k] if x["part"] == p]; v = [v[i] for i in a.permutation(len(v))]; T = {k: [x for x in T[k] if x["part"] != p] + v[i::2] for i, k in enumerate("AB")}
    L, near = rows(part, how, T, np.random.default_rng(num(how, part, "broken"))); X, M = [], []
    H = test if name.startswith(("judge", "known", "letters")) else new
    for _ in range(n):
        h = H[r.integers(len(H))]
        while True:
            i, a = L["A"][r.integers(len(L["A"]))]
            if near[len(a)]: break
        j, b = L["B"][near[len(a)][r.integers(len(near[len(a)]))]]
        if name.startswith("letters"): a, b = scrambled(a, r), scrambled(b, r)
        for k, t, l in (("A", i, a), ("B", j, b)):
            strokes = None if ai is None else (ai if k == "A" else 0.) if name.startswith("learn") else None
            for s in ((None,) if ai is None else (strokes,) if name.startswith("learn") else (ai, 0.)):
                g = line(U[h], l, style(r), r, s); X.append(g); M.append({"text": k, "number": t, "hand": h, "line": l, "strokes": None if s is None else "ai" if s > 0 else "human", "label": int(k == "A")})
    w = [x.shape[1] for x in X]; f.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(f, strip=np.hstack(X), width=np.array(w), meta=json.dumps(M))


def draw(path, workers=3):
    J = []
    for run, (how, ai) in RUNS.items():
        J += [(f"learn_{run}", path, how, "learn", ai, run == "b", PAIRS // 24, b) for b in range(24)]
        if run != "b": J += [(f"judge_{run}", path, how, "judge", ai, False, 250 if ai is None else 200, b) for b in range(12)]
        if run in ("a1", "a2"): J += [(f"known_{run}", path, how, "learn", None, False, 250, b) for b in range(4)] + [(f"letters_{run}", path, how, "judge", None, False, 250, b) for b in range(8)]
    J += [("judge_b", path, "words", "judge", None, True, 250, b) for b in range(12)]
    with Pool(int(workers)) as p: [print(i + 1, "of", len(J), flush=True) for i, _ in enumerate(p.imap_unordered(cell, J)) if i % 20 == 19]


def load(name):
    X, M = [], []
    for f in sorted((DIR / "pictures").glob(f"{name}_*.npz"), key=lambda f: int(f.stem.rsplit("_", 1)[1])): z = np.load(f); c, strip = np.cumsum([0, *z["width"]]), z["strip"]; X += [strip[:, a:b] for a, b in zip(c, c[1:])]; M += json.loads(str(z["meta"]))
    k = whole(M) if not name.endswith(("_a1", "_signs")) else np.ones(len(M), bool); return [x for x, q in zip(X, k) if q], [m for m, q in zip(M, k) if q]


def whole(M):
    """Pairs in which a line holds a crumb of a formula (a single letter that is no word) are left out, both lines: crumbs stand mostly in the bank and are no wording."""
    if not M or "line" not in M[0] or "version" in M[0]: return np.ones(len(M), bool)
    n = 4 if any(m.get("strokes") for m in M) and {m["strokes"] for m in M[:4]} == {"ai", "human"} and M[0]["line"] == M[1]["line"] else 2; bad = np.array([any(len(w) == 1 and w not in "ai" for w in m["line"].split()) for m in M]).reshape(-1, n).any(1); return ~np.repeat(bad, n)


def scrambled(l, r):
    """Every letter replaced by one drawn by chance (as often as letters come in English), capitals, digits, signs and word lengths kept."""
    e = "etaoinshrdlcumwfgypbvkjxqz"; f = np.array([127, 91, 82, 75, 70, 67, 63, 61, 60, 43, 40, 28, 28, 24, 24, 22, 20, 20, 19, 15, 10, 8, 2, 2, 1, 1.]); return "".join((lambda q: q.upper() if c.isupper() else q)(e[r.choice(26, p=f / f.sum())]) if c.isalpha() else str(r.integers(10)) if c.isdigit() else c for c in l)


def window(x, r=None):
    """One window of 256 pixels (random place when learning, otherwise all of them, half overlapping), padded with its paper."""
    if x.shape[1] < W: x = np.pad(x, ((0, 0), (0, W - x.shape[1])), constant_values=int(np.percentile(x, 80)))
    if r is not None: a = int(r.integers(x.shape[1] - W + 1)); return x[:, a:a + W]
    return np.stack([x[:, a:a + W] for a in sorted({*range(0, x.shape[1] - W + 1, W // 2), x.shape[1] - W})])


def net():
    """V9 with every layer free to learn (its own forward() keeps the first ones fixed: use run_forward)."""
    import v18_blur_trial as T
    n = T.v9(True)
    for p in n.parameters(): p.requires_grad_(True)
    import torch
    return n.to(memory_format=torch.channels_last)


def scores(n, X, batch=128):
    import torch
    n.eval(); w = [window(x) for x in X]; of = np.repeat(np.arange(len(w)), [len(v) for v in w]); w = np.concatenate(w)[:, None]; s = []
    with torch.no_grad():
        for i in range(0, len(w), batch): s.append(torch.sigmoid(run_forward(n, torch.from_numpy(w[i:i + batch].astype(np.float32) / 255.)).double()).numpy())
    s = np.concatenate(s); return np.bincount(of, s) / np.bincount(of)


def train(run, seed, threads=3):
    import time

    import torch
    f = DIR / "scores" / f"{run}_{seed}.json"
    if f.exists(): return print("done already", f)
    torch.set_num_threads(int(threads)); torch.manual_seed(int(seed)); r = np.random.default_rng([int(seed), num(run)]); X, M = load(f"learn_{run}"); y = np.array([m["label"] for m in M], np.float32); side = [np.flatnonzero(y == k) for k in (0, 1)]; n = net(); A = torch.optim.swa_utils; avg = A.AveragedModel(n, multi_avg_fn=A.get_ema_multi_avg_fn(.99)); steps = LINES // BATCH; o = torch.optim.AdamW(n.parameters(), 2e-4, weight_decay=1e-4); sc = torch.optim.lr_scheduler.CosineAnnealingLR(o, steps); t0, hist, res = time.time(), [], {}
    def ask(tag):
        for name in [q for q in ((f"judge_{run}",) if tag == "half" else (f"judge_{run}", f"known_{run}", f"letters_{run}")) if list((DIR / "pictures").glob(q + "_*.npz"))]: V, _ = load(name); res[f"{name}|{tag}"] = scores(avg.module, V).tolist()
    for s in range(steps):
        i = np.concatenate([r.choice(v, BATCH // 2) for v in side]); x = np.stack([window(X[j], r) for j in i]).astype(np.float32)[:, None]; x = np.clip((x - 255) * r.uniform(.8, 1.15, (len(i), 1, 1, 1)) + 255, 0, 255).astype(np.float32) / 255.
        n.train(); loss = torch.nn.functional.binary_cross_entropy_with_logits(run_forward(n, torch.from_numpy(x)), torch.from_numpy(y[i])); o.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(n.parameters(), 5.); o.step(); sc.step(); avg.update_parameters(n); hist.append(float(loss.detach()))
        if s % 100 == 99: print(run, seed, s + 1, "of", steps, "loss", round(float(np.mean(hist[-100:])), 3), round((s + 1) * BATCH / (time.time() - t0)), "lines/s", flush=True)
        if s + 1 == steps // 2: ask("half")
    ask("end"); (DIR / "nets").mkdir(exist_ok=True); torch.save(avg.module.state_dict(), DIR / "nets" / f"{run}_{seed}.pt"); f.parent.mkdir(exist_ok=True); f.write_text(json.dumps({"loss": [round(float(np.mean(hist[i:i + 50])), 4) for i in range(0, steps, 50)], "scores": res}))


def run_forward(n, x, half=True):
    """All layers in half precision (three times faster here; the PC's training does the same on its card), the last mean and the sum in full."""
    import torch
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=half):
        h = torch.nn.functional.max_pool2d(torch.relu(n.stem(x.to(memory_format=torch.channels_last))), 3, 2, 1)
        for b in n.b: h = b(h)
    return n.fc(h.float().mean((2, 3)))[:, 0]


# ---- judging
def area(s, y, w):
    """Area under the curve with weights; equal scores count half."""
    o = np.argsort(s, kind="stable"); s, y, w = s[o], y[o], w[o]; p, n = w * (y == 1), w * (y == 0); cut = np.flatnonzero(np.r_[True, s[1:] != s[:-1]]); P, N = np.add.reduceat(p, cut), np.add.reduceat(n, cut); below = np.cumsum(N) - N; return float((P * (below + N / 2)).sum() / max(P.sum() * N.sum(), 1e-12))


def ranged(S, M, pick=None, label=None, draws=1000, seed=0):
    """Mean value of the seeds (S: seeds x lines) and its 90% range: texts of each class and hands are drawn again, together."""
    k = np.ones(len(M), bool) if pick is None else np.array([pick(m) for m in M]); M = [m for m, q in zip(M, k) if q]; S = np.asarray(S)[:, k]; y = np.array([m["label"] if label is None else label(m) for m in M]); t = np.unique([f"{m['text']}{m['number']}" for m in M], return_inverse=True); h = np.unique([m["hand"] for m in M], return_inverse=True); A = np.flatnonzero(np.char.startswith(t[0].astype(str), "A")); B = np.setdiff1d(np.arange(len(t[0])), A); r = np.random.default_rng(seed); each = [area(s, y, np.ones(len(y))) for s in S]; d = []
    for _ in range(draws):
        wt = np.zeros(len(t[0])); [np.add.at(wt, r.choice(v, len(v)), 1) for v in (A, B) if len(v)]; wh = np.bincount(r.integers(0, len(h[0]), len(h[0])), minlength=len(h[0])); w = wt[t[1]] * wh[h[1]]; d.append(np.mean([area(s, y, w) for s in S]))
    return {"value": round(float(np.mean(each)), 3), "range_90": np.percentile(d, (5, 95)).round(3).tolist(), "each seed": [round(e, 3) for e in each]}


def pages(S, M, strokes=None):
    """Mean of the lines one hand wrote of one text (about three)."""
    g = {}
    for i, m in enumerate(M):
        if strokes is None or m["strokes"] == strokes: g.setdefault((m["text"], m["number"], m["hand"]), []).append(i)
    return [[float(np.mean(s[v])) for v in g.values()] for s in np.asarray(S)], [{"text": k[0], "number": k[1], "hand": k[2], "label": int(k[0] == "A")} for k in g]


def typed(how, M):
    """The same lines as typed text: the two readers of the words check, taught with the lines of the texts to learn."""
    from scipy import sparse

    import v18_words as V
    T = json.loads((DIR / "texts.json").read_text()); L, _ = rows("learn", how, T, np.random.default_rng(num(how, "learn", "broken"))); learn = [(k == "A", l) for k in "AB" for _, l in L[k]]; X = [V.marks(l) for _, l in learn] + [V.marks(m["line"]) for m in M]; y = np.array([int(a) for a, _ in learn] + [0] * len(M)); part = np.array([1] * len(learn) + [0] * len(M)); return V.read(X, y, part, parts=1)[:, len(learn):]


def reading(v, known=None, half=None, letters=None):
    """The rule of the plan, with its safeguards: "hardly" needs a reader that can learn a text at all and has stopped rising; "wording" needs more than the word lengths give."""
    a = "uses wording" if v["range_90"][0] > .55 else "hardly uses it" if v["range_90"][1] < .55 else "open"
    if a == "hardly uses it" and ((known and known["range_90"][0] <= .5) or (half and v["value"] - half["value"] > .02)): return "open: trained too little"
    if a == "uses wording" and letters and letters["value"] >= v["value"] - .03: return "open: word lengths and signs give as much"
    return a


def judge(*runs):
    """All runs, or only those named (asked for by the PC: the words first). What is judged stays judged."""
    old = json.loads(OUT.read_text()) if OUT.exists() else {}; runs = runs or tuple(RUNS); assert not set(runs) & set(old), "judged already"
    res = {"texts a class, new ones": [205, 55], "new hands": 18}; get = lambda run: [json.loads((DIR / "scores" / f"{run}_{s}.json").read_text()) for s in SEEDS]
    for run in runs:
        how, ai = RUNS[run]; G = get(run); _, M = load(f"judge_{run}"); S = np.array([g["scores"][f"judge_{run}|end"] for g in G]); H = np.array([g["scores"][f"judge_{run}|half"] for g in G]); q = {"loss, start and end": [[g["loss"][0], g["loss"][-1]] for g in G]}
        if ai is None:
            q["lines"] = ranged(S, M); q["lines, half the training"] = ranged(H, M, draws=200)
            if run != "b":
                P, N = pages(S, M); q["pages of about 3 lines"] = ranged(P, N); T = json.loads((DIR / "texts.json").read_text()); q.update({f"lines, B only {g}": ranged(S, M, lambda m, g=g: m["text"] == "A" or T["B"][m["number"]]["genre"] == g, draws=300) for g in ("study", "ordinary")}); _, Z = load(f"letters_{run}"); q["the same lines with letters by chance (word lengths, capitals and signs kept)"] = ranged([g["scores"][f"letters_{run}|end"] for g in G], Z, draws=300)
                _, K = load(f"known_{run}"); q["lines of texts it has learned, new hands"] = ranged([g["scores"][f"known_{run}|end"] for g in G], K, draws=300); R = typed(how, M); q["the same lines read as typed text: naive Bayes, logistic"] = [ranged([r], M, draws=300) for r in R]; q["reading"] = reading(q["lines"], q["lines of texts it has learned, new hands"], q["lines, half the training"], q["the same lines with letters by chance (word lengths, capitals and signs kept)"])
        else:
            same = lambda s: lambda m: m["strokes"] == s; isA, isAI = lambda m: int(m["text"] == "A"), lambda m: int(m["strokes"] == "ai"); q["pull of the words within human strokes"] = ranged(S, M, same("human"), isA); q["pull of the words within ai strokes"] = ranged(S, M, same("ai"), isA); q["reading, human strokes"] = reading(q["pull of the words within human strokes"]); q["reading, ai strokes"] = reading(q["pull of the words within ai strokes"])
            q["strokes alone, same words"] = ranged(S, M, label=isAI, draws=300); q["right pairs (ai strokes + bank, human strokes + human text)"] = ranged(S, M, lambda m: (m["strokes"] == "ai") == (m["text"] == "A"), isAI, draws=300); q["swapped pairs (ai strokes + human text, human strokes + bank)"] = ranged(S, M, lambda m: (m["strokes"] == "ai") != (m["text"] == "A"), isAI, draws=300); a, b = (q[k]["value"] for k in q if k.startswith(("right pairs", "swapped pairs"))); q["the drop: right minus swapped"] = round(a - b, 3)
        res[run] = q
    res = old | res; b = res["b"]["lines"]; res["control holds"] = bool(.47 <= b["value"] <= .53 and b["range_90"][0] <= .5 <= b["range_90"][1]); OUT.write_text(json.dumps(res, indent=1) + "\n"); print(json.dumps(res, indent=1))


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
