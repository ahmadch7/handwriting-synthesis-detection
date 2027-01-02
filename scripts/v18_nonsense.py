"""Task 45: does the line reader learn "a word that does not exist = AI"?   Rule: docs/v18_nonsense_plan.md. The bench is scripts/v18_words_or_strokes.py.

python scripts/v18_nonsense.py texts HUMAN_TEXTS.json CODESPELL_DICTIONARY.txt
python scripts/v18_nonsense.py draw UJIPENCHARS2.txt [WORKERS]
python scripts/v18_nonsense.py train RUN SEED [THREADS]           RUN: letters melted learner
python scripts/v18_nonsense.py judge                              -> results/v18_nonsense.json"""
import json, re, sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
import v18_words_or_strokes as Q  # noqa: E402

DIR, OUT = Path("outputs/v18/nonsense"), Path("results/v18_nonsense.json"); Q.DIR = DIR
RUNS = {"letters": (("clean", 0.), ("nonsense", .3)), "melted": (("clean", 0.), ("melted", .3)), "learner": (("human", .3), ("nonsense", .3))}          # real side, AI side
VERSIONS = (("clean", 0.), ("human", .1), ("human", .3), ("nonsense", .1), ("nonsense", .2), ("nonsense", .3), ("nonsense", .6), ("melted", .3)); LEARN, JUDGE, PAIRS, LINES_JUDGE = 400, 150, 12000, 1800
NEAR = {a: b for a, b in zip("abcdefghijklmnopqrstuvwxyz", ["eou", "dhl", "eo", "bcl", "aoc", "tl", "qyj", "bnk", "lj", "iy", "hx", "iht", "nw", "mur", "ace", "qb", "pg", "nv", "zc", "fl", "vn", "uw", "vm", "yz", "gv", "sx"])}


def texts(human, words):
    r = np.random.default_rng(45); H = json.loads(Path(human).read_text(encoding="utf-8")); who = lambda x: x["source"] if x["source"].startswith("student notes") else x["author_or_doc"]; names = sorted({who(x) for x in H}); lot = {n: i for i, n in enumerate(r.permutation(names))}; H = sorted((H[i] for i in r.permutation(len(H))), key=lambda x: lot[who(x)])
    def take(rows, n): out = [x["text"] for x in rows]; return [out[i] for i in r.permutation(len(out))[:n]]
    judge, n = [], 0
    for x in H:
        if n >= 1.3 * JUDGE and who(x) != who(judge[-1]): break
        judge.append(x); n += 1
    T = {"learn": take(H[len(judge):], LEARN), "judge": take(judge, JUDGE)}; M = {}
    for l in Path(words).read_text(encoding="utf-8").splitlines():
        a, b = l.strip().split("->", 1); b = b.split(",")[0].strip()
        if (a + b).isascii() and a.isalpha() and b.isalpha() and len(b) >= 4: M.setdefault(b, []).append(a)
    known = sorted({w.lower() for x in H for w in re.findall(r"[A-Za-z]+", x["text"])}); DIR.mkdir(parents=True, exist_ok=True); (DIR / "texts.json").write_text(json.dumps({"texts": T, "human": {k: M[k] for k in known if k in M}, "known": known}, ensure_ascii=False)); print({k: len(v) for k, v in T.items()}, sum(k in M for k in known), "words with a human mistake of", sum(len(k) >= 4 for k in known))


def like(a, b): return b.upper() if a.isupper() and len(a) > 1 else b[:1].upper() + b[1:] if a[:1].isupper() else b


def nonsense(w, r, known):
    """A word as image tools write it: one to three mistakes, no longer a word and no known human mistake."""
    for _ in range(50):
        s = list(w.lower())
        for _ in range(int(r.choice([1, 2, 3], p=[.45, .35, .2]))):
            i = int(r.integers(1, len(s))) if len(s) > 1 else 0; k = r.choice(["double", "swap", "replace", "drop", "add", "end"], p=[.17, .17, .26, .17, .13, .10])
            if k == "double": s.insert(i, s[i])
            elif k == "swap" and i + 1 < len(s): s[i], s[i + 1] = s[i + 1], s[i]
            elif k == "replace": s[i] = str(r.choice(list(NEAR.get(s[i], "aeo")))) if r.random() < .6 else str(r.choice(list("abcdefghilmnoprstuwy")))
            elif k == "drop" and len(s) > 3: s.pop(i)
            elif k == "add": s.insert(i, str(r.choice(list("aeilnrstu"))))
            elif k == "end" and len(s) > 4: s[-2:] = list(str(r.choice(["el", "al", "us", "ine", "ul", "ata", "ore", "ile"])))
        v = "".join(s)
        if v not in known and v != w.lower(): return like(w, v)
    return w


def spoil(line, kind, share, r, D):
    """(line with mistakes, which characters belong to a wrong word). The share counts words of 4 letters and more; chance rounds it."""
    if kind == "clean" or not share: return line, [False] * len(line)
    parts = re.split(r"([A-Za-z]+)", line); at = [i for i, p in enumerate(parts) if p.isalpha() and len(p) >= 4 and (kind != "human" or p.lower() in D["human"])]; every = sum(p.isalpha() and len(p) >= 4 for p in parts); n = share * every; n = min(int(n) + (r.random() < n % 1), len(at)); wrong = set(r.choice(at, n, replace=False).tolist()) if n else set(); out, mark = "", []
    for i, p in enumerate(parts):
        q = p if i not in wrong else like(p, str(r.choice(D["human"][p.lower()]))) if kind == "human" else nonsense(p, r, D["bad"]); out += q; mark += [i in wrong] * len(q)
    return out, mark


def melt(hand, line, mark, st, r):
    """The line with two or three neighbouring letters of every wrong word run into each other: drawn closer and bent."""
    g = Q.line(hand, line, st, r)
    if not any(mark): return g
    x = g.shape[1] / len(line); i = 0; f = g.astype(np.float32)
    while i < len(mark):
        if not mark[i]: i += 1; continue
        j = i
        while j < len(mark) and mark[j]: j += 1
        c = (i + r.uniform(.25, .75) * (j - i)) * x; w = r.uniform(1.6, 2.8) * x; h, n = g.shape; yy, xx = np.mgrid[0:h, 0:n].astype(np.float32); near = np.exp(-(((xx - c) / (w / 2)) ** 4)).astype(np.float32); d = [cv2.GaussianBlur(r.normal(0, 1, (h, n)).astype(np.float32), (0, 0), 5) for _ in (0, 1)]; d = [q / (q.std() + 1e-6) * r.uniform(2., 4.) for q in d]
        bent = cv2.remap(f, xx + near * (d[0] + (c - xx) * -.25), yy + near * d[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); f = f * (1 - near) + near * bent; i = j          # bent, not smeared: blur would be a trace of its own
    return np.clip(f, 0, 255).astype(np.uint8)


def cell(job):
    name, path, n, block = job; f = DIR / "pictures" / f"{name}_{block}.npz"
    if f.exists(): return
    cv2.setNumThreads(1); U, new, test = Q.hands(path); D = json.loads((DIR / "texts.json").read_text()); D["bad"] = set(D["known"]) | {a for v in D["human"].values() for a in v}; part = "judge" if name == "judge" else "learn"; r = np.random.default_rng(Q.num("45", name, block)); b = np.random.default_rng(Q.num("45", part, "broken")); L = [(i, l) for i, t in enumerate(D["texts"][part]) for l in Q.broken(Q.form(t, "written"), b)]; H = test if part == "judge" else new; X, M = [], []
    for _ in range(n):
        h = H[r.integers(len(H))]; i, l = L[r.integers(len(L))]
        for k, (kind, share) in enumerate(VERSIONS if part == "judge" else RUNS[name]):
            t, mark = spoil(l, kind, share, r, D); g = melt(U[h], t, mark, Q.style(r), r) if kind == "melted" else Q.line(U[h], t, Q.style(r), r); X.append(g); M.append({"text": "T", "number": i, "hand": h, "line": t, "version": f"{kind} {share:g}", "label": k if part == "learn" else 0})
    f.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(f, strip=np.hstack(X), width=np.array([x.shape[1] for x in X]), meta=json.dumps(M))


def draw(path, workers=3):
    J = [(k, path, PAIRS // 24, b) for k in RUNS for b in range(24)] + [("judge", path, LINES_JUDGE // 12, b) for b in range(12)]
    with Pool(int(workers)) as p: [print(i + 1, "of", len(J), flush=True) for i, _ in enumerate(p.imap_unordered(cell, J)) if i % 20 == 19]


def train(run, seed, threads=3):
    """The very training of task 41, with these pictures."""
    for b in range(24):          # Q.train looks for learn_RUN and judge_RUN
        a, c = DIR / "pictures" / f"learn_{run}_{b}.npz", DIR / "pictures" / f"{run}_{b}.npz"
        if not a.exists(): a.symlink_to(c.name)
    for b in range(12):
        a = DIR / "pictures" / f"judge_{run}_{b}.npz"
        if not a.exists(): a.symlink_to(f"judge_{b}.npz")
    Q.train(run, seed, threads)


def judge():
    """Same lines, two versions: the value is how often the second stands above the first, ranges over texts and hands."""
    assert not OUT.exists(), "judged already"
    _, M = Q.load("judge_letters"); res = {}; v = np.array([m["version"] for m in M])
    def against(S, a, b, draws=1000):
        k = (v == a) | (v == b); N = [{"text": "A" if m["version"] == b else "B", "number": m["number"], "hand": m["hand"], "label": int(m["version"] == b)} for m, q in zip(M, k) if q]; return paired(np.asarray(S)[:, k], N, draws)
    names = [f"{k} {s:g}" for k, s in VERSIONS]
    for run, ((ra, rs), (aa, as_)) in RUNS.items():
        G = [json.loads((DIR / "scores" / f"{run}_{s}.json").read_text()) for s in Q.SEEDS]; S = np.array([g["scores"][f"judge_{run}|end"] for g in G]); own = against(S, f"{ra} {rs:g}", f"{aa} {as_:g}"); res[run] = {"its own question": own, "reading": {"uses wording": "learns it", "hardly uses it": "hardly"}.get(Q.reading(own), "open"), "half the training": against(np.array([g["scores"][f"judge_{run}|half"] for g in G]), f"{ra} {rs:g}", f"{aa} {as_:g}", 200), "against clean lines": {n: against(S, "clean 0", n, 400) for n in names[1:]}, "loss, start and end": [[g["loss"][0], g["loss"][-1]] for g in G]}
    low = lambda run: [s for s in (.1, .2, .3, .6) if res[run]["against clean lines"][f"nonsense {s:g}"]["value"] < .55]; res["decisions"] = {"nonsense is a shortcut": any(res[r]["reading"] == "learns it" for r in ("letters", "melted")), "real students are in danger": any(res[r]["against clean lines"]["human 0.3"]["range_90"][0] > .55 for r in ("letters", "melted")), "human mistakes on the real side are a remedy": res["learner"]["reading"] != "learns it", "highest share of nonsense words under 0.55": {r: max(low(r), default=0) for r in ("letters", "melted")}}
    OUT.write_text(json.dumps(res, indent=1) + "\n"); print(json.dumps(res, indent=1))


def paired(S, M, draws, seed=0):
    """As ranged() of task 41, but a text and its changed twin are drawn together."""
    y = np.array([m["label"] for m in M]); t = np.unique([m["number"] for m in M], return_inverse=True); h = np.unique([m["hand"] for m in M], return_inverse=True); r = np.random.default_rng(seed); each = [Q.area(s, y, np.ones(len(y))) for s in S]; d = []
    for _ in range(draws): w = (np.bincount(r.integers(0, len(t[0]), len(t[0])), minlength=len(t[0]))[t[1]] * np.bincount(r.integers(0, len(h[0]), len(h[0])), minlength=len(h[0]))[h[1]]).astype(float); d.append(np.mean([Q.area(s, y, w) for s in S]))
    return {"value": round(float(np.mean(each)), 3), "range_90": np.percentile(d, (5, 95)).round(3).tolist(), "each seed": [round(e, 3) for e in each]}


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
