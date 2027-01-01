"""Task AL (35): can the words alone tell real pages from AI pages?   Method: docs/v18_words_plan.md

python scripts/v18_words.py check FILE.json           FILE: [{"id": "p1", "side": "real" or "ai", "lines": ["...", ...], "twin": 17 (optional)}, ...]. Ends with 1 above 0.60
python scripts/v18_words.py plan REAL.json OWN.json SHARE OUT.json [SEED]    what the pasted pages have to write: twins of the real pages, and own texts for the rest
python scripts/v18_words.py trial                     -> results/v18_words.json"""
import json, re, sys
from pathlib import Path

import numpy as np

HIGHEST, BITS, SIZES = .60, 16, ("page", "line", "three words")


def marks(text):
    """Words, pairs of words, and groups of 1 to 3 letters, as numbers."""
    import zlib
    w = re.findall(r"\w+|[^\w\s]", text.lower()); t = " " + re.sub(r"\s+", " ", text) + " "; f = ["w" + a for a in w] + ["p" + a + " " + b for a, b in zip(w, w[1:])] + ["c" + t[i:i + n] for n in (1, 2, 3) for i in range(len(t) - n + 1)]
    return np.unique([zlib.crc32(a.encode()) & (1 << BITS) - 1 for a in f])


def pieces(page, size):
    if size == "page": return ["\n".join(page["lines"])]
    if size == "line": return [l for l in page["lines"] if l.strip()]
    return [" ".join(w[i:i + 3]) for w in (l.split() for l in page["lines"]) for i in range(0, max(len(w) - 2, 1), 2) if w]


def auc(y, s):
    """Area under the curve; equal scores count half."""
    from scipy.stats import rankdata
    r = rankdata(s); a, b = int((y == 1).sum()), int((y == 0).sum()); return float((r[y == 1].sum() - a * (a + 1) / 2) / (a * b))


def read(X, y, part, parts=5):
    """Scores of the two readers, each page judged by readers that did not see it (or its twin)."""
    from scipy import sparse
    n = len(X); M = sparse.csr_matrix((np.ones(sum(map(len, X)), np.float32), np.concatenate(X), np.cumsum([0] + [len(x) for x in X])), (n, 1 << BITS)); out = np.zeros((2, n))
    for k in range(parts):
        a, b = part != k, part == k
        if not b.any() or len(set(y[a])) < 2: continue
        A, t = M[a], y[a]; one, zero = (np.asarray(A[t == v].sum(0)).ravel() + .5 for v in (1, 0)); nb = np.log(one / ((t == 1).sum() + 1)) - np.log(zero / ((t == 0).sum() + 1)); size = np.maximum(np.asarray(M[b].sum(1)).ravel(), 1); out[0, b] = M[b] @ nb / size
        use = np.asarray(A.sum(0)).ravel() > 1; S = sparse.diags(1 / np.sqrt(np.maximum(np.asarray(A.sum(1)).ravel(), 1))) @ A[:, use]; w, c, m = np.zeros(S.shape[1]), 0., np.zeros(S.shape[1]); weight = np.where(t == 1, .5 / (t == 1).mean(), .5 / (t == 0).mean())
        for _ in range(300): e = weight * (1 / (1 + np.exp(-(S @ w + c))) - t) / len(t); m = .9 * m + S.T @ e + 1e-4 * w; w -= 4 * m; c -= 4 * e.sum()
        out[1, b] = (M[b][:, use] @ w) / np.sqrt(size) + c
    return out


def check(pages, seed=0, draws=200):
    """{size: value of the better reader, 90% range over pages}, and whether all are at most 0.60."""
    r = np.random.default_rng(seed); group = np.array([f"t{p['twin']}" if p.get("twin") is not None else f"p{i}" for i, p in enumerate(pages)]); names = sorted(set(group)); lot = dict(zip(names, r.permutation(len(names)) % 5)); res = {}
    for size in SIZES:
        T = [(i, t) for i, p in enumerate(pages) for t in pieces(p, size)]; of = np.array([i for i, _ in T]); y = np.array([pages[i]["side"] == "ai" for i in of]).astype(int); S = read([marks(t) for _, t in T], y, np.array([lot[group[i]] for i in of])); v = [auc(y, s) for s in S]; best = int(np.argmax(np.abs(np.array(v) - .5))); rows = [np.flatnonzero(of == i) for i in range(len(pages))]; d = []
        for _ in range(draws): k = np.concatenate([rows[i] for i in r.integers(0, len(pages), len(pages))]); d.append(auc(y[k], S[best][k]) if 0 < y[k].sum() < len(k) else .5)
        res[size] = {"value": round(v[best], 3), "range_90": np.percentile(d, (5, 95)).round(3).tolist(), "reader": ("naive Bayes", "logistic")[best]}
    res["passes"] = all(res[s]["value"] <= HIGHEST for s in SIZES); return res


def plan(real, own, share, seed=0):
    """One pasted page for every real page: `share` of them are twins (the same lines), the rest write own texts. Twins are spread evenly over the real texts."""
    r = np.random.default_rng(seed); n = len(real); key = [re.sub(r"\W", "", "".join(p["lines"])).lower()[:12] for p in real]; order = sorted(range(n), key=lambda i: (key[i], r.random())); twin = {order[int(j)] for j in np.floor((np.arange(round(share * n)) + r.random()) * n / max(round(share * n), 1)).clip(0, n - 1)}; rest = [own[i % len(own)] for i in r.permutation(max(n, len(own)))]
    return [{"id": f"a{i}", "side": "ai", "twin": i, "lines": list(p["lines"])} if i in twin else {"id": f"a{i}", "side": "ai", "lines": list(rest[i]["lines"])} for i, p in enumerate(real)], [{**p, "side": "real", "twin": i} for i, p in enumerate(real)]


def example(seed):
    """200 real pages with four open texts, line breaks as they fall, and the 73 own texts of the bank."""
    from v18_letters_make import TEXTS
    T = [TEXTS[0], TEXTS[1], "The early bird may get the worm, but the second mouse gets the cheese.", "We, the People of the United States, in order to form a more perfect Union, establish Justice, insure domestic Tranquility, provide for the common Defense, promote the general Welfare, and secure the Blessings of Liberty to ourselves and our posterity, do ordain and establish this CONSTITUTION for the United States of America."]
    r = np.random.default_rng([35, seed]); real = []
    for i in range(200):
        out, cur, width = [], "", r.integers(28, 52)
        for w in T[i % 4].split():
            if cur and len(cur) + 1 + len(w) > width + r.integers(-4, 5): out.append(cur); cur = w
            else: cur = (cur + " " + w).strip()
        real.append({"id": f"r{i}", "lines": (out + [cur]) * (3 if i % 4 == 2 else 1)})
    X = [x for x in json.loads(Path("data/v18_student_texts.json").read_text(encoding="utf-8")) if x["language"] == "en"]; return real, [{"lines": X[i]["text"].split("\n")} for i in r.permutation(len(X))[:73]]


def trial():
    from multiprocessing import Pool
    J = [(s, d, how) for how in ("pages", "lines") for s in (0., .2, .4, .6, .7, .8, .9, 1.) for d in range(5)] + [(1., d, "one word in ten lines") for d in range(5)]
    with Pool(4) as p: R = p.map(one, J)
    res = {"formula": {str(s): 1 - s / 2 for s in (0., .2, .4, .6, .7, .8, .9, 1.)}}
    for how in dict.fromkeys(j[2] for j in J): res[how] = {str(s): {k: [round(float(np.mean([r[k] for j, r in zip(J, R) if j[0] == s and j[2] == how])), 3), round(max(r[k] for j, r in zip(J, R) if j[0] == s and j[2] == how), 3)] for k in SIZES} for s in dict.fromkeys(j[0] for j in J if j[2] == how)}
    Path("results/v18_words.json").write_text(json.dumps(res, indent=1) + "\n"); print(json.dumps(res, indent=1))


def one(j):
    s, d, how = j; real, own = example(d); r = np.random.default_rng([36, d]); ai, real = plan(real, own, s if how == "pages" else 1., d)
    if how == "lines":          # every pasted page mixes: a share s of its lines from its twin, the others from an own text
        for p in ai: o = own[r.integers(len(own))]["lines"]; p["lines"] = [l if r.random() < s else o[i % len(o)] for i, l in enumerate(p["lines"])]
    if how.startswith("one word"):
        for p in ai: p["lines"] = [l + " homework" if r.random() < .1 else l for l in p["lines"]]
    c = check(real + ai, d, 2); return {k: c[k]["value"] for k in SIZES}


if __name__ == "__main__":
    a = sys.argv[1:]; load = lambda f: json.loads(Path(f).read_text(encoding="utf-8"))
    if a[0] == "check": v = check(load(a[1])); print(json.dumps(v, indent=1)); sys.exit(not v["passes"])
    if a[0] == "plan": ai, real = plan(load(a[1]), load(a[2]), float(a[3]), int(a[5]) if len(a) > 5 else 0); Path(a[4]).write_text(json.dumps(real + ai, ensure_ascii=False, indent=1), encoding="utf-8"); print(sum("twin" in p for p in ai), "twins,", sum("twin" not in p for p in ai), "own texts")
    if a[0] == "trial": trial()
