"""Task 47: the mix with the facts of January 2.   Plan: docs/v18_mix_3_plan.md      python scripts/v18_mix_3.py HUMAN_TEXTS.json NONSENSE_TEXTS.json -> results/v18_mix_3.json"""
import json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
import v18_mix as M  # noqa: E402
import v18_words as W  # noqa: E402

DRAWS, TRIES, N, PAGES = 96000, 10, 300, {"F2 old": 643, "F2 new": 170, "F3": 140, "F4": 120, "ASAP": 350}
PANDA = 185 / 350          # of the ASAP pages; the others are about "invasive"


def sides(x, home, new, invasive=0.):
    """x: ASAP share of the real draws; home: homework share of the AI draws; new: share of the 170 new pages in F2's 20%; invasive: AI answers on that topic."""
    p = .2 * new; ai = {"H": home, "P": p, "V": invasive}; ai["G"] = 1 - sum(ai.values()); real = {"P": x * PANDA, "V": x * (1 - PANDA)}; real["G"] = 1 - sum(real.values()); return {k: v for k, v in ai.items() if v > 1e-9}, {k: v for k, v in real.items() if v > 1e-9}


LIKE, HALF = 170 / 813, .5
MIXES = {**{f"F3 and F4 homework, ASAP {x:.0%}": (x, .4, LIKE, 0.) for x in (0., .04, .08, .10, .15)}, **{f"only F3 homework, ASAP {x:.0%}": (x, .2, LIKE, 0.) for x in (0., .04, .08, .10, .15)}, "only F3 homework, ASAP 15%, new pages half of F2": (.15, .2, HALF, 0.), "only F3 homework, ASAP 15%, new pages half of F2, 'invasive' answers by AI 7%": (.15, .2, HALF, .07),
         "homework 13%, ASAP 15%, new pages half of F2": (.15, .13, HALF, 0.), "homework 13%, ASAP 15%, new pages half of F2, 'invasive' by AI 7%": (.15, .13, HALF, .07), "homework 5%, ASAP 15%, new pages half of F2, 'invasive' by AI 7%": (.15, .05, HALF, .07), "no homework, ASAP 8%, new pages like the others": (.08, 0., LIKE, 0.)}


def pool(f):
    H = json.loads(Path(f).read_text(encoding="utf-8")); s = lambda *w: [x["text"] for x in H if any(k in x["source"].lower() for k in w)]; P = s("economics", "notes 06"); V = s("anatomy", "biology", "microbio", "bio-notes", "notes 07"); notes = [x["text"] for x in H if x["source"].startswith("student notes") and x["text"] not in P + V]; return P, V, notes, [x["text"] for x in H if x["genre"] == "ordinary"]


def one(job):
    import v18_nonsense as X
    name, d, f, g = job; ai, real = sides(*MIXES[name]); r = np.random.default_rng([47, d]); mix = lambda T: [T[i] for i in r.permutation(len(T))]; P, V, notes, usual = map(mix, pool(f)); bank = mix([x["text"] for x in json.loads(Path("data/v18_student_texts.json").read_text(encoding="utf-8")) if x["split"] == "train" and x["language"] == "en"]); D = json.loads(Path(g).read_text()); D["bad"] = set(D["known"]) | {a for v in D["human"].values() for a in v}
    def wrap(t): v, k = t.split(), int(r.integers(5, 10)); return [" ".join(v[i:i + k]) for i in range(0, len(v), k)]
    half = {"P": (P[::2], P[1::2]), "V": (V[::2], V[1::2])}; out, at = [], 0
    for side, shares in (("real", real), ("ai", ai)):
        for k, s in shares.items():
            for i in range(round(s * N)):
                if k == "G": t = usual[at]; at += 1
                elif k == "H": t = bank[i % len(bank)].replace("\n", " ")
                else: T = half[k][side == "ai"]; t = T[i % len(T)]; t = X.spoil(t, "nonsense", .3, r, D)[0] if side == "ai" else t          # other answers on the same topic, with words that do not exist
                out.append({"id": f"{side}{k}{i}", "side": side, "lines": [x for x in map(M.even, wrap(t)) if x]})
    c = W.check(out, d, 2)
    # a reader that has learned the whole list: does it point at real homework that is on neither side?
    a, b = [wrap(M.even(t)) for t in notes[:150]], [wrap(M.even(t)) for t in usual[at:at + 150]]; T = [("\n".join(p["lines"]), p["side"] == "ai", 1) for p in out] + [("\n".join(t), 1, 0) for t in a] + [("\n".join(t), 0, 0) for t in b]; S = W.read([W.marks(t) for t, _, _ in T], np.array([int(y) for _, y, _ in T]), np.array([p for _, _, p in T]), parts=1)[:, len(out):]; y = np.array([1] * len(a) + [0] * len(b)); return [*[c[s]["value"] for s in W.SIZES], float(np.mean([W.auc(y, s) for s in S]))]


if __name__ == "__main__":
    J = [(m, d, *sys.argv[1:3]) for m in MIXES for d in range(TRIES)]
    with Pool(1) as p: O = p.map(one, J, chunksize=2)
    res = {}
    for m, v in MIXES.items():
        ai, real = sides(*v); o = np.array([q for j, q in zip(J, O) if j[0] == m]); w = o[:, :3].mean(0); x, home, new, inv = v; draws = {"new F2 page": round(ai.get("P", 0) * DRAWS / 170), "ASAP page": round(x * DRAWS / 350), "F3 homework page": round(min(home, .2) * DRAWS / 140)}
        res[m] = {"best possible": round(M.best(ai, real), 3), **{s: round(float(a), 3) for s, a in zip(W.SIZES, w)}, "tries over 0.60": int((o[:, :3].max(1) > .6).sum()), "holds": bool(w.max() <= .6 and (o[:, :3].max(1) > .6).sum() <= 2), "real homework above ordinary real pages": round(float(o[:, 3].mean()), 3), "draws of a page": draws}; print(m, list(res[m].values()), flush=True)
    Path("results/v18_mix_3.json").write_text(json.dumps(res, indent=1) + "\n")
