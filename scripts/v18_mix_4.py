"""Task 49: the mix with the facts of the evening of January 1.   Plan: docs/v18_mix_4_plan.md      python scripts/v18_mix_4.py HUMAN_TEXTS.json NONSENSE_TEXTS.json -> results/v18_mix_4.json"""
import json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
import v18_mix as M  # noqa: E402
import v18_mix_3 as T  # noqa: E402
import v18_words as W  # noqa: E402

DRAWS, TRIES, N, ASAP, NOTES, HANDS = 96000, 10, 300, 350, 734, .10
HOME, REAL = (.20, .10, .05, .025, 0.), (0., .07, .10, .15, .20, .25, .30, .35)
SCIENCE = ("statistics", "physics", "notes 02", "notes 03", "notes 05", "notes 08", "notes 11")          # statistics, physics, computer science, mathematics


def sides(h, x):
    a = x * ASAP / (ASAP + NOTES); ai = {"H": h, "P": HANDS, "G": 1 - h - HANDS}; real = {"P": a * T.PANDA, "V": a * (1 - T.PANDA), "U": x * NOTES / (ASAP + NOTES), "G": 1 - x}; return {k: v for k, v in ai.items() if v > 1e-9}, {k: v for k, v in real.items() if v > 1e-9}


def one(job):
    import v18_nonsense as X
    h, x, d, f, g = job; ai, real = sides(h, x); r = np.random.default_rng([49, d]); mix = lambda Q: [Q[i] for i in r.permutation(len(Q))]; all_ = json.loads(Path(f).read_text(encoding="utf-8")); P, V, _, usual = map(mix, T.pool(f)); S = mix([q["text"] for q in all_ if any(s in q["source"].lower() for s in SCIENCE)]); U, like = S[::2], S[1::2]; used = set(P + V + S); other = mix([q["text"] for q in all_ if q["genre"] == "study" and q["text"] not in used]); bank = mix([q["text"] for q in json.loads(Path("data/v18_student_texts.json").read_text(encoding="utf-8")) if q["split"] == "train" and q["language"] == "en"]); D = json.loads(Path(g).read_text()); D["bad"] = set(D["known"]) | {a for v in D["human"].values() for a in v}
    def wrap(t): v, k = t.split(), int(r.integers(5, 10)); return [" ".join(v[i:i + k]) for i in range(0, len(v), k)]
    out, at = [], 0
    for side, shares in (("real", real), ("ai", ai)):
        for k, s in shares.items():
            for i in range(round(s * N)):
                if k == "G": t = usual[at]; at += 1
                elif k == "H": t = bank[i % len(bank)].replace("\n", " ")
                elif k == "P": t = P[side == "ai"::2]; t = t[i % len(t)]; t = X.spoil(t, "nonsense", .3, r, D)[0] if side == "ai" else t
                else: t = (V if k == "V" else U); t = t[i % len(t)]
                out.append({"id": f"{side}{k}{i}", "side": side, "lines": [q for q in map(M.even, wrap(t)) if q]})
    c = W.check(out, d, 2); new = [["\n".join(wrap(M.even(t))) for t in Q] for Q in (like[:100], other[:100], usual[at:at + 60])]; L = [("\n".join(p["lines"]), p["side"] == "ai", 1) for p in out] + [(t, 0, 0) for Q in new for t in Q]; S_ = W.read([W.marks(t) for t, _, _ in L], np.array([int(y) for _, y, _ in L]), np.array([p for _, _, p in L]), parts=1)[:, len(out):]; n = np.cumsum([0, *map(len, new)]); part = lambda s, i: s[n[i]:n[i + 1]]
    return [*[c[s]["value"] for s in W.SIZES], *[float(np.mean([W.auc(np.r_[np.ones(n[i + 1] - n[i]), np.zeros(n[3] - n[2])].astype(int), np.r_[part(s, i), part(s, 2)]) for s in S_])) for i in (0, 1)]]


if __name__ == "__main__":
    J = [(h, x, d, *sys.argv[1:3]) for h in HOME for x in REAL for d in range(TRIES)]
    with Pool(1) as p: O = p.map(one, J, chunksize=4)
    res = {}
    for h in HOME:
        for x in REAL:
            o = np.array([q for j, q in zip(J, O) if j[:2] == (h, x)]); w = o[:, :3].mean(0); over = int((o[:, :3].max(1) > .6).sum()); k = f"homework {h:.1%} of the AI draws, student pages {x:.0%} of the real draws"
            res[k] = {"best possible": round(M.best(*sides(h, x)), 3), **{s: round(float(a), 3) for s, a in zip(W.SIZES, w)}, "tries over 0.60": over, "holds": bool(w.max() <= .6 and over <= 2), "real homework like the notes, above ordinary": round(float(o[:, 3].mean()), 3), "real homework in other subjects, above ordinary": round(float(o[:, 4].mean()), 3), "draws of a page: homework, student page": [round(h * DRAWS / 140), round(x * DRAWS / (ASAP + NOTES))]}; print(k, list(res[k].values()), flush=True)
    Path("results/v18_mix_4.json").write_text(json.dumps(res, indent=1) + "\n")
