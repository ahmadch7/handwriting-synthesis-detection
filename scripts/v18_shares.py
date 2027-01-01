"""Task AH (31): which shares and rounds can be kept with the pages there are?   Rules: docs/v18_shares_plan.md      -> results/v18_shares.json

python scripts/v18_shares.py count          the calculation
python scripts/v18_shares.py trial          few pages often against many pages rarely (needs the blur trial's files)
python scripts/v18_shares.py shares         a small family beside a big one: equal shares against shares by pages"""
import json, sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
OUT, DRAWS, CAP = Path("results/v18_shares.json"), 96000, .30          # draws of the AI side in the whole training; no family above 30%
NOW = {"F1": (239, 1733), "F2": (643, 4635), "F3": (183, 1350), "F4": (120, 896), "F5": (3650, 26707)}          # pages, usable lines a round at 8 a page; F3 with the pages already ordered; F5's pages from its lines
SECONDS = {"F1 by Z-Image": 34, "F1 by FLUX.1": 130, "F2": 10, "F3": 75, "F4": 160}


def equal(F): return {k: 1 / len(F) for k in F}


def capped(F, cap=CAP):
    """Everybody gives in proportion to what there is, nobody above the cap; what the big ones may not give goes to the small ones."""
    s, big = {}, set()
    while True:
        rest = {k: v[1] for k, v in F.items() if k not in big}; left = 1 - cap * len(big); t = sum(rest.values()); s = {k: cap for k in big} | {k: left * v / t for k, v in rest.items()}; over = {k for k, v in s.items() if v > cap + 1e-9}
        if not over or len(F) * cap < 1: return s
        big |= over


def levelled(F, page=None, cap=CAP):
    """Third way: shares as equal as they can be while no page is drawn more than `page` times; what a small family cannot give, the others share equally, up to the cap."""
    s = {k: 0. for k in F}; room = {k: min(cap, F[k][0] * page / DRAWS) for k in F}; left = 1.
    while left > 1e-9:
        free = [k for k in F if room[k] - s[k] > 1e-12]
        if not free: return None          # not enough pages for this limit
        step = min(left / len(free), min(room[k] - s[k] for k in free)); s = {k: v + step * (k in free) for k, v in s.items()}; left -= step * len(free)
    return s


def per_page(F, s, draws=DRAWS): return {k: round(draws * s[k] / F[k][0], 1) for k in F}


def count():
    res = {"today": {"run A, own tools (763 pages)": round(32000 / 763, 1), "run B, own tool (119 pages)": round(32000 / 119, 1)}}
    for name, way in (("A equal shares", equal), ("B small ones give all, cap 30%", capped), ("C level, no page more than 80 times", lambda F: levelled(F, 80)), ("C level, no page more than 120 times", lambda F: levelled(F, 120))):
        s = way(NOW); q = {"shares": {k: round(v, 3) for k, v in s.items()} if s else None}
        if s:
            p = per_page(NOW, s); q |= {"draws of one page": p, "draws of one line (22 a page)": {k: round(v / 22, 1) for k, v in p.items()}, "lines a round at 8 a page, both sides": round(2 * min(NOW[k][1] / s[k] for k in s)), "rounds": round(DRAWS / min(NOW[k][1] / s[k] for k in s), 1)}; out = {}
            for gone in NOW:
                G = {k: v for k, v in NOW.items() if k != gone}; t = way(G); out[gone] = {"shared out again": {k: round(per_page(G, t)[k] / p[k], 2) for k in G} if t else "impossible", "same draws, AI side weighted by": round(1 / (1 - s[gone]), 2)}
            q["one family left out: draws of a page against the full run"] = out; v = [x for o in out.values() if isinstance(o["shared out again"], dict) for x in o["shared out again"].values()]; q["worst change when shared out again"] = [min(v), max(v)] if v else "impossible"
        res[name] = q
    gain = {}          # an hour of drawing: how many draws of one page does the most repeated family lose, and how much does the smallest "share times pages" grow?
    base = per_page(NOW, equal(NOW))
    for k, sec in SECONDS.items(): f = k.split()[0]; n = 3600 / sec; gain[k] = {"pages an hour": round(n, 1), "equal shares: draws of one of its pages, now and after": [base[f], round(DRAWS / 5 / (NOW[f][0] + n), 1)]}
    res["one hour of drawing"] = gain; need = {k: max(0, round(DRAWS / 5 / 80 - v[0])) for k, v in NOW.items()}; res["pages missing for EQUAL shares with no page drawn more than 80 times"] = need; res["hours for that"] = {"F4 by Mage-Flow": round(need["F4"] * 160 / 3600, 1), "F3 by Qwen": round(need["F3"] * 75 / 3600, 1), "F1 by Z-Image": round(need["F1"] * 34 / 3600, 1), "F1 by FLUX.1": round(need["F1"] * 130 / 3600, 1)}
    old = json.loads(OUT.read_text()) if OUT.exists() else {}; OUT.write_text(json.dumps(old | {"count": res}, indent=1) + "\n"); print(json.dumps(res, indent=1)); return res


def one(job):
    """One small reader with the artificial side cut down to n pages."""
    import torch
    torch.set_num_threads(1); import v18_blur_trial as T
    n, sd = job; z = np.load(T.store("control", sd)); B = T.batches("control", sd); key = np.array([q[3]["key"] for s in range(T.STEPS) for q in B.draw.batch(s)]); y = z["y"]; ai = sorted(set(key[y == 1])); r = np.random.default_rng([31, n, sd]); keep = set(ai if n >= len(ai) else [ai[i] for i in r.permutation(len(ai))[:n]]); mine = np.flatnonzero((y == 1) & np.isin(key, list(keep))); pick = np.concatenate([np.flatnonzero(y == 0), mine if len(mine) == (y == 1).sum() else r.choice(mine, int((y == 1).sum()))])
    f = Path(f"outputs/v18/blur_trial/features/few_{n}_{sd}.npz"); np.savez(f, F=z["F"][pick], y=y[pick], k=z["k"][pick]); real = T.store; T.store = lambda *a, **k: f
    try: h = T.head("control", sd)
    finally: T.store = real
    s = T.pages_of(lambda p: h(np.load(p)["F"])); f.unlink(); return s, len(mine)


def trial():
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    import v18_blur_trial as T
    N, J = (20, 50, 100, 200, 400), None; J = [(n, s) for n in N for s in T.SEEDS]; who = [f.stem for f in sorted((T.DIR / "test_features").glob("*.npz"))]; P = T.people(); A, B = (np.array([i for i, w in enumerate(who) if w in P[k]]) for k in ("limit", "test"))
    with ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("spawn")) as ex: R = dict(zip(J, ex.map(one, J)))
    def caught(n, a, b): M = T.numbers([R[n, s][0] for s in T.SEEDS], a, b, "chat"); return np.array([M["pasted", "all", 0.], M["copy", "all", 0.]])
    r = np.random.default_rng(0); D = [(r.choice(A, len(A)), r.choice(B, len(B))) for _ in range(300)]; res = {}
    for n in N: m = caught(n, A, B); gap = np.array([(caught(400, a, b) - caught(n, a, b)).mean() for a, b in D]) if n != 400 else None; res[f"{n} pages"] = {"different windows": int(np.mean([R[n, s][1] for s in T.SEEDS])), "pasted caught": round(float(m[0]), 3), "copies caught": round(float(m[1]), 3), "mean": round(float(m.mean()), 3), "less than with 400, 90% range": None if gap is None else [round(float((caught(400, A, B) - m).mean()), 3), *np.percentile(gap, (5, 95)).round(3).tolist()]}
    g = res["100 pages"]["less than with 400, 90% range"]; res["reading"] = "repeating hurts" if g[0] >= .05 and g[1] > 0 else "it does not matter" if g[0] < .02 and g[1] <= 0 <= g[2] else "open"; old = json.loads(OUT.read_text()) if OUT.exists() else {}; OUT.write_text(json.dumps(old | {"trial": res}, indent=1) + "\n"); print(json.dumps(res, indent=1))


def two(job):
    """One small reader: one kind cut down to 50 pages, with half or a fifth of the draws."""
    import torch
    torch.set_num_threads(1); import v18_blur_trial as T
    small, part, sd = job; z = np.load(T.store("control", sd)); B = T.batches("control", sd); Q = [q[3] for s in range(T.STEPS) for q in B.draw.batch(s)]; y = z["y"]; key, fam = np.array([q["key"] for q in Q]), np.array([q["family"].split()[0] for q in Q]); r = np.random.default_rng([32, small == "copy", sd]); total = int((y == 1).sum()); pick = [np.flatnonzero(y == 0)]
    for kind in ("copy", "pasted"):
        rows = np.flatnonzero((y == 1) & (fam == kind)); n = round(total * (part if kind == small else 1 - part))
        if kind == small: rows = rows[np.isin(key[rows], r.permutation(sorted(set(key[rows])))[:50])]
        pick.append(r.choice(rows, n, replace=n > len(rows)))
    pick = np.concatenate(pick); f = Path(f"outputs/v18/blur_trial/features/two_{small}_{part}_{sd}.npz"); np.savez(f, F=z["F"][pick], y=y[pick], k=z["k"][pick]); real = T.store; T.store = lambda *a, **k: f
    try: h = T.head("control", sd)
    finally: T.store = real
    s = T.pages_of(lambda p: h(np.load(p)["F"])); f.unlink(); return s


def shares():
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    import v18_blur_trial as T
    J = [(k, p, s) for k in ("copy", "pasted") for p in (.5, .2) for s in T.SEEDS]; who = [f.stem for f in sorted((T.DIR / "test_features").glob("*.npz"))]; P = T.people(); A, B = (np.array([i for i, w in enumerate(who) if w in P[k]]) for k in ("limit", "test"))
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn")) as ex: R = dict(zip(J, ex.map(two, J)))
    def caught(k, p, a, b): M = T.numbers([R[k, p, s] for s in T.SEEDS], a, b, "chat"); c, q = float(M["copy", "all", 0.]), float(M["pasted", "all", 0.]); return np.array([c, q] if k == "copy" else [q, c])          # small, big
    gap = lambda a, b: np.array([caught(k, .5, a, b) - caught(k, .2, a, b) for k in ("copy", "pasted")]); r = np.random.default_rng(0); D = np.array([gap(r.choice(A, len(A)), r.choice(B, len(B))) for _ in range(300)]); g = gap(A, B); rng = lambda x: np.percentile(x, (5, 95)).round(3).tolist()
    res = {f"small family: {k}": {"equal shares: small, big caught": caught(k, .5, A, B).round(3).tolist(), "shares by pages: small, big caught": caught(k, .2, A, B).round(3).tolist()} for k in ("copy", "pasted")} | {"equal minus by pages": {"small family": [round(float(g[:, 0].mean()), 3), *rng(D[:, :, 0].mean(1))], "big family": [round(float(g[:, 1].mean()), 3), *rng(D[:, :, 1].mean(1))], "mean of both": [round(float(g.mean()), 3), *rng(D.mean((1, 2)))]}}
    m = res["equal minus by pages"]["mean of both"]; res["reading"] = "equal shares win" if m[0] >= .03 and m[1] > 0 else "shares by pages win" if m[0] <= -.03 and m[2] < 0 else "no difference seen"; old = json.loads(OUT.read_text()); OUT.write_text(json.dumps(old | {"small family beside a big one": res}, indent=1) + "\n"); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"count": count, "trial": trial, "shares": shares}[sys.argv[1]]()
