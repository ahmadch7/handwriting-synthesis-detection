"""Task 57: which V19 version goes to the one test?   Rule: reports/V19_CLOUD_Choice.txt

python scripts/v19_choice.py decide SCORES.json      prints every number and the decision
python scripts/v19_choice.py simulate                how many versions the practice pages can carry            -> results/v19_choice.json

SCORES.json: {"V9": reader, "V18": reader, "versions": {"name": reader, ...}}, the versions in the order written down before the training (the plainest first).
A reader: {"limit": page limit as on the site (highest calibration page + 0.5, 0 to 1 or log-odds, the same kind as its scores), "old": [[kind, page, capture, score], ...], "new": [[tool, text, score], ...], "real": [[person, score], ...]}.
One row a page, the SAME rows in the same order for every reader. score null = no answer: an AI page is missed, a real page is not flagged. capture: any word, such as "clean" and "photo"; every old page once in every capture.
kind: the older tools, at least 5 with 20 pages or more; smaller ones are put together as "other" first. tool: Qwen, students' hands, FLUX.2, Z-Image, Mage-Flow, FLUX.1 (our own and the web pages together)."""
import json, sys
from pathlib import Path

import numpy as np

RULER, MARGIN, NEW_LOSS, CLOSE, KINDS, PAGES, TOOLS, REAL, MOST = .08, .03, .08, .04, 5, 20, 6, 500, 4


def share(rows, limit, groups):
    """Mean over groups (kinds, captures or tools) of the part that is caught."""
    hit = np.array([r[-1] is not None and r[-1] >= limit for r in rows]); g = np.array([groups(r) for r in rows]); return float(np.mean([hit[g == x].mean() for x in np.unique(g)]))


def numbers(R): return {"old": share(R["old"], R["limit"], lambda r: f"{r[0]}|{r[2]}"), "new": share(R["new"], R["limit"], lambda r: r[0]), "real pages flagged": sum(r[-1] is not None and r[-1] >= R["limit"] for r in R["real"])}


def checked(S):
    """Stops if the lists cannot carry the decision."""
    A = {"V9": S["V9"], "V18": S["V18"], **S["versions"]}; first = S["V9"]; assert len(A) == 2 + len(S["versions"]), "a version may not be called V9 or V18"
    assert 1 <= len(S["versions"]) <= MOST, f"1 to {MOST} versions, not {len(S['versions'])}"
    for n, R in A.items():
        for k in ("old", "new", "real"): assert [r[:-1] for r in R[k]] == [r[:-1] for r in first[k]], f"{n}: other pages or another order in '{k}'"
        assert all(r[-1] is None or np.isfinite(r[-1]) for k in ("old", "new", "real") for r in R[k]) and np.isfinite(R["limit"]), f"{n}: a score is not a number"
    caps = sorted({r[2] for r in first["old"]}); kinds = {k: [{r[1] for r in first["old"] if r[0] == k and r[2] == c} for c in caps] for k in {r[0] for r in first["old"]}}
    assert len(first["old"]) == sum(len(p) for c in kinds.values() for p in c) and len(kinds) >= KINDS and all(p == c[0] and len(p) >= PAGES for c in kinds.values() for p in c), f"old pages: at least {KINDS} kinds, {PAGES} pages each, every page once in every capture"
    assert len({r[0] for r in first["new"]}) == TOOLS, f"today's tools: {TOOLS} groups"
    assert len(first["real"]) >= REAL, f"at least {REAL} real practice pages"
    return A


def decide(S):
    N = {n: numbers(R) for n, R in checked(S).items()}; out = {"numbers": N}
    if N["V9"]["old"] - N["V18"]["old"] < RULER: return out | {"decision": "NO DECISION: the old pages do not show what the test showed (V18 far behind V9). The ruler is broken, mend it first"}
    gates = {n: {"real practice pages: not more flagged than by V9": N[n]["real pages flagged"] <= N["V9"]["real pages flagged"], "old pages: 3 points above V9": N[n]["old"] >= N["V9"]["old"] + MARGIN - 1e-9, "today's tools: at most 8 points below V18": N[n]["new"] >= N["V18"]["new"] - NEW_LOSS - 1e-9} for n in S["versions"]}
    good = [n for n in S["versions"] if all(gates[n].values())]; value = {n: (N[n]["old"] + N[n]["new"]) / 2 for n in S["versions"]}; out |= {"gates": gates, "value": value}
    if not good: return out | {"decision": "NONE goes to the test"}
    top = max(value[n] for n in good); return out | {"decision": next(n for n in good if value[n] >= top - CLOSE - 1e-9)}          # closer than 4 points: the first in the written order


def simulate(tries=8000, seed=57, margins=(0., .03, .05), many=(1, 2, 3, 4, 6, 8, 12)):
    """Assumed: V9 keeps 83% of the old practice pages (264 of 319). A version's truth (old, new) is drawn around 82% and 65% with a spread of 6 points; for each reader the practice pages differ from the test by 5 points (other hands and texts); the 319 old pages
    count as 200 and the 461 new ones as 230, because they share hands and texts. Each version has its own limit, the highest of 3,850 real pages + 0.5: the tail of real scores falls by a factor e every 0.35, a limit higher by 1 costs 10 points of catch.
    Then the rule as it stands, with a margin above V9 at the gate."""
    r = np.random.default_rng(seed); out = {}; tail = .35
    for m in margins:
        for k in many:
            luck = r.gumbel(size=(tries, k)) * tail; T = np.clip(r.normal((.82, .65), .06, (tries, k, 2)) - .10 * (luck - .577 * tail)[..., None], .02, .98); P = np.clip(T + r.normal(0, .05, T.shape), .02, .98); seen = np.stack([r.binomial(200, P[..., 0]) / 200, r.binomial(230, P[..., 1]) / 230], -1)
            ok = (seen[..., 0] >= .83 + m) & (seen[..., 1] >= .70 - NEW_LOSS); v = np.where(ok, seen.mean(-1), -1); w = v.argmax(1); i = np.arange(tries); any_ = ok.any(1); t = T[i, w][any_]; s = seen[i, w][any_]; clean = np.exp(-4560 / 3850 * np.exp(-(luck[i, w][any_] + .5) / tail))
            out[f"margin {100 * m:.0f} points, {k} versions"] = {"one is chosen": round(float(any_.mean()), 2), "it is truly above V9 on old pages": round(float((t[:, 0] > .83).mean()), 2), "old pages look better than they are, points": round(100 * float((s - t)[:, 0].mean()), 1), "no real page flagged among 4,560": round(float(clean.mean()), 2), "chosen, truly above V9 and no real page flagged": round(float((any_.mean() * ((t[:, 0] > .83) * clean).mean())), 2)}
    return out


if __name__ == "__main__":
    if sys.argv[1] == "decide": print(json.dumps(decide(json.loads(Path(sys.argv[2]).read_text())), indent=1))
    else: q = simulate(); Path("results/v19_choice.json").write_text(json.dumps(q, indent=1) + "\n"); [print(k, *v.values()) for k, v in q.items()]
