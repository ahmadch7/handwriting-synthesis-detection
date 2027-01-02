"""Task 53: can the rule for test versions A and B (task 51) choose the wrong one by luck?   python scripts/v18_ab_review.py PATH_OF_v18_ab_rule.py [TRIES]  -> results/v18_ab_review.json

Uses the rule's own code unchanged. Only the made-up scores differ from its simulation: student pages may stand higher in BOTH versions ("base"), every reader may have its own luck with the
student pages ("luck", log-odds, one number a reader), and the people of the student side may differ more from each other than ordinary people do ("people")."""
import json, sys, time, types
from pathlib import Path

import numpy as np


def made(M, r, better=0., harm_a=0., base=0., luck=0., people=1.):
    d = M.made(r, better, harm_a); rows = d["A"][0]["real"]; who = np.array([int(p[0][1:]) if p[1] == "student" else -1 for p in rows]); more = r.normal(0, np.sqrt(max(people ** 2 - 1, 0)), 8)
    for v in "AB":
        for k, R in enumerate(d[v]): s = base + r.normal(0, luck) if luck else base; R["real"] = [[p, g, x + (s + more[w] if w >= 0 else 0.)] for (p, g, x), w in zip(R["real"], who)]
    return d


CASES = {"as in the report, no difference": {}, "students 0.5 higher in both": dict(base=.5), "students 1.0 higher in both": dict(base=1.), "luck 0.25": dict(luck=.25), "luck 0.4": dict(luck=.4), "0.5 higher, luck 0.15": dict(base=.5, luck=.15), "0.5 higher, luck 0.25": dict(base=.5, luck=.25), "0.5 higher, luck 0.4": dict(base=.5, luck=.4),
         "1.0 higher, luck 0.25": dict(base=1., luck=.25), "1.0 higher, luck 0.4": dict(base=1., luck=.4), "0.5 higher, luck 0.25, students differ 1.5 times": dict(base=.5, luck=.25, people=1.5),
         "B better by 10 points": dict(better=.7), "B better by 10 points, 0.5 higher, luck 0.25": dict(better=.7, base=.5, luck=.25), "A better by 10 points, 0.5 higher, luck 0.25": dict(better=-.7, base=.5, luck=.25), "A lifts students 0.5, luck 0.25": dict(harm_a=.5, luck=.25), "A lifts students 1.0, luck 0.25": dict(harm_a=1., luck=.25)}
for n in (3, 4): CASES |= {f"{n} readers, 0.5 higher, luck 0.25": dict(base=.5, luck=.25, readers=n), f"{n} readers, 0.5 higher, luck 0.4": dict(base=.5, luck=.4, readers=n), f"{n} readers, B better by 10 points, 0.5 higher, luck 0.25": dict(better=.7, base=.5, luck=.25, readers=n), f"{n} readers, A lifts students 1.0, luck 0.25": dict(harm_a=1., luck=.25, readers=n)}


def main(path, tries=100):
    code = Path(path).read_text(); assert code.count("for _ in range(2): real") == 1; rules = {}
    for n in (2, 3, 4): rules[n] = types.ModuleType(f"rule{n}"); exec(compile(code.replace("for _ in range(2): real", f"for _ in range({n}): real"), str(path), "exec"), rules[n].__dict__)          # only the made-up data gets more readers
    out = {}; t = time.time()
    for name, k in CASES.items():
        k = dict(k); M = rules[k.pop('readers', 2)]; O = []
        for s in range(int(tries)):
            d = made(M, np.random.default_rng([53, s]), **k); x = M.decide(d, draws=200); one = {}
            D = M.load(d); S = [p for p in range(len(D["A"][0]["real"]["people"])) if D["A"][0]["real"]["people"][p][0] == "s"]; full = np.ones(len(D["A"][0]["real"]["people"])); keep = []
            for p in S: w = full.copy(); w[p] = 0; q = {v: np.mean([M.numbers(R, w)[:2] for R in D[v]], 0) for v in "AB"}; keep.append(q["B"] - q["A"])          # one student left out, nothing else
            keep = np.array(keep); by = x["why"].split()[0]; c, h = x["B minus A"][0], x["B minus A "][0]; rule = "catch" if "clearly more" in x["why"] else "harm" if x["why"].startswith("under A") else "none"
            firm = rule == "none" or (rule == "catch" and (np.sign(keep[:, 0]) == np.sign(c)).all() and abs(keep[:, 0]).min() >= .04) or (rule == "harm" and (keep[:, 1] <= -.03).all()); O.append((x["decision"], rule, c, h, float(np.ptp(keep[:, 0])), firm))
        share = lambda f: round(100 * float(np.mean([f(o) for o in O])), 1)
        out[name] = {"settings": CASES[name], "tries": len(O), "B chosen, of 100": share(lambda o: o[0] == "B"), "by line 2, catch": share(lambda o: o[0] == "B" and o[1] == "catch"), "by line 3, harm": share(lambda o: o[1] == "harm"), "B chosen if line 3 asks for 10 fewer": share(lambda o: o[0] == "B" and (o[1] == "catch" or o[3] <= -.10)), "A called clearly better": share(lambda o: o[0] == "A" and o[1] == "catch"), "spread of the catch difference, points": round(100 * float(np.std([o[2] for o in O])), 1),
                     "one student left out moves the difference by, points (median)": round(100 * float(np.median([o[4] for o in O])), 1), "B chosen if it must also hold with any one student left out": share(lambda o: o[0] == "B" and o[5])}
        print(name, list(out[name].values())[2:], round(time.time() - t), "s", flush=True)
    Path("results/v18_ab_review.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__": main(*sys.argv[1:])
