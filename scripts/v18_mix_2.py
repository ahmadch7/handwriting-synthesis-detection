"""Task 40: which mix keeps the words check at 0.60 WITHOUT SMHD?   Plan: docs/v18_mix_2_plan.md

python scripts/v18_mix_2.py HUMAN_TEXTS.json      -> results/v18_mix_2.json     (texts by people, fields text and genre: study or ordinary; not in the repository)"""
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v18_mix as M  # noqa: E402
import v18_words as W  # noqa: E402

DRAWS, HOME, TIMES = 96000, 375, 10          # line draws of a side; homework pages that exist
#   name: AI side, real side (shares of the draws), pages behind H, pages behind S on the AI side, real pages behind S
MIXES = {"1 as it stands: all 375 homework pages carry bank words": ({"H": .40, "G": .60}, {"G": 1.}, HOME, 0, 0),
         "2 ASAP-SAS only as real pages, 25%": ({"H": .40, "G": .60}, {"S": .25, "G": .75}, HOME, 0, 350),
         "3 120 new AI pages write ASAP texts, all pages drawn alike": ({"H": .303, "S": .097, "G": .60}, {"S": .14, "G": .86}, HOME, 120, 350),
         "4 120 such pages, half of the homework draws": ({"H": .20, "S": .20, "G": .60}, {"S": .25, "G": .75}, HOME, 120, 350),
         "5 240 such pages, half of the homework draws": ({"H": .20, "S": .20, "G": .60}, {"S": .25, "G": .75}, HOME, 240, 350),
         "6 240 such pages, two thirds of the homework draws": ({"H": .133, "S": .267, "G": .60}, {"S": .31, "G": .69}, HOME, 240, 350),
         "7 no ASAP: 120 new AI pages write ordinary texts of people, half of the draws": ({"H": .20, "G": .80}, {"G": 1.}, HOME, 0, 0),
         "8 no ASAP: bank words only 10% of the AI side": ({"H": .10, "G": .90}, {"G": 1.}, HOME, 0, 0),
         "9 as 4, CSAFE 10% with twins": ({"H": .20, "S": .20, "C": .10, "G": .50}, {"S": .257, "C": .129, "G": .614}, HOME, 120, 350)}


def one(job):
    name, d, f = job; ai, real = MIXES[name][:2]; r = np.random.default_rng([40, d, int(name[0])]); n = 300; H = json.loads(Path(f).read_text(encoding="utf-8")); wrap = lambda t: [" ".join(w) for w in (lambda v, k: [v[i:i + k] for i in range(0, len(v), k)])(t.split(), int(r.integers(5, 10)))]; mix = lambda T: [T[i] for i in r.permutation(len(T))]
    study, usual = mix([x["text"] for x in H if x["genre"] == "study"]), mix([x["text"] for x in H if x["genre"] == "ordinary"]); bank = mix([x["text"].split("\n") for x in json.loads(Path("data/v18_student_texts.json").read_text(encoding="utf-8")) if x["split"] == "train" and x["language"] == "en"]); four = mix([p["lines"] for p in W.example(d)[0]]); out, at = [], 0
    for side, shares in (("real", real), ("ai", ai)):
        for k, s in shares.items():
            for i in range(round(s * n)):
                if k == "G": t = wrap(usual[at]); at += 1          # one pool, each text once: the same text on both sides in different parts would teach the reader the opposite
                else: t = {"H": bank, "C": four}[k][i % len({"H": bank, "C": four}[k])] if k in "HC" else wrap(study[i % len(study)])
                out.append({"id": f"{side}{k}{i}", "side": side, "lines": [x for x in map(M.even, t) if x], **({"twin": f"{k}{i}"} if k in "CS" else {})})
    c = W.check(out, d, 2); return [c[s]["value"] for s in W.SIZES]


if __name__ == "__main__":
    from multiprocessing import Pool
    J = [(m, d, sys.argv[1]) for m in MIXES for d in range(TIMES)]
    with Pool(2) as p: O = p.map(one, J, chunksize=1)
    res = {}
    for m, (ai, real, h, s, rs) in MIXES.items():
        o_ = np.array([o for j, o in zip(J, O) if j[0] == m]); v = o_.mean(0); res[m] = {"best possible": round(M.best(ai, real), 3), **{k: round(float(x), 3) for k, x in zip(W.SIZES, v)}, "passes": bool(max(v) <= W.HIGHEST), "of ten draws over 0.60": int((o_.max(1) > W.HIGHEST).sum()), "draws of a page: bank, AI page with shared text, real page with shared text": [round(ai.get("H", 0) * DRAWS / h), round(ai["S"] * DRAWS / s) if s else None, round(real["S"] * DRAWS / rs) if rs else None]}; print(m, list(res[m].values()))
    Path("results/v18_mix_2.json").write_text(json.dumps(res, indent=1) + "\n")
