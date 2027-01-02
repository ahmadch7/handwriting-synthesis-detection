"""Task AO (38): which mix of pages keeps the words check at 0.60?   Plan: docs/v18_mix_plan.md

python scripts/v18_mix.py trial SMHD_WORDS.json SMHD_JOBS.json [after]     -> results/v18_mix.json   (both files come from scripts/v18_smhd.py words / jobs)
python scripts/v18_mix.py best '{"H": .27, "S": .13, "G": .6}' '{"S": .21, "G": .79}'      the best any word reader can do with these shares of draws: AI side, real side"""
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v18_real_texts as R  # noqa: E402
import v18_words as W  # noqa: E402

#        name: (AI side, real side), shares of the draws
MIXES = {"1 today: 375 homework pages, no SMHD": ({"H": .40, "G": .60}, {"G": 1.}),
         "2 SMHD on the real side only": ({"H": .40, "G": .60}, {"S": .20, "G": .80}),
         "3 120 of 375 write SMHD, all pages drawn alike": ({"H": .272, "S": .128, "G": .60}, {"S": .20, "G": .80}),
         "4 the same 120 drawn as often as the other 255 together": ({"H": .20, "S": .20, "G": .60}, {"S": .20, "G": .80}),
         "5 240 write SMHD, 135 others, all drawn alike": ({"H": .144, "S": .256, "G": .60}, {"S": .20, "G": .80}),
         "6 only SMHD texts on the homework pages": ({"S": .40, "G": .60}, {"S": .20, "G": .80}),
         "7 as 4, CSAFE texts are 10% of the real side, no twins": ({"H": .20, "S": .20, "G": .60}, {"S": .20, "C": .10, "G": .70}),
         "8 as 4, CSAFE 10%, twins of it 10% of the AI side": ({"H": .20, "S": .20, "C": .10, "G": .50}, {"S": .20, "C": .10, "G": .70}),
         "9 as 5, CSAFE 10%, twins of it 10% of the AI side": ({"H": .144, "S": .256, "C": .10, "G": .50}, {"S": .20, "C": .10, "G": .70}),
         "A as 4, SMHD 25% of the real side": ({"H": .20, "S": .20, "G": .60}, {"S": .25, "G": .75}),
         "B as A, real pages in pieces as long as the AI pages": ({"H": .20, "S": .20, "G": .60}, {"S": .25, "G": .75}),
         "C as 5, SMHD 30% of the real side": ({"H": .144, "S": .256, "G": .60}, {"S": .30, "G": .70}),
         "D as C, real pages in pieces": ({"H": .144, "S": .256, "G": .60}, {"S": .30, "G": .70}),
         "E as D, CSAFE 10% with twins": ({"H": .144, "S": .256, "C": .10, "G": .50}, {"S": .28, "C": .11, "G": .61}),
         "F bank pages a quarter of the homework draws, SMHD 33%, pieces": ({"H": .10, "S": .30, "G": .60}, {"S": .33, "G": .67})}
AFTER = "ABCDEF"; PIECES = "BDEF"          # added after 1 to 9 were seen; real SMHD pages cut like the AI ones


def best(ai, real):
    """The area under the curve of the best reader that sees only the kind of text."""
    k = sorted(set(ai) | set(real), key=lambda x: ai.get(x, 0) / max(real.get(x, 0), 1e-12)); below = total = 0.
    for x in k: total += ai.get(x, 0) * (below + .5 * real.get(x, 0)); below += real.get(x, 0)
    return total


def even(l):
    import re
    return re.sub(r"\s+", " ", re.sub(r"\s*([^\w\s])\s*", r"\1 ", l.replace("#", " ").replace("~~", " "))).strip()


def one(job):
    name, d, f, g = job; ai, real = MIXES[name]; r = np.random.default_rng([39, d, ord(name[0])]); n = 500; page = {x["page"]: x for x in json.loads(Path("data/v18_smhd_pages.json").read_text())}; free = " ".join(p.read_text("latin1") for p in sorted(Path("/usr/share/common-licenses").glob("*")) if p.is_file() and not p.is_symlink()).split()
    full = [x["lines"] for x in json.loads(Path(f).read_text()) if page[x["id"][5:]]["split"] == "train"]; pieces = [x["text"].split("\n") for x in json.loads(Path(g).read_text()) if x["split"] == "train"]; bank = [x["text"].split("\n") for x in json.loads(Path("data/v18_student_texts.json").read_text()) if x["split"] == "train" and x["language"] == "en"]; four = [p["lines"] for p in W.example(d)[0]]
    mix = lambda T: [T[i] for i in r.permutation(len(T))]; full, pieces, bank, four = mix(full), mix(pieces), mix(bank), mix(four); full = mix(pieces) if name[0] in PIECES else full; source = {("real", "S"): full, ("ai", "S"): pieces, ("ai", "H"): bank, ("real", "C"): four, ("ai", "C"): four}; out = []
    for side, shares in (("real", real), ("ai", ai)):
        for k, s in shares.items():
            for i in range(round(s * n)): t = R.neutral(r, free) if k == "G" else source[side, k][i % len(source[side, k])]; out.append({"id": f"{side}{k}{i}", "side": side, "lines": [x for x in map(even, t) if x], **({"twin": i} if k == "C" and "C" in ai and "C" in real else {})})
    c = W.check(out, d, 2); return [c[s]["value"] for s in W.SIZES]


def trial(f, g, only=None):
    from multiprocessing import Pool
    J = [(m, d, f, g) for m in MIXES for d in range(3) if (m[0] in AFTER) == (only == "after")]
    with Pool(4) as p: O = p.map(one, J, chunksize=1)
    res = {m: {"best possible": round(best(*MIXES[m]), 3), **{s: round(float(np.mean([o[i] for j, o in zip(J, O) if j[0] == m])), 3) for i, s in enumerate(W.SIZES)}, "passes": bool(max(np.mean([o for j, o in zip(J, O) if j[0] == m], 0)) <= W.HIGHEST)} for m in dict.fromkeys(j[0] for j in J)}; old = json.loads(Path("results/v18_mix.json").read_text()) if only else {}; res = old | res; Path("results/v18_mix.json").write_text(json.dumps(res, indent=1) + "\n")
    for m, v in res.items(): print(m, list(v.values()))


if __name__ == "__main__":
    if sys.argv[1] == "trial": trial(*sys.argv[2:])
    else: print(round(best(json.loads(sys.argv[2]), json.loads(sys.argv[3])), 3))
