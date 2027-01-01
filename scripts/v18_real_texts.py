"""Task AN (37): how many real pages with student words bring the words check to 0.60?   Method: docs/v18_real_texts_plan.md      python scripts/v18_real_texts.py -> results/v18_real_texts.json"""
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v18_words as W  # noqa: E402

SHARES = (0., .2, .4, .6)


def neutral(r, words):
    i = int(r.integers(len(words) - 60)); w = words[i:i + int(r.integers(28, 50))]; k = int(r.integers(5, 9)); return [" ".join(w[j:j + k]) for j in range(0, len(w), k)]


def one(job):
    case, q, d = job; r = np.random.default_rng([37, int(q * 100), d, "abc".index(case[0])]); words = " ".join(p.read_text("latin1") for p in sorted(Path("/usr/share/common-licenses").glob("*")) if p.is_file() and not p.is_symlink()).split()
    B = [x["text"].split("\n") for x in json.loads(Path("data/v18_student_texts.json").read_text(encoding="utf-8")) if x["language"] == "en"]; B = [B[i] for i in r.permutation(len(B))]; mine, theirs = B[:160], B[160:]; n = 600 if case[0] != "b" else 260; a, b = round(.6 * n), round(q * n); take = lambda T, m: [T[i % len(T)] for i in range(m)]
    real = [{"id": f"r{i}", "side": "real", "lines": list(t)} for i, t in enumerate(take(theirs, b) + [neutral(r, words) for _ in range(n - b)])]; ai = [{"id": f"a{i}", "side": "ai", "lines": list(t)} for i, t in enumerate(take(mine, a) + [neutral(r, words) for _ in range(n - a)])]
    if case[0] == "c":          # as many AI student pages as there are real ones write exactly their lines
        for i in range(min(a, b)): ai[i]["lines"] = list(real[i]["lines"]); ai[i]["twin"] = real[i]["twin"] = i
    c = W.check(real + ai, d, 2); return {s: c[s]["value"] for s in W.SIZES}


if __name__ == "__main__":
    from multiprocessing import Pool
    J = [(c, q, d) for c in ("a texts come back", "b each text once", "c real student pages have twins") for q in SHARES for d in range(3)]
    with Pool(4) as p: R = p.map(one, J, chunksize=1)
    res = {"formula": {str(q): .5 + (.6 - q) / 2 for q in SHARES}} | {c: {str(q): {s: round(float(np.mean([r[s] for j, r in zip(J, R) if j[:2] == (c, q)])), 3) for s in W.SIZES} for q in SHARES} for c in dict.fromkeys(j[0] for j in J)}; Path("results/v18_real_texts.json").write_text(json.dumps(res, indent=1) + "\n")
    for k, v in res.items(): print(k); [print("   ", a, b) for a, b in v.items()]
