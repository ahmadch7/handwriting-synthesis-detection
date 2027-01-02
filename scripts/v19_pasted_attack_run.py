"""Runs the attack on the check of task 58.   Plan: docs/v19_pasted_attack_plan.md.   From a checkout that holds scripts/v19_letters.py and its study:

python scripts/v19_pasted_attack_run.py people OUT.jsonl [try]       every case for every person who may be used (not the 125 of the author's full judging)
python scripts/v19_pasted_attack_run.py pastes OUT.jsonl [try]       pages pasted from the letters of 60 people
python scripts/v19_pasted_attack_run.py table OUT.jsonl PASTES.jsonl RESULT.json"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
import v19_pasted_attack as A  # noqa: E402
from v19_letters import LIMIT, page_check  # noqa: E402

SPLIT = json.loads(Path("results/v19_letters_writers.json").read_text())["split"]; GROUP = {w: k for k, v in SPLIT.items() for w in v}


def person(f):
    cv2.setNumThreads(1); w = Path(f).name[:5]; out = []; t = time.time()
    try: C = A.cases(cv2.imread(str(f), 0), int(w[1:]))
    except Exception as e: return [{"person": w, "case": "could not be made", "error": repr(e)[:200]}]
    C["run again"] = C["1 scan as it is"]
    for k, g in C.items():
        try: x = page_check(g); out.append({"person": w, "group": GROUP.get(w, "unknown"), "case": k, "value": x["value"], "pieces": x["pieces"]})
        except Exception as e: out.append({"person": w, "group": GROUP.get(w, "unknown"), "case": k, "error": repr(e)[:200]})
    return out


def paste(w):
    import v19_letters_study as T
    cv2.setNumThreads(1); out = []
    for k in (1, 3, 5, 10):
        for change in ("exact", "bend 4", "bend 10"):
            g = T.pasted(w, k, change, 15, 58)
            if g is None: return [{"person": w, "case": "no letters"}]
            g = (g[0] if isinstance(g, tuple) else g); g = np.clip(g, 0, 255).astype(np.uint8); r = np.random.default_rng([59, int(w[1:]), k, len(change)])
            for c, q in (("as is", g), ("chat twice", A.chat(g, r))): x = page_check(q); out.append({"person": w, "k": k, "change": change, "capture": c, "value": x["value"], "pieces": x["pieces"]})
    return out


def run(what, out, trying=False):
    a, b = A.people(); fs = [f for f in (a if trying else b) if GROUP.get(f.name[:5]) != "full judging"]; t = time.time()
    if what == "pastes": fs = [f.name[:5] for f in fs]; fs = [fs[i] for i in np.random.default_rng(60).permutation(len(fs))[:60]]
    with open(out, "w") as h, ProcessPoolExecutor(4) as ex:
        for i, R in enumerate(ex.map(person if what == "people" else paste, fs)): [h.write(json.dumps(x) + "\n") for x in R]; h.flush()
    print(len(fs), "people", round(time.time() - t), "s")


def table(f, p, out):
    R = [json.loads(x) for x in open(f)]; even = set(json.loads(Path("results/v19_attack_even.json").read_text())["most_even_30"]); res = {"limit": LIMIT, "errors": [x for x in R if "error" in x], "cases": {}, "pastes": {}}; R = [x for x in R if "error" not in x]; first = {x["person"]: x["value"] for x in R if x["case"] == "1 scan as it is"}
    sets = {"all": lambda x: True, "author's build and limit people": lambda x: x["group"] in ("build", "limit"), "author's small judging, used up": lambda x: x["group"] == "small judging", "30 most even hands": lambda x: x["person"] in even}
    for c in sorted({x["case"] for x in R}, key=lambda c: (int(c.split()[0]) if c[0].isdigit() else 99, c)):
        res["cases"][c] = {}
        for s, keep in sets.items():
            Q = [x for x in R if x["case"] == c and keep(x)]; V = [x for x in Q if x["value"] is not None]; F = sorted(x["person"] for x in V if x["value"] >= LIMIT)
            res["cases"][c][s] = {"people": len(Q), "with answer": len(V), "flagged": len(F), "of 100 with answer": round(100 * len(F) / max(len(V), 1), 1), "highest": round(max([x["value"] for x in V], default=0), 2), "middle": round(float(np.median([x["value"] for x in V])), 2) if V else None, **({"who": F} if s == "all" and len(F) <= 12 else {})}
        res["cases"][c]["flag changed against the plain scan"] = sum((x["value"] is not None and x["value"] >= LIMIT) != (first.get(x["person"]) is not None and first[x["person"]] >= LIMIT) for x in R if x["case"] == c)
    res["run again, same number"] = sum(x["value"] == first[x["person"]] for x in R if x["case"] == "run again")
    P = [json.loads(x) for x in open(p)]; res["paste people"] = len({x["person"] for x in P if "k" in x})
    for x in P:
        if "k" in x: q = res["pastes"].setdefault(f"{x['k']} copies, {x['change']}, {x['capture']}", [0, 0, 0]); q[0] += 1; q[1] += x["value"] is not None; q[2] += x["value"] is not None and x["value"] >= LIMIT
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    for c, v in res["cases"].items(): print(f"{c:34s}", " | ".join(f"{s[:14]}: {q['flagged']} of {q['with answer']} ({q['people']})" for s, q in v.items() if isinstance(q, dict)), "max", v["all"]["highest"], "mid", v["all"]["middle"])
    print("errors", len(res["errors"]), "same again", res["run again, same number"]); [print(k, v) for k, v in res["pastes"].items()]


if __name__ == "__main__":
    if sys.argv[1] == "table": table(*sys.argv[2:])
    else: run(sys.argv[1], sys.argv[2], "try" in sys.argv[3:])
