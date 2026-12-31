"""Task D, the evaluation of version 3. Rules: docs/v18_print_plan.md. (Version 1: commit b6a425f, version 2: commit 5774338.)

python scripts/v18_print_study.py UJI_FILE HAND_FONTS PRINT_FONTS -> results/v18_print_3.json"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.argv = [sys.argv[0], "eval", *sys.argv[1:]]                         # v18_letters_study.make() reads argv[2] and argv[3]
import v18_letters as L, v18_letters_make as M, v18_letters_study as A, v18_print as P  # noqa: E402

OUT, LONG, SHORT = Path("results/v18_print_3.json"), "s01_pLND_r01", "s03_pPHR_r01"
FONTS = sorted(Path(sys.argv[4]).glob("*.ttf")) if len(sys.argv) > 4 else []


HARD, UJI = [(.3, .5, .3), (.4, .6, .3), (.5, .6, .3), (.5, .8, .6), (.6, .8, .3), (.2, .3, .15)], None


def hard(w, b, i):
    """Pasted pages like those version 2 missed on the PC: a share of the letters has no twin, many touch, rows are uneven."""
    global UJI
    if UJI is None: UJI = M.uji(sys.argv[2])
    u, gap, un = HARD[b]; return M.pasted_page(UJI[w], M.TEXTS[i % 2], variants=2, jitter=.05, unique=u, gap=gap, uneven=un, seed=1000 + i)


def work(j):
    cv2.setNumThreads(1); k, a, b, lay, cap, i = j; g = hard(a, b, i) if k == "many letters" else A.make(k, a, b)
    if g is None: return j, "no page", 0
    if lay: g = M.with_print(g, FONTS[i % len(FONTS)], lay, size=(34, 44, 56)[i % 3], seed=i)
    g = M.capture(g, cap, i); t = time.time(); n = P.page_numbers(g); s = time.time() - t
    if k == "many letters": q = L.page_numbers(g); n = {**(n or {"none": True}), "plain": q and q["closest_quarter"]}          # what the comparison says when nothing is taken out
    return j, n, s


def main():
    if OUT.exists(): raise SystemExit("this evaluation has been run already")
    ws = json.loads(Path("results/v18_print_writers_3.json").read_text())["writers"]; tst = sorted(w for w in M.uji(sys.argv[2]) if w.startswith("tst")); E = list(enumerate(ws))
    J = [("human", w, LONG, lay, "as is", i) for lay in [None, *M.LAYOUTS] for i, w in E] + [("human", w, LONG, lay, c, i) for lay in ("header", "worksheet") for c in ("scan noise", "half size", "phone 1", "small") for i, w in E]
    J += [("human", w, SHORT, "header", "as is", i) for i, w in E]
    for lay in (None, "header"):
        for c in ("as is", "half size", "phone 1"): J += [("font", f, b, lay, c, i) for i, f in enumerate(A.SEPARATE) for b in (0, 3)] + [("pasted", w, i, lay, c, i) for i, w in enumerate(tst)] + [("pasted scan", w, i, lay, c, i) for i, w in E[:30]]
    J += [("many letters", w, b, lay, "as is", i) for b in range(len(HARD)) for lay in (None, "header") for i, w in enumerate(tst)]
    with ProcessPoolExecutor(4) as ex: R = {j: n for j, n, _ in ex.map(work, J, chunksize=6) if n != "no page"}; plain = {j: n.pop("plain") for j, n in R.items() if j[0] == "many letters"}; R = {j: None if n and n.get("none") else n for j, n in R.items()}
    Path("outputs/v18").mkdir(parents=True, exist_ok=True); Path("outputs/v18/print_3_raw.json").write_text(json.dumps([[*j, n] for j, n in R.items()]))
    base = {j[1]: n for j, n in R.items() if j[0] == "human" and j[2] == LONG and not j[3]}; rows, flagged = {}, set()
    for j, n in R.items():
        r = rows.setdefault(" | ".join([j[0] + (" short" if j[2] == SHORT else ""), j[3] or "no print", j[4]]), {"pages": 0, "copied": 0, "varies": 0, "not_judged": 0, "print_taken_out": 0, "same_answer": 0, "change": []}); k = P.kind(n)
        r["pages"] += 1; r[k or "not_judged"] += 1; r["print_taken_out"] += bool(n and n["printed_share"] > 0)
        if j[0] == "human":
            if k == "copied": flagged.add(j[1])
            if j[2] == LONG: r["same_answer"] += k == P.kind(base[j[1]]); r["change"] += [abs(n["closest_quarter"] - base[j[1]]["closest_quarter"])] if n and base[j[1]] else []
    for r in rows.values(): c = r.pop("change"); r["change_50_95_max"] = [round(float(v), 3) for v in np.percentile(c, [50, 95, 100])] if c else None
    free = [work(j)[2] for j in J[100:500:14]]                              # one page after the other, nothing else running
    lay = [rows[f"human | {x} | as is"] for x in M.LAYOUTS]; fake = [r for k, r in rows.items() if not k.startswith(("human", "many"))]; seen = [R[j] for j, v in plain.items() if v is not None and v < L.LIMIT]; found = sum(P.kind(n) == "copied" for n in seen)      # no answer counts as missed
    rule = {"1 no person flagged in any layout or capture": not flagged, "2 same answer with and without print on 90% of pages, every layout": all(r["same_answer"] >= .90 * r["pages"] for r in lay), "3 at least 90% of the difficult pasted pages that the plain comparison finds are still found": found >= .9 * len(seen),
            "4 at least 95% of fonts and pasted pages flagged, with and without a printed header, every capture": all(r["copied"] >= .95 * r["pages"] for r in fake), "5 print taken out of at most 2% of pages without print": rows["human | no print | as is"]["print_taken_out"] <= .02 * len(ws), "6 at most 3 seconds a page": max(free) <= 3}
    res = {"people": len(ws), "people_flagged": len(flagged), "difficult_pasted_found": f"{found}/{len(seen)}", "groups": rows, "seconds_one_core": {"median": round(float(np.median(free)), 2), "max": round(max(free), 2)}, "rule": {k: bool(v) for k, v in rule.items()}}
    text = json.dumps(res, indent=1, default=lambda v: v.item()); OUT.write_text(text + "\n"); print(text)


if __name__ == "__main__":
    main()
