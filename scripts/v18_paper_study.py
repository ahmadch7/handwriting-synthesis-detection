"""Task D version 4, the evaluation: ruled and squared paper. Rules: docs/v18_print_plan.md.   python scripts/v18_paper_study.py UJI_FILE PRINT_FONTS -> results/v18_paper.json"""
import collections, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v18_letters_make as M, v18_print as P  # noqa: E402

UJI, CAPS, OUT = None, ["as is", "phone 1", "half size"], Path("results/v18_paper.json")
FONTS = sorted(Path(sys.argv[2]).glob("*.ttf")) if len(sys.argv) > 2 else []


def work(j):
    global UJI
    cv2.setNumThreads(1); kind, who, paper, cap, i = j
    if kind == "pasted":
        if UJI is None: UJI = M.uji(sys.argv[1])
        g = M.pasted_page(UJI[who], M.TEXTS[i % 2], variants=2, jitter=.05, unique=(0, .2)[i // 2 % 2], gap=(1., .6)[i // 2 % 2], uneven=.25, seed=2000 + i); H = 30
    else: g = cv2.imread(f"data/csafe/{who}_s01_pLND_r01.png", 0); H = 50
    if kind == "person, form": g = M.with_print(g, FONTS[i % len(FONTS)], "header", seed=i)
    g = M.capture(M.on_paper(g, paper, 900 + i, H), cap, i); t = time.time(); n = P.page_numbers(g); t = time.time() - t; same = None
    if paper == "plain": keep, P.RULED = P.RULED, 1e18; q = P.page_numbers(g); P.RULED = keep; same = q == n                 # version 3 is this with the new step off
    return j, n, t, same


def main():
    if OUT.exists(): raise SystemExit("this evaluation has been run already")
    ws = json.loads(Path("results/v18_paper_writers.json").read_text())["writers"]; tst = sorted(w for w in M.uji(sys.argv[1]) if w.startswith("tst"))
    J = [(k, w, p, c, i) for p in M.PAPERS for c in CAPS for k, s in (("person", ws), ("pasted", tst)) for i, w in enumerate(s)] + [("person, form", w, p, "as is", i) for p in ("plain", "grey grid", "lined") for i, w in enumerate(ws)]
    with ProcessPoolExecutor(4) as ex: R = list(ex.map(work, J, chunksize=6))
    row = collections.defaultdict(lambda: {"pages": 0, "copied": 0, "varies": 0, "not_judged": 0}); base = {(j[1], j[3]): P.kind(n) for j, n, _, _ in R if j[0] == "person" and j[2] == "plain"}; flagged, equal = set(), []
    for j, n, _, _ in R:
        k = P.kind(n); r = row[" | ".join(j[:1] + j[2:4])]; r["pages"] += 1; r[k or "not_judged"] += 1
        if j[0] != "pasted" and k == "copied": flagged.add(j[1])
        if j[0] == "person" and j[2] != "plain": equal.append(k == base[j[1], j[3]])
    free = [work(j)[2] for j in J[:: len(J) // 30] if j[2] != "plain"]; hit = lambda papers, caps: [row[f"pasted | {p} | {c}"]["copied"] / row[f"pasted | {p} | {c}"]["pages"] for p in papers for c in caps]; plain = [s for *_, s in R if s is not None]
    rule = {"1 no person flagged on any paper or capture": not flagged, "2a pasted pages found on every paper as is, 95%": min(hit(M.PAPERS, ["as is"])) >= .95, "2b in photos and half size, dark grid aside, 80%": min(hit([p for p in M.PAPERS if p != "dark grid"], CAPS[1:])) >= .8,
            "3 pages without ruling: exactly the numbers of version 3": all(plain), "4 people: same answer with and without ruling on 95% of pages": float(np.mean(equal)) >= .95, "5 at most 3 seconds a page": max(free) <= 3}
    res = {"people": len(ws), "people_flagged": len(flagged), "plain_pages_identical_to_version_3": f"{sum(plain)}/{len(plain)}", "same_answer_with_ruling": round(float(np.mean(equal)), 3), "seconds_one_core": {"median": round(float(np.median(free)), 2), "max": round(max(free), 2)}, "groups": row, "rule": rule}
    text = json.dumps(res, indent=1, default=lambda v: v.item()); OUT.write_text(text + "\n"); print(text)


if __name__ == "__main__":
    main()
