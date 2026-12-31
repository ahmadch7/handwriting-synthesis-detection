"""Study 2, ground truth: are the shapes that page_numbers() calls "the same" really the same letter?

UJI: every letter is labelled and written twice by each person (pen strokes).   CSAFE: the text is known, so the ink pieces of a
page are aligned with it (dynamic programming on widths, heights and word gaps, refined with the page's own letter shapes).
The alignment is imperfect, above all in joined writing, so the CSAFE numbers are lower bounds."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v18_letters import SAME, page_numbers  # noqa: E402

TEXT = ("Our London business is good, but Vienna and Berlin are quiet. Mr. D. Lloyd has gone to Switzerland and I hope for good news. He will be there for a week at 1496 Zermott Street "
        "and then goes to Turin and Rome and will join Colonel Parry and arrive at Athens, Greece, November 27 or December 2. Letters there should be addressed King James Blvd. 3580. "
        "We expect Charles E. Fuller Tuesday. Dr. L. McQuaid and Robert Unger, Esq., left on the 'Y. X.' Express tonight.")
CH, SPACE = [], []                                           # letters, and whether a word ends after each of them
for word in TEXT.split():
    q = [c for c in word if c.isalnum()]; CH += q; SPACE += [False] * (len(q) - 1) + [True]
N, SPACE = len(CH), np.array(SPACE)
WIDE = np.array([.35 if c in "il1jIt" else 1.5 if c in "mwMW" else 1.1 if c.isupper() else .8 for c in CH]); TALL = np.array([c.isupper() or c in "bdfhklt0123456789" for c in CH]); LOW = np.array([c in "gjpqy" for c in CH])


def align(p):
    """piece -> the one letter it was aligned with (pieces that hold several letters are left out)"""
    base = [np.median((p["y"] + p["h"])[r]) for r in p["rows"]]; lines = []
    for b, r in sorted(zip(base, p["rows"])):
        if lines and b - lines[-1][0] < .9 * p["H"]: lines[-1][1].extend(r)
        else: lines.append([b, list(r)])
    seq = [i for b, r in lines for i in sorted(r, key=lambda i: p["x"][i])]; row = {i: n for n, (b, r) in enumerate(lines) for i in r}; M = len(seq); H = p["H"]
    w, h = p["w"][seq] / H, p["h"][seq] / H; x = p["x"][seq]; same = np.array([row[seq[k]] == row[seq[k + 1]] for k in range(M - 1)] + [False])
    gap = np.where(same, (np.append(x[1:], 0) - x - p["w"][seq]) / H, 9.); wordgap = gap > .55
    tmpl, got = {}, {}
    for it in range(5):
        C = np.full((M + 1, N + 1), 1e9); back = np.zeros((M + 1, N + 1), int); C[0, 0] = 0; F = np.full((M, N), .5)
        if tmpl:
            for k, i in enumerate(seq):
                if i in p["shapes"]:
                    d = {c: float(np.sqrt(max(0, 2 - 2 * p["shapes"][i][0] @ t))) for c, t in tmpl.items()}; F[k] = [d.get(c, .9) for c in CH]
        for k in range(M):
            for n in range(0, 9):                            # this piece holds n letters
                m = N - n + 1
                if n == 0: c = np.full(N + 1, 1.3)
                else:
                    j = np.arange(m); cw = np.concatenate([[0], np.cumsum(WIDE)]); c = 1.1 * abs(np.log((w[k] + .15) / (cw[j + n] - cw[j] + .15))) + .25 * (n - 1)
                    inside = np.concatenate([[0], np.cumsum(SPACE)]); c = c + 1.5 * (inside[j + n - 1] - inside[j]) + np.where(SPACE[j + n - 1] != wordgap[k], .8, 0)
                    t, l = (np.concatenate([[0], np.cumsum(v)]) for v in (TALL, LOW)); hi = (t[j + n] - t[j] > 0) | (l[j + n] - l[j] > 0); c = c + np.where(hi != (h[k] > 1.2), .4, 0) + (1.6 * F[k][j] if n == 1 else .8)
                e = C[k, :N + 1 - n] + c; tgt = C[k + 1, n:]; b = e < tgt; tgt[b] = e[b]; back[k + 1, n:][b] = n
            for j in range(1, N + 1):                        # a letter that left no piece of its own
                if C[k + 1, j - 1] + 1.2 < C[k + 1, j]: C[k + 1, j] = C[k + 1, j - 1] + 1.2; back[k + 1, j] = -1
        k, j, got = M, N, {}
        while k > 0:
            n = back[k, j]
            if n == -1: j -= 1; continue
            if n == 1: got[seq[k - 1]] = CH[j - 1]
            k -= 1; j -= n
        if len(got) < 40: return got
        g = {}
        for i, c in got.items():
            if i in p["shapes"]: g.setdefault(c, []).append(p["shapes"][i][0])
        tmpl = {c: np.median(v, 0) / (np.linalg.norm(np.median(v, 0)) + 1e-9) for c, v in g.items()}
    return got


FOLD = str.maketrans({"0": "o", "O": "o", "S": "s", "C": "c", "W": "w", "V": "v", "X": "x", "Z": "z", "U": "u", "P": "p", "K": "k", "M": "m", "Y": "y", "J": "j", "l": "i", "I": "i", "1": "i"})


def csafe(w, sess=1, want=False):
    cv2.setNumThreads(1); r = page_numbers(cv2.imread(f"data/csafe/{w}_s{sess:02d}_pLND_r01.png", 0), detail=True)
    if r is None: return None
    n, d = r; got = align(d["p"]); L = [got.get(i) for i in d["ids"]]; L = [c.translate(FOLD) if c else None for c in L]
    pr = [(L[a] == L[b], float(d["D"][a, b])) for a, b in d["pairs"] if L[a] and L[b]]; D = d["D"]
    al = [float(D[a, b]) for a in range(len(L)) for b in range(a) if L[a] and L[a] == L[b] and D[a, b] < 9]; idx = [i for i, c in enumerate(L) if c]
    ch = np.mean([L[a] == L[b] for a in idx for b in idx if a < b]) if len(idx) > 1 else None
    out = {"writer": w, "pieces": len(L), "aligned": len(idx), "pairs": len(pr), "same": sum(s for s, _ in pr), "chance": ch, "letter_dist": al, "matched": n["matched"]}
    return (out, d, got) if want else out


if __name__ == "__main__":
    ws = sum(json.loads(Path("results/v18_csafe_writers.json").read_text())["split"].values(), [])
    with ProcessPoolExecutor(4) as ex: R = [r for r in ex.map(csafe, ws) if r]
    sep = [r for r in R if r["aligned"] >= .5 * N]; print(len(R), "pages,", len(sep), "with at least half of the letters written separately and aligned")
    for n, q in (("all pages", R), ("separate letters", sep)):
        k, m = sum(r["same"] for r in q), sum(r["pairs"] for r in q); print(f"{n}: {k} of {m} matched pairs are the same letter ({k / m:.0%}); by chance {np.mean([r['chance'] for r in q]):.0%}")
    v = np.concatenate([r["letter_dist"] for r in sep]); print("distance of the same letter on one page, percentiles 1 5 25 50 75:", np.percentile(v, [1, 5, 25, 50, 75]).round(2), "n", len(v))
