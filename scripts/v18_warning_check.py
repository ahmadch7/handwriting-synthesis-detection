"""Does the source test (v18_source_test.py) detect AI, or photos? Every page here is written by a PERSON.

"AI" group 1 and 2: human pages made to look like phone photos, in two different ways. "AI" group 3: human pages left as scans.
Real pages: scans of other people. A test of AI signs must catch about 5% of all three groups; a test of photo signs catches 1 and 2."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v18_source_test as t  # noqa: E402


def photo(g, kind, seed):
    r = np.random.default_rng(seed); h, w = g.shape; y, x = np.mgrid[0:1:h * 1j, 0:1:w * 1j].astype(np.float32); a = r.uniform(0, 6.28)
    light = 1 - r.uniform(.15, .35) * (np.cos(a) * x + np.sin(a) * y - min(0, np.cos(a)) - min(0, np.sin(a)))
    q = np.float32([[0, 0], [w, 0], [w, h], [0, h]]); m = cv2.getPerspectiveTransform(q, q + r.uniform(-.02, .02, (4, 2)).astype(np.float32) * w)
    f = cv2.warpPerspective(g, m, (w, h), borderMode=cv2.BORDER_REPLICATE).astype(np.float32) * light * (.85 if kind == 1 else .75)
    f = cv2.GaussianBlur(f, (0, 0), 1.2 if kind == 1 else .8); tint = np.float32([.93, .98, 1] if kind == 1 else [1, .98, .95])
    f = f[..., None] * tint + r.normal(0, 3 if kind == 1 else 5, (h, w, 1)); s = .6 if kind == 1 else .75
    return cv2.imdecode(cv2.imencode(".jpg", cv2.resize(np.clip(f, 0, 255).astype(np.uint8), None, fx=s, fy=s, interpolation=cv2.INTER_AREA), [1, 80])[1], 1)


def work(j):
    p, kind, i = j; g = cv2.imread(p, 0); tmp = Path(sys.argv[1]) / f"{i}.png"; cv2.imwrite(str(tmp), photo(g, kind, i) if kind else g); return t.page_numbers(str(tmp))


if __name__ == "__main__":
    ws = sum(json.loads(Path("results/v18_csafe_writers.json").read_text())["split"].values(), []); jobs, rows = [], []
    for i, w in enumerate(ws):
        for s in (1, 2, 3):
            k = {0: 1, 1: 2, 2: 0}.get(i // 8, 0); ai = i < 24; jobs.append((f"data/csafe/{w}_s{s:02d}_pLND_r01.png", k, len(jobs)))
            tool = ["photo kind 1", "photo kind 2", "still a scan"][i // 8] if ai else ""
            rows.append({"label": "ai" if ai else "real", "tool": tool, "group": tool + " / x" if ai else "real", "family": w})
    with ProcessPoolExecutor(4) as ex: X = list(ex.map(work, jobs, chunksize=4))
    ok = [i for i, v in enumerate(X) if v is not None]; X = np.array([X[i] for i in ok]); rows = [rows[i] for i in ok]
    g, tl, fam = (np.array([r[k] for r in rows]) for k in ("group", "tool", "family")); tl[tl == ""] = "real"; out = {}
    for v, s in t.VIEWS.items(): out[v] = {k: q["tool"] for k, q in t.left_out(X[:, s], g, tl, fam).items()}
    print(json.dumps({"pages": len(ok), "human pages 'caught' when their group is left out": out}, indent=1))
