"""The attack on the check for pasted letters (task 58).   Plan, written before its code was seen: docs/v19_pasted_attack_plan.md

python scripts/v19_pasted_attack.py show PAGE.png OUT.png           one person's page in every case, to look at
python scripts/v19_pasted_attack.py even                            the 30 most even hands by the OLD measure -> results/v19_attack_even.json  (before the new check is run)
cases(gray, seed) gives every case of the plan as a grey picture. The check itself is plugged in later; nothing here knows it. Scans (CSAFE v2, CC BY 4.0) stay outside the repository."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
from v18_letters import page_numbers  # noqa: E402

PRACTICE = set("w0002 w0004 w0063 w0089 w0093 w0099 w0153 w0175 w0177 w0276 w0284 w0372 w0378 w0428 w0445 w0467 w0501 w0528 w0533 w0537 w0543 w0562 w0571 w0581 w0598 w0619 w0620 w0627 w0637 w0641 w0656 w0660 w0671 w0675 w0678 w0679 w0695".split())          # in the PC's practice list: never used in the attack
FONT = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"; HEAD = "Answer the questions below in full sentences. Use the text from the last lesson and write between the lines. Hand this sheet in at the end of the hour. Each answer gives two points, a good example gives one more. "


def straight(g):
    """The page levelled and turned upright, as the old measure sees it."""
    from hwsd.preprocess.pipeline import binarize, estimate_skew_deg
    from v18_csafe_study import even_ink
    e = even_ink(g)
    if e is None: return None
    h, w = e.shape; a = estimate_skew_deg(binarize(e)); return cv2.warpAffine(e, cv2.getRotationMatrix2D((w / 2, h / 2), a, 1), (w, h), borderValue=255) if abs(a) >= .3 else e


def traced(g, d, share):
    """A person who traces or drills: every letter is bent smoothly towards one typical letter of the SAME person (shape and size), by this share. 0%: only drawn again, the control.
    Which letter a piece is comes from the known text of the scans; pieces that were not aligned with one letter stay as they are. Strokes stay whole: the ink is moved, not averaged."""
    from v18_letters_truth import align
    p, ids, D = d["p"], d["ids"], d["D"]; name = align(p); out = g.copy(); lab = cv2.connectedComponents((g < 150).astype(np.uint8), connectivity=8)[1]; cut, flow = {}, cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    for k, i in enumerate(ids):
        x, y, w, h = (int(p[c][i]) for c in "xywh"); L = lab[y:y + h, x:x + w]; v = np.bincount(L[L > 0].ravel()) if (L > 0).any() else [0]
        if max(v) >= 20 and name.get(i): m = cv2.dilate((L == int(np.argmax(v))).astype(np.uint8), np.ones((3, 3), np.uint8)); cut[k] = (x, y, w, h, m, np.where(m > 0, 255. - g[y:y + h, x:x + w], 0).astype(np.float32))
    for c in sorted({name[ids[k]] for k in cut}):
        left = [k for k in cut if name[ids[k]] == c]
        while len(left) > 1:          # one way of writing this letter after the other: the most typical copy and all that are near it
            near = {k: [j for j in left if j != k and D[k, j] < .85] for k in left}; m = max(left, key=lambda k: (len(near[k]), -sum(D[k, j] for j in near[k])))
            if not near[m]: break
            S, P = 72, 12; box = lambda a: np.pad(cv2.resize(a, (S, S), interpolation=cv2.INTER_LINEAR), P); see = lambda a: np.clip(cv2.GaussianBlur(a, (0, 0), 2.5) * 2, 0, 255).astype(np.uint8); M = box(cut[m][5])
            for k in near[m]:
                x, y, w, h, mask, ink = cut[k]; I = box(ink); F = flow.calc(see(M), see(I), None); yy, xx = np.mgrid[:S + 2 * P, :S + 2 * P].astype(np.float32); a = cv2.remap(I, xx + share * F[..., 0], yy + share * F[..., 1], cv2.INTER_LINEAR)
                W, H = (max(4, int(round(float(u ** (1 - share) * v ** share)))) for u, v in ((w, cut[m][2]), (h, cut[m][3]))); b = cv2.resize(a, (int(W * (S + 2 * P) / S), int(H * (S + 2 * P) / S)), interpolation=cv2.INTER_AREA); pw, ph = (b.shape[1] - W) // 2, (b.shape[0] - H) // 2
                out[y:y + h, x:x + w][mask > 0] = 255; X, Y = max(x + (w - W) // 2 - pw, 0), max(y + h - H - ph, 0); t = out[Y:Y + b.shape[0], X:X + b.shape[1]]; np.minimum(t, np.clip(255 - b[:t.shape[0], :t.shape[1]], 0, 255).astype(np.uint8), out=t)
            left = [k for k in left if k != m and k not in near[m]]
    return out


def printed(width, letters, size):
    """Rows of print with about so many letters."""
    from PIL import Image, ImageDraw, ImageFont
    f = ImageFont.truetype(FONT, size); text = (HEAD * (letters // 150 + 2)).split(); rows, cur, n = [], "", 0
    for w in text:
        if n >= letters: break
        if f.getlength(cur + " " + w) > .88 * width: rows.append(cur); cur = w
        else: cur = (cur + " " + w).strip()
        n += sum(c.isalpha() for c in w)
    rows.append(cur); im = Image.new("L", (width, int(1.5 * size * len(rows)) + size), 255); d = ImageDraw.Draw(im); [d.text((int(.06 * width), size // 2 + int(1.5 * size * i)), t, 30, font=f) for i, t in enumerate(rows)]; return np.array(im)


def things(width, H, r, n=60):
    """Things a person repeats: boxes, bullets, dashes, crosses, equal signs, each drawn anew with a slightly unsteady hand."""
    a = np.full((int(2.2 * H * (n // 12 + 1)) + int(2 * H), width), 255, np.uint8); pen = max(2, int(.09 * H)); u = lambda *q: np.int32([[x + r.normal(0, .045), y + r.normal(0, .045)] for x, y in q])
    for i in range(n):
        x, y = (1.5 + (i % 12) * .9 * width / 12 / H) * H, (1.2 + 2.2 * (i // 12)) * H; kind = i // 12 % 5; at = lambda *q: np.int32([[x + H * (c + r.normal(0, .045)), y + H * (e + r.normal(0, .045))] for c, e in q])
        for s in ([at((0, 0), (1, 0), (1, 1), (0, 1), (0, 0))], [at((.4, .4), (.5, .5), (.45, .55), (.4, .45))], [at((0, .5), (1, .5))], [at((0, 0), (1, 1)), at((1, 0), (0, 1))], [at((0, .3), (1, .3)), at((0, .7), (1, .7))])[kind]: cv2.polylines(a, [s], False, 60, pen if kind != 1 else 3 * pen, cv2.LINE_AA)
    return a


def chat(g, r): from_ = __import__("v18_degrade"); return from_.apply(from_.apply(g, from_.draw(r), r), from_.draw(r), r)


def jpeg(g, q): return cv2.imdecode(cv2.imencode(".jpg", g, [1, q])[1], 0)


def fit(g, n): s = n / max(g.shape); return cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g


def cases(g, seed):
    """name -> picture. Cases that need single letters are missing when the old measure cannot read the page."""
    from v18_letters_make import on_paper
    from v18_warning_check import photo
    r = np.random.default_rng([58, seed]); px = max(g.shape) / 1024; out = {"1 scan as it is": g}; s = straight(g); n = page_numbers(s, True, True) if s is not None else None
    for b in (.7, 1, 2): out[f"4 blur {b}"] = cv2.GaussianBlur(g, (0, 0), b * px)
    out |= {"5 small 1000": fit(g, 1000), "5 jpeg 40": jpeg(fit(g, 1600), 40), "5 chat twice": chat(g, r), "6 black and white": cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]}
    for k in (1, 2): out[f"7 phone {k}"] = cv2.cvtColor(photo(g, k, seed), cv2.COLOR_BGR2GRAY)
    h, w = g.shape; c = lambda a: cv2.warpAffine(g, cv2.getRotationMatrix2D((w / 2, h / 2), a, 1), (w, h), borderValue=int(np.median(g)))
    out |= {"12 upside down": g[::-1, ::-1].copy(), "12 sideways": np.rot90(g).copy(), "12 tilted 5": c(5), "12 white border": cv2.copyMakeBorder(g, 200, 200, 200, 200, cv2.BORDER_CONSTANT, value=255), "12 twice as large": cv2.resize(g, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)}
    if n is None: return out
    d = n[1]; p, H, many = d["p"], d["p"]["H"], len(d["p"]["x"])
    for a in (0, .25, .5, .75): out[f"3 traced {int(100 * a)}%"] = traced(s, d, a)
    for q in (.05, .2, .5): t = printed(w, int(q / (1 - q) * many), max(18, int(1.35 * H))); out[f"8 print {int(100 * q)}% of letters, header"] = np.vstack([t, g])
    rows = [min(p["y"][i] for i in r_) for r_ in p["rows"] if len(r_) >= 6]; m = int(np.sort(rows)[len(rows) // 2] - .3 * H) if rows else h // 2; t2 = printed(w, int(.125 * many), max(18, int(1.35 * H))); out["8 print 20%, worksheet"] = np.vstack([t2, s[:m], t2, s[m:]])
    for k in ("lined", "grey grid", "dark grid", "broken grid", "dotted"): out[f"9 {k}"] = on_paper(g, k, seed, H)
    box = s.copy(); [cv2.rectangle(box, (int(p["x"][i] + p["w"][i] / 2 - 1.1 * H), int(p["y"][i] + p["h"][i] - 1.7 * H)), (int(p["x"][i] + p["w"][i] / 2 + 1.1 * H), int(p["y"][i] + p["h"][i] + .5 * H)), 120, max(1, int(.05 * H))) for i in range(many)]; out["9 a box around each letter"] = box
    out["10 boxes, bullets, dashes"] = np.vstack([g, things(w, H, r)])
    ys = sorted((float(np.median(p["y"][r_])), float(np.median(p["y"][r_] + p["h"][r_]))) for r_ in p["rows"] if len(r_) >= 6); lines = []
    for a, b in ys:
        if not lines or a - lines[-1] > H: lines.append(a)
    for k in (3, 5, 8):
        if len(lines) > k: out[f"11 first {k} lines"] = s[:int((lines[k - 1] + lines[k]) / 2 + .8 * H)]
    return out


def people():
    """(20 to try things on, all others): files of everybody who is not in the practice list. The nine I had looked at before this list was made are among the 20."""
    fs = [f for f in sorted(Path("data/csafe").glob("*_s01_pLND_r01.png")) if f.name[:5] not in PRACTICE]; seen = "w0001 w0013 w0064 w0066 w0069 w0070 w0071 w0073 w0074".split(); more = [f.name[:5] for f in fs if f.name[:5] not in seen]
    tried = set(seen) | {more[i] for i in np.random.default_rng(1958).permutation(len(more))[:11]}; return [f for f in fs if f.name[:5] in tried], [f for f in fs if f.name[:5] not in tried]


def even(f): n = page_numbers(cv2.imread(str(f), 0)); return Path(f).name[:5], None if n is None else n["closest_quarter"]


if __name__ == "__main__":
    if sys.argv[1] == "show":
        C = cases(cv2.imread(sys.argv[2], 0), 1); T = []
        for k, v in C.items(): a = cv2.resize(v[:int(.45 * len(v)) if "first" not in k else len(v)], (700, int(700 * min(len(v) * (.45 if "first" not in k else 1), 9e9) / v.shape[1]))); a = np.pad(a[:420], ((30, max(0, 420 - len(a))), (0, 8)), constant_values=200)[:450]; cv2.putText(a, k, (5, 22), 0, .7, 0, 2); T.append(a)
        while len(T) % 5: T.append(np.full_like(T[0], 255))
        cv2.imwrite(sys.argv[3], np.vstack([np.hstack(T[i:i + 5]) for i in range(0, len(T), 5)])); print(len(C), "cases", list(C))
    else:
        fs = people()[1]
        with ProcessPoolExecutor(4) as ex: R = dict(ex.map(even, fs, chunksize=4))
        ok = sorted((v, k) for k, v in R.items() if v is not None); Path("results/v19_attack_even.json").write_text(json.dumps({"people": len(R), "measured": len(ok), "most_even_30": sorted(k for _, k in ok[:30]), "closest_quarter_of_these": [round(ok[0][0], 3), round(ok[29][0], 3)], "median_of_all": round(ok[len(ok) // 2][0], 3)}, indent=1) + "\n"); print(len(R), len(ok), ok[:3])
