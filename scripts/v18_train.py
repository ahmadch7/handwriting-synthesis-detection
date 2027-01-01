"""Task W: the training script of V18. Plan and order of the tests before V18: docs/v18_train_plan.md

python scripts/v18_train.py cut   LIST.csv LINES --not-in PRACTICE.csv     pages -> lines, V9's cutter with the second try. Stop and start again at any time
python scripts/v18_train.py table LINES [--leave-out F1] [...]             what a training would draw: counts and shares, no file names. Trains nothing
python scripts/v18_train.py train LINES OUT --init V9.pt --own flux2 zimage --leave-out-source flux1 "web flux"     WITHOUT A SWITCH THIS IS TODAY'S RECIPE (the readers of December 31). Changes:
      --balance family     fixed shares: every family alike, in it every source, then every person, then every page (--shares FILE changes them)
      --balance today      the default. 48,000 lines drawn once and used in each round, freely mixed: 26,000 real and 14,000 older AI lines, the sources in turn, at most 2,500 of each; 8,000 lines of the
                           run's own image tools (the sources named with --own), a plain draw. AI lines count 26/22. Every reader draws other lines.    turns, lines: two more ways, for comparison
      --leave-out F1       a whole family; --leave-out-source flux1   one source (test 0 only: a tool whose relatives stay in is not really unseen)
      --blur real | both   lines from pages blurred by 0 to 1.2 pixels; match: both, and in every batch the two sides are made equally sharp, scan against scan, photo against photo (the column kind must say how an AI page LOOKS)     --worst   the AI family with the highest loss counts more
      --res-aug .3  --grey-aug .3  --ema .999 (0 = the last step itself)  --lr 2e-4  --lr-down round | step

LIST.csv, columns  path,side,family,source,person,what,kind
  side     real | ai
  family   what leaves the training TOGETHER with --leave-out. FLUX.1 (also from the web) and Z-Image are one family. Everything drawn or redrawn by Qwen, homework too, is family Qwen
  source   the kind of page inside the family: one tool, one collection, "messy homework" ...
  person   who wrote it (real) or made it / which text (ai). Empty = unknown: counted, printed, and every such page stands for itself
  what     page | line. line = an old picture of one line, taken as it is
  kind     scan | phone | web | empty
Every reader is a function of (lines, settings, seed): what step 1,234 draws does not depend on workers, stops or earlier steps. Training ends after the last step, the best is never looked for."""
import argparse, csv, hashlib, json, multiprocessing, os, random, re, signal, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
CLOSED = re.compile(r"blind|locked|sealed", re.I)
NOT_ALLOWED = re.compile(r"google|gemini|nano.?banana|imagen(?![a-z])|openai|dall.?e(?![a-z])|(?<![a-z])(?:chat)?gpt", re.I)
SMALL, VIEWS, PER, SOFT, WIDTH = 1024, 3, 8, 1.2, 256          # pages under 1,024 pixels are left out on both sides; once as it is, twice as sent by chat; 8 lines a view
COLUMNS = ("path", "side", "family", "source", "person", "what", "kind"); KEPT = ("side", "family", "source", "person", "what", "kind", "known", "tool")
TODAY = (26000, 14000, 8000)          # of 48,000: real, older AI, the run's own image tools
CAP, OFTEN = 2500, 20          # today's readers took at most 2,500 lines of a source; a line drawn more often than 20 times is learned by heart
TOOLS = {"FLUX.1 or Z-Image (one decoder)": r"flux(?![ ._-]?2)|z[ ._-]?image", "FLUX.2": r"flux[ ._-]?2", "Qwen": r"qwen", "Mage": r"(?<![a-z])mage(?![a-z])", "Stable Diffusion": r"stable[ ._-]?diffusion|(?<![a-z])sd(?:xl|[ ._-]?[123])", "Seedream": r"seedream", "HiDream": r"hidream"}


# ---- the list
def read_list(f):
    """The rows, checked. Stops with a reason and a count, never with a file name."""
    with open(f, encoding="utf-8-sig", newline="") as h: rows = [{k: (r.get(k) or "").strip() for k in COLUMNS} for r in csv.DictReader(h)]
    bad = lambda why, n: (_ for _ in ()).throw(SystemExit(f"stopped: {n} rows, {why}")) if n else None; bad("the list is empty", not rows)
    bad("side must be real or ai", sum(r["side"] not in ("real", "ai") for r in rows)); bad("what must be page or line", sum(r["what"] not in ("page", "line") for r in rows)); bad("path, family and source must be filled in", sum(not (r["path"] and r["family"] and r["source"]) for r in rows))
    where = [f"{r['path']} {os.path.realpath(r['path'])}" for r in rows]          # the real place too: folders on the PC are links
    bad("blind, locked or sealed in the path, or in the place a link leads to", sum(bool(CLOSED.search(f"{w} {r['family']} {r['source']}")) for r, w in zip(rows, where))); bad("decoder copies, closed for V18", sum(bool(re.search(r"decoder.{0,3}cop", f"{r['family']} {r['source']}", re.I)) for r in rows)); bad("kind must be scan, phone, web or empty", sum(r["kind"] not in ("scan", "phone", "web", "") for r in rows)); bad("AI pages of Google or OpenAI", sum(r["side"] == "ai" and bool(NOT_ALLOWED.search(f"{w} {r['family']} {r['source']}")) for r, w in zip(rows, where)))
    bad("the same file twice", len(rows) - len({os.path.realpath(r["path"]) for r in rows})); bad("a family is on both sides", len({r["family"] for r in rows if r["side"] == "ai"} & {r["family"] for r in rows if r["side"] == "real"})); bad("the file is not there", sum(not os.path.exists(r["path"]) for r in rows))
    for r in rows: r["key"] = hashlib.sha256(Path(r["path"]).as_posix().encode()).hexdigest()[:16]; r["known"] = bool(r["person"]); r["tool"] = next((t for t, x in TOOLS.items() if r["side"] == "ai" and re.search(x, f"{r['source']} {r['path']} {os.path.realpath(r['path'])}", re.I)), ""); r["person"] = r["person"] or r["key"]
    return rows


def one_family_a_tool(rows, allowed=()):
    """A tool whose name stands in the source, the family or the path of two families would stay in training when one of them is left out."""
    seen = {t: sorted({r["family"] for r in rows if r["side"] == "ai" and re.search(x, f"{r['family']} {r['source']} {r['path']} {os.path.realpath(r['path'])}", re.I)}) for t, x in TOOLS.items()}; two = {t: f for t, f in seen.items() if len(f) > 1}
    wrong = {t: f for t, f in two.items() if not any(a.lower() in t.lower() for a in allowed)}
    if wrong: raise SystemExit("stopped: one tool in several families: " + "; ".join(f"{t} in {f}" for t, f in wrong.items()) + ". Put them into one family, or allow it with --same-tool-ok")
    if two: print("ALLOWED BY HAND, one tool in several families:", two)
    return two


# ---- cut: lines on disk, each one sharp and softened
def store(f, b):
    t = f.with_suffix(".part"); t.write_bytes(b); os.replace(t, f)


def png(x): return cv2.imencode(".png", x)[1].tobytes()


def cut_one(job):
    """One page: the lines of its three views. Every line twice: as it is, and at the SAME place from the page blurred by 0 to 1.2 pixels (of a 1,024-pixel page) before it was sent by chat."""
    from hwsd.preprocess.pipeline import page_lines
    from v10_build import grey, recapture
    r, out = job; out = Path(out); done = out / "pages" / f"{r['key']}.json"
    if done.exists(): return "done before"
    cv2.setNumThreads(1); info = {k: r[k] for k in (*KEPT, "key")} | {"lines": [], "why": ""}
    try:
        g = grey(r["path"]); blurred = lambda x, s: cv2.GaussianBlur(x, (0, 0), s) if s > .05 else x
        if g is None: info["why"] = "cannot be read"
        elif r["what"] == "line": store(out / "lines" / f"{r['key']}_0_00.png", png(g)); info["lines"] = [[0, 0, 0.]]          # softened when it is drawn, scale: median of the pages
        elif max(g.shape) < SMALL: info["why"] = "too small"
        else:
            for v in range(VIEWS):
                k = f"{r['key']}-{v}"; s = random.Random(f"{k}-soft").uniform(0, SOFT) * max(g.shape) / 1024; a, b = ((recapture(x, random.Random(k)) if v else x) for x in (g, blurred(g, s))); at, box = {}, {}; L = page_lines(a, rescue=True, twin=b, twins=at, where=box)
                for j, l in sorted(random.Random(f"{k}-lines").sample(list(enumerate(L)), min(PER, len(L))), key=lambda z: z[0]): store(out / "lines" / f"{r['key']}_{v}_{j:02d}.png", png(l)); store(out / "lines" / f"{r['key']}_{v}_{j:02d}s.png", png(at[id(l)])); info["lines"].append([v, j, round(64 / box[id(l)][3] * max(a.shape) / 1024, 3)])
            info["why"] = "" if info["lines"] else "no line found"
    except (cv2.error, ValueError, IndexError, ZeroDivisionError, OSError) as e: info["why"] = f"error {type(e).__name__}"; info["lines"] = []
    store(done, json.dumps(info).encode()); return info["why"] or "cut"


def cutter():
    """Lines cut by other code must not be mixed."""
    here = Path(__file__).resolve().parent; return hashlib.sha256(b"".join((here / f).read_bytes().replace(b"\r\n", b"\n") for f in ("../src/hwsd/preprocess/pipeline.py", "v10_build.py"))).hexdigest()[:16]


def overlap(rows, others):
    """(files, people, real sources with the same name) of the training list that are also in another list. Files: the same place or the same bytes. People: the same source and person."""
    look = lambda f: hashlib.sha256(Path(f).read_bytes()).digest(); fs = [x["path"] for x in others]; there = {os.path.realpath(f) for f in fs}; size = {os.path.getsize(f) for f in fs}; twin = {look(f) for f in fs}; who = lambda r: (r["source"].lower(), r["person"].lower())
    shared = {r["source"].lower() for r in rows if r["side"] == "real"} & {r["source"].lower() for r in others if r["side"] == "real"}
    return sum(os.path.realpath(r["path"]) in there or (os.path.getsize(r["path"]) in size and look(r["path"]) in twin) for r in rows), len({who(r) for r in rows if r["known"]} & {who(r) for r in others if r["known"]}), sorted(shared)


def cut(o):
    rows, out = read_list(o.list), Path(o.lines); allowed = one_family_a_tool(rows, o.same_tool_ok); compared = []
    for f in o.not_in:
        other = read_list(f); n, m, same = overlap(rows, other)
        if n or m: raise SystemExit(f"stopped: {n} training files and {m} people of the training are also in a list of --not-in")
        print(f"real sources with the same name in both lists: {len(same)}", same)
        if not same and any(x["side"] == "real" for x in other) and not o.other_names_ok: raise SystemExit("stopped: no real source has the same name in both lists, so the same people cannot be found. Write the names alike, or --other-names-ok if the collections really are different")
        compared.append({"list": hashlib.sha256(Path(f).read_bytes()).hexdigest()[:16], "pages": len(other), "real sources in both": len(same), "person unknown": sum(not x["known"] for x in other)}); print("compared with a list:", compared[-1])
    print(f"person unknown: {sum(not r['known'] for r in rows)} of {len(rows)} training pages" + ("" if compared else " | NOT COMPARED with any practice list: train will refuse these lines"))
    [(out / d).mkdir(parents=True, exist_ok=True) for d in ("lines", "pages")]; s = {"cutter": cutter(), "views": VIEWS, "per": PER, "soft": SOFT, "small": SMALL}; f = out / "settings.json"
    if f.exists() and {k: v for k, v in json.loads(f.read_text()).items() if k in s} != s: raise SystemExit("stopped: these lines were cut with other settings or other code; use a new folder")
    store(f, json.dumps(s | {"compared": [], "one tool in several families, allowed": allowed}, indent=1).encode()); keys = {r["key"] for r in rows}; gone = [p for p in (out / "pages").glob("*.json") if p.stem not in keys]
    if gone: raise SystemExit(f"stopped: the folder holds {len(gone)} pages that are not in this list; use a new folder")
    old = {p.stem: json.loads(p.read_text()) for p in (out / "pages").glob("*.json")}; moved = sum(any(old[r["key"]][k] != r[k] for k in KEPT) for r in rows if r["key"] in old)
    if moved: raise SystemExit(f"stopped: {moved} pages have another side, family, source or person than when they were cut; use a new folder")
    with ProcessPoolExecutor(o.workers, mp_context=multiprocessing.get_context("spawn")) as ex: c = Counter(ex.map(cut_one, [(r, str(out)) for r in rows], chunksize=4))
    store(f, json.dumps(s | {"compared": compared, "one tool in several families, allowed": allowed}, indent=1).encode()); store(out / "complete.json", json.dumps({"pages": len(rows)}).encode()); print(dict(c)); return dict(c)


# ---- what is drawn
def load(lines):
    f = Path(lines); P = [json.loads(p.read_text()) for p in sorted((f / "pages").glob("*.json"))]
    if not (f / "complete.json").exists() or json.loads((f / "complete.json").read_text())["pages"] != len(P): raise SystemExit("stopped: cutting is not finished")
    m = [l[2] for p in P for l in p["lines"] if p["what"] == "page"]; m = float(np.median(m)) if m else 1.8
    for p in P: p["lines"] = [(v, j, z or m) for v, j, z in p["lines"]]
    return [p for p in P if p["lines"]], P


def slots(share, n):
    """n places for the names in share, so that after EVERY place each name has had its share, give or take one."""
    names = sorted(share); w = np.array([share[k] for k in names], float); w /= w.sum(); due = np.zeros(len(w)); out = np.empty(n, int)
    for i in range(n): due += w; out[i] = k = int(np.argmax(due)); due[k] -= 1
    return [names[k] for k in out]


class Draw:
    """batch(step): which line, for every place of the batch. A function of the settings, the seed and the step alone."""

    def __init__(self, pages, seed, steps, batch=64, balance="turns", leave_out=(), shares=None, rounds=4, own=(), leave_out_source=(), older_ok=()):
        known = {p["family"] for p in pages}; lost = set(leave_out) - known
        if lost: raise SystemExit(f"stopped: no such family in the lines: {sorted(lost)}. There are {sorted(known)}")
        shares = shares or {}; wrong = set(shares) - {"families", "sources"} | set(shares.get("families", {})) - known | set(shares.get("sources", {})) - {p["source"] for p in pages}
        if wrong: raise SystemExit(f"stopped: the share file names what is not in the lines: {sorted(wrong)}")
        lost = set(leave_out_source) - {p["source"] for p in pages}
        if lost: raise SystemExit(f"stopped: no such source in the lines: {sorted(lost)}")
        pages = [p for p in pages if p["family"] not in leave_out and p["source"] not in leave_out_source]; self.older_ok = set(older_ok); self.seed, self.half, self.balance, self.tree, self.plan, self.share, self.pages, self.steps, self.extra = seed, batch // 2, balance, {}, {}, {}, {}, steps, 1.
        if balance == "today": self.today(pages, set(own), steps * batch, rounds); return
        for side in ("real", "ai"):
            T = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
            for p in pages:
                if p["side"] == side: T[p["family"]][p["source"]][p["person"]].append(p)
            if not T: raise SystemExit(f"stopped: no {side} pages are left")
            if balance == "turns":          # today: one line of every source in turn, at most CAP of each, until a round is full; the same lines for every reader, in each round in another order
                n = -(-steps * self.half // rounds); pool, heap = [], [random.Random(f"pool-{side}-{f}-{s}").sample(L := [(p, *l) for q in sorted(T[f][s]) for p in T[f][s][q] for l in p["lines"]], min(CAP, len(L))) for f in sorted(T) for s in sorted(T[f])]
                for i in range(CAP): pool += [h[i] for h in heap if i < len(h)]
                pool = pool[:n]; order = []
                for k in range(rounds):
                    at = len(order)
                    for again in range(n // len(pool) + 1): x = pool[:]; random.Random(f"{seed}-{side}-{k}-{again}").shuffle(x); order += x
                    order = order[:at + n]
                self.plan[side] = order[:steps * self.half]; c = Counter(); w = Counter(); [(c.update([(side, p["family"], p["source"])]), w.update([p["key"]])) for p, *_ in self.plan[side]]; t = len(self.plan[side]); self.share |= {k: v / t for k, v in c.items()}; self.pages[side] = {k: v / t for k, v in w.items()}; continue
            if balance == "lines": F = {f: sum(len(p["lines"]) for q in S.values() for ps in q.values() for p in ps) for f, S in T.items()}; Q = {f: {s: sum(len(p["lines"]) for ps in q.values() for p in ps) for s, q in S.items()} for f, S in T.items()}
            else: F = {f: float(shares.get("families", {}).get(f, 1)) for f in T}; Q = {f: {s: float(shares.get("sources", {}).get(s, 1)) for s in S} for f, S in T.items()}
            if min([*F.values(), *(v for q in Q.values() for v in q.values())]) <= 0: raise SystemExit("stopped: every share must be above 0; use --leave-out to leave a family out")
            fam = slots(F, steps * self.half); it = {f: iter(slots(Q[f], fam.count(f))) for f in F}; self.plan[side] = [(f, next(it[f])) for f in fam]; t = sum(F.values()); self.share |= {(side, f, s): F[f] / t * v / sum(Q[f].values()) for f in F for s, v in Q[f].items()}
            self.pages[side] = {p["key"]: self.share[side, f, s] * (len(p["lines"]) / sum(len(x["lines"]) for ps in q.values() for x in ps) if balance == "lines" else 1 / len(q) / len(ps)) for f, S in T.items() for s, q in S.items() for ps in q.values() for p in ps}
            self.tree[side] = {(f, s): [q[k] for k in sorted(q)] if balance == "family" else [[p] for k in sorted(q) for p in q[k] for _ in p["lines"]] for f, S in T.items() for s, q in S.items()}          # by lines: a page counts as often as it has lines
        self.fam()

    def today(self, pages, own, total, rounds):
        """As scripts/v18_left_out.py on the PC feeds its readers."""
        lost = own - {p["source"] for p in pages if p["side"] == "ai"}
        if lost or not own: raise SystemExit(f"stopped: --balance today needs --own with the sources of the run's image tools" + (f"; not in the lines: {sorted(lost)}" if lost else ""))
        hidden = sorted({f"{p['source']} ({p['tool']})" for p in pages if p["side"] == "ai" and p["tool"] and p["source"] not in own | self.older_ok})
        if hidden: raise SystemExit(f"stopped: image tools that are neither --own nor left out would be fed as older AI lines: {hidden}. Name them in --own, leave them out (--leave-out-source), or allow them with --older-ok")
        if total % rounds: raise SystemExit("stopped: lines and rounds do not divide evenly")
        size = total // rounds; want = [size * k // sum(TODAY) for k in TODAY[1:]]; want = [size - sum(want), *want]; pool = []; rnd = random.Random(f"{self.seed}-today"); lines = defaultdict(list); [lines[p["side"], p["family"], p["source"]].append((p, *l)) for p in sorted(pages, key=lambda p: p["key"]) for l in p["lines"]]
        for n, name, test in ((want[0], "real", lambda k: k[0] == "real"), (want[1], "older AI", lambda k: k[0] == "ai" and k[2] not in own)):
            heap = [rnd.sample(lines[k], min(CAP, len(lines[k]))) for k in sorted(lines) if test(k)]; got = [h[i] for i in range(CAP) for h in heap if i < len(h)]
            if len(got) < n: raise SystemExit(f"stopped: {len(got)} {name} lines are there (at most {CAP} of a source), {n} are needed. Take a smaller --per-round")
            pool += got[:n]
        tools = [x for k in sorted(lines) if k[0] == "ai" and k[2] in own for x in lines[k]]; pool += rnd.sample(tools * -(-want[2] // len(tools)), want[2]); self.extra = want[0] / (want[1] + want[2]); self.pool = want; order = []
        for k in range(rounds): x = pool[:]; random.Random(f"{self.seed}-round-{k}").shuffle(x); order += x
        self.plan = order
        for side in ("real", "ai"): mine = [p for p, *_ in pool if p["side"] == side]; c, w = Counter((side, p["family"], p["source"]) for p in mine), Counter(p["key"] for p in mine); self.share |= {k: v / len(mine) for k, v in c.items()}; self.pages[side] = {k: v / len(mine) for k, v in w.items()}
        self.fam()

    def fam(self): self.family_share = {side: {f: sum(v for (a, b, _), v in self.share.items() if (a, b) == (side, f)) for f in {k[1] for k in self.share if k[0] == side}} for side in ("real", "ai")}

    def side_lines(self, side): return self.steps * self.half if self.balance != "today" else self.steps * self.half * 2 * (self.pool[0] if side == "real" else self.pool[1] + self.pool[2]) // sum(self.pool)

    def batch(self, step):
        if self.balance == "today": n = 2 * self.half; return [(p["side"], p["family"], p["source"], p, v, j, z, random.Random(f"{self.seed}-{step}-{i}").randrange(1 << 60)) for i, (p, v, j, z) in enumerate(self.plan[step * n:(step + 1) * n])]
        out = []
        for side in ("real", "ai"):
            for i in range(self.half):
                if self.balance == "turns": p, v, j, z = self.plan[side][step * self.half + i]; out.append((side, p["family"], p["source"], p, v, j, z, random.Random(f"{self.seed}-{step}-{side}-{i}").randrange(1 << 60))); continue
                f, s = self.plan[side][step * self.half + i]; r = random.Random(f"{self.seed}-{step}-{side}-{i}"); ps = r.choice(self.tree[side][f, s]); p = r.choice(ps); v, j, z = r.choice(p["lines"]); out.append((side, f, s, p, v, j, z, r.randrange(1 << 60)))
        return out


def window(d, root, blur, grey_aug, res_aug, res_low=.4):
    """One 64 x 256 window before contrast and noise, and its random numbers. The same treatment for both sides; only blur="real" is one-sided, on purpose."""
    from hwsd.detector.dataset import camera_capture_grey, random_resolution, random_stroke_width
    from hwsd.detector.lines import normalize_text_height
    side, _, _, p, v, j, z, seed = d; r = random.Random(seed); soft = blur in ("both", "match") or (blur == "real" and side == "real"); f = root / "lines" / f"{p['key']}_{v}_{j:02d}{'s' if soft and p['what'] == 'page' else ''}.png"
    x = cv2.imdecode(np.fromfile(str(f), np.uint8), 0)
    if x is None: raise RuntimeError("a line picture is missing or broken; cut again in a new folder")
    k = r.uniform(0, SOFT) * z          # drawn always, so that the switch changes nothing else
    if soft and p["what"] == "line" and k > .05: x = cv2.GaussianBlur(x, (0, 0), k * x.shape[0] / 64)
    x = random_resolution(random_stroke_width(normalize_text_height(camera_capture_grey(x, r, grey_aug)), r), r, res_aug, res_low, .8); w = x.shape[1]
    if w >= WIDTH: a = r.randint(0, w - WIDTH); x = x[:, a:a + WIDTH]
    else: x = np.concatenate([x, np.full((64, WIDTH - w), 255, np.uint8)], 1)
    return x, r


def finish(x, r):
    """Contrast, brightness and grain: drawn without looking at the side, after everything that changes sharpness."""
    x = x.astype(np.float32) / 255; c, m, b, n = r.random() < .5, r.uniform(.8, 1.2), r.uniform(-.1, .1), r.random() < .3
    if c: x = (x - .5) * m + .5 + b
    if n: x = x + np.random.default_rng(r.randrange(1 << 60)).standard_normal(x.shape, np.float32) * .02
    return np.clip(x, 0, 1).astype(np.float32)


def picture(*a): return finish(*window(*a))


def soften(x, s, how="gauss"):
    """Three ways to lose sharpness, about equally strong at the same s (pixels): a Gaussian, an out-of-focus disc, and a picture made small and large again."""
    if s <= .05: return x
    if how == "gauss": return cv2.GaussianBlur(x, (0, 0), s)
    if how == "disc": r = 2 * s; n = int(np.ceil(r)); y, z = np.mgrid[-n:n + 1, -n:n + 1]; k = np.clip(r + .5 - np.hypot(y, z), 0, 1); return cv2.filter2D(x, -1, k / k.sum(), borderType=cv2.BORDER_REPLICATE)
    f = 1 / max(3.46 * s, 1.); h, w = x.shape; return cv2.resize(cv2.resize(x, (max(4, round(w * f)), max(4, round(h * f))), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_CUBIC)


def soften_to(x, goal, how="gauss"):
    """The least softening that brings a line down to this sharpness (stroke_sharpness, as in the blur check)."""
    from hwsd.detector.lines import stroke_sharpness
    lo, hi = 0., 8.
    for _ in range(7): m = (lo + hi) / 2; s = stroke_sharpness(soften(x, m, how)); lo, hi = (m, hi) if s is not None and s > goal else (lo, m)
    return soften(x, hi, how)


WAYS = ("gauss", "disc", "small")


def match(X, d, seed, tell=None):
    """Every AI line gets a real line of the same kind of picture (scan, phone, web), and the SHARPER of the two is softened until both are equally sharp. So in every batch and inside every kind
    both sides have the same spread, and softness says nothing. The way of softening is drawn for each line, and afterwards half of the pairs get a further softening, the same for both lines: if mostly
    one side needed softening, "has been softened" must not become a sign of that side. Lines without a partner of their kind take one of another kind; lines left over are brought to the sharpness of some pair.
    tell: a list that gets, for each pair, (same kind, which side was softened, sharpness of both)."""
    from hwsd.detector.lines import stroke_sharpness
    r = random.Random(seed); S = [stroke_sharpness(x) for x in X]; groups = defaultdict(lambda: ([], [])); [groups[q[3]["kind"]][q[0] == "ai"].append(i) for i, q in enumerate(d) if S[i] is not None]; pairs, rest = [], ([], [])
    for k in sorted(groups): a, b = groups[k]; r.shuffle(a); r.shuffle(b); n = min(len(a), len(b)); pairs += zip(a[:n], b[:n]); rest[0].extend(a[n:]); rest[1].extend(b[n:])
    n = min(map(len, rest)); pairs += zip(rest[0][:n], rest[1][:n]); goals = [min(S[a], S[b]) for a, b in pairs]
    for (a, b), g in zip(pairs, goals):
        i = a if S[a] > S[b] else b; X[i] = soften_to(X[i], g, r.choice(WAYS)) if S[i] > g else X[i]; more, s, way = r.random() < .5, r.uniform(.3, 1.2), r.choice(WAYS)
        if tell is not None: tell.append((d[a][3]["kind"] == d[b][3]["kind"], "real" if i == a else "ai", a, b, more))
        if more: X[a], X[b] = soften(X[a], s, way), soften(X[b], s, way)
    for i in rest[0][n:] + rest[1][n:]:
        g = r.choice(goals) if goals else S[i]
        if S[i] > g: X[i] = soften_to(X[i], g, r.choice(WAYS))
    return X


def fine_detail(x):
    """A second measure of sharpness that the matching does not use: the share of the energy of the brightness steps in the upper half of the frequencies along the line."""
    e = (np.abs(np.fft.rfft(np.diff(x.astype(np.float32), axis=1), axis=1)) ** 2).sum(0); return float(e[len(e) // 2:].sum() / max(e.sum(), 1e-9))


def match_report(batches, steps=30):
    """What the matching does to the batches of this training. Stops if the kinds of the AI pages are not known or do not meet their like."""
    from hwsd.detector.lines import stroke_sharpness
    same, side, own, second = [], Counter(), [], []
    for s in range(min(steps, len(batches))):
        d = batches.draw.batch(s); X = match([window(q, batches.root, "both", batches.grey_aug, batches.res_aug, batches.res_low)[0] for q in d], d, f"{batches.draw.seed}-{s}-match", T := []); same += [t[0] for t in T]; side.update(t[1] for t in T); softer = lambda f, a, b: (f(X[b]) < f(X[a])) + .5 * (f(X[b]) == f(X[a])); own += [softer(lambda x: stroke_sharpness(x) or 0, a, b) for _, _, a, b, _ in T]; second += [softer(fine_detail, a, b) for _, _, a, b, _ in T]
    out = {"pairs of the same kind": round(float(np.mean(same)), 3), "share of pairs in which the real line was softened": round(side["real"] / len(same), 3), "AI line softer than its partner, by the measure used": round(float(np.mean(own)), 3), "by fine detail": round(float(np.mean(second)), 3)}; print("matching:", out)
    if out["pairs of the same kind"] < .9: raise SystemExit("stopped: fewer than 9 in 10 pairs are of the same kind of picture. Give every AI page its kind, by how it LOOKS (phone: a photo of a page; scan: flat), and shares that fit")
    return out


class Batches:
    """For a DataLoader: item = step, so several workers prepare whole batches and the order stays."""

    def __init__(self, draw, root, blur, grey_aug, families, res_aug=.3, res_low=.4): self.res_low = res_low; self.draw, self.root, self.blur, self.grey_aug, self.families, self.res_aug = draw, Path(root), blur, grey_aug, families, res_aug

    def __len__(self): return self.draw.steps

    def __getitem__(self, step):
        cv2.setNumThreads(1); d = self.draw.batch(step); w = [window(q, self.root, self.blur, self.grey_aug, self.res_aug, self.res_low) for q in d]; X = [x for x, _ in w]; X = match(X, d, f"{self.draw.seed}-{step}-match") if self.blur == "match" else X; return np.stack([finish(x, r) for x, (_, r) in zip(X, w)])[:, None], np.array([q[0] == "ai" for q in d], np.float32), np.array([self.families.index(q[1]) if q[0] == "ai" else -1 for q in d])


# ---- the family with the highest loss gets more weight (AI side only: the real side keeps its shares, so that the switch does not touch false alarms by itself)
class Worst:
    LOW, HIGH = .5, 3.          # no family below half or above three times its fixed share

    def __init__(self, share, on, eta=2., keep=.98, wait=200): self.names = sorted(share); self.share = np.array([share[k] for k in self.names]); self.on, self.eta, self.keep, self.wait = on, eta, keep, wait; self.loss, self.step = np.full(len(share), np.nan), 0

    def weights(self):
        """What one line of each family counts; the average over the AI side stays 1."""
        if not self.on or self.step < self.wait or np.isnan(self.loss).any(): return np.ones(len(self.share))
        raw = np.exp(self.eta * (self.loss - self.loss.max())); lo, hi = -20., 20.
        for _ in range(60): m = (lo + hi) / 2; w = np.clip(raw * np.exp(m), self.LOW, self.HIGH); lo, hi = (m, hi) if (w * self.share).sum() < 1 else (lo, m)          # the factor that brings the average back to 1, inside the limits
        return w

    def see(self, loss, fam):
        for i in range(len(self.share)):
            if (fam == i).any(): v = float(loss[fam == i].mean()); self.loss[i] = v if np.isnan(self.loss[i]) else self.keep * self.loss[i] + (1 - self.keep) * v
        self.step += 1


# ---- training
def lines_hash(pages, lines): return hashlib.sha256(json.dumps([[p[k] for k in ("key", *KEPT, "lines")] for p in pages]).encode() + (Path(lines) / "settings.json").read_bytes()).hexdigest()[:16]


def settings(o, pages):
    return {"lines": lines_hash(pages, o.lines), "init": hashlib.sha256(Path(o.init).read_bytes()).hexdigest()[:16], "steps": o.steps or o.per_round * o.rounds // o.batch, "batch": o.batch, "lr": o.lr, "weight_decay": o.weight_decay, "balance": o.balance, "leave_out": sorted(o.leave_out), "blur": o.blur,
            "worst": o.worst, "grey_aug": o.grey_aug, "res_aug": o.res_aug, "res_low": o.res_low, "ema": o.ema, "lr_down": o.lr_down, "own": sorted(o.own), "leave_out_source": sorted(o.leave_out_source), "older_ok": sorted(o.older_ok), "rounds": o.rounds, "shares": json.loads(Path(o.shares).read_text()) if o.shares else None, "code": hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]}


def reader(o, k, pages, build=None, stop_at=None):
    """Reader number k. stop_at: for tests, stop as if the power went out after that step."""
    import torch
    from torch.utils.data import DataLoader, Subset
    s = settings(o, pages) | {"seed": k}; out = Path(o.out); final, half = out / f"reader_{k}.pt", out / f"reader_{k}.half"; out.mkdir(parents=True, exist_ok=True); note = out / f"reader_{k}.json"
    if final.exists():
        if json.loads(note.read_text())["settings"] != s: raise SystemExit("stopped: a reader with other settings is in this folder; use a new one")
        print(f"reader {k} is finished already"); return final
    if build is None: from hwsd.detector.model import build_detector; build = lambda: build_detector(pretrained=False)
    torch.manual_seed(k); torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False; dev = o.device if o.device != "auto" else "cuda" if torch.cuda.is_available() else "cpu"; steps = s["steps"]; draw = Draw(pages, k, steps, o.batch, o.balance, o.leave_out, s["shares"], o.rounds, o.own, o.leave_out_source, o.older_ok); worst = Worst(draw.family_share["ai"], o.worst)
    net = build().to(dev); A = torch.optim.swa_utils; average = lambda: A.AveragedModel(net, multi_avg_fn=A.get_ema_multi_avg_fn(o.ema), use_buffers=True) if o.ema else None; opt = torch.optim.AdamW(net.parameters(), lr=o.lr, weight_decay=o.weight_decay); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps if o.lr_down == "step" else o.rounds); each = -(-steps // o.rounds); scaler = torch.amp.GradScaler(enabled=dev == "cuda"); start = 0
    if half.exists():
        h = torch.load(half, map_location=dev, weights_only=False)
        if h["settings"] != s: raise SystemExit("stopped: a half-finished reader with other settings is in this folder; use a new one")
        net.load_state_dict(h["net"]); avg = average(); avg and avg.load_state_dict(h["avg"]); torch.set_rng_state(h["random"].cpu()); opt.load_state_dict(h["opt"]); sched.load_state_dict(h["sched"]); scaler.load_state_dict(h["scaler"]); worst.loss, worst.step, start = h["loss"], h["step"], h["step"]; print(f"reader {k}: going on at step {start} of {steps}")
    else: net.load_state_dict(torch.load(o.init, map_location=dev, weights_only=True)); avg = average()
    def keep(n): t = half.with_suffix(".part"); torch.save({"settings": s, "net": net.state_dict(), "avg": avg.state_dict() if avg else None, "random": torch.get_rng_state(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(), "loss": worst.loss, "step": n}, t); os.replace(t, half)
    data = Batches(draw, o.lines, o.blur, o.grey_aug, worst.names, o.res_aug, o.res_low); dl = DataLoader(Subset(data, range(start, steps)), batch_size=None, num_workers=o.workers, pin_memory=dev == "cuda"); net.train(); o.blur == "match" and not start and match_report(data); t0, n = time.time(), start
    asked = []; before = signal.signal(signal.SIGINT, lambda *_: asked.append(1))          # Ctrl-C is obeyed after a whole step, so that the saved state is one the training really had
    try:
        for x, y, fam in dl:
            x, y, fam = torch.as_tensor(x).to(dev), torch.as_tensor(y).to(dev), np.asarray(fam); w = np.where(fam >= 0, draw.extra * worst.weights()[fam], 1.)
            with torch.autocast(dev, enabled=dev == "cuda"): l = torch.nn.functional.binary_cross_entropy_with_logits(net(x).squeeze(1), y, reduction="none")
            loss = (l * torch.as_tensor(w, dtype=l.dtype, device=dev)).mean()
            if not torch.isfinite(loss): raise RuntimeError(f"the loss is not a number at step {n}")
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); avg and avg.update_parameters(net); worst.see(l.detach().float().cpu().numpy(), fam); n += 1
            if o.lr_down == "step" or n % each == 0: sched.step()
            if stop_at and n == stop_at: return None          # nothing is saved here: the last regular save counts
            if (n % o.save == 0 or asked) and n < steps: keep(n)
            if asked and n < steps: print(f"stopped at step {n} of {steps}; the same command goes on from there"); raise SystemExit(130)
            if n % 100 == 0: print(f"reader {k}: {n} of {steps}, loss {float(loss.detach()):.3f}, {(n - start) * o.batch / (time.time() - t0):.0f} lines a second", flush=True)
    finally: signal.signal(signal.SIGINT, before)
    note.write_text(json.dumps({"settings": s, "last loss by AI family": {f: round(float(v), 4) for f, v in zip(worst.names, worst.loss)}, "last weight by AI family": {f: round(float(v), 3) for f, v in zip(worst.names, worst.weights())}}, indent=1)); t = final.with_suffix(".part"); torch.save({a: b.cpu() for a, b in (avg.module if avg else net).state_dict().items()}, t); os.replace(t, final); half.unlink(missing_ok=True); return final


def table(o):
    """Counts and shares. "draws a line" is the column to look at: a line that is drawn 50 times is learned by heart."""
    pages, every = load(o.lines); steps = o.steps or o.per_round * o.rounds // o.batch; d = Draw(pages, 0, steps, o.batch, o.balance, o.leave_out, json.loads(Path(o.shares).read_text()) if o.shares else None, o.rounds, o.own, o.leave_out_source, o.older_ok); rows = []; why = defaultdict(Counter); [why[p["side"], p["family"], p["source"]].update([p["why"] or "cut"]) for p in every]
    for (side, f, s), v in sorted(d.share.items()):
        ps = [p for p in pages if (p["side"], p["family"], p["source"]) == (side, f, s)]; n = sum(len(p["lines"]) for p in ps); older = o.balance == "turns" or o.balance == "today" and s not in o.own; used = min(n, CAP) if older else n; rows.append({"side": side, "family": f, "source": s, "pages": len(ps), "people": len({p["person"] for p in ps if p["known"]}), "person unknown": sum(not p["known"] for p in ps), "lines": n, "share of the side": round(v, 4), "draws a line": round(v * d.side_lines(side) / used, 1), "not used": dict(why[side, f, s] - Counter({"cut": len(ps)}))})
    for r in rows: print("  ".join(f"{k}: {v}" for k, v in r.items() if v not in ({}, 0)))
    by = {p["key"]: p for p in pages}; info = {"often": [r["source"] for r in rows if r["draws a line"] > OFTEN], "lines": {s: d.side_lines(s) for s in ("real", "ai")}}
    for side, w in d.pages.items():
        who = Counter(); [who.update({(by[k]["source"], by[k]["person"]): v}) for k, v in w.items()]; part = lambda test: round(sum(v for k, v in w.items() if test(by[k])), 3); info[side] = {"one page at most": round(max(w.values()), 4), "one person at most": round(max(who.values()), 4), "phone photos": part(lambda p: p["kind"] == "phone"), "kind not given": part(lambda p: not p["kind"]), "single old lines (blurred after cutting, pages before)": part(lambda p: p["what"] == "line")}
        print(f"{side}, shares of the lines drawn:", "  ".join(f"{k}: {v:.1%}" for k, v in info[side].items()))
    if o.blur == "both" and abs(info["real"]["single old lines (blurred after cutting, pages before)"] - info["ai"]["single old lines (blurred after cutting, pages before)"]) > .1: print("CAREFUL: the two sides hold different shares of single lines, so --blur both is not the same treatment for both")
    print(f"{steps} steps of {o.batch} lines", f"| more than {OFTEN} draws a line: {info['often']}" if info["often"] else ""); return rows, info


def may_train(o):
    """What the trainer refuses, and how a person can allow it."""
    s = json.loads((Path(o.lines) / "settings.json").read_text()); least = o.least_phone if o.least_phone is not None else 1 / 3 if o.balance == "family" else 0.
    if not s.get("compared"): raise SystemExit("stopped: these lines were never compared with a practice list. Run cut again with --not-in, it takes seconds")
    _, info = table(o)
    if info["often"] and not o.repeat_ok: raise SystemExit(f"stopped: lines of {info['often']} would be drawn more than {OFTEN} times. Smaller shares, more pages, or --repeat-ok")
    if info["real"]["phone photos"] < least: raise SystemExit(f"stopped: {info['real']['phone photos']:.0%} of the real lines are phone photos, {least:.0%} are wanted. Change the shares, or --least-phone")


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="do", required=True); c = sub.add_parser("cut"); c.add_argument("list"); c.add_argument("lines"); c.add_argument("--workers", type=int, default=10); c.add_argument("--not-in", nargs="*", default=[], help="lists of practice and limit pages, same columns: no file and no person may be in both"); c.add_argument("--other-names-ok", action="store_true"); c.add_argument("--same-tool-ok", nargs="*", default=[], help="names of tools that may stand in two families")
    for what in ("table", "train"):
        q = sub.add_parser(what); q.add_argument("lines"); q.add_argument("--leave-out", nargs="*", default=[]); q.add_argument("--leave-out-source", nargs="*", default=[]); q.add_argument("--older-ok", nargs="*", default=[]); q.add_argument("--balance", choices=["today", "turns", "family", "lines"], default="today"); q.add_argument("--own", nargs="*", default=[], help="sources that are the run's own image tools, for --balance today"); q.add_argument("--blur", choices=["off", "real", "both", "match"], default="off"); q.add_argument("--worst", action="store_true"); q.add_argument("--shares")
        q.add_argument("--batch", type=int, default=64); q.add_argument("--per-round", type=int, default=48000); q.add_argument("--rounds", type=int, default=4); q.add_argument("--steps", type=int, default=0, help="instead of lines and rounds")
        if what == "train": q.add_argument("out"); q.add_argument("--init", required=True); q.add_argument("--readers", type=int, default=2); q.add_argument("--lr", type=float, default=2e-4); q.add_argument("--lr-down", choices=["round", "step"], default="round"); q.add_argument("--ema", type=float, default=.999); q.add_argument("--res-aug", type=float, default=.3); q.add_argument("--res-low", type=float, default=.4, help="how far down the resolution may go; the upper end is 0.8"); q.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto"); q.add_argument("--repeat-ok", action="store_true"); q.add_argument("--least-phone", type=float); q.add_argument("--weight-decay", type=float, default=1e-4); q.add_argument("--grey-aug", type=float, default=.3); q.add_argument("--workers", type=int, default=6); q.add_argument("--save", type=int, default=200)
    o = ap.parse_args(argv)
    if o.do != "cut" and o.batch % 2: ap.error("--batch must be even: half real, half AI")
    if o.do == "cut": return cut(o)
    if o.do == "table": return table(o)
    may_train(o); pages, _ = load(o.lines); return [reader(o, k, pages) for k in range(o.readers)]


if __name__ == "__main__":
    main()
