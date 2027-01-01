"""Task W: the training script of V18. Plan and order of the tests before V18: docs/v18_train_plan.md

python scripts/v18_train.py cut   LIST.csv LINES [--not-in PRACTICE.csv]       pages -> lines, V9's cutter with the second try. Stop and start again at any time
python scripts/v18_train.py table LINES [--leave-out F1] [...]         what a training would draw: counts and shares, no file names. Trains nothing
python scripts/v18_train.py train LINES OUT --init V9.pt [--leave-out F1] [--balance family|lines] [--blur off|real|both] [--worst] [--shares FILE] [--readers 2]

LIST.csv, columns  path,side,family,source,person,what
  side     real | ai
  family   what leaves the training TOGETHER with --leave-out. FLUX.1 and Z-Image are one family. Messy homework drawn by Qwen is family Qwen with a source of its own
  source   the kind of page inside the family: one tool, one collection, "messy homework" ...   Every source of a family gets the same share, or the one in --shares
  person   who wrote it (real) or made it / which text (ai). Empty = every page for itself
  what     page | line. line = an old picture of one line, taken as it is
Every reader is a function of (lines, settings, seed): what step 1,234 draws does not depend on workers, stops or earlier steps. The last step is kept, never the best."""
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
COLUMNS = ("path", "side", "family", "source", "person", "what")


# ---- the list
def read_list(f):
    """The rows, checked. Stops with a reason and a count, never with a file name."""
    with open(f, encoding="utf-8-sig", newline="") as h: rows = [{k: (r.get(k) or "").strip() for k in COLUMNS} for r in csv.DictReader(h)]
    bad = lambda why, n: (_ for _ in ()).throw(SystemExit(f"stopped: {n} rows, {why}")) if n else None; bad("the list is empty", not rows)
    bad("side must be real or ai", sum(r["side"] not in ("real", "ai") for r in rows)); bad("what must be page or line", sum(r["what"] not in ("page", "line") for r in rows)); bad("path, family and source must be filled in", sum(not (r["path"] and r["family"] and r["source"]) for r in rows))
    where = [f"{r['path']} {os.path.realpath(r['path'])}" for r in rows]          # the real place too: folders on the PC are links
    bad("blind, locked or sealed in the path, or in the place a link leads to", sum(bool(CLOSED.search(w)) for w in where)); bad("AI pages of Google or OpenAI", sum(r["side"] == "ai" and bool(NOT_ALLOWED.search(f"{w} {r['family']} {r['source']}")) for r, w in zip(rows, where)))
    bad("the same file twice", len(rows) - len({os.path.realpath(r["path"]) for r in rows})); bad("a family is on both sides", len({r["family"] for r in rows if r["side"] == "ai"} & {r["family"] for r in rows if r["side"] == "real"})); bad("the file is not there", sum(not os.path.exists(r["path"]) for r in rows))
    for r in rows: r["key"] = hashlib.sha256(Path(r["path"]).as_posix().encode()).hexdigest()[:16]; r["person"] = r["person"] or r["key"]
    return rows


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
    cv2.setNumThreads(1); info = {k: r[k] for k in ("side", "family", "source", "person", "key", "what")} | {"lines": [], "why": ""}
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
    """How many files of the training list are also in another list (practice, limits): the same place or the same bytes."""
    look = lambda f: hashlib.sha256(Path(f).read_bytes()).digest(); there = {os.path.realpath(f) for f in others}; size = {os.path.getsize(f) for f in others if os.path.exists(f)}; twin = {look(f) for f in others if os.path.exists(f)}
    return sum(os.path.realpath(r["path"]) in there or (os.path.getsize(r["path"]) in size and look(r["path"]) in twin) for r in rows)


def cut(o):
    rows, out = read_list(o.list), Path(o.lines); n = overlap(rows, [x["path"] for f in o.not_in for x in read_list(f)])
    if n: raise SystemExit(f"stopped: {n} training files are also in the list of --not-in")
    [(out / d).mkdir(parents=True, exist_ok=True) for d in ("lines", "pages")]; s = {"cutter": cutter(), "views": VIEWS, "per": PER, "soft": SOFT, "small": SMALL}; f = out / "settings.json"
    if f.exists() and json.loads(f.read_text()) != s: raise SystemExit("stopped: these lines were cut with other settings or other code; use a new folder")
    store(f, json.dumps(s, indent=1).encode()); keys = {r["key"] for r in rows}; gone = [p for p in (out / "pages").glob("*.json") if p.stem not in keys]
    if gone: raise SystemExit(f"stopped: the folder holds {len(gone)} pages that are not in this list; use a new folder")
    old = {p.stem: json.loads(p.read_text()) for p in (out / "pages").glob("*.json")}; moved = sum(any(old[r["key"]][k] != r[k] for k in ("side", "family", "source", "person", "what")) for r in rows if r["key"] in old)
    if moved: raise SystemExit(f"stopped: {moved} pages have another side, family, source or person than when they were cut; use a new folder")
    with ProcessPoolExecutor(o.workers, mp_context=multiprocessing.get_context("spawn")) as ex: c = Counter(ex.map(cut_one, [(r, str(out)) for r in rows], chunksize=4))
    store(out / "complete.json", json.dumps({"pages": len(rows)}).encode()); print(dict(c)); return dict(c)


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

    def __init__(self, pages, seed, steps, batch=64, balance="family", leave_out=(), shares=None):
        known = {p["family"] for p in pages}; lost = set(leave_out) - known
        if lost: raise SystemExit(f"stopped: no such family in the lines: {sorted(lost)}. There are {sorted(known)}")
        shares = shares or {}; wrong = set(shares) - {"families", "sources"} | set(shares.get("families", {})) - known | set(shares.get("sources", {})) - {p["source"] for p in pages}
        if wrong: raise SystemExit(f"stopped: the share file names what is not in the lines: {sorted(wrong)}")
        pages = [p for p in pages if p["family"] not in leave_out]; self.seed, self.half, self.balance, self.tree, self.plan, self.share = seed, batch // 2, balance, {}, {}, {}
        for side in ("real", "ai"):
            T = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
            for p in pages:
                if p["side"] == side: T[p["family"]][p["source"]][p["person"]].append(p)
            if not T: raise SystemExit(f"stopped: no {side} pages are left")
            if balance == "lines": F = {f: sum(len(p["lines"]) for q in S.values() for ps in q.values() for p in ps) for f, S in T.items()}; Q = {f: {s: sum(len(p["lines"]) for ps in q.values() for p in ps) for s, q in S.items()} for f, S in T.items()}
            else: F = {f: float(shares.get("families", {}).get(f, 1)) for f in T}; Q = {f: {s: float(shares.get("sources", {}).get(s, 1)) for s in S} for f, S in T.items()}
            if min([*F.values(), *(v for q in Q.values() for v in q.values())]) <= 0: raise SystemExit("stopped: every share must be above 0; use --leave-out to leave a family out")
            fam = slots(F, steps * self.half); it = {f: iter(slots(Q[f], fam.count(f))) for f in F}; self.plan[side] = [(f, next(it[f])) for f in fam]; t = sum(F.values()); self.share |= {(side, f, s): F[f] / t * v / sum(Q[f].values()) for f in F for s, v in Q[f].items()}
            self.tree[side] = {(f, s): [q[k] for k in sorted(q)] if balance == "family" else [[p] for k in sorted(q) for p in q[k] for _ in p["lines"]] for f, S in T.items() for s, q in S.items()}          # by lines: a page counts as often as it has lines
        self.family_share = {side: {f: sum(v for (a, b, _), v in self.share.items() if (a, b) == (side, f)) for f in {k[1] for k in self.share if k[0] == side}} for side in ("real", "ai")}

    def batch(self, step):
        out = []
        for side in ("real", "ai"):
            for i in range(self.half):
                f, s = self.plan[side][step * self.half + i]; r = random.Random(f"{self.seed}-{step}-{side}-{i}"); ps = r.choice(self.tree[side][f, s]); p = r.choice(ps); v, j, z = r.choice(p["lines"]); out.append((side, f, s, p, v, j, z, r.randrange(1 << 60)))
        return out


def picture(d, root, blur, grey_aug):
    """One 64 x 256 window. The same treatment for both sides; only blur="real" is one-sided, on purpose."""
    from hwsd.detector.dataset import camera_capture_grey, random_stroke_width
    from hwsd.detector.lines import normalize_text_height
    side, _, _, p, v, j, z, seed = d; r = random.Random(seed); soft = blur == "both" or (blur == "real" and side == "real"); f = root / "lines" / f"{p['key']}_{v}_{j:02d}{'s' if soft and p['what'] == 'page' else ''}.png"
    x = cv2.imdecode(np.fromfile(str(f), np.uint8), 0)
    if x is None: raise RuntimeError("a line picture is missing or broken; cut again in a new folder")
    k = r.uniform(0, SOFT) * z          # drawn always, so that the switch changes nothing else
    if soft and p["what"] == "line" and k > .05: x = cv2.GaussianBlur(x, (0, 0), k * x.shape[0] / 64)
    x = random_stroke_width(normalize_text_height(camera_capture_grey(x, r, grey_aug)), r); w = x.shape[1]
    if w >= WIDTH: a = r.randint(0, w - WIDTH); x = x[:, a:a + WIDTH]
    else: x = np.concatenate([x, np.full((64, WIDTH - w), 255, np.uint8)], 1)
    x = x.astype(np.float32) / 255; c, m, b, n = r.random() < .5, r.uniform(.8, 1.2), r.uniform(-.1, .1), r.random() < .3
    if c: x = (x - .5) * m + .5 + b
    if n: x = x + np.random.default_rng(r.randrange(1 << 60)).standard_normal(x.shape, np.float32) * .02
    return np.clip(x, 0, 1).astype(np.float32)


class Batches:
    """For a DataLoader: item = step, so several workers prepare whole batches and the order stays."""

    def __init__(self, draw, root, blur, grey_aug, families): self.draw, self.root, self.blur, self.grey_aug, self.families = draw, Path(root), blur, grey_aug, families

    def __len__(self): return len(self.draw.plan["ai"]) // self.draw.half

    def __getitem__(self, step):
        cv2.setNumThreads(1); d = self.draw.batch(step); return np.stack([picture(q, self.root, self.blur, self.grey_aug) for q in d])[:, None], np.array([q[0] == "ai" for q in d], np.float32), np.array([self.families.index(q[1]) if q[0] == "ai" else -1 for q in d])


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
def lines_hash(pages, lines): return hashlib.sha256(json.dumps([[p[k] for k in ("key", "side", "family", "source", "person", "what", "lines")] for p in pages]).encode() + (Path(lines) / "settings.json").read_bytes()).hexdigest()[:16]


def settings(o, pages):
    return {"lines": lines_hash(pages, o.lines), "init": hashlib.sha256(Path(o.init).read_bytes()).hexdigest()[:16], "steps": o.steps or o.per_round * o.rounds // o.batch, "batch": o.batch, "lr": o.lr, "weight_decay": o.weight_decay, "balance": o.balance, "leave_out": sorted(o.leave_out), "blur": o.blur,
            "worst": o.worst, "grey_aug": o.grey_aug, "shares": json.loads(Path(o.shares).read_text()) if o.shares else None, "code": hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]}


def reader(o, k, pages, build=None, stop_at=None):
    """Reader number k. stop_at: for tests, stop as if the power went out after that step."""
    import torch
    from torch.utils.data import DataLoader, Subset
    s = settings(o, pages) | {"seed": k}; out = Path(o.out); final, half = out / f"reader_{k}.pt", out / f"reader_{k}.half"; out.mkdir(parents=True, exist_ok=True); note = out / f"reader_{k}.json"
    if final.exists():
        if json.loads(note.read_text())["settings"] != s: raise SystemExit("stopped: a reader with other settings is in this folder; use a new one")
        print(f"reader {k} is finished already"); return final
    if build is None: from hwsd.detector.model import build_detector; build = lambda: build_detector(pretrained=False)
    torch.manual_seed(k); torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False; dev = "cuda" if torch.cuda.is_available() else "cpu"; steps = s["steps"]; draw = Draw(pages, k, steps, o.batch, o.balance, o.leave_out, s["shares"]); worst = Worst(draw.family_share["ai"], o.worst)
    net = build().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=o.lr, weight_decay=o.weight_decay); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps); scaler = torch.amp.GradScaler(enabled=dev == "cuda"); start = 0
    if half.exists():
        h = torch.load(half, map_location=dev, weights_only=False)
        if h["settings"] != s: raise SystemExit("stopped: a half-finished reader with other settings is in this folder; use a new one")
        net.load_state_dict(h["net"]); opt.load_state_dict(h["opt"]); sched.load_state_dict(h["sched"]); scaler.load_state_dict(h["scaler"]); worst.loss, worst.step, start = h["loss"], h["step"], h["step"]; print(f"reader {k}: going on at step {start} of {steps}")
    else: net.load_state_dict(torch.load(o.init, map_location=dev, weights_only=True))
    def keep(n): t = half.with_suffix(".part"); torch.save({"settings": s, "net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(), "loss": worst.loss, "step": n}, t); os.replace(t, half)
    data = Batches(draw, o.lines, o.blur, o.grey_aug, worst.names); dl = DataLoader(Subset(data, range(start, steps)), batch_size=None, num_workers=o.workers, pin_memory=dev == "cuda"); net.train(); t0, n = time.time(), start
    asked = []; before = signal.signal(signal.SIGINT, lambda *_: asked.append(1))          # Ctrl-C is obeyed after a whole step, so that the saved state is one the training really had
    try:
        for x, y, fam in dl:
            x, y, fam = torch.as_tensor(x).to(dev), torch.as_tensor(y).to(dev), np.asarray(fam); w = np.where(fam >= 0, worst.weights()[fam], 1.)
            with torch.autocast(dev, enabled=dev == "cuda"): l = torch.nn.functional.binary_cross_entropy_with_logits(net(x).squeeze(1), y, reduction="none")
            loss = (l * torch.as_tensor(w, dtype=l.dtype, device=dev)).mean()
            if not torch.isfinite(loss): raise RuntimeError(f"the loss is not a number at step {n}")
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); worst.see(l.detach().float().cpu().numpy(), fam); n += 1
            if stop_at and n == stop_at: return None          # nothing is saved here: the last regular save counts
            if (n % o.save == 0 or asked) and n < steps: keep(n)
            if asked and n < steps: print(f"stopped at step {n} of {steps}; the same command goes on from there"); raise SystemExit(130)
            if n % 100 == 0: print(f"reader {k}: {n} of {steps}, loss {float(loss.detach()):.3f}, {(n - start) * o.batch / (time.time() - t0):.0f} lines a second", flush=True)
    finally: signal.signal(signal.SIGINT, before)
    note.write_text(json.dumps({"settings": s, "last loss by AI family": {f: round(float(v), 4) for f, v in zip(worst.names, worst.loss)}, "last weight by AI family": {f: round(float(v), 3) for f, v in zip(worst.names, worst.weights())}}, indent=1)); t = final.with_suffix(".part"); torch.save({a: b.cpu() for a, b in net.state_dict().items()}, t); os.replace(t, final); half.unlink(missing_ok=True); return final


def table(o):
    """Counts and shares. The last column is the one to look at: a line that is drawn 50 times is learned by heart."""
    pages, every = load(o.lines); steps = o.steps or o.per_round * o.rounds // o.batch; d = Draw(pages, 0, steps, o.batch, o.balance, o.leave_out, json.loads(Path(o.shares).read_text()) if o.shares else None); rows = []; why = defaultdict(Counter); [why[p["side"], p["family"], p["source"]].update([p["why"] or "cut"]) for p in every]
    for (side, f, s), v in sorted(d.share.items()):
        ps = [p for p in pages if (p["side"], p["family"], p["source"]) == (side, f, s)]; n = sum(len(p["lines"]) for p in ps); rows.append({"side": side, "family": f, "source": s, "pages": len(ps), "people": len({p["person"] for p in ps}), "lines": n, "share of the side": round(v, 4), "draws a line": round(v * steps * o.batch / 2 / n, 1), "not used": dict(why[side, f, s] - Counter({"cut": len(ps)}))})
    for r in rows: print("  ".join(f"{k}: {v}" for k, v in r.items() if v != {}))
    many = [r["source"] for r in rows if r["draws a line"] > 20]; print(f"{steps} steps of {o.batch} lines", f"| WARNING, more than 20 draws a line: {many}" if many else ""); return rows


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="do", required=True); c = sub.add_parser("cut"); c.add_argument("list"); c.add_argument("lines"); c.add_argument("--workers", type=int, default=10); c.add_argument("--not-in", nargs="*", default=[], help="lists of practice and limit pages, same columns: no file may be in both")
    for what in ("table", "train"):
        q = sub.add_parser(what); q.add_argument("lines"); q.add_argument("--leave-out", nargs="*", default=[]); q.add_argument("--balance", choices=["family", "lines"], default="family"); q.add_argument("--blur", choices=["off", "real", "both"], default="off"); q.add_argument("--worst", action="store_true"); q.add_argument("--shares")
        q.add_argument("--batch", type=int, default=64); q.add_argument("--per-round", type=int, default=48000); q.add_argument("--rounds", type=int, default=4); q.add_argument("--steps", type=int, default=0, help="instead of lines and rounds")
        if what == "train": q.add_argument("out"); q.add_argument("--init", required=True); q.add_argument("--readers", type=int, default=2); q.add_argument("--lr", type=float, default=3e-4); q.add_argument("--weight-decay", type=float, default=1e-4); q.add_argument("--grey-aug", type=float, default=.5); q.add_argument("--workers", type=int, default=6); q.add_argument("--save", type=int, default=200)
    o = ap.parse_args(argv)
    if o.do != "cut" and o.batch % 2: ap.error("--batch must be even: half real, half AI")
    if o.do == "cut": return cut(o)
    if o.do == "table": return table(o)
    pages, _ = load(o.lines); return [reader(o, k, pages) for k in range(o.readers)]


if __name__ == "__main__":
    main()
