"""Task P, idea 2: a frozen general network with a linear head, whole tools left out.   Rules: docs/v18_frozen_plan.md

python scripts/v18_frozen_test.py TRAIN.csv PRACTICE.csv --leave-out F1 F2 [--today TODAY.csv] [--nets pe resnet18 dinov3]   -> results/v18_frozen.json

Both lists have the columns of scripts/v18_train.py: path,side,family,source,person,what,kind. Only rows with what = page are used.
--leave-out   families; one run for each. All practice pages are judged in every run, "left out" says which ones were strangers
--today       source,percent: what today's readers catch at 1% on the SAME pages. Without it the first rule cannot be read

Features are kept in outputs/v18/frozen, so a second run takes seconds. The networks come from huggingface.co (about 0.5 GB, once; needs pip install timm).
The output holds counts and the source names of the list, never a file name."""
import argparse, csv, hashlib, json, random, re, sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
from hwsd.detector.lines import normalize_text_height  # noqa: E402
from hwsd.preprocess.pipeline import MIN_LINES, page_lines, to_gray  # noqa: E402

NETS = {"pe": "timm/vit_pe_core_base_patch16_224.fb", "dinov3": "timm/vit_small_patch16_dinov3.lvd1689m", "resnet18": "timm/resnet18.tv_in1k"}
MAIN, CONTROL = "pe", "resnet18"
CLOSED = re.compile(r"blind|locked|sealed", re.I)
NOT_ALLOWED = re.compile(r"google|gemini|nano.?banana|imagen(?![a-z])|openai|dall.?e(?![a-z])|(?<![a-z])(?:chat)?gpt", re.I)
TILE, GAP, PICTURES, STRENGTH, FPR, MIN_GROUP = 224, 16, 8, 0.01, 0.01, 20
CACHE, OUT = Path("outputs/v18/frozen"), Path("results/v18_frozen.json")


def read_list(f, training):
    with open(f, encoding="utf-8-sig", newline="") as h:
        rows = [{k: (v or "").strip() for k, v in r.items() if k} for r in csv.DictReader(h)]
    rows = [r for r in rows if r.get("what") == "page"]
    if not rows: raise SystemExit("no page rows in a list")
    if any(r["side"] not in ("real", "ai") or not (r["family"] and r["source"]) for r in rows): raise SystemExit("side, family and source must be filled in")
    if any(CLOSED.search(f"{r['path']} {r['source']}") for r in rows): raise SystemExit("blind, locked or sealed pages in a list")
    if training and any(r["side"] == "ai" and NOT_ALLOWED.search(f"{r['family']} {r['source']} {r['path']}") for r in rows): raise SystemExit("a tool whose terms forbid training is in the training list")
    return rows


def key(path):
    return hashlib.sha256(Path(path).as_posix().encode()).hexdigest()[:16]


def recapture(g, r):
    """As sent by chat: the same steps as in scripts/v10_build.py, which needs its own data to be imported."""
    s = min(1.0, r.uniform(900, 1700) / max(g.shape)); g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    if r.random() < 0.5: g = cv2.GaussianBlur(g, (0, 0), r.uniform(0.3, 0.9))
    if r.random() < 0.3: g = np.clip(g.astype(np.float32) * r.uniform(0.75, 1.05) + r.uniform(-10, 10), 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, r.randint(55, 95)])[1], 0)


def treat(g, form, k):
    if form == "chat": return recapture(g, random.Random(f"v18-frozen-{k}"))          # the seed comes from the file, never from the side
    if form == "blur": return cv2.GaussianBlur(g, (0, 0), max(g.shape) / 1024)
    return g


def pictures(lines, k):
    """Lines -> 224 x 224 pictures: three 64-pixel strips with white between them. No pixel is resized. Strips without ink are skipped."""
    strips = []
    for ln in lines:
        ln = normalize_text_height(ln)
        for x in range(0, ln.shape[1], TILE):
            s = ln[:, x:x + TILE]; s = np.pad(s, ((0, 0), (0, TILE - s.shape[1])), constant_values=255)
            if (s < 160).mean() > 0.01: strips.append(s)
    random.Random(f"strips-{k}").shuffle(strips); out = []
    for i in range(0, min(len(strips), 3 * PICTURES), 3):
        p = np.full((TILE, TILE), 255, np.uint8)
        for j, s in enumerate(strips[i:i + 3]): p[j * (64 + GAP):j * (64 + GAP) + 64] = s
        out.append(p)
    return out


class Net:
    """A frozen network. Returns the last layer's summary and the mean of a middle layer, side by side."""

    def __init__(self, which, device):
        import timm, torch
        self.torch, self.which, self.device = torch, which, device
        self.net = timm.create_model("hf_hub:" + NETS[which], pretrained=True).eval().requires_grad_(False).to(device)
        c = self.net.pretrained_cfg; self.mean, self.std = (np.array(c[k], np.float32)[:, None, None] for k in ("mean", "std"))

    def __call__(self, pics):
        x = np.stack([(np.repeat(p[None], 3, 0) / 255 - self.mean) / self.std for p in pics]).astype(np.float32); t = self.torch
        with t.no_grad():
            x = t.from_numpy(x).to(self.device); conv = not hasattr(self.net, "blocks"); mid = 3 if conv else len(self.net.blocks) // 2          # ResNet-18: its third stage of four
            last, middle = self.net.forward_intermediates(x, indices=[mid], output_fmt="NCHW")
            return t.cat([self.net.forward_head(last, pre_logits=True), middle[0].mean((2, 3))], 1).float().cpu().numpy()


def features(rows, forms, which, net, cache=CACHE):
    """{(path, form): page feature, or None with fewer than 4 lines}. net is made only when something is missing."""
    got = {}; cache = Path(cache) / which; cache.mkdir(parents=True, exist_ok=True)
    for n, r in enumerate(rows):
        f = cache / f"{key(r['path'])}.npz"; d = dict(np.load(f)) if f.exists() else {}; todo = [m for m in forms if m not in d]
        if todo:
            raw = np.fromfile(r["path"], np.uint8); m = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None; g = None if m is None else to_gray(m)
            for form in todo:
                lines = [] if g is None else [ln for ln in page_lines(treat(g, form, key(r["path"])), rescue=True) if ln.shape[1] >= 128]; pics = pictures(lines, key(r["path"])) if len(lines) >= MIN_LINES else []
                if pics and callable(net) and isinstance(net, type(lambda: 0)): net = net()
                d[form] = net(pics).mean(0) if pics else np.zeros(0, np.float32)
            np.savez(f, **d)
        for form in forms: got[r["path"], form] = d[form] if d[form].size else None
        if n % 100 == 99: print(f"  {which}: {n + 1} of {len(rows)} pages", flush=True)
    return got


def weights(rows):
    """Both sides weigh the same; inside a side every source weighs the same."""
    n = defaultdict(int)
    for r in rows: n[r["side"], r["source"]] += 1
    sides = {s: sum(k[0] == s for k in n) for s in ("real", "ai")}; return np.array([1 / n[r["side"], r["source"]] / sides[r["side"]] for r in rows])


def head(X, y, w):
    from sklearn.linear_model import LogisticRegression
    m = np.average(X, axis=0, weights=w); s = np.sqrt(np.average((X - m) ** 2, axis=0, weights=w)) + 1e-6; c = LogisticRegression(C=STRENGTH, max_iter=3000).fit((X - m) / s, y, sample_weight=w / w.mean()); return lambda Z: c.decision_function((Z - m) / s)


def limit(real):
    """The score that at most 1% of the real pages pass."""
    return float(np.sort(real)[::-1][int(FPR * len(real))])


def judge(train, practice, F, leave):
    """One run. F: features(). leave: family that is not in training."""
    tr = [(r, F[r["path"], m]) for r in train if r["family"] != leave for m in ("as is", "chat")]; tr = [(r, x) for r, x in tr if x is not None]
    if {r["side"] for r, _ in tr} != {"real", "ai"}: raise SystemExit(f"without {leave} one side is empty")
    score = head(np.stack([x for _, x in tr]), np.array([r["side"] == "ai" for r, _ in tr], int), weights([r for r, _ in tr])); S = {}
    for m in ("as is", "chat", "blur"):
        for r in practice:
            x = F.get((r["path"], m)); S[r["path"], m] = -np.inf if x is None else float(score(x[None])[0])          # an unread page never passes
    real = [r for r in practice if r["side"] == "real"]; val = lambda rs, m="as is": np.array([S[r["path"], m] for r in rs]); lim = limit(val(real)); out = {"left out": leave, "training pages": {s: len({r["path"] for r, _ in tr if r["side"] == s}) for s in ("real", "ai")}, "real pages": len(real)}
    out["real flagged"] = {m: round(100 * float((val(real, m) > lim).mean()), 1) for m in ("as is", "blur")}; groups = defaultdict(list)
    for r in practice:
        if r["side"] == "ai": groups[r["source"]].append(r)
    who = lambda r: r["person"] or r["path"]; R = np.random.default_rng(18); rp = defaultdict(list); [rp[who(r)].append(S[r["path"], "as is"]) for r in real]; rp = [np.array(v) for v in rp.values()]; table = {}
    for s, rs in sorted(groups.items()):
        ap = defaultdict(list); [ap[who(r)].append(S[r["path"], "as is"]) for r in rs]; ap = [np.array(v) for v in ap.values()]; draws = []
        for _ in range(1000): l = limit(np.concatenate([rp[i] for i in R.integers(0, len(rp), len(rp))])); draws.append((np.concatenate([ap[i] for i in R.integers(0, len(ap), len(ap))]) > l).mean())
        v = val(rs); table[s] = {"stranger": rs[0]["family"] == leave, "pages": len(rs), "read": int(np.isfinite(v).sum()), "caught": int((v > lim).sum()), "percent": round(100 * float((v > lim).mean()), 1), "range 90%": [round(100 * float(q), 1) for q in np.quantile(draws, (.05, .95))], "percent, as sent by chat": round(100 * float((val(rs, "chat") > lim).mean()), 1)}
    return out | {"sources": table}


def reading(runs, today):
    """The fixed rules. runs: {net: [judge(), ...]}. The worst stranger is chosen for the main network; control and today are read on the same source."""
    strangers = lambda n: {s: t["percent"] for run in runs[n] for s, t in run["sources"].items() if t["stranger"] and t["pages"] >= MIN_GROUP}
    a, c = strangers(MAIN), strangers(CONTROL)
    if not a: return {"verdict": "no left-out source with enough pages"}
    worst = min(a, key=a.get); safe = all(r["real flagged"]["blur"] - r["real flagged"]["as is"] <= 2 for r in runs[MAIN]); out = {"worst stranger": worst, "percent": a[worst], "control": c.get(worst), "today": today.get(worst), "blur safe": safe}
    if worst not in today: return out | {"verdict": "open: today's number for this source is missing (--today)"}
    gain, over = a[worst] - today[worst] >= 10, a[worst] - c[worst] >= 5
    return out | {"verdict": "out: it flags blurred people" if not safe else "go on" if gain and over else "wrong here: the gain comes from the simple head" if gain else "wrong here"}


def main():
    a = argparse.ArgumentParser(); a.add_argument("train"); a.add_argument("practice"); a.add_argument("--leave-out", nargs="+", required=True); a.add_argument("--today"); a.add_argument("--nets", nargs="+", default=[MAIN, CONTROL, "dinov3"], choices=NETS); a.add_argument("--device"); a.add_argument("--out", default=str(OUT)); a = a.parse_args()
    if Path(a.out).exists(): raise SystemExit(f"{a.out} exists: this test is read once")
    train, practice = read_list(a.train, True), read_list(a.practice, False); same = {key(r["path"]) for r in train} & {key(r["path"]) for r in practice}
    if same: raise SystemExit(f"{len(same)} pages are in both lists")
    missing = set(a.leave_out) - {r["family"] for r in train if r["side"] == "ai"}
    if missing: raise SystemExit(f"not an AI family of the training list: {sorted(missing)}")
    import torch
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu"); today = {r["source"].strip(): float(r["percent"]) for r in csv.DictReader(open(a.today, encoding="utf-8-sig"))} if a.today else {}; runs = {}
    for n in a.nets:
        F = features(train, ("as is", "chat"), n, lambda n=n: Net(n, dev)) | features(practice, ("as is", "chat", "blur"), n, lambda n=n: Net(n, dev)); runs[n] = [judge(train, practice, F, f) for f in a.leave_out]
        for r in runs[n]: print(n, json.dumps(r), flush=True)
    res = {"runs": runs, "reading": reading(runs, today) if {MAIN, CONTROL} <= set(runs) else "needs both networks"}; Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(res, indent=1) + "\n"); print(json.dumps(res["reading"]))


if __name__ == "__main__":
    main()
