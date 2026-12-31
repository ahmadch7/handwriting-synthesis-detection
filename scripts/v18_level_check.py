"""Task B: ink levelling in front of the line finder, on REAL pages. Does it give more verdicts, and does V9 flag anyone more?

python scripts/v18_level_check.py FOLDER_OR_LIST [--sim] [--group REGEX] [--out result.json]
FOLDER_OR_LIST: a folder with pictures of real pages, or a text file with one path per line. Never locked or blind pages.
--sim also tests simulated faded, blurred, small and phone copies.   --group: the part of the file name that names the person.
Uses the public V9 file and its online limit. Prints and saves counts only, no file names."""
import argparse, json, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
from hwsd.detector.infer import Detector, as_uint8  # noqa: E402
from hwsd.preprocess.pipeline import page_lines, to_gray  # noqa: E402

WAYS = {"online": {}, "level": {"level": True}, "second try": {"rescue": True}, "second try, then level": {"level": True, "rescue": True}}
SIMS = ["as is", "faded 50%", "faded 35%", "blur", "half size", "small", "phone 1", "phone 2"]
DET = None


def work(j):
    global DET
    cv2.setNumThreads(1); path, sim, seed = j
    if DET is None:
        DET = Detector(str(Path(__file__).resolve().parent.parent / "src/hwsd/weights/detector_pages.onnx"), threshold=0.6733651922293105); import onnxruntime as ort; q = ort.SessionOptions(); q.intra_op_num_threads = 1; DET.backend.sess = ort.InferenceSession(DET.ckpt, q, providers=["CPUExecutionProvider"])   # one core per worker
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None: return j, None
    g = to_gray(as_uint8(img))
    if sim.startswith("faded"): g = np.clip(255 - (255. - g) * int(sim[6:8]) / 100 + np.random.default_rng(seed).normal(0, 3, g.shape), 0, 255).astype(np.uint8)
    elif sim != "as is": from v18_letters_make import capture; g = capture(g, sim, seed)
    out, seen, lines = {}, {}, {k: page_lines(g, **o) for k, o in WAYS.items() if len(o) < 2}
    lines["second try, then level"] = lines["second try"] if len(lines["second try"]) >= 4 else lines["level"]          # what page_lines does with both on
    for k, ln in lines.items():
        key = hash(b"".join(x.tobytes() for x in ln))
        if key not in seen: seen[key] = float(np.mean([DET.score_line(x).score for x in ln])) if len(ln) >= 4 else None
        out[k] = seen[key]
    return j, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("where"); ap.add_argument("--sim", action="store_true"); ap.add_argument("--only", help="comma separated captures"); ap.add_argument("--group", default=r"^.*$"); ap.add_argument("--out"); ap.add_argument("--workers", type=int, default=4); o = ap.parse_args()
    w = Path(o.where); files = [Path(x) for x in w.read_text(encoding="utf-8").split("\n") if x.strip()] if w.is_file() else sorted(p for p in w.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
    if any(re.search(r"blind|locked", str(f), re.I) for f in files): raise SystemExit("blind or locked pages in the list")
    J = [(str(f), s, i) for s in (o.only.split(",") if o.only else SIMS if o.sim else SIMS[:1]) for i, f in enumerate(files)]; who = lambda f: (re.search(o.group, Path(f).name) or [Path(f).name])[0]
    with ProcessPoolExecutor(o.workers) as ex: R = {j: r for j, r in ex.map(work, J, chunksize=8) if r}
    T, res = 0.6733651922293105, {"pages": len(files), "people_or_files": len({who(str(f)) for f in files})}
    for s in dict.fromkeys(j[1] for j in J):
        res[s] = {}
        for k in WAYS:
            v = [(j[0], r[k]) for j, r in R.items() if j[1] == s and r[k] is not None]; new = [x for (f, x) in v if R[next(j for j in R if j[0] == f and j[1] == s)]["online"] is None] if k != "online" else []
            res[s][k] = {"judged": len(v), "flagged": sum(x >= T for _, x in v), "people_flagged": len({who(f) for f, x in v if x >= T}), "highest_score": round(max((x for _, x in v), default=0), 3), "newly_judged": len(new), "highest_new_score": round(max(new, default=0), 3)}
    changed = sum(r["online"] is not None and r["level"] != r["online"] for r in R.values()); res["pages_already_judged_whose_score_changed"] = changed
    print(json.dumps(res, indent=1))
    if o.out: Path(o.out).write_text(json.dumps(res, indent=1) + "\n")
