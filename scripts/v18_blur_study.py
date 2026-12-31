"""Task E, the evaluation: no verdict on blurred pages. Rules: docs/v18_blur_plan.md, committed before a page of these people was scored.

python scripts/v18_blur_study.py                              the one evaluation -> results/v18_blur.json
python scripts/v18_blur_study.py --folder DIR [--every N]     any other pictures as they are (real photos, AI pages): counts only"""
import argparse, json, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
from hwsd.detector.infer import _PKG_WEIGHTS, Detector  # noqa: E402
from hwsd.detector.lines import page_sharpness  # noqa: E402

DET, MILD, OUT = None, .24, Path("results/v18_blur.json")
KINDS = ["as is", "gauss 1", "gauss 1.5", "gauss 2", "gauss 2.5", "gauss 3", "disk 2", "disk 3", "disk 4", "motion 5", "motion 9", "noisy 2", "half", "half 1", "phone", "phone 1", "phone 1.5"]


def degrade(g, kind, seed):
    """Simulated: focus blur (gauss, disk), camera shake (motion), blur with sensor noise, half size JPEG, phone photo; the number is the blur in pixels."""
    from v18_warning_check import photo
    t, _, s = kind.partition(" "); r = np.random.default_rng(seed)
    if kind == "as is": return g
    s = float(s or 0); soft = lambda x: cv2.GaussianBlur(x, (0, 0), s) if s else x
    if t == "gauss": return soft(g)
    if t == "disk": n = int(2 * s + 3) | 1; q = np.zeros((n, n), np.float32); cv2.circle(q, (n // 2, n // 2), int(round(s)), 1, -1); return cv2.filter2D(g, -1, q / q.sum())
    if t == "motion": n = int(s) | 1; q = np.zeros((n, n), np.float32); q[n // 2] = 1; q = cv2.warpAffine(q, cv2.getRotationMatrix2D((n // 2, n // 2), r.uniform(0, 180), 1), (n, n)); return cv2.filter2D(g, -1, q / q.sum())
    if t == "noisy": return np.clip(soft(g).astype(np.float32) + r.normal(0, 5, g.shape), 0, 255).astype(np.uint8)
    if t == "half": return cv2.imdecode(cv2.imencode(".jpg", soft(cv2.resize(g, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)), [1, 80])[1], 0)
    return soft(cv2.cvtColor(photo(g, 1 + seed % 2, seed), cv2.COLOR_BGR2GRAY))


def work(j):
    """What V9 says without the check, and the sharpness; the check itself is then a comparison with the limit."""
    global DET
    cv2.setNumThreads(1)
    if DET is None:
        import onnxruntime as ort
        DET = Detector(str(_PKG_WEIGHTS / "detector_mix.onnx"), str(_PKG_WEIGHTS / "detector_mix.json")); DET._page_model = "not loaded"; m, meta = DET.page_model(); o = ort.SessionOptions(); o.intra_op_num_threads = 1
        m.backend.sess = ort.InferenceSession(m.ckpt, o, providers=["CPUExecutionProvider"]); DET._page_model = (m, {k: v for k, v in meta.items() if k != "min_sharpness"})
    path, kind, seed = j; g = cv2.imdecode(np.fromfile(path, np.uint8), 0 if kind != "as is" else cv2.IMREAD_COLOR)
    if g is None: return j, None, None
    v = DET.analyze(degrade(g, kind, seed), kind="page"); return j, v.score, page_sharpness([x.image for x in v.lines]) if v.score is not None else None


def count(rows, limit, T, who):
    ok = [r for r in rows if r[1] is not None]; soft = lambda r, q: r[2] is not None and r[2] < q; ai = [r for r in ok if r[1] >= T]; keep = [r for r in ai if not soft(r, limit)]; p = lambda v: len({who(r[0][0]) for r in v})
    return {"pages": len(rows), "judged_before": len(ok), "called_ai_before": len(ai), "people_before": p(ai), "loses_verdict": sum(soft(r, limit) for r in ok), "called_ai_after": len(keep), "people_after": p(keep),
            f"loses_verdict_at_{MILD}": sum(soft(r, MILD) for r in ok), f"called_ai_after_at_{MILD}": sum(not soft(r, MILD) for r in ai), "sharpness_5_50_95": [round(float(v), 3) for v in np.percentile([r[2] for r in ok if r[2] is not None] or [0], [5, 50, 95])]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--folder"); ap.add_argument("--every", type=int, default=1); ap.add_argument("--workers", type=int, default=4); o = ap.parse_args(); meta = json.loads((_PKG_WEIGHTS / "detector_pages.json").read_text()); T, limit = meta["page_threshold"], meta["min_sharpness"]
    if o.folder:
        f = sorted(p for p in Path(o.folder).rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))[::o.every]
        if any(re.search("blind|locked", str(x), re.I) for x in f): raise SystemExit("blind or locked pages in the folder")
        with ProcessPoolExecutor(o.workers) as ex: print(json.dumps(count(list(ex.map(work, [(str(x), "as is", 0) for x in f], chunksize=4)), limit, T, lambda x: x), indent=1))
        return
    if OUT.exists(): raise SystemExit("the evaluation has been run already")
    ws = json.loads(Path("results/v18_blur_writers.json").read_text())["writers"]
    with ProcessPoolExecutor(o.workers) as ex: R = list(ex.map(work, [(f"data/csafe/{w}_s01_pLND_r01.png", k, i) for k in KINDS for i, w in enumerate(ws)], chunksize=8))
    who = lambda p: Path(p).name[:5]; res = {k: count([r for r in R if r[0][1] == k], limit, T, who) for k in KINDS}; every = count(R, limit, T, who); left = sorted({who(r[0][0]) for r in R if r[1] is not None and r[1] >= T and not (r[2] is not None and r[2] < limit)})
    rule = {"1 at most 1% of sharp pages lose their verdict": res["as is"]["loses_verdict"] <= .01 * res["as is"]["judged_before"], "2 no person called AI, in any capture": not left}
    text = json.dumps({"limit": limit, "people": len(ws), "all_captures": every, "captures": res, "rule": rule}, indent=1, default=lambda v: v.item()); OUT.write_text(text + "\n"); print(text)


if __name__ == "__main__":
    main()
