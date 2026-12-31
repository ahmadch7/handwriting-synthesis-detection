"""V18 AI source test: do AI pages give away WHO MADE them, and is that why V17 failed on other people's pages?

python scripts/v18_source_test.py outputs/v18/source_list.csv        -> results/v18_source_test.json
How to write the list, the rules and what the answer means: docs/v18_source_plan.md

A diagnosis, not a detector: small linear models on simple page numbers, nothing is saved that could be shipped.
CPU only (numpy, opencv, scikit-learn). Measured pages are cached, so a second run takes seconds.
The output holds counts and the maker codes from the list, never file names."""
import argparse, csv, hashlib, inspect, json, re, sys, warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
import v18_csafe_study as study  # noqa: E402
from hwsd.preprocess.pipeline import page_lines, to_gray  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
COLS = ("path", "label", "tool", "maker", "original", "family", "split")
BLOCKED = re.compile(r"google|gemini|nano.?banana|imagen", re.I)                    # terms forbid it: never used
ASK = re.compile(r"openai|chat.?gpt|\bgpt|dall.?e|claude|anthropic", re.I)          # terms unclear: only if the owner says so
LOCKED = re.compile(r"blind|locked|(^|[/\\_-])test([/\\_.-]|$)", re.I)              # never open a final-test page
STABLE = [i for i, n in enumerate(study.NAMES) if n not in ("pen_width", "letter_fill")]     # these two changed with blur
MIN_GROUP, MIN_FAMILIES, MIN_REAL, CAP_AI, CAP_REAL, FOLDS, SHUFFLES = 10, 5, 100, 150, 500, 5, 200
VIEWS = {"page look": slice(0, 9), "writing shape": slice(9, 19), "line texture": slice(19, 33), "everything": slice(0, 33)}


def read_list(path, with_ask=False):
    """One row per original page, or an error that says what to fix. Never silently uses a locked or blocked page."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        d = csv.DictReader(f); miss = set(COLS) - set(d.fieldnames or ())
        if miss: raise SystemExit(f"columns missing in the list: {sorted(miss)}")
        rows = [{k: (r[k] or "").strip() for k in COLS} for r in d]
    bad, out, held, seen = [], [], Counter(), set()
    for i, r in enumerate(rows, 2):
        if any(not r[k] for k in COLS if k != "tool" or r["label"] == "ai"): bad.append((i, "empty field"))
        elif r["label"] not in ("ai", "real"): bad.append((i, "label must be ai or real"))
        elif r["split"] not in ("train", "practice"): bad.append((i, "split must be train or practice, never a test page"))
        elif LOCKED.search(r["path"]): bad.append((i, "the path looks like a test or blind-test page"))
        elif BLOCKED.search(r["tool"] + " " + r["maker"]): held["blocked: Google's terms"] += 1
        elif ASK.search(r["tool"] + " " + r["maker"]) and not with_ask: held["left out: provider's terms unclear (--with-unclear)"] += 1
        elif not Path(r["path"]).is_file(): bad.append((i, "file not found"))
        elif (r["label"], r["original"]) in seen: held["second version of the same original"] += 1
        else: seen.add((r["label"], r["original"])); out.append(r)
    if bad: raise SystemExit(f"{len(bad)} rows need fixing (row number, reason): {bad[:12]}")
    return out, dict(held)


def choose(rows):
    """At most CAP pages per maker, picked by a fixed hash; makers with too few pages or too few families are left out."""
    g = defaultdict(list)
    for r in rows: g["real" if r["label"] == "real" else f"{r['tool']} / {r['maker']}"].append(r)
    key = lambda r: hashlib.sha256(("v18-src" + r["original"]).encode()).hexdigest()
    out, small = [], {}
    for k, v in sorted(g.items()):
        fam = len({r["family"] for r in v})
        if k != "real" and (len(v) < MIN_GROUP or fam < MIN_FAMILIES): small[k] = f"{len(v)} pages, {fam} families"; continue
        out += [dict(r, group=k) for r in sorted(v, key=key)[:CAP_REAL if k == "real" else CAP_AI]]
    return out, small


def page_numbers(path):
    """33 numbers of a page (see VIEWS), or None when the writing cannot be measured."""
    cv2.setNumThreads(1)
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)            # works with any Windows file name
    if img is None: return None
    if max(img.shape[:2]) > 3300: s = 3300 / max(img.shape[:2]); img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    g = to_gray(img); shape = study.measure(g); lines = page_lines(g, rescue=True)
    if shape is None or not lines: return None
    h, w = g.shape; paper = g > np.percentile(g, 50) - 1; lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    small = cv2.resize(cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((31, 31))), (8, 8), interpolation=cv2.INTER_AREA)
    look = [np.log(h * w), h / w, np.median(g[paper]), small.std(), np.percentile(g, 1), lab[..., 1][paper].mean(), lab[..., 2][paper].mean(),
            np.abs(cv2.Laplacian(g, cv2.CV_32F))[paper].mean(), len(lines)]
    tex = []
    for ln in lines[:20]:                                                       # 64 px lines, exactly what the line reader sees
        f = ln.astype(np.float32) / 255
        p = np.abs(np.fft.rfft2(f[:, :max(64, f.shape[1] // 64 * 64)] - f.mean(), s=(64, 512))) ** 2
        r = np.hypot(np.fft.fftfreq(64)[:, None], np.fft.rfftfreq(512)[None]); e = np.array([p[(r >= a) & (r < a + .0625)].sum() for a in np.arange(0, .5, .0625)])
        gx, gy = cv2.Sobel(f, cv2.CV_32F, 1, 0), cv2.Sobel(f, cv2.CV_32F, 0, 1); m = np.hypot(gx, gy); ink = f < .6
        tex.append([*np.log(e / e.sum() + 1e-9), m.max(), np.percentile(m, 95), abs(gx).sum() / (abs(gy).sum() + 1e-6),
                    float(np.median(f[ink])) if ink.any() else 1, ink.mean(), np.log(f.shape[1])])
    out = np.array([*look, *[shape[i] for i in STABLE], *np.median(tex, 0)], np.float64)
    return out if np.isfinite(out).all() else None


def model():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import RobustScaler, FunctionTransformer
    return make_pipeline(RobustScaler(), FunctionTransformer(np.clip, kw_args={"a_min": -6, "a_max": 6}), LogisticRegression(C=.1, max_iter=2000))


def equal_weight(groups):
    """Every group counts the same, however many pages it has."""
    c = Counter(groups); w = np.array([1 / c[g] for g in groups]); return w * len(w) / w.sum()


def who_made_it(X, y, family, seed=0, shuffles=SHUFFLES):
    """Balanced accuracy at naming the maker on families the model never saw, and how often shuffled names do as well.
    Names are shuffled per family: ten pages in one hand are one piece of evidence, not ten."""
    from sklearn.model_selection import StratifiedGroupKFold
    y = np.asarray(y); ks = sorted(set(y)); unit = [f"{f}|{m}" for f, m in zip(family, y)]; name = {u: m for u, m in zip(unit, y)}; us = sorted(name)
    cut = list(StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed).split(X, y, family))
    def score(t):
        p = np.empty(len(t), object)
        for a, b in cut:
            p[b] = model().fit(X[a], t[a], logisticregression__sample_weight=equal_weight(t[a])).predict(X[b]) if len(set(t[a])) > 1 else t[a][0]
        return float(np.mean([(p[t == k] == k).mean() for k in ks]))
    real = score(y); r = np.random.default_rng(seed); null = []
    for _ in range(shuffles):
        d = dict(zip(us, r.permutation([name[u] for u in us]))); null.append(score(np.array([d[u] for u in unit])))
    return {"makers": len(ks), "pages": len(y), "families": len(us), "accuracy": round(real, 3), "chance": round(1 / len(ks), 3), "p": round((1 + sum(n >= real for n in null)) / (1 + shuffles), 3)}


def left_out(X, group, tool, family, seed=0):
    """AI pages caught at 5% real false alarms, by the same kind of model on the same pages: maker known / maker left out / whole tool left out."""
    group, tool = np.asarray(group), np.asarray(tool); ai = group != "real"; hit = {k: np.zeros(len(X), bool) for k in ("known", "maker", "tool")}
    who = np.random.default_rng(seed).permutation(sorted(set(family))); fold = dict(zip(who, np.arange(len(who)) % FOLDS)); fold = np.array([fold[x] for x in family])
    for a, b in ((np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(FOLDS)):      # a family, such as a real page and its AI copy, stays together
        def run(train):
            w = np.zeros(len(train)); t = ai[train]
            for c in (True, False): w[t == c] = equal_weight(group[train][t == c]) * len(train) / (2 * (t == c).sum())
            s = model().fit(X[train], t, logisticregression__sample_weight=w).decision_function(X[b]); return s > np.quantile(s[~ai[b]], .95)
        hit["known"][b] = run(a)
        for k, key in (("maker", group), ("tool", tool)):
            for g in set(key[b][ai[b]]):
                keep = a[key[a] != g]
                if ai[keep].any(): m = key[b] == g; hit[k][b[m]] = run(keep)[m]
    return {g: {"pages": int((group == g).sum()), **{k: round(float(v[group == g].mean()), 3) for k, v in hit.items()}} for g in sorted(set(group[ai]))}


def verdict(makers, gaps):
    """The rules of docs/v18_source_plan.md, fixed before any AI page was measured."""
    strong = [t for t, v in makers.items() if v["everything"]["accuracy"] >= (1 + v["everything"]["chance"]) / 2 and v["everything"]["p"] < .05]
    drop = round(float(np.mean([v["known"] - v["maker"] for v in gaps.values()])), 3) if gaps else None
    return {"tools with an obvious maker": f"{len(strong)}/{len(makers)}", "average drop when the maker is left out": drop,
            "makers leave habits (at least half of the tools)": bool(makers) and 2 * len(strong) >= len(makers),
            "habits cost detection (drop of at least 0.20)": drop is not None and drop >= .2}


def analyse(X, rows, shuffles=SHUFFLES):
    tool, group = np.array([r["tool"] if r["label"] == "ai" else "real" for r in rows]), np.array([r["group"] for r in rows])
    fam = np.array([r["family"] for r in rows]); makers = {}
    for t in sorted(set(tool) - {"real"}):
        m = tool == t
        if len(set(group[m])) > 1: makers[t] = {v: who_made_it(X[m][:, s], group[m], fam[m], shuffles=shuffles if v == "everything" else 20) for v, s in VIEWS.items()}
    gaps = left_out(X, group, tool, fam) if (group == "real").sum() >= MIN_REAL and len(set(group)) > 2 else {}
    return {"who_made_it": makers, "caught_at_5pct_false_alarms": gaps, "verdict": verdict(makers, gaps)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("list"); ap.add_argument("--with-unclear", action="store_true", help="also use ChatGPT and Claude pages")
    ap.add_argument("--check", action="store_true", help="only check the list"); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results/v18_source_test.json"); ap.add_argument("--cache", default="outputs/v18/source_pages.json"); o = ap.parse_args()
    rows, held = read_list(o.list, o.with_unclear); rows, small = choose(rows); n = Counter(r["group"] for r in rows)
    print("pages used:", dict(n)); print("held back:", held or "none"); print(f"makers with fewer than {MIN_GROUP} pages or {MIN_FAMILIES} families, left out:", small or "none")
    per_tool = Counter(k.split(" / ")[0] for k in n if k != "real")
    if not any(v > 1 for v in per_tool.values()): print("NOTE: no tool has two makers, so the maker question cannot be answered")
    if n["real"] < MIN_REAL: print(f"NOTE: fewer than {MIN_REAL} real pages, so the left-out question cannot be answered")
    if o.check: return
    cache = Path(o.cache); known = json.loads(cache.read_text()) if cache.exists() else {}
    code = hashlib.sha256(inspect.getsource(page_numbers).encode() + Path(study.__file__).read_bytes()).hexdigest()[:12]
    keys = [f"{code}:{hashlib.sha256(Path(r['path']).read_bytes()).hexdigest()}" for r in rows]; todo = [(k, r["path"]) for k, r in zip(keys, rows) if k not in known]
    print(f"measuring {len(todo)} pages, about {len(todo) * 2 / o.workers / 60:.0f} minutes", flush=True); cache.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(o.workers) as ex:
        for i in range(0, len(todo), 100):                                      # saved every 100 pages, so it can be stopped and continued
            part = todo[i:i + 100]; known.update({k: None if v is None else v.tolist() for (k, _), v in zip(part, ex.map(page_numbers, [p for _, p in part], chunksize=4))})
            cache.write_text(json.dumps(known)); print("  ", min(i + 100, len(todo)), "done", flush=True)
    ok = [i for i, k in enumerate(keys) if known[k] is not None]; lost = Counter(rows[i]["group"] for i in range(len(rows)) if known[keys[i]] is None)
    left = Counter(rows[i]["group"] for i in ok); ok = [i for i in ok if rows[i]["group"] == "real" or left[rows[i]["group"]] >= MIN_GROUP]
    res = {"pages": dict(Counter(rows[i]["group"] for i in ok)), "not_measurable": dict(lost), "held_back": held, "too_few_pages": small, **analyse(np.array([known[keys[i]] for i in ok]), [rows[i] for i in ok])}
    Path(o.out).parent.mkdir(parents=True, exist_ok=True); Path(o.out).write_text(json.dumps(res, indent=1) + "\n"); print(json.dumps(res, indent=1)); print("saved", o.out)


if __name__ == "__main__":
    main()
