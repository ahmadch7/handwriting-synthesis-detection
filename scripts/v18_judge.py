"""Task X: the sealed test. V9 as it is online against V18, once, by a rule that was committed before. Guide: docs/v18_collect_guide.md

python scripts/v18_judge.py freeze RULE.json STORE --v18 V18.json V18.onnx [MORE.onnx] --tool "HiDream-O1=FOLDER" --tool "second tool=FOLDER" --before BEFORE.json
        writes the rule with the checksums of everything. Commit RULE.json. Judges nothing
python scripts/v18_judge.py run RULE.json STORE --v18 ... --tool ... --tool ...          judges, ONCE. After a power cut the same command goes on
python scripts/v18_recount.py RULE.json STORE                                            a second person or agent counts again from the raw scores
python scripts/v18_judge.py dry                                                          the whole way on invented pages

BEFORE.json: the points that come first, each with the result file that shows it: {"a": {"passed": true, "file": "results/..."}, "b": ..., c, d, e, g, h, i, m, n}. One not passed: the sealed test stays closed.
V18 may be a team: several ONNX files, page score = plain average of their page scores. The site must then do the same, or ONE file must hold the same average.
"run" writes RULE.started.json next to the rule and commits it before the first score. A rule whose start is there but whose scores are gone is refused for good.
A tool folder holds the 80 pictures of the 80 sealed prompts, named s01.png to s80.png, and has "sealed" in its name. No page, file name or person is printed, and nothing at all before the end."""
import argparse, hashlib, json, multiprocessing, os, random, secrets, shutil, subprocess, sys, tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent / "src")]
V9_SETTINGS = {"page_threshold": 0.6733651922293105, "min_lines": 4, "min_sharpness": 0.24}          # exactly what main has since 0.5.3: no second try, and no flag on a blurred page
V9_FILE, V9_SHA = HERE.parent / "src/hwsd/weights/detector_pages.onnx", "cc30fd0fd57ed90d"
KINDS = ("scan", "phone", "way unknown"); FIRST, PROMPTS, NEEDED, FLOOR, MAX_GROUP, BLURS = "abcdeghimn", 80, 32, 100, 10, (0, .4, .7, 1, 2, "chat")
REQUIRED, ANSWERS = (.4, .7, 1, 2), .9          # point k: nobody flagged at any of these blurs; "chat" is only reported. Point p: this share of the people must get an answer
RULE = {"j": "0 people flagged by V18, a person counts as flagged if the scan or one of the two phone photos is", "k": "0 people flagged by V18 on the same pictures blurred by 0.4, 0.7, 1 and 2 pixels (of a picture with 1,024 pixels on its longer side; 0.4 and 0.7 are about 1 and 2 pixels of a 300 dpi scan). People with an answer are printed at each step. As sent by chat is only reported", "p": "at least 90 of 100 people get an answer from V18 for their unblurred scan, and at least 90 of 100 for their unblurred photos (at least one of the two)", "l": f"first never-seen tool: at least {NEEDED} of {PROMPTS} pages caught by V18", "o": f"second never-seen tool: at least {NEEDED} of {PROMPTS}",
        "no answer": "a real picture without an answer is not flagged and is reported, an AI picture without an answer is missed", "people": f"fewer than {FLOOR} people WITH AN ANSWER from V18, or more than {MAX_GROUP} from one group: a first look, never a release", "pass": "j, k, l, o and p all hold. One try"}
CODE = ["scripts/v18_judge.py", "src/hwsd/detector/infer.py", "src/hwsd/detector/lines.py", "src/hwsd/preprocess/pipeline.py"]


def stop(why): raise SystemExit("stopped: " + why)
def sha(b): return hashlib.sha256(b).hexdigest()
def text_sha(f): return sha(Path(f).read_bytes().replace(b"\r\n", b"\n"))


def tools_of(o):
    """{name: {id: file}}, checked."""
    out = {}
    for x in o.tool or []:
        name, _, d = x.partition("="); d = Path(d); fs = {f.stem: f for f in d.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")} if d.is_dir() else stop("a tool folder is not there")
        if "sealed" not in d.resolve().name.lower(): stop('a tool folder must have "sealed" in its name, so that no other script reads it')
        if set(fs) != {f"s{i:02d}" for i in range(1, PROMPTS + 1)} or len(list(d.iterdir())) != PROMPTS: stop(f"a tool folder must hold exactly {PROMPTS} pictures, s01 to s{PROMPTS}, one a prompt. A prompt the tool refused is drawn again before the test, not left out")
        out[name] = fs
    if len(out) != 2: stop("two never-seen tools with different names are needed")
    return out


def frozen(o):
    """Everything the result depends on, as it is now."""
    s = Path(o.store); m = s / "manifest.json"
    if not m.exists(): stop("the store is not sealed (v18_collect.py seal)")
    M = json.loads(m.read_text()); now = {f.name: sha(f.read_bytes()) for f in (s / "pictures").glob("*")}
    g = s / "deleted after sealing.json"; gone = json.loads(g.read_text()) if g.exists() else []
    if now != {f: h for f, h in M["files"].items() if f.split("_")[0] not in gone}: stop("the pictures are not the ones that were sealed")
    if not sha(V9_FILE.read_bytes()).startswith(V9_SHA): stop("this is not the V9 that is online")
    j, *ws = map(Path, o.v18); J = json.loads(j.read_text())
    if not {"page_threshold", "min_lines"} <= set(J) or J["min_lines"] < 4: stop("V18's settings need page_threshold and min_lines (at least 4)")
    T = tools_of(o); return {"rule": RULE, "v9": {"weights": sha(V9_FILE.read_bytes()), "settings": V9_SETTINGS}, "v18": {"weights": [sha(w.read_bytes()) for w in ws], "settings": J}, "code": {c: text_sha(HERE.parent / c) for c in CODE}, "store": sha(m.read_bytes()), "people sealed": len({f.split("_")[0] for f in M["files"]}), "largest group": M["largest group"],
                             "tools": {n: sha("".join(f"{k}{sha(fs[k].read_bytes())}" for k in sorted(fs)).encode()) for n, fs in T.items()}}


def freeze(o):
    f = Path(o.rule); B = json.loads(Path(o.before).read_text()); root = Path(o.before).resolve().parent; ok = lambda q: isinstance(q, dict) and q.get("passed") is True and (root / str(q.get("file"))).is_file(); bad = [p for p in FIRST if not ok(B.get(p))]
    if bad: stop(f"points {', '.join(bad)} did not pass, or their result file is missing. The sealed test stays closed")
    if (Path(o.store) / "judged").exists(): stop("these people have been judged already")
    if f.exists(): stop("the rule file is there already. A new rule needs a new name and a reason in the commit")
    f.write_text(json.dumps(frozen(o) | {"passed before, with the checksum of the result": {p: sha((root / B[p]["file"]).read_bytes()) for p in FIRST}}, indent=1)); print("frozen. Commit this file now; run refuses without the commit")


def committed(f):
    f = Path(f).resolve(); g = lambda *a: subprocess.run(["git", "-C", str(f.parent), *a], capture_output=True, text=True); return g("ls-files", "--error-unmatch", f.name).returncode == 0 and g("log", "-1", "--format=%H", "--", f.name).stdout.strip() != "" and g("status", "--porcelain", "--", f.name).stdout.strip() == ""


def branch(f): return subprocess.run(["git", "-C", str(Path(f).resolve().parent), "symbolic-ref", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() or "none"


def commit(f):
    """The start goes into the repository before the first score."""
    f = Path(f).resolve(); g = lambda *a: subprocess.run(["git", "-C", str(f.parent), *a], capture_output=True, text=True); print(f"the start is committed on the branch {branch(f)}; nothing is pushed"); g("add", "--", f.name); r = g("commit", "-m", f"The sealed test begins: {f.name}", "--", f.name)
    if r.returncode or not committed(f): f.unlink(); stop("the start could not be committed, so nothing was scored. Is git set up with a name and an e-mail?")


# ---- one picture, both detectors
def models(v18):
    import onnxruntime as ort

    from hwsd.detector import infer
    o = ort.SessionOptions(); o.intra_op_num_threads = 1; out = []
    for w, meta in ((str(V9_FILE), V9_SETTINGS), *((w, json.loads(Path(v18[0]).read_text())) for w in v18[1:])): d = infer.Detector(w, threshold=meta["page_threshold"]); d.backend.sess = ort.InferenceSession(w, o, providers=["CPUExecutionProvider"]); d._page_model = (d, meta); out.append(d)
    return out


def start(v18): global D; cv2.setNumThreads(1); D = models(v18)


def picture(f, b):
    """The picture at one blur, or as a chat app would pass it on."""
    b_ = Path(f).read_bytes(); img = cv2.imdecode(np.frombuffer(b_, np.uint8), cv2.IMREAD_COLOR)
    if img is None: raise ValueError("cannot be read")
    if b == "chat": from v10_build import recapture; return recapture(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), random.Random(sha(b_)))
    return cv2.GaussianBlur(img, (0, 0), b * max(img.shape[:2]) / 1024) if b else img


def opens(job):
    """Before the test begins: can every picture be read and cut in every form? No score is computed."""
    from hwsd.preprocess.pipeline import page_lines
    try:
        for b in job[1]:
            x = picture(job[0], b); g = x if x.ndim == 2 else cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
            for rescue in (False, True): page_lines(g, rescue=rescue)
        return ""
    except Exception as e: return type(e).__name__


def one(job):
    """[(blur, V9's score or None, V18's score or None)], exact scores. An error stops the run; nothing is written for this picture."""
    f, blurs = job; out = []
    for b in blurs: x = picture(f, b); a = [float(v.score) if (v := d.analyze(x, kind="page")).path == "page" and v.score is not None else None for d in D]; out.append((b, a[0], None if None in a[1:] else float(np.mean(a[1:]))))
    return out


def run(o):
    R = json.loads(Path(o.rule).read_text()); s = Path(o.store); J = s / "judged"; raw, salt = J / "raw.part", J / "salt"
    if (J / "raw.json").exists(): stop("this test has been run. It counts once; there is no second try on these people")
    if branch(o.rule) in ("main", "master", "none"): stop(f"the open branch is {branch(o.rule)}. main publishes the live site; the start of the test must not be committed there. Open your working branch")
    if not committed(o.rule): stop("the rule file is not committed, or was changed after the commit")
    now = frozen(o); diff = [k for k in now if json.loads(json.dumps(now[k])) != R.get(k)]
    if diff: stop(f"not what was frozen: {', '.join(diff)}")
    rule = text_sha(o.rule); lock = J / "started.json"; public = Path(o.rule).with_suffix(".started.json")
    if lock.exists() and json.loads(lock.read_text())["rule"] != rule: stop("the test was started with another rule")
    if public.exists() and not (lock.exists() and json.loads(lock.read_text())["start"] == json.loads(public.read_text())["start"]): stop("this rule was started once already, and the scores of that start are not in the store. It cannot be run again")
    if not lock.exists():
        pics = [(str(f), BLURS) for f in (s / "pictures").glob("*")] + [(str(f), (0, "chat")) for fs in tools_of(o).values() for f in fs.values()]
        with ProcessPoolExecutor(o.workers, mp_context=multiprocessing.get_context("spawn"), initializer=cv2.setNumThreads, initargs=(1,)) as ex: bad = [e for e in ex.map(opens, pics) if e]
        if bad: stop(f"{len(bad)} pictures cannot be read or cut ({', '.join(sorted(set(bad)))}). Nothing was scored and nothing has begun; find the reason first")
        begin = secrets.token_hex(8); public.write_text(json.dumps({"rule": rule, "start": begin})); commit(public); J.mkdir(exist_ok=True); salt.write_text(secrets.token_hex(16)); lock.write_text(json.dumps({"rule": rule, "start": begin}))
    done = {}
    for x in raw.read_text().split("\n") if raw.exists() else []:
        try: q = json.loads(x); done[q["at"]] = q
        except ValueError: pass          # the line that a power cut broke
    code = lambda t: sha(f"{salt.read_text()}|{t}".encode())[:16]; jobs = []
    way = json.loads((s / "manifest.json").read_text())["way"]          # a "scan" made with a phone is a photo; a photo without camera data came some unknown way (chat, app)
    for f in sorted((s / "pictures").glob("*")): n, kind = f.stem.split("_"); jobs.append((code(f.name), {"side": "real", "who": code(n), "slot": "scan" if kind == "scan" else "photo", "kind": "scan" if way[f.name] == "scanner" else "phone" if way[f.name] == "camera" else "way unknown"}, str(f), BLURS))
    for t, fs in tools_of(o).items(): jobs += [(code(t + k), {"side": "ai", "who": k, "kind": t}, str(f), (0, "chat")) for k, f in sorted(fs.items())]
    todo = [j for j in jobs if j[0] not in done]; random.Random(0).shuffle(todo)
    with open(raw, "a", encoding="utf-8") as h, ProcessPoolExecutor(o.workers, mp_context=multiprocessing.get_context("spawn"), initializer=start, initargs=(list(map(str, o.v18)),)) as ex:
        h.write("\n")
        answers = ex.map(one, [(j[2], j[3]) for j in todo])
        for i, j in enumerate(todo):
            try: a = next(answers)
            except Exception as e: stop(f"NOT FINISHED, not failed: an error ({type(e).__name__}) after {i} pictures. No result was counted or shown. Repair the cause outside the frozen files and give the same command again")
            done[j[0]] = j[1] | {"at": j[0], "answers": a}; h.write(json.dumps(done[j[0]]) + "\n"); h.flush()
            if (i + 1) % 50 == 0: print(f"{i + 1} of {len(todo)} pictures", flush=True)
    rows = [done[j[0]] for j in jobs]; names = sorted({q["who"] for q in rows if q["side"] == "real"}); secrets.SystemRandom().shuffle(names); new = {w: f"r{i + 1:03d}" for i, w in enumerate(names)}          # new numbers by lot: nobody can go back from a score to a person
    flat = sorted(({"side": q["side"], "who": new.get(q["who"], q["who"]), "slot": q.get("slot", ""), "kind": q["kind"], "blur": b, "v9": x, "v18": y} for q in rows for b, x, y in q["answers"]), key=lambda q: (q["side"], q["kind"], q["who"], str(q["blur"]), str(q["v18"])))
    res = count(flat, R); t = J / "raw.tmp"; t.write_text(json.dumps({"rule": rule, "rows": flat}, indent=0)); (J / "result.json").write_text(json.dumps(res, indent=1)); os.replace(t, J / "raw.json"); raw.unlink(); salt.unlink(); print(report(res)); return res


# ---- counting
def upper(k, n, level=.95):
    """Highest true rate that still gives k or fewer of n in 5 of 100 tests."""
    from math import comb
    if n == 0 or k >= n: return 1.
    lo, hi = 0., 1.
    for _ in range(60): m = (lo + hi) / 2; lo, hi = (m, hi) if sum(comb(n, i) * m ** i * (1 - m) ** (n - i) for i in range(k + 1)) > 1 - level else (lo, m)
    return hi


def count(rows, R):
    lim = {"v9": R["v9"]["settings"]["page_threshold"], "v18": R["v18"]["settings"]["page_threshold"]}; hit = lambda q, v: q[v] is not None and q[v] >= lim[v]; real = [q for q in rows if q["side"] == "real"]; n = len({q["who"] for q in real}); who = lambda v, test: len({q["who"] for q in real if test(q) and hit(q, v)}); out = {"people": n, "deleted after sealing": R["people sealed"] - n, "people with such a picture": {k: len({q["who"] for q in real if q["kind"] == k}) for k in KINDS}, "pictures": {k: sum(q["kind"] == k and q["blur"] == 0 for q in real) for k in KINDS}, "largest group": R["largest group"]}; got = lambda v, test: len({q["who"] for q in real if test(q) and q[v] is not None})
    for v in lim:
        sharp, soft = who(v, lambda q: q["blur"] == 0), who(v, lambda q: q["blur"] in REQUIRED); m = got(v, lambda q: q["blur"] == 0); out[v] = {"people flagged": sharp, "by scan": who(v, lambda q: q["blur"] == 0 and q["kind"] == "scan"), "by phone photo": who(v, lambda q: q["blur"] == 0 and q["kind"] == "phone"), "by a picture that came an unknown way": who(v, lambda q: q["blur"] == 0 and q["kind"] == "way unknown"), "people flagged, blurred": soft, "people flagged by blur": {str(b): who(v, lambda q: q["blur"] == b) for b in BLURS[1:]}, "people with an answer by blur": {str(b): len({q["who"] for q in real if q["blur"] == b and q[v] is not None}) for b in BLURS}, "people with an answer": m, "true rate up to": round(upper(sharp, m), 4), "true rate up to, by blur": {str(b): round(upper(who(v, lambda q: q["blur"] == b), got(v, lambda q: q["blur"] == b)), 4) for b in BLURS[1:]},
                  "pictures without an answer": {f"{k}, blur {b}": sum(q[v] is None for q in real if q["kind"] == k and q["blur"] == b) for k in KINDS for b in BLURS}, "people without any answer": n - m, "people with an answer, scan": got(v, lambda q: q["blur"] == 0 and q["slot"] == "scan"), "people with an answer, photos": got(v, lambda q: q["blur"] == 0 and q["slot"] == "photo"), "people with an answer on both photos": sum(sum(q["who"] == w and q["slot"] == "photo" and q["blur"] == 0 and q[v] is not None for q in real) == 2 for w in {q["who"] for q in real}), "caught": {t: sum(hit(q, v) for q in rows if q["kind"] == t and q["blur"] == 0) for t in R["tools"]}, "caught as sent by chat (only reported)": {t: sum(hit(q, v) for q in rows if q["kind"] == t and q["blur"] == "chat") for t in R["tools"]}}
    out["caught by one only"] = {t: {"V18": sum(hit(q, "v18") and not hit(q, "v9") for q in rows if q["kind"] == t and q["blur"] == 0), "V9": sum(hit(q, "v9") and not hit(q, "v18") for q in rows if q["kind"] == t and q["blur"] == 0)} for t in R["tools"]}
    c = list(out["v18"]["caught"].values()); out["points"] = {"j": out["v18"]["people flagged"] == 0, "k": out["v18"]["people flagged, blurred"] == 0, "l": c[0] >= NEEDED, "o": c[1] >= NEEDED, "p": min(out["v18"]["people with an answer, scan"], out["v18"]["people with an answer, photos"]) >= ANSWERS * n}; good = all(out["points"].values()); enough = out["v18"]["people with an answer"] >= FLOOR and R["largest group"] <= MAX_GROUP
    out["verdict"] = "PASSED" if good and enough else "FIRST LOOK ONLY, NO RELEASE: " + ("every point held, but" if good else "points failed, and") + " there are too few people or too many from one group" if not enough else "FAILED"; return out


def report(r):
    L = [f"{r['verdict']}", f"{r['people']} people, three pictures each; {r['deleted after sealing']} deleted on request after sealing", f"{'':44}{'V9 online':>12}{'V18':>10}   needed"]; row = lambda t, f, need="": L.append(f"{t:44}{f(r['v9']):>12}{f(r['v18']):>10}   {need}")
    row("j  people flagged", lambda x: x["people flagged"], "0"); row("     by the scan", lambda x: x["by scan"]); row("     by a phone photo", lambda x: x["by phone photo"]); row("     by a picture, way unknown", lambda x: x["by a picture that came an unknown way"]); row("k  people flagged, blurred", lambda x: x["people flagged, blurred"], "0"); [row(f"     {b if b == 'chat' else str(b) + ' pixels'}{'' if b in REQUIRED else ' (reported)'}, flagged / answered", lambda x: f"{x['people flagged by blur'][str(b)]} / {x['people with an answer by blur'][str(b)]}") for b in BLURS[1:]]; [row(f"   no answer, {k}, of {r['pictures'][k]}", lambda x: x["pictures without an answer"][f"{k}, blur 0"]) for k in KINDS if r["pictures"][k]]; [row(f"p  people with an answer, {k}", lambda x: x[f"people with an answer, {k}"], str(int(np.ceil(ANSWERS * r['people'] - 1e-9)))) for k in ("scan", "photos")]; row("     on both photos", lambda x: x["people with an answer on both photos"]); row("   people without any answer", lambda x: x["people without any answer"])
    for p, t in zip("lo", r["v18"]["caught"]): row(f"{p}  {t[:24]}, caught of {PROMPTS}", lambda x: x["caught"][t], str(NEEDED)); row("     the same as sent by chat", lambda x: x["caught as sent by chat (only reported)"][t], "(reported)")
    u = r["v18"]["true rate up to"]; L.append(f"V18 flagged {r['v18']['people flagged']} of {r['v18']['people with an answer']} people who got an answer. Even so, as many as " + (f"1 in {int(1 / u)}" if u < .5 else "every second") + " of people like these could be flagged (95% sure it is not more)" + (f". People came in groups (up to {r['largest group']}), so the true range is wider." if r["largest group"] > 1 else ".")); return "\n".join(L)


# ---- rehearsal on invented pages
def invented(seed, size=(2200, 1700), lines=9):
    """A page of wobbling plotter letters. Nobody wrote it."""
    r = random.Random(seed); h, w = size; g = np.full((h, w), 235, np.uint8); k = w / 1700
    for i in range(lines):
        x = 120 * k
        while x < w - 260 * k: t = "".join(r.choice("aeionrstlcdu") for _ in range(r.randint(2, 7))); cv2.putText(g, t, (int(x), int((210 + i * (h / k - 300) / lines + r.uniform(-7, 7)) * k)), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 2.3 * k * r.uniform(.92, 1.08), 50, max(1, round(4 * k)), cv2.LINE_AA); x += (len(t) * 42 + 50) * k
    return cv2.GaussianBlur(np.clip(g + np.random.default_rng(seed).normal(0, 3, g.shape), 0, 255).astype(np.uint8), (0, 0), .8)


def rehearse(d, people=4, v18_limit=.9, before=None, workers=4, team=False):
    """Register, collect, seal, freeze, commit: everything up to the run. Gives the arguments of the run."""
    import csv

    import v18_collect as C
    d = Path(d); reg, store, inc = d / "key" / "register.csv", d / "pages" / "sealed_people", d / "incoming"; C.main(["register", str(reg), "--people", str(people)]); R = list(csv.reader(open(reg, encoding="utf-8-sig"))); csv.writer(open(reg, "w", encoding="utf-8-sig", newline="")).writerows([R[0]] + [[x[0], f"invented {x[0]}", f"class {i // 2}", "yes", "yes", "yes", "", ""] for i, x in enumerate(R[1:])])
    for i in range(people):
        p = inc / f"{i + 1:03d}"; p.mkdir(parents=True); g = invented(i); cv2.imwrite(str(p / "scan.png"), g); [cv2.imwrite(str(p / f"IMG_{j}.jpg"), np.clip(g * (.8 + .1 * j), 0, 255).astype(np.uint8), [1, 80 + j]) for j in (1, 2)]
    if C.main(["add", str(inc), str(store), str(reg)]) != people: stop("the rehearsal pages were not all taken")
    C.main(["seal", str(store), "--few"]); a = ["--v18", str(d / "v18.json"), str(d / "v18.onnx"), *([str(d / "v18.onnx")] if team else []), "--workers", str(workers)]; shutil.copy(V9_FILE, d / "v18.onnx"); (d / "v18.json").write_text(json.dumps({"page_threshold": v18_limit, "min_lines": 4, "rescue": True}))          # the stand-in for V18: V9's weights, another limit, the second try
    for t in ("tool one", "tool two"):
        f = d / f"sealed {t}"; f.mkdir(); [cv2.imwrite(str(f / f"s{i:02d}.png"), invented(1000 + i, (640, 480), 5)) for i in range(1, PROMPTS + 1)]; a += ["--tool", f"{t}={f}"]
    (d / "result.json").write_text("{}"); (d / "before.json").write_text(json.dumps({p: {"passed": True, "file": "result.json"} for p in FIRST} | (before or {}))); git = d / "repo"; git.mkdir(); rule = git / "rule.json"; g = lambda *x: subprocess.run(["git", "-C", str(git), "-c", "user.name=rehearsal", "-c", "user.email=rehearsal@example.org", "-c", "commit.gpgsign=false", *x], check=True, capture_output=True); g("init", "-q", "-b", "rehearsal"); g("config", "user.name", "rehearsal"); g("config", "user.email", "rehearsal@example.org"); g("config", "commit.gpgsign", "false")
    main(["freeze", str(rule), str(store), *a, "--before", str(d / "before.json")]); g("add", "rule.json"); g("commit", "-qm", "rule"); return ["run", str(rule), str(store), *a], reg


def dry(o):
    with tempfile.TemporaryDirectory() as d:
        a, _ = rehearse(d, workers=o.workers); r = main(a); import v18_recount; v18_recount.main(a[1:3])
        try: main(a); raise AssertionError("a second run must be refused")
        except SystemExit as e: print("second run:", e)
    print("REHEARSAL ON INVENTED PAGES. The numbers mean nothing; the way works"); return r


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="do", required=True)
    for what in ("freeze", "run"):
        q = sub.add_parser(what); q.add_argument("rule"); q.add_argument("store"); q.add_argument("--v18", nargs="+", required=True); q.add_argument("--tool", action="append"); q.add_argument("--workers", type=int, default=4)
        if what == "freeze": q.add_argument("--before", required=True)
    sub.add_parser("dry").add_argument("--workers", type=int, default=4); o = ap.parse_args(argv); return {"freeze": freeze, "run": run, "dry": dry}[o.do](o)


if __name__ == "__main__":
    main()
