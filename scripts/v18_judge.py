"""Task X: the sealed test. V9 as it is online against V18 (or V19), once, by a rule that was committed before. Guide: docs/v18_collect_guide.md, plan for two voters: docs/v19_judge_plan.md

python scripts/v18_judge.py freeze RULE.json STORE --reader V18.json V18.onnx [MORE.onnx] --tool "HiDream-O1=FOLDER" --tool "second tool=FOLDER" --before BEFORE.json --blind-test-3 after [--letters LETTERS.json] [--label V19]
        writes the rule with the checksums of everything. Commit RULE.json. Judges nothing
python scripts/v18_judge.py run RULE.json STORE --reader ... --tool ... --tool ... [--letters ...]          judges, ONCE. After a power cut the same command goes on
python scripts/v18_recount.py RULE.json STORE                                            a second person or agent counts again from the raw scores
python scripts/v18_judge.py dry [--letters LETTERS.json] [--label V19]                   the whole way on invented pages

BEFORE.json: the points that come first, each with the result file that shows it: {"a": {"passed": true, "file": "results/..."}, "b": ..., c, d, e, g, h, i, m, n}. One not passed: the sealed test stays closed.
--blind-test-3: point e is opened "before" the new people (then it must be in BEFORE.json) or "after" them (then a pass says that it is still to come). It stands in the rule as one word.
LETTERS.json: the second voter, {"limit": number}, optional "script" (default scripts/v19_letters.py) and "files" (data the script reads). A page is flagged if the reader OR the letter check is at or above its limit. Only the reader gives answers.
--reader and --v18 are the same. --label is the name in the rule, the output and the files.
V18 may be a team: several ONNX files, page score = plain average of their page scores. The site must then do the same, or ONE file must hold the same average.
"run" writes RULE.started.json next to the rule and commits it before the first score. A rule whose start is there but whose scores are gone is refused for good.
Before the first score every picture is opened, cut and put through the letter check once; the numbers are thrown away, only errors are told.
A tool folder holds the 80 pictures of the 80 sealed prompts, named s01.png to s80.png, and has "sealed" in its name. No page, file name or person is printed, and nothing at all before the end."""
import argparse, ast, hashlib, json, math, multiprocessing, os, random, re, secrets, shutil, subprocess, sys, tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path[:0] = [str(HERE), str(HERE.parent / "src")]
V9_SETTINGS = {"page_threshold": 0.6733651922293105, "min_lines": 4, "min_sharpness": 0.24}          # exactly what main has since 0.5.3: no second try, and no flag on a blurred page
V9_FILE, V9_SHA = HERE.parent / "src/hwsd/weights/detector_pages.onnx", "cc30fd0fd57ed90d"
AFTER = ", BUT BLIND TEST 3 IS STILL TO COME, NO RELEASE BEFORE IT"
KINDS = ("scan", "phone", "way unknown"); FIRST, PROMPTS, NEEDED, FLOOR, MAX_GROUP, BLURS = "abcdeghimn", 80, 32, 100, 10, (0, .4, .7, 1, 2, "chat")
REQUIRED, ANSWERS = (.4, .7, 1, 2), .9          # point k: nobody flagged at any of these blurs; "chat" is only reported. Point p: this share of the people must get an answer
RULE = {"j": "0 people flagged by V18, a person counts as flagged if the scan or one of the two phone photos is", "k": "0 people flagged by V18 on the same pictures blurred by 0.4, 0.7, 1 and 2 pixels (of a picture with 1,024 pixels on its longer side; 0.4 and 0.7 are about 1 and 2 pixels of a 300 dpi scan). People with an answer are printed at each step. As sent by chat is only reported", "p": "at least 90 of 100 people get an answer from V18 for their unblurred scan, and at least 90 of 100 for their unblurred photos (at least one of the two)", "l": f"first never-seen tool: at least {NEEDED} of {PROMPTS} pages caught by V18", "o": f"second never-seen tool: at least {NEEDED} of {PROMPTS}",
        "no answer": "a real picture without an answer is not flagged and is reported, an AI picture without an answer is missed", "people": f"fewer than {FLOOR} people WITH AN ANSWER from V18, or more than {MAX_GROUP} from one group: a first look, never a release", "pass": "j, k, l, o and p all hold. One try"}
SAME = "the same picture is there twice: in two tools, twice in one tool, or with a tool and with a person. Each must be its own"
CODE = ["scripts/v18_judge.py", "src/hwsd/detector/infer.py", "src/hwsd/detector/lines.py", "src/hwsd/preprocess/pipeline.py", "scripts/v10_build.py", "scripts/v8_build.py", *(f"src/hwsd/{x}.py" for x in ("__init__", "detector/__init__", "preprocess/__init__", "generator/__init__", "generator/base", "generator/onedm"))]          # whatever else gets loaded stops the run before it begins
ORDER = {"after": "after the new people", "before": "before the new people"}          # blind test 3, point e
TWO = {"two voters": "a page is flagged by V18 if the reader or the letter check is at or above its own limit, and counts once. It has an answer only if the reader has one: a flag by the letter check counts also where the reader is silent, and letters without a finding are no answer, so points p and the number of people rest on the reader alone",
       "no answer": "a real picture on which the reader is silent is flagged only if the letter check flags it, and is reported; an AI picture on which both are silent is missed"}


def stop(why): raise SystemExit("stopped: " + why)
def sha(b): return hashlib.sha256(b).hexdigest()
def text_sha(f): return sha(Path(f).read_bytes().replace(b"\r\n", b"\n"))
def first(order): return [p for p in FIRST if p != "e" or order == ORDER["before"]]


def put(f, text):
    """Written whole or not at all, also when the power goes."""
    t = f.with_suffix(".tmp")
    with open(t, "w", encoding="utf-8", newline="\n") as h: h.write(text); h.flush(); os.fsync(h.fileno())
    os.replace(t, f)


def parts(script):
    """The script and every file of this project that it imports, also inside functions and through other files."""
    seen, todo = set(), [Path(script).resolve()]
    while todo:
        f = todo.pop()
        if f in seen: continue
        seen.add(f)
        for n in ast.walk(ast.parse(f.read_bytes())):
            if isinstance(n, ast.Import): names, level = [a.name for a in n.names], 0
            elif isinstance(n, ast.ImportFrom): names, level = [".".join(filter(None, (n.module, a.name))) for a in n.names], n.level
            else: continue
            for b in [f.parents[level - 1]] if level else [Path(script).resolve().parent, HERE, ROOT / "src"]:
                for x in names:
                    p = b; todo += [b / "__init__.py"] if level and (b / "__init__.py").is_file() else []
                    for w in x.split("."): p = p / w; todo += [c.resolve() for c in (p / "__init__.py", p.with_suffix(".py")) if c.is_file()]
    return seen


def letters_of(o):
    """The second voter: {"settings", "script", "files": {name: file}}, or None."""
    if not getattr(o, "letters", None): return None
    S = json.loads(Path(o.letters).read_text(encoding="utf-8")); x = S.get("limit") if isinstance(S, dict) else None; at = Path(o.letters).resolve().parent
    if type(x) not in (int, float) or not math.isfinite(x): stop("the settings of the letter check need a limit, a number")
    def find(n):
        if Path(n).is_absolute(): stop("give files of the letter check relative to its settings or to the project, so that no folder name of this computer gets into the rule")
        return next((q.resolve() for q in (at / n, ROOT / n) if q.is_file()), None) or stop(f"the letter check's file {n} is not there")
    s = find(S.get("script", "scripts/v19_letters.py")); return {"settings": S, "script": s, "files": {f.relative_to(ROOT).as_posix() if f.is_relative_to(ROOT) else f"beside the settings: {Path(os.path.relpath(f, at)).as_posix()}": f for f in sorted(parts(s) | {find(n) for n in S.get("files", [])})}}


def blank(f): g = cv2.imdecode(np.frombuffer(Path(f).read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE); return g is not None and int(g.max()) - int(g.min()) < 25          # a prompt that a tool could not draw


def twice(pairs):
    """Is one picture there under two names? pairs: (checksum, file). Empty ones may repeat."""
    seen = {}
    for h, f in pairs: seen.setdefault(h, []).append(f)
    return sum(len(v) > 1 and not blank(v[0]) for v in seen.values())


def tools_of(o):
    """{name: {id: file}}, checked."""
    out = {}
    for x in o.tool or []:
        name, _, d = x.partition("="); d = Path(d); fs = {f.stem: f for f in d.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")} if d.is_dir() else stop("a tool folder is not there")
        if "sealed" not in d.resolve().name.lower(): stop('a tool folder must have "sealed" in its name, so that no other script reads it')
        if set(fs) != {f"s{i:02d}" for i in range(1, PROMPTS + 1)} or len(list(d.iterdir())) != PROMPTS: stop(f"a tool folder must hold exactly {PROMPTS} pictures, s01 to s{PROMPTS}, one a prompt. A prompt the tool refused is drawn again before the test, not left out")
        out[name] = fs
    if {*out} & {*KINDS, ""}: stop("a tool needs its own name")
    if len(out) != 2: stop("two never-seen tools with different names are needed")
    return out


def frozen(o, N="V18"):
    """Everything the result depends on, as it is now."""
    s = Path(o.store); m = s / "manifest.json"
    if not m.exists(): stop("the store is not sealed (v18_collect.py seal)")
    M = json.loads(m.read_text()); now = {f.name: sha(f.read_bytes()) for f in (s / "pictures").glob("*")}
    g = s / "deleted after sealing.json"; gone = json.loads(g.read_text()) if g.exists() else []
    if now != {f: h for f, h in M["files"].items() if f.split("_")[0] not in gone}: stop("the pictures are not the ones that were sealed")
    if sorted(f.split(".")[0] for f in M["files"]) != sorted(f"{p}_{x}" for p in {f.split("_")[0] for f in M["files"]} for x in ("scan", "photo1", "photo2")): stop("a person without one scan and two photos was sealed")
    if not sha(V9_FILE.read_bytes()).startswith(V9_SHA): stop("this is not the V9 that is online")
    j, *ws = map(Path, o.v18); J = json.loads(j.read_text())
    if not {"page_threshold", "min_lines"} <= set(J) or J["min_lines"] < 4: stop(f"{N}'s settings need page_threshold and min_lines (at least 4)")
    T = tools_of(o); H = {n: {k: sha(f.read_bytes()) for k, f in fs.items()} for n, fs in T.items()}; L = letters_of(o)
    if twice([(h, s / "pictures" / f) for f, h in now.items()] + [(H[n][k], f) for n, fs in T.items() for k, f in fs.items()]): stop(SAME)
    return {"rule": {k: v.replace("V18", N) for k, v in (RULE | (TWO if L else {})).items()}, "v9": {"weights": sha(V9_FILE.read_bytes()), "settings": V9_SETTINGS}, N.lower(): {"weights": [sha(w.read_bytes()) for w in ws], "settings": J}, **({"letters": {"script": next(k for k, f in L["files"].items() if f == L["script"]), "settings": L["settings"]}} if L else {}), "code": {c: text_sha(ROOT / c) for c in CODE} | ({k: text_sha(f) for k, f in L["files"].items()} if L else {}), "store": sha(m.read_bytes()), "people sealed": len({f.split("_")[0] for f in M["files"]}), "largest group": M["largest group"],
                             "tools": {n: sha("".join(f"{k}{h[k]}" for k in sorted(h)).encode()) for n, h in H.items()}}


def freeze(o):
    f = Path(o.rule); B = json.loads(Path(o.before).read_text()); root = Path(o.before).resolve().parent; ok = lambda q: isinstance(q, dict) and q.get("passed") is True and (root / str(q.get("file"))).is_file(); N, order = o.label, ORDER[o.blind_test_3]; bad = [p for p in first(order) if not ok(B.get(p))]
    if bad: stop(f"points {', '.join(bad)} did not pass, or their result file is missing. The sealed test stays closed")
    if not re.fullmatch(r"V\d+[\w.-]{0,6}", N) or N == "V9": stop("the label must be one short word such as V19, and not V9")
    if (Path(o.store) / "judged").exists(): stop("these people have been judged already")
    if f.exists(): stop("the rule file is there already. A new rule needs a new name and a reason in the commit")
    F = frozen(o, N)
    if begun(f, F["store"]): stop("these people have been judged already: the repository knows a start of this test")
    L = letters_of(o)
    if L:
        try:
            with pool(1, ready, (str(L["script"]), known(L))) as ex: bad, limit = ex.submit(trial).result()
        except Exception as e: stop(f"the letter check cannot be loaded ({type(e).__name__})")
        if bad: stop(f"the letter check does not work on an invented page: {bad}")
        if limit != L["settings"]["limit"]: print(f"NOTE: the letter check's own script says LIMIT = {limit}, its settings say {L['settings']['limit']}. The test uses the settings; the website must use the same number")
        if set(L["settings"]) - {"limit", "script", "files"}: print("NOTE: kept in the rule, but without any effect here:", ", ".join(sorted(set(L["settings"]) - {"limit", "script", "files"})))
    f.write_text(json.dumps({"label": N, "blind test 3": order} | F | {"passed before, with the checksum of the result": {p: sha((root / B[p]["file"]).read_bytes()) for p in first(order)}, "libraries, for information": {m: __import__(m).__version__ for m in ("numpy", "cv2", "onnxruntime")}}, indent=1)); S = F[N.lower()]["settings"]
    print(f"{N}: reader's limit {S['page_threshold']}, its blur check {S.get('min_sharpness', 'NONE')}; letter check " + (f"with the limit {L['settings']['limit']}" if L else "NONE") + f". Blind test 3 comes {order}\nfrozen. Commit this file now; run refuses without the commit")


def committed(f):
    f = Path(f).resolve(); g = lambda *a: subprocess.run(["git", "-C", str(f.parent), *a], capture_output=True, text=True); return g("ls-files", "--error-unmatch", f.name).returncode == 0 and g("log", "-1", "--format=%H", "--", f.name).stdout.strip() != "" and g("status", "--porcelain", "--", f.name).stdout.strip() == ""


def branch(f): return subprocess.run(["git", "-C", str(Path(f).resolve().parent), "symbolic-ref", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() or "none"


def begun(f, store):
    """Was a test on these people ever started, in any commit that the repository still knows, under whatever file name?"""
    r = subprocess.run(["git", "-C", str(Path(f).resolve().parent), "log", "--all", "--reflog", "--format=%H", "-S", store, "--", ":(top)*.started.json"], capture_output=True, text=True); return bool(r.stdout.strip())


def commit(f):
    """The start goes into the repository before the first score."""
    f = Path(f).resolve(); g = lambda *a: subprocess.run(["git", "-C", str(f.parent), *a], capture_output=True, text=True); print(f"the start is committed on the branch {branch(f)}; nothing is pushed"); g("add", "--", f.name); r = g("commit", "-m", f"The sealed test begins: {f.name}", "--", f.name)
    if r.returncode or not committed(f): f.unlink(); stop("the start could not be committed, so nothing was scored. Is git set up with a name and an e-mail?")


# ---- one picture, both detectors, and the letter check
VOTER, KNOWN, THERE, OPENED = None, None, None, []


def pool(n, init, args): return ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("spawn"), initializer=init, initargs=args)
def known(L): return [str(ROOT / c) for c in CODE] + ([str(f) for f in L["files"].values()] if L else [])


def voter(script):
    import importlib.util
    s = Path(script); sys.path.insert(0, str(s.parent)); q = importlib.util.spec_from_file_location(s.stem, s); m = importlib.util.module_from_spec(q); sys.modules[s.stem] = m; q.loader.exec_module(m); return m


def letters(x):
    """The letter check's number for a page, or None. Anything that is not a number is an error: it would count as "not flagged"."""
    v = VOTER.page_check((x if x.ndim == 2 else cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)).copy())["value"]; v = None if v is None else float(v)
    if v is not None and not math.isfinite(v): raise ValueError("not a number")
    return v


def ready(script=None, files=()):
    """A worker that only looks: it notes which files of the project are used."""
    global VOTER, KNOWN, THERE
    cv2.setNumThreads(1); KNOWN, THERE = set(files), set(sys.modules); sys.addaudithook(lambda e, a: OPENED.append(a[0]) if e == "open" and isinstance(a[0], (str, bytes, Path)) else None); VOTER = voter(script) if script else None


def strangers(near=()):
    """Files of this project that were used and have no checksum in the rule."""
    f = {m.__file__ for k, m in list(sys.modules.items()) if k not in THERE and getattr(m, "__file__", None)} | {os.fsdecode(x) for x in OPENED}; OPENED.clear(); f = {Path(os.path.realpath(x)) for x in f}
    return sorted(x.name for x in f if any(x.is_relative_to(r) for r in (ROOT, *near)) and x.suffix != ".pyc" and not {".git", "site-packages"} & set(x.parts) and x.is_file() and str(x) not in KNOWN)


def trial():
    """Does the letter check keep to its interface? One invented page, twice. Gives (what is wrong, its own limit)."""
    try: g = invented(7); a, b = letters(g), letters(g); s = strangers([Path(VOTER.__file__).resolve().parent]); return "two answers for one page" if a != b else f"it uses files that it does not import by name; list them under \"files\": {', '.join(s)}" if s else "", getattr(VOTER, "LIMIT", None)
    except Exception as e: return f"{type(e).__name__}: {e}", None


def models(v18):
    import onnxruntime as ort

    from hwsd.detector import infer
    o = ort.SessionOptions(); o.intra_op_num_threads = 1; out = []
    for w, meta in ((str(V9_FILE), V9_SETTINGS), *((w, json.loads(Path(v18[0]).read_text())) for w in v18[1:])): d = infer.Detector(w, threshold=meta["page_threshold"]); d.backend.sess = ort.InferenceSession(w, o, providers=["CPUExecutionProvider"]); d._page_model = (d, meta); out.append(d)
    return out


def start(v18, script=None): global D, VOTER; cv2.setNumThreads(1); D = models(v18); VOTER = voter(script) if script else None


def picture(f, b):
    """The picture at one blur, or as a chat app would pass it on."""
    b_ = Path(f).read_bytes(); img = cv2.imdecode(np.frombuffer(b_, np.uint8), cv2.IMREAD_COLOR)
    if img is None: raise ValueError("cannot be read")
    if b == "chat": from v10_build import recapture; return recapture(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), random.Random(sha(b_)))
    return cv2.GaussianBlur(img, (0, 0), b * max(img.shape[:2]) / 1024) if b else img


def opens(job):
    """Before the test begins: can every picture be read and cut in every form, and does the letter check get through? No score of the reader is computed, and the letter check's number is thrown away here.
    Gives (what is wrong, checksum of the picture as it is seen)."""
    from hwsd.preprocess.pipeline import page_lines
    try:
        for b in job[1]:
            x = picture(job[0], b); g = x if x.ndim == 2 else cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
            if b == 0: same = sha(str(x.shape).encode() + x.tobytes())
            for rescue in (False, True): page_lines(g, rescue=rescue)
            OPENED.clear()
            if VOTER: letters(x)
            s = strangers()
            if s: return f"used without a checksum in the rule: {', '.join(s)}", same
        return "", same
    except Exception as e: return type(e).__name__, ""


def one(job):
    """[(blur, V9's score or None, the reader's score or None)], with the letter check also its number or None. Exact scores. An error stops the run; nothing is written for this picture."""
    f, blurs = job; out = []
    for b in blurs:
        x = picture(f, b); a = [float(v.score) if (v := d.analyze(x, kind="page")).path == "page" and v.score is not None else None for d in D]; out.append((b, a[0], None if None in a[1:] else float(np.mean(a[1:])), *([letters(x)] if VOTER else [])))
        if not all(v is None or math.isfinite(v) for v in out[-1][1:]): raise ValueError("not a number")
    return out


def run(o):
    R = json.loads(Path(o.rule).read_text()); s = Path(o.store); J = s / "judged"; raw, salt = J / "raw.part", J / "salt"
    if (J / "raw.json").exists(): [f.unlink(missing_ok=True) for f in (raw, salt)]; stop("this test has been run. It counts once; there is no second try on these people. The result is in judged/result.json")
    if branch(o.rule) in ("main", "master", "none"): stop(f"the open branch is {branch(o.rule)}. main publishes the live site; the start of the test must not be committed there. Open your working branch")
    if not committed(o.rule): stop("the rule file is not committed, or was changed after the commit")
    N, order = R.get("label", "V18"), R.get("blind test 3"); key = N.lower()
    if order not in ORDER.values() or not set(first(order)) <= set(R.get("passed before, with the checksum of the result", [])): stop("the rule does not say when blind test 3 is opened, or a point that comes first has no result in it")
    now = frozen(o, N); L = letters_of(o); changed = lambda now: [k for k in now | {"letters": 0} if json.loads(json.dumps(now.get(k))) != R.get(k)]; diff = changed(now)
    if diff: stop(f"not what was frozen: {', '.join(diff)}")
    rule = text_sha(o.rule); lock = J / "started.json"; public = Path(o.rule).with_suffix(".started.json")
    if lock.exists() and json.loads(lock.read_text())["rule"] != rule: stop("the test was started with another rule")
    if public.exists() and not (lock.exists() and json.loads(lock.read_text())["start"] == json.loads(public.read_text())["start"]): stop("this rule was started once already, and the scores of that start are not in the store. It cannot be run again")
    if not lock.exists():
        if begun(o.rule, now["store"]): stop("the test on these people was started once already; the repository knows it, and the scores of that start are not in the store. It cannot be run again")
        pics = [(str(f), BLURS) for f in (s / "pictures").glob("*")] + [(str(f), (0, "chat")) for fs in tools_of(o).values() for f in fs.values()]
        with pool(o.workers, ready, (L and str(L["script"]), known(L))) as ex: look = list(ex.map(opens, pics)); bad = [e for e, _ in look if e]
        if bad: stop(f"{len(bad)} pictures do not get through ({', '.join(sorted(set(bad)))}). Nothing was scored and nothing has begun; find the reason first")
        if twice([(h, f) for (_, h), (f, _) in zip(look, pics)]): stop(SAME)
        J.mkdir(exist_ok=True); put(salt, secrets.token_hex(16)); put(lock, json.dumps({"rule": rule, "start": secrets.token_hex(8), "store": now["store"]}))
    if not committed(public):          # the first time, or the power went between the lock and the commit
        if not public.exists(): put(public, lock.read_text())
        if not committed(public):
            try: commit(public)
            except SystemExit:
                if not raw.exists(): shutil.rmtree(J)
                raise
    done = {}
    for x in raw.read_text(encoding="utf-8", errors="replace").split("\n") if raw.exists() else []:
        try: q = json.loads(x); done[q["at"]] = q
        except ValueError: pass          # the line that a power cut broke
    code = lambda t: sha(f"{salt.read_text()}|{t}".encode())[:16]; jobs = []
    way = json.loads((s / "manifest.json").read_text())["way"]          # a "scan" made with a phone is a photo; a photo without camera data came some unknown way (chat, app)
    for f in sorted((s / "pictures").glob("*")): n, kind = f.stem.split("_"); jobs.append((code(f.name), {"side": "real", "who": code(n), "slot": "scan" if kind == "scan" else "photo", "kind": "scan" if way[f.name] == "scanner" else "phone" if way[f.name] == "camera" else "way unknown"}, str(f), BLURS))
    for t, fs in tools_of(o).items(): jobs += [(code(t + k), {"side": "ai", "who": k, "kind": t}, str(f), (0, "chat")) for k, f in sorted(fs.items())]
    todo = [j for j in jobs if j[0] not in done]; random.Random(0).shuffle(todo)
    with open(raw, "a", encoding="utf-8") as h, pool(o.workers, start, (list(map(str, o.v18)), L and str(L["script"]))) as ex:
        h.write("\n")
        answers = ex.map(one, [(j[2], j[3]) for j in todo])
        for i, j in enumerate(todo):
            try: a = next(answers)
            except Exception as e: stop(f"NOT FINISHED, not failed: an error ({type(e).__name__}) after {i} pictures. No result was counted or shown. Repair the cause outside the frozen files and give the same command again")
            done[j[0]] = j[1] | {"at": j[0], "answers": a}; h.write(json.dumps(done[j[0]]) + "\n"); h.flush()
            if (i + 1) % 50 == 0: print(f"{i + 1} of {len(todo)} pictures", flush=True)
    try: diff = changed(frozen(o, N))
    except SystemExit as e: diff = [str(e)]
    if diff: raw.unlink(); stop(f"NOT FINISHED, not failed: something frozen was changed while the test ran ({', '.join(diff)}). The scores were thrown away, nobody has seen them. Put the file back and give the same command again")
    rows = [done[j[0]] for j in jobs]; names = sorted({q["who"] for q in rows if q["side"] == "real"}); secrets.SystemRandom().shuffle(names); new = {w: f"r{i + 1:03d}" for i, w in enumerate(names)}          # new numbers by lot: nobody can go back from a score to a person
    flat = sorted(({"side": q["side"], "who": new.get(q["who"], q["who"]), "slot": q.get("slot", ""), "kind": q["kind"], "blur": b, "v9": x, key: y} | ({"letters": z[0]} if L else {}) for q in rows for b, x, y, *z in q["answers"]), key=lambda q: (q["side"], q["kind"], q["who"], str(q["blur"]), str(q[key]), str(q.get("letters"))))
    res = count(flat, R); t = json.dumps({"rule": rule, "rows": flat}, indent=0); res |= {"checksum of the raw scores": sha(t.encode())} if L else {}; put(J / "result.json", json.dumps(res, indent=1)); put(J / "raw.json", t); raw.unlink(); salt.unlink(); print(report(res)); return res


# ---- counting
def upper(k, n, level=.95):
    """Highest true rate that still gives k or fewer of n in 5 of 100 tests."""
    from math import comb
    if n == 0 or k >= n: return 1.
    lo, hi = 0., 1.
    for _ in range(60): m = (lo + hi) / 2; lo, hi = (m, hi) if sum(comb(n, i) * m ** i * (1 - m) ** (n - i) for i in range(k + 1)) > 1 - level else (lo, m)
    return hi


def count(rows, R):
    N = R.get("label", "V18"); m_ = N.lower(); L = R.get("letters"); lim = {"v9": R["v9"]["settings"]["page_threshold"], m_: R[m_]["settings"]["page_threshold"]}; reader = lambda q, v: q[v] is not None and q[v] >= lim[v]; copies = lambda q: bool(L) and q["letters"] is not None and q["letters"] >= L["settings"]["limit"]; hit = lambda q, v: reader(q, v) or v == m_ and copies(q); real = [q for q in rows if q["side"] == "real"]; n = len({q["who"] for q in real}); who = lambda v, test: len({q["who"] for q in real if test(q) and hit(q, v)}); out = {"people": n, "deleted after sealing": R["people sealed"] - n, "people with such a picture": {k: len({q["who"] for q in real if q["kind"] == k}) for k in KINDS}, "pictures": {k: sum(q["kind"] == k and q["blur"] == 0 for q in real) for k in KINDS}, "largest group": R["largest group"]}; got = lambda v, test, flagged=False: len({q["who"] for q in real if test(q) and (q[v] is not None or flagged and hit(q, v))})          # flagged: who was flagged without an answer counts below the line too
    for v in lim:
        sharp, soft = who(v, lambda q: q["blur"] == 0), who(v, lambda q: q["blur"] in REQUIRED); m = got(v, lambda q: q["blur"] == 0); out[v] = {"people flagged": sharp, "by scan": who(v, lambda q: q["blur"] == 0 and q["kind"] == "scan"), "by phone photo": who(v, lambda q: q["blur"] == 0 and q["kind"] == "phone"), "by a picture that came an unknown way": who(v, lambda q: q["blur"] == 0 and q["kind"] == "way unknown"), "people flagged, blurred": soft, "people flagged by blur": {str(b): who(v, lambda q: q["blur"] == b) for b in BLURS[1:]}, "people with an answer by blur": {str(b): len({q["who"] for q in real if q["blur"] == b and q[v] is not None}) for b in BLURS}, "people with an answer": m, "true rate up to": round(upper(sharp, got(v, lambda q: q["blur"] == 0, True)), 4), "true rate up to, by blur": {str(b): round(upper(who(v, lambda q: q["blur"] == b), got(v, lambda q: q["blur"] == b, True)), 4) for b in BLURS[1:]},
                  "pictures without an answer": {f"{k}, blur {b}": sum(q[v] is None for q in real if q["kind"] == k and q["blur"] == b) for k in KINDS for b in BLURS}, "people without any answer": n - m, "people with an answer, scan": got(v, lambda q: q["blur"] == 0 and q["slot"] == "scan"), "people with an answer, photos": got(v, lambda q: q["blur"] == 0 and q["slot"] == "photo"), "people with an answer on both photos": sum(sum(q["who"] == w and q["slot"] == "photo" and q["blur"] == 0 and q[v] is not None for q in real) == 2 for w in {q["who"] for q in real}), "caught": {t: sum(hit(q, v) for q in rows if q["kind"] == t and q["blur"] == 0) for t in R["tools"]}, "caught as sent by chat (only reported)": {t: sum(hit(q, v) for q in rows if q["kind"] == t and q["blur"] == "chat") for t in R["tools"]}}
    out["caught by one only"] = {t: {N: sum(hit(q, m_) and not hit(q, "v9") for q in rows if q["kind"] == t and q["blur"] == 0), "V9": sum(hit(q, "v9") and not hit(q, m_) for q in rows if q["kind"] == t and q["blur"] == 0)} for t in R["tools"]}
    if L:          # for information: who was flagged by which voter
        def by(qs): a, b = {q["who"] for q in qs if reader(q, m_)}, {q["who"] for q in qs if copies(q)}; return {"reader only": len(a - b), "letters only": len(b - a), "both": len(a & b), "letters had an answer": len({q["who"] for q in qs if q["letters"] is not None}), "flagged by the letters on a page where the reader was silent": len({q["who"] for q in qs if copies(q) and q[m_] is None})}
        out["people flagged by the letters alone who had no answer"] = got(m_, lambda q: q["blur"] == 0, True) - got(m_, lambda q: q["blur"] == 0); out["by voter"] = {"people": by([q for q in real if q["blur"] == 0]), "people, blurred": by([q for q in real if q["blur"] in REQUIRED]), "people by blur": {str(b): by([q for q in real if q["blur"] == b]) for b in BLURS[1:]}, "tools": {t: by([q for q in rows if q["kind"] == t and q["blur"] == 0]) for t in R["tools"]}, "tools, as sent by chat": {t: by([q for q in rows if q["kind"] == t and q["blur"] == "chat"]) for t in R["tools"]}}
    c = list(out[m_]["caught"].values()); out["points"] = {"j": out[m_]["people flagged"] == 0, "k": out[m_]["people flagged, blurred"] == 0, "l": c[0] >= NEEDED, "o": c[1] >= NEEDED, "p": min(out[m_]["people with an answer, scan"], out[m_]["people with an answer, photos"]) >= ANSWERS * n}; good = all(out["points"].values()); enough = out[m_]["people with an answer"] >= FLOOR and R["largest group"] <= MAX_GROUP
    out["verdict"] = "PASSED" + (AFTER if R.get("blind test 3") == ORDER["after"] else "") if good and enough else "FIRST LOOK ONLY, NO RELEASE: " + ("every point held, but" if good else "points failed, and") + " there are too few people or too many from one group" if not enough else "FAILED"; out |= {"label": N} if N != "V18" else {}; return out


def report(r):
    N = r.get("label", "V18"); n = N.lower(); two = r.get("by voter"); L = [f"{r['verdict']}", f"{r['people']} people, three pictures each; {r['deleted after sealing']} deleted on request after sealing", f"{'':44}{'V9 online':>12}{N:>10}   needed"]; row = lambda t, f, need="": L.append(f"{t:44}{f(r['v9']):>12}{f(r[n]):>10}   {need}")
    row("j  people flagged", lambda x: x["people flagged"], "0"); row("     by the scan", lambda x: x["by scan"]); row("     by a phone photo", lambda x: x["by phone photo"]); row("     by a picture, way unknown", lambda x: x["by a picture that came an unknown way"]); row("k  people flagged, blurred", lambda x: x["people flagged, blurred"], "0"); [row(f"     {b if b == 'chat' else str(b) + ' pixels'}{'' if b in REQUIRED else ' (reported)'}, flagged / answered", lambda x: f"{x['people flagged by blur'][str(b)]} / {x['people with an answer by blur'][str(b)]}") for b in BLURS[1:]]; [row(f"   no answer, {k}, of {r['pictures'][k]}", lambda x: x["pictures without an answer"][f"{k}, blur 0"]) for k in KINDS if r["pictures"][k]]; [row(f"p  people with an answer, {k}", lambda x: x[f"people with an answer, {k}"], str(int(np.ceil(ANSWERS * r['people'] - 1e-9)))) for k in ("scan", "photos")]; row("     on both photos", lambda x: x["people with an answer on both photos"]); row("   people without any answer", lambda x: x["people without any answer"])
    if two: L.append("   (an answer is an answer of the reader; a flag can also come from the letter check)")
    for p, t in zip("lo", r[n]["caught"]): row(f"{p}  {t[:24]}, caught of {PROMPTS}", lambda x: x["caught"][t], str(NEEDED)); row("     the same as sent by chat", lambda x: x["caught as sent by chat (only reported)"][t], "(reported)")
    if two: L += [f"{N}'s two voters, for information{'reader only':>25}{'letters only':>14}{'both':>6}"] + [f"   {k:40}{x['reader only']:>13}{x['letters only']:>14}{x['both']:>6}" for k, x in (("real people flagged", two["people"]), ("real people flagged, blurred", two["people, blurred"]), *((f"{t[:24]}, pages", x) for t, x in two["tools"].items()))]
    u = r[n]["true rate up to"]; L.append(f"{N} flagged {r[n]['people flagged']} of {r[n]['people with an answer'] + r.get('people flagged by the letters alone who had no answer', 0)} people who got an answer{' or a flag' if two else ''}. Even so, as many as " + (f"1 in {int(1 / u)}" if u < .5 else "every second") + " of people like these could be flagged (95% sure it is not more)" + (f". People came in groups (up to {r['largest group']}), so the true range is wider." if r["largest group"] > 1 else ".")); return "\n".join(L)


# ---- rehearsal on invented pages
def invented(seed, size=(2200, 1700), lines=9):
    """A page of wobbling plotter letters. Nobody wrote it."""
    r = random.Random(seed); h, w = size; g = np.full((h, w), 235, np.uint8); k = w / 1700
    for i in range(lines):
        x = 120 * k
        while x < w - 260 * k: t = "".join(r.choice("aeionrstlcdu") for _ in range(r.randint(2, 7))); cv2.putText(g, t, (int(x), int((210 + i * (h / k - 300) / lines + r.uniform(-7, 7)) * k)), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 2.3 * k * r.uniform(.92, 1.08), 50, max(1, round(4 * k)), cv2.LINE_AA); x += (len(t) * 42 + 50) * k
    return cv2.GaussianBlur(np.clip(g + np.random.default_rng(seed).normal(0, 3, g.shape), 0, 255).astype(np.uint8), (0, 0), .8)


def rehearse(d, people=4, v18_limit=.9, before=None, workers=4, team=False, letters=None, label="V18", order="after"):
    """Register, collect, seal, freeze, commit: everything up to the run. Gives the arguments of the run."""
    import csv

    import v18_collect as C
    d = Path(d); reg, store, inc = d / "key" / "register.csv", d / "pages" / "sealed_people", d / "incoming"; C.main(["register", str(reg), "--people", str(people)]); R = list(csv.reader(open(reg, encoding="utf-8-sig"))); csv.writer(open(reg, "w", encoding="utf-8-sig", newline="")).writerows([R[0]] + [[x[0], f"invented {x[0]}", f"class {i // 2}", "yes", "yes", "yes", "", ""] for i, x in enumerate(R[1:])])
    for i in range(people):
        p = inc / f"{i + 1:03d}"; p.mkdir(parents=True); g = invented(i); cv2.imwrite(str(p / "scan.png"), g); [cv2.imwrite(str(p / f"IMG_{j}.jpg"), np.clip(g * (.8 + .1 * j), 0, 255).astype(np.uint8), [1, 80 + j]) for j in (1, 2)]
    if C.main(["add", str(inc), str(store), str(reg)]) != people: stop("the rehearsal pages were not all taken")
    C.main(["seal", str(store), "--few"]); a = ["--v18", str(d / "v18.json"), str(d / "v18.onnx"), *([str(d / "v18.onnx")] if team else []), "--workers", str(workers)]; shutil.copy(V9_FILE, d / "v18.onnx"); (d / "v18.json").write_text(json.dumps({"page_threshold": v18_limit, "min_lines": 4, "rescue": True}))          # the stand-in for V18: V9's weights, another limit, the second try
    for t in ("tool one", "tool two"):
        f = d / f"sealed {t}"; f.mkdir(); [cv2.imwrite(str(f / f"s{i:02d}.png"), invented((1000 if t == "tool one" else 2000) + i, (640, 480), 5)) for i in range(1, PROMPTS + 1)]; a += ["--tool", f"{t}={f}"]
    a += ["--letters", str(letters)] if letters else []; (d / "result.json").write_text("{}"); (d / "before.json").write_text(json.dumps({p: {"passed": True, "file": "result.json"} for p in FIRST} | (before or {}))); git = d / "repo"; git.mkdir(); rule = git / "rule.json"; g = lambda *x: subprocess.run(["git", "-C", str(git), "-c", "user.name=rehearsal", "-c", "user.email=rehearsal@example.org", "-c", "commit.gpgsign=false", *x], check=True, capture_output=True); g("init", "-q", "-b", "rehearsal"); g("config", "user.name", "rehearsal"); g("config", "user.email", "rehearsal@example.org"); g("config", "commit.gpgsign", "false")
    main(["freeze", str(rule), str(store), *a, "--before", str(d / "before.json"), "--label", label, "--blind-test-3", order]); g("add", "rule.json"); g("commit", "-qm", "rule"); return ["run", str(rule), str(store), *a], reg


def dry(o):
    with tempfile.TemporaryDirectory() as d:
        a, _ = rehearse(d, workers=o.workers, letters=o.letters, label=o.label, order=o.blind_test_3); r = main(a); import v18_recount; v18_recount.main(a[1:3])
        try: main(a); raise AssertionError("a second run must be refused")
        except SystemExit as e: print("second run:", e)
    print("REHEARSAL ON INVENTED PAGES. The numbers mean nothing; the way works"); return r


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="do", required=True)
    for what in ("freeze", "run", "dry"):
        q = sub.add_parser(what); q.add_argument("--workers", type=int, default=4); q.add_argument("--letters")
        if what != "dry": q.add_argument("rule"); q.add_argument("store"); q.add_argument("--reader", "--v18", dest="v18", nargs="+", required=True); q.add_argument("--tool", action="append")
        if what != "run": q.add_argument("--label", default="V18"); q.add_argument("--blind-test-3", choices=list(ORDER), required=what == "freeze", default="after")
        if what == "freeze": q.add_argument("--before", required=True)
    o = ap.parse_args(argv); return {"freeze": freeze, "run": run, "dry": dry}[o.do](o)


if __name__ == "__main__":
    main()
