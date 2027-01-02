"""Handwritten ASAP-SAS (Gold and Zesch 2020, doi:10.5281/zenodo.8088866), made ready for V18.   Facts and open questions: reports/V18_CLOUD_ASAP.txt

python scripts/v18_asap.py unpack HANDWRITTEN.zip DIR       only the archive with the right checksum, only plain files, nothing outside DIR
python scripts/v18_asap.py look   DIR                       folders, picture sizes, tables and their columns. Shows no answer. RUN THIS FIRST and compare with what list finds
python scripts/v18_asap.py list   DIR PAGES.json [--columns file=A text=B id=C writer=D status=E pen=F] [--leave-status X ...]
python scripts/v18_asap.py words  PAGES.json OUT.json       the typed lines, for scripts/v18_words.py
python scripts/v18_asap.py jobs   PAGES.json OUT.json       what the drawing tools may write: 25 to 60 words of an answer, mistakes and all. Same form as v18_smhd.py jobs

WRITTEN WITHOUT SEEING THE ARCHIVE. The project page says only: pictures of 1,960 x 1,575 pixels, and one table for a prompt with file names, ASAP numbers, texts, pen colour and status;
the table of prompt 4 may be missing. So the columns are found by their names, a doubt stops the script, and pages without a text are counted, never dropped in silence.
WRITERS: if no column names them, all pages go to ONE side (training). The same hand on both sides would make practice look better than it is.
PAGES.json, OUT.json and the pictures stay out of the repository; the script refuses to write them where git would pick them up."""
import argparse, csv, hashlib, io, json, re, stat, subprocess, sys, zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import numpy as np

MD5, LARGEST = "d365ea3ca8afc19d4758a22daa2e1ea2", 2 * 1024 ** 3
PICTURES, TABLES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}, {".csv", ".tsv", ".txt", ".xlsx"}
SOURCE = "Handwritten ASAP-SAS, Gold and Zesch 2020, doi:10.5281/zenodo.8088866"
NAMES = {"file": r"^(file ?_?-?(name)?s?|image( ?_?name)?|path|img|scan)$", "text": r"^(original ?_?)?(texts?|answer|essay ?_?text|transcri\w+|gold)$", "id": r"^(asap ?_?-?)?(sas ?_?-?)?ids?$", "writer": r"^(writer|author|participant|person|schreiber\w*|subject)( ?_?-?(id|nr|no))?$", "status": r"^status$", "pen": r"^(pen ?_?-?)?colou?r$|^pen$"}
LEAST, MOST = 25, 60


def unpack(archive, out, md5=MD5):
    h = hashlib.md5(usedforsecurity=False)
    with open(archive, "rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""): h.update(part)
    if h.hexdigest() != md5: raise SystemExit("this is not the archive of the record: checksum differs")
    out = private(out); n = 0
    with zipfile.ZipFile(archive) as z:
        if sum(m.file_size for m in z.infolist()) > LARGEST: raise SystemExit("the archive would unpack to more than 2 GB")
        for m in z.infolist():
            p = PurePosixPath(m.filename.replace("\\", "/"))
            if m.is_dir() or "__MACOSX" in p.parts or p.name.startswith("."): continue
            if p.is_absolute() or ".." in p.parts or ":" in p.parts[0] or stat.S_ISLNK(m.external_attr >> 16): raise SystemExit("a file in the archive points outside the folder: nothing more is unpacked")
            if p.suffix.lower() not in PICTURES | TABLES | {".md", ".pdf"}: print("left in the archive:", p.suffix or "no ending"); continue
            t = out.joinpath(*p.parts); t.parent.mkdir(parents=True, exist_ok=True); t.write_bytes(z.read(m)); n += 1
    print(n, "files"); return n


def private(path):
    """The path, unless git would see a file there."""
    p = Path(path).resolve(); root = Path(__file__).resolve().parent.parent
    if p.is_relative_to(root) and subprocess.run(["git", "-C", str(root), "check-ignore", "-q", str(p / "x" if not p.suffix else p)]).returncode != 0: raise SystemExit("git would pick this up: choose a folder outside the repository, or one that .gitignore names")
    return p


# ---- tables
def read_table(f):
    """Rows of a table as lists. [] when it is not one (a read-me file, for example)."""
    if f.suffix.lower() == ".xlsx":
        try: import openpyxl
        except ImportError: raise SystemExit("an Excel table: pip install openpyxl")
        w = openpyxl.load_workbook(f, read_only=True, data_only=True); return [["" if c is None else str(c).strip() for c in r] for r in w.worksheets[0].iter_rows(values_only=True) if any(c is not None for c in r)]
    raw = f.read_bytes()
    try: t = raw.decode("utf-8-sig")
    except UnicodeDecodeError: t = raw.decode("cp1252", "replace")
    best = []
    for d in "\t;,|":
        rows = [[c.strip() for c in r] for r in csv.reader(io.StringIO(t, newline=""), delimiter=d, quoting=csv.QUOTE_NONE if d == "\t" and '"' not in t.split("\n")[0] and t.count('"') % 2 else csv.QUOTE_MINIMAL) if any(c.strip() for c in r)]
        if len(rows) > 1 and len(rows[0]) > 1 and sum(len(r) == len(rows[0]) for r in rows) >= .9 * len(rows) and len(rows[0]) > len(best[0] if best else [0]): best = rows
    return best


def columns(head, given=None):
    """{what: number of the column}. given: {what: name or number from 1} wins over the search by name."""
    low = [h.lower().strip() for h in head]; out = {}
    for k, pat in NAMES.items():
        if given and k in given:
            v = given[k]; i = int(v) - 1 if v.isdigit() else low.index(v.lower()) if v.lower() in low else -1
            if not 0 <= i < len(head): raise SystemExit(f"no column {v!r} for {k}")
            out[k] = i; continue
        hit = [i for i, h in enumerate(low) if re.search(pat, h)]
        if len(hit) > 1: raise SystemExit(f"{len(hit)} columns could be {k!r} ({[head[i] for i in hit]}): name one with --columns {k}=...")
        if hit: out[k] = hit[0]
    return out


def found(d):
    fs = sorted(p for p in Path(d).rglob("*") if p.is_file()); return [p for p in fs if p.suffix.lower() in PICTURES], [p for p in fs if p.suffix.lower() in TABLES]


def look(d):
    import cv2
    pics, tabs = found(d); print(len(pics), "pictures in", dict(Counter(str(p.parent.relative_to(d)) for p in pics)))
    size = Counter(); [size.update([None if (m := cv2.imread(str(p), 0)) is None else m.shape[::-1]]) for p in pics]; print("sizes, width x height:", dict(size.most_common(5)), "| the project page says 1960 x 1575")
    print("file names look like:", sorted({re.sub(r"[a-zA-Z]+", "a", re.sub(r"\d+", "9", p.stem)) for p in pics})[:8])
    for f in tabs:
        rows = read_table(f)
        if not rows: print(f.relative_to(d), "is not a table"); continue
        print(f.relative_to(d), len(rows) - 1, "rows, columns:")
        for i, h in enumerate(rows[0]): v = [r[i] for r in rows[1:] if i < len(r) and r[i]]; few = sorted(set(v)) if len(set(v)) <= 8 and all(len(x) <= 20 for x in v) else "-"; print(f"   {i + 1}. {h!r}: {len(v)} filled, {len(set(v))} different, {min(map(len, v), default=0)} to {max(map(len, v), default=0)} characters, values {few}")
    return {"pictures": len(pics), "tables": len(tabs)}


# ---- pages
def clean(t):
    """The answer as typed. The ASAP files mark a new paragraph with ^p (and may double quotation marks)."""
    t = t.strip(); t = t[1:-1] if len(t) > 1 and t[0] == t[-1] == '"' else t
    return re.sub(r"[ \t]+", " ", re.sub(r"\s*\^p\s*|\s*\r?\n\s*", "\n", t.replace('""', '"'))).strip()


def groups(pages):
    """Pages by one writer, or with one and the same answer, stay together: {page id: number of its group}."""
    up = {}
    def top(a):
        up.setdefault(a, a)
        while up[a] != a: a = up[a]
        return a
    for p in pages:
        for k in (("w", p["writer"]), ("t", re.sub(r"\W+", " ", p["text"].lower()).strip())):
            if k[1]: up[top(("p", p["id"]))] = top(k)
    return {p["id"]: top(("p", p["id"])) for p in pages}


def split(pages, share=.2, seed=40):
    """Adds split to every page. Practice only when every page has a known writer; then whole groups, by lot, until a fifth is reached."""
    if not pages or not all(p["writer"] for p in pages):
        for p in pages: p["split"] = "train"
        return "one side: writers are not known"
    g = groups(pages); of = defaultdict(list); [of[g[p["id"]]].append(p) for p in pages]; names = sorted(of, key=str); n = 0
    for p in pages: p["split"] = "train"
    for i in np.random.default_rng(seed).permutation(len(names)):
        v = of[names[i]]
        if n + len(v) <= share * len(pages):
            for p in v: p["split"] = "practice"
            n += len(v)
    return f"split by writer: {len({p['writer'] for p in pages})} writers, {n} of {len(pages)} pages for practice"


def listing(d, given=None, leave=()):
    d = Path(d); pics, tabs = found(d); by = defaultdict(list); [by[p.stem.lower()].append(p) for p in pics]; told, lost, twice, used = {}, 0, 0, 0
    for f in tabs:
        rows = read_table(f)
        if not rows: continue
        c = columns(rows[0], given)
        if "file" not in c or "text" not in c: print(f"{f.relative_to(d)}: no column for {'file' if 'file' not in c else 'text'} found in {rows[0]}; not used. See look, and --columns"); continue
        used += 1
        for r in rows[1:]:
            get = lambda k: r[c[k]].strip() if k in c and c[k] < len(r) else ""
            name = PurePosixPath(get("file").replace("\\", "/")); hit = by.get((name.stem if name.suffix.lower() in PICTURES else name.name).lower(), [])
            if len(hit) > 1: near = [p for p in hit if f.parent in p.parents] if f.parent != d else []; num = re.findall(r"\d+", f.stem); hit = near if len(near) == 1 else [p for p in hit if set(num) & set(re.findall(r"\d+", p.parent.name))]
            if len(hit) != 1: lost += 1; continue
            if hit[0] in told: twice += 1; continue
            told[hit[0]] = {k: get(k) for k in NAMES}
    if tabs and not used: raise SystemExit("no table could be read: run look, then give --columns")
    if twice: raise SystemExit(f"{twice} pictures stand in the tables more than once: which text is theirs?")
    pages, no_text, left = [], Counter(), 0
    for p in pics:
        t = told.get(p); where = str(p.parent.relative_to(d))
        if t is None or not clean(t["text"]): no_text[where] += 1; continue
        if t["status"] in leave: left += 1; continue
        pages.append({"id": f"asap-{hashlib.sha256(p.relative_to(d).as_posix().encode()).hexdigest()[:10]}", "path": str(p), "folder": where, "asap": t["id"], "writer": t["writer"], "status": t["status"], "pen": t["pen"], "text": clean(t["text"])})
    how = split(pages); note = {"pictures": len(pics), "pages with a text": len(pages), "pictures without a text": dict(no_text), "rows without their picture": lost, "left out by status": left, "status": dict(Counter(p["status"] for p in pages)), "split": how, "different answers": len({p["text"].lower() for p in pages}), "words": sum(len(p["text"].split()) for p in pages)}
    return pages, note


# ---- texts
def wrapped(p):
    """Lines as a hand would break them. The tables do not say where the writer broke the line, so the width is drawn for each page; use the same lines on both sides."""
    r = np.random.default_rng(int(p["id"][-8:], 16)); width, out = int(r.integers(28, 52)), []
    for para in p["text"].split("\n"):
        cur = ""
        for w in para.split():
            if cur and len(cur) + 1 + len(w) > width + r.integers(-4, 5): out.append(cur); cur = w
            else: cur = f"{cur} {w}".strip()
        if cur: out.append(cur)
    return out


def words(pages):
    """For v18_words.py check. twin: an AI page written from this answer (the "page" of its job) must carry the same word, or both are judged as strangers and the check says nothing."""
    return [{"id": p["id"], "side": "real", "lines": wrapped(p), "twin": p["id"]} for p in pages]


def piece(text):
    """Whole sentences from the start, 25 to 60 words; a longer first sentence is cut at 60. None when the answer is too short."""
    w, n = text.split(), 0
    for i, a in enumerate(w[:MOST], 1):
        if re.search(r"[.!?][\"')]?$", a) and i >= LEAST: n = i
    n = len(w) if len(w) <= MOST else n or MOST; return " ".join(w[:n]) if n >= LEAST else None


def jobs(pages):
    """One job for every DIFFERENT answer. Left out: answers under 25 words, with characters that could not be read, or with an address or a long number in them."""
    out, seen, left = [], set(), Counter()
    for p in pages:
        t, same = piece(p["text"]), p["text"].lower()
        why = "the same answer again" if same in seen else "too short" if t is None else "unreadable characters" if "\ufffd" in t else "address or long number" if re.search(r"\S+@\S+|https?:|\d{6,}", t) else None; seen.add(same)
        if why: left[why] += 1; continue
        out.append({"id": "A" + p["id"][5:], "page": p["id"], "split": p["split"], "level": "school", "subject": p["folder"], "language": "en", "text": "\n".join(wrapped({"id": p["id"], "text": t})), "crossed": 0, "source": SOURCE})
    return out, dict(left)


def save(f, x): f = private(f); f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(x, ensure_ascii=False, indent=1), encoding="utf-8")


def main(a=None):
    q = argparse.ArgumentParser(); s = q.add_subparsers(dest="do", required=True)
    for n, args in (("unpack", ("zip", "out")), ("look", ("dir",)), ("list", ("dir", "out")), ("words", ("pages", "out")), ("jobs", ("pages", "out"))):
        c = s.add_parser(n); [c.add_argument(x) for x in args]
        if n == "list": c.add_argument("--columns", nargs="*", default=[]); c.add_argument("--leave-status", nargs="*", default=[])
    a = q.parse_args(a)
    if a.do == "unpack": unpack(a.zip, a.out)
    elif a.do == "look": look(Path(a.dir))
    elif a.do == "list":
        given = dict(x.split("=", 1) for x in a.columns)
        if set(given) - set(NAMES): raise SystemExit(f"unknown: {sorted(set(given) - set(NAMES))}; possible: {list(NAMES)}")
        pages, note = listing(a.dir, given, a.leave_status); save(a.out, pages); print(json.dumps(note, indent=1))
    else:
        pages = json.loads(Path(a.pages).read_text(encoding="utf-8")); x, left = (words(pages), {}) if a.do == "words" else jobs(pages); save(a.out, x); print(len(x), "pages" if a.do == "words" else "jobs", "left out:" if left else "", left or "")


if __name__ == "__main__":
    main()
