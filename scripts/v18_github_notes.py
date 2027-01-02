"""Handwritten notes that adults published on GitHub under an open licence: fetch exactly the listed files, make pages.   Report: reports/V18_CLOUD_GitHub_Notes.txt

python scripts/v18_github_notes.py plan                      what would be fetched: repositories, licences, files, MB. Downloads nothing
python scripts/v18_github_notes.py fetch DIR [--only TEXT]   the files of scripts/v18_github_notes.json. Stop and start again at any time
python scripts/v18_github_notes.py pages DIR OUT [--most 24] PDF pages -> pictures, OUT/list.csv in the form of v18_train.py, OUT/CREDITS.txt        (pip install pymupdf)
python scripts/v18_github_notes.py sheets OUT                overviews of 20 pages. LOOK AT ALL OF THEM BEFORE TRAINING: names, faces, print, tablets

THE LIST HOLDS NO FILE NAMES. One course names its files after the students who wrote them, and our repository is public. A file is named by its git fingerprint instead; the name is looked up
in the repository's own list at the fixed commit. The fingerprint also proves that every byte is the one that was listed. Writers are codes (QC07 is a person, the same in both courses).
LEFT OUT by pages, and counted: pages drawn on a tablet (pen strokes stored as lines), dark pages, typed pages, nearly empty pages. In the two course sets, where students used both,
a page that only LOOKS like a tablet is marked "look" in list.csv; the other sets were seen to be paper."""
import argparse, csv, hashlib, json, subprocess, sys, urllib.parse, urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v18_asap import private  # noqa: E402   refuses folders where git would pick the files up

LIST, LARGEST = Path(__file__).resolve().parent / "v18_github_notes.json", 40_000_000
SMALL, LARGE = 1024, 3300                                         # long side of a page
COLUMNS = ("path", "side", "family", "source", "person", "what", "kind", "look")


def read_list(f=LIST): return json.loads(Path(f).read_text(encoding="utf-8"))


def fingerprint(data): return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def git(d, *a): return subprocess.run(["git", "-C", str(d), *a], check=True, capture_output=True).stdout


def names(repo, commit, work, source="https://github.com/"):
    """{fingerprint: path}: the repository's list of files at that commit. No file is fetched by this."""
    d = Path(work) / repo.replace("/", "__")
    if not d.exists():
        d.mkdir(parents=True); git(d, "init", "-q", "--bare"); git(d, "remote", "add", "origin", f"{source}{repo}")
    if subprocess.run(["git", "-C", str(d), "cat-file", "-e", f"{commit}^{{tree}}"], capture_output=True).returncode: git(d, "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", commit)
    return {e.split(b"\t", 1)[0].split()[2].decode(): e.split(b"\t", 1)[1].decode("utf-8", "surrogateescape") for e in git(d, "ls-tree", "-rz", commit).split(b"\0") if e}


def download(url, most):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "notes-fetch"}), timeout=90) as r: return r.read(most + 1)


def plan(L):
    for R in L: print(f"{R['repo']:55} {R['licence']:13} {len(R['files']):4} files {len({f['writer'] for f in R['files']}):3} hands {sum(f['bytes'] for f in R['files']) / 1e6:6.0f} MB")
    F = [f for R in L for f in R["files"]]; print(f"together {len(F)} files, {len({f['writer'] for f in F})} hands, {sum(f['bytes'] for f in F) / 1e6:.0f} MB")


def fetch(L, out, source="https://github.com/", get=download):
    out = private(out); bad = Counter(); new = 0
    for R in L:
        todo = [f for f in R["files"] if not (out / f"{f['blob']}.{f['type']}").exists()]
        if not todo: continue
        where = names(R["repo"], R["commit"], out / "trees", source)
        for f in todo:
            p = where.get(f["blob"])
            if p is None: bad["not in the repository at that commit"] += 1; continue
            if f["bytes"] > LARGEST: bad["too large"] += 1; continue
            try: data = get(f"https://raw.githubusercontent.com/{R['repo']}/{R['commit']}/{urllib.parse.quote(p.encode('utf-8', 'surrogateescape'))}", f["bytes"])
            except OSError as e: bad[f"no answer ({type(e).__name__})"] += 1; continue
            if len(data) != f["bytes"]: bad["other size"] += 1; continue
            if fingerprint(data) != f["blob"]: bad["other content"] += 1; continue
            t = out / f"{f['blob']}.{f['type']}"; part = t.with_suffix(".part"); part.write_bytes(data); part.replace(t); new += 1
        print(R["repo"], "done", flush=True)
    print(new, "files fetched,", dict(bad) or "none refused"); return new, dict(bad)


# ---- pages
def pdf_pages(f):
    """(number, BGR picture, pen strokes stored as lines, typed letters, share of the page that is a picture) for every page."""
    import fitz
    fitz.TOOLS.mupdf_display_errors(False)
    with fitz.open(f) as d:
        for n, q in enumerate(d):
            pics = [i for i in q.get_image_info() if i["width"] > 300]; area = max(q.rect.width * q.rect.height, 1); share = min(sum(abs(fitz.Rect(i["bbox"]) & q.rect) for i in pics) / area, 1.)
            best = max((max(i["width"], i["height"]) * max(q.rect.width, q.rect.height) / max(max(fitz.Rect(i["bbox"]).width, fitz.Rect(i["bbox"]).height), 1) for i in pics), default=2200)          # one pixel of the scan stays one pixel
            z = float(np.clip(best, SMALL, LARGE)) / max(q.rect.width, q.rect.height, 1); strokes = sum(len(p["items"]) for p in q.get_cdrawings()); x = q.get_pixmap(matrix=fitz.Matrix(z, z), alpha=False, colorspace=fitz.csRGB)
            yield n, np.frombuffer(x.samples, np.uint8).reshape(x.h, x.w, 3)[:, :, ::-1].copy(), strokes, len(q.get_text().strip()), share


def verdict(m, strokes=0, letters=0, share=1.):
    """None: take it. Otherwise why not."""
    g = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
    if max(g.shape) < SMALL: return "too small"
    if np.median(g) < 70: return "dark page"
    if strokes > 400 and share < .5: return "tablet"                  # a phone scan is one picture; a tablet page is thousands of lines
    if letters > 250 and share < .5: return "typed"
    s = cv2.resize(g, None, fx=800 / max(g.shape), fy=800 / max(g.shape), interpolation=cv2.INTER_AREA).astype(np.float32); paper = cv2.morphologyEx(s, cv2.MORPH_CLOSE, np.ones((25, 25))); ink = s < .72 * paper
    return "nearly empty" if ink[10:-10, 10:-10].mean() < .008 else None


def like_tablet(m):
    """Paper of exactly one colour everywhere: a tablet page saved as a picture, or a scan that an app has whitened. Only an eye can tell, so it is a mark and not a reason to leave it out."""
    g = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY); v = np.bincount(g.ravel(), minlength=256); return bool(v.max() > .8 * g.size)


def spread(v, n): return v if len(v) <= n else [v[int((i + .5) * len(v) / n)] for i in range(n)]


def pages(L, d, out, most=24):
    d, out = Path(d), private(out); out.mkdir(parents=True, exist_ok=True); left, rows, here = Counter(), [], defaultdict(list)
    for R in L:
        for f in R["files"]:
            p = d / f"{f['blob']}.{f['type']}"
            if not p.exists(): left["file not fetched"] += 1; continue
            try: it = pdf_pages(p) if f["type"] == "pdf" else [(0, cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR), 0, 0, 1.)]; got = list(it)
            except Exception as e: left[f"cannot be read ({type(e).__name__})"] += 1; continue
            for n, m, strokes, letters, share in got:
                why = "cannot be read" if m is None else verdict(m, strokes, letters, share)
                if why: left[why] += 1; continue
                k = LARGE / max(m.shape); m = cv2.resize(m, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else m; t = out / f"{f['writer']}-{f['blob'][:10]}-{n:02d}.jpg"; cv2.imwrite(str(t), m, [cv2.IMWRITE_JPEG_QUALITY, 95]); here[f["writer"]].append((t, R, not R["kind"] and like_tablet(m)))
    for w, v in sorted(here.items()):
        keep = spread(v, most); left["more than enough of one hand"] += len(v) - len(keep); [t.unlink() for t, *_ in v if t not in {k[0] for k in keep}]
        rows += [{"path": str(t), "side": "real", "family": "github notes", "source": R["repo"].split("/")[1], "person": w, "what": "page", "kind": R["kind"] or "empty", "look": "paper or tablet?" if flat else ""} for t, R, flat in keep]
    with open(out / "list.csv", "w", newline="", encoding="utf-8") as h: c = csv.DictWriter(h, COLUMNS); c.writeheader(); c.writerows(rows)
    (out / "CREDITS.txt").write_text("Pages made from these works. Changes: PDF pages turned into pictures, some left out.\n" + "".join(f"https://github.com/{R['repo']} at {R['commit']}, {R['licence']}\n" for R in L if any(r["source"] == R["repo"].split("/")[1] for r in rows)), encoding="utf-8")
    print(len(rows), "pages,", len({r["person"] for r in rows}), "hands; to look at:", sum(bool(r["look"]) for r in rows), "| left out:", dict(left)); return rows, dict(left)


def sheets(out, many=20):
    out = Path(out); rows = list(csv.DictReader(open(out / "list.csv", encoding="utf-8"))); (out / "sheets").mkdir(exist_ok=True)
    for i in range(0, len(rows), many):
        S = np.full((4 * 470, 5 * 340, 3), 200, np.uint8)
        for j, r in enumerate(rows[i:i + many]): m = cv2.imdecode(np.fromfile(r["path"], np.uint8), 1); k = min(334 / m.shape[1], 440 / m.shape[0]); m = cv2.resize(m, None, fx=k, fy=k, interpolation=cv2.INTER_AREA); y, x = j // 5 * 470, j % 5 * 340; S[y + 24:y + 24 + m.shape[0], x:x + m.shape[1]] = m; cv2.putText(S, Path(r["path"]).stem[:22] + (" ?" if r["look"] else ""), (x + 2, y + 17), 0, .5, (0, 0, 200), 1)
        cv2.imwrite(str(out / "sheets" / f"{i // many:03d}.jpg"), S)
    print((len(rows) + many - 1) // many, "sheets")


def main(a=None):
    q = argparse.ArgumentParser(); s = q.add_subparsers(dest="do", required=True); s.add_parser("plan"); c = s.add_parser("fetch"); c.add_argument("dir"); c.add_argument("--only", default=""); c = s.add_parser("pages"); c.add_argument("dir"); c.add_argument("out"); c.add_argument("--most", type=int, default=24); c = s.add_parser("sheets"); c.add_argument("out")
    a = q.parse_args(a); L = read_list()
    if a.do == "plan": plan(L)
    elif a.do == "fetch": fetch([R for R in L if a.only.lower() in R["repo"].lower()], a.dir)
    elif a.do == "pages": pages(L, a.dir, a.out, a.most)
    else: sheets(a.out)


if __name__ == "__main__":
    main()
