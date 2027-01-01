"""Task X: collect the pages of new people for the sealed test. Guide for the owner: docs/v18_collect_guide.md

python scripts/v18_collect.py register REGISTER.csv [--people 160]           an empty register to fill in with Excel. It is the KEY: who has which number. Keep it apart
python scripts/v18_collect.py add      INCOMING STORE REGISTER.csv           INCOMING holds one folder a person, named by the number on the sheet: 017
python scripts/v18_collect.py status   STORE                                 how many people, groups, phones
python scripts/v18_collect.py delete   STORE REGISTER.csv 17                 somebody wants the pages deleted
python scripts/v18_collect.py seal     STORE                                 no more pages; from now on every file has a checksum

This script never shows, prints or copies out anything that is written on a page. It prints numbers and reasons. STORE must have "sealed" in its name: all other scripts refuse such folders.
The FIRST pictures of a person are taken as they come, also small, blurred or badly readable ones: real pages are like that, and leaving them out would make the test look safer than life. Such pictures are counted.
What is stored: the picture exactly as it was taken, without place, time, phone owner, comments or hidden pictures. No pixel is changed."""
import argparse, csv, hashlib, io, json, os, re, secrets, struct, sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
COLUMNS = ["number", "contact", "group", "consent (yes)", "adult, or parent signed (yes)", "never gave pages before (yes)", "training after the test (yes, only if the extra box is ticked)", "date"]
CLOUD = re.compile(r"onedrive|dropbox|google ?drive|my drive|icloud|nextcloud", re.I)
SMALL, SOFT, MAX_GROUP, FLOOR, WANTED = 1600, .10, 10, 100, 150          # SOFT: far below the limit of the blur check (0.24). Only pictures on which nothing is sharp are sent back


def stop(why): raise SystemExit("stopped: " + why)


def private(*paths):
    """The register and the pages must lie on this computer only, outside every repository, and apart from each other."""
    for p in paths:
        q = Path(os.path.realpath(p))
        if CLOUD.search(str(q)): stop("this folder is copied to the internet (OneDrive, Dropbox ...). The pages were promised to stay on one computer. Use another folder")
        if any((a / ".git").exists() for a in (q, *q.parents)): stop("this folder belongs to a code repository. Use a folder outside it")


def apart(store, register):
    s, r = Path(os.path.realpath(store)), Path(os.path.realpath(register)); private(s, r.parent)
    if "sealed" not in s.name.lower(): stop('the name of the store must contain "sealed"')
    if r.parent == s or s in r.parents or r.parent in s.parents: stop("the register must not lie in the store, nor above it. Keep the key apart from the pages")
    return s, r


# ---- pictures without their hidden data
def clean_jpeg(b, turn):
    """The same compressed picture. Only what a picture needs is kept; everything after its end (films, second pictures) goes too."""
    if b[:2] != b"\xff\xd8": stop("not a JPG")
    exif = b"Exif\0\0MM\0*\0\0\0\x08" + struct.pack(">HHHIHHI", 1, 0x0112, 3, 1, turn, 0, 0); out = [b"\xff\xd8"] + ([b"\xff\xe1" + struct.pack(">H", len(exif) + 2) + exif] if turn > 1 else []); i = 2
    while True:
        while b[i:i + 2] == b"\xff\xff": i += 1
        if i + 4 > len(b) or b[i] != 0xFF:
            if b[i:i + 2] == b"\xff\xd9": return b"".join(out) + b"\xff\xd9"
            raise ValueError("broken JPG")
        m = b[i + 1]
        if m == 0xD9: return b"".join(out) + b"\xff\xd9"
        n = struct.unpack(">H", b[i + 2:i + 4])[0]; seg = b[i:i + 2 + n]; i += 2 + n
        if not (0xE0 <= m <= 0xEF or m == 0xFE) or (m == 0xEE and seg[4:9] == b"Adobe") or (m == 0xE0 and seg[4:9] == b"JFIF\0" and seg[16:18] == b"\0\0"): out.append(seg)
        if m == 0xDA:          # the picture itself, up to the next real marker
            j = i
            while not (b[j] == 0xFF and b[j + 1] not in (0, *range(0xD0, 0xD8))): j += 1
            out.append(b[i:j]); i = j


def clean_png(b):
    if b[:8] != b"\x89PNG\r\n\x1a\n": raise ValueError("not a PNG")
    out, i = [b[:8]], 8
    while i < len(b):
        n, k = struct.unpack(">I4s", b[i:i + 8])
        if k in (b"IHDR", b"PLTE", b"tRNS", b"IDAT", b"IEND"): out.append(b[i:i + 12 + n])
        i += 12 + n
        if k == b"IEND": break
    return b"".join(out)


def look(b): return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_GRAYSCALE)


def clean(b):
    """(bytes without hidden data, ending, phone or "", was it taken by a camera)   Every pixel must be what it was."""
    from PIL import Image
    if b[4:12] in (b"ftypheic", b"ftypheix", b"ftypmif1", b"ftypheim", b"ftyphevc"): raise ValueError("an iPhone picture in HEIC. Send it as JPG (the sheet says how)")
    if b[:4] == b"%PDF": raise ValueError("a PDF. Save the scan as JPG or PNG")
    if b[:2] != b"\xff\xd8" and b[:8] != b"\x89PNG\r\n\x1a\n": raise ValueError("not a JPG or PNG")
    im = Image.open(io.BytesIO(b)); e = im.getexif(); turn = int(e.get(0x0112, 1) or 1); turn = turn if 1 <= turn <= 8 else 1; phone = f"{e.get(0x010F, '')}|{e.get(0x0110, '')}".strip("| \0"); jpg = b[:2] == b"\xff\xd8"; c = clean_jpeg(b, turn) if jpg else clean_png(b); x, y = look(b), look(c)
    if x is None or y is None or x.shape != y.shape or not np.array_equal(x, y): raise ValueError("the picture cannot be cleaned without changing it. Save it again as JPG")
    if hidden(c): raise ValueError("hidden data are still there")
    camera = bool({0x829A, 0x829D, 0x920A} & set(e.get_ifd(0x8769))) or bool(e.get_ifd(0x8825)); return c, ".jpg" if jpg else ".png", phone, camera          # exposure, aperture, focal length or place: a scanner writes none of them


def hidden(b):
    """What a picture file still tells besides the picture: must be nothing but how it is turned."""
    from PIL import Image
    im = Image.open(io.BytesIO(b)); im.load(); return sorted(({str(k) for k in im.getexif()} - {"274"}) | (set(im.info) - {"jfif", "jfif_version", "jfif_unit", "jfif_density", "dpi", "exif", "adobe", "adobe_transform", "progressive", "progression", "transparency"}))


def notes(b):
    """What makes a picture hard, only to be counted. Nobody is asked for a better one."""
    from hwsd.detector.lines import page_sharpness
    from hwsd.preprocess.pipeline import page_lines
    g = look(b); L = page_lines(g, rescue=True); s = page_sharpness(L); return [w for w, yes in (("under 1,600 pixels", max(g.shape) < SMALL), ("fewer than 4 lines found", len(L) < 4), ("nothing on it is sharp", s is not None and s < SOFT)) if yes]


# ---- the register and the store
def read_register(f):
    try: text = Path(f).read_text(encoding="utf-8-sig")
    except UnicodeDecodeError: text = Path(f).read_text(encoding="cp1252")
    rows = list(csv.DictReader(io.StringIO(text), delimiter=";" if text.split("\n")[0].count(";") > text.split("\n")[0].count(",") else ","))
    if not rows or not set(COLUMNS) <= set(rows[0]): stop("the register does not have the columns it was made with")
    out = {}
    for r in rows:
        n = (r["number"] or "").strip()
        if not n: continue
        if not n.isdigit() or int(n) in out: stop("a number in the register is missing its digits or is there twice")
        out[int(n)] = {k: (r[k] or "").strip() for k in COLUMNS}
    return out


def register(o):
    f = Path(o.register); private(f.parent)
    if f.exists(): stop("the register is there already; it is never overwritten")
    f.parent.mkdir(parents=True, exist_ok=True)
    with open(f, "w", encoding="utf-8-sig", newline="") as h: w = csv.writer(h); w.writerow(COLUMNS); w.writerows([[f"{i:03d}"] + [""] * (len(COLUMNS) - 1) for i in range(1, o.people + 1)])
    print(f"an empty register for {o.people} people. One line a person: how to reach them, where they come from (class, workplace, family ...), and three times yes")


def people(s): f = s / "people.json"; return json.loads(f.read_text()) if f.exists() else {"people": {}, "sent back": {}, "deleted": 0}          # "sent back": {"003 scan": reason}, once a person and picture


def put(f, b): t = f.with_suffix(".part"); t.write_bytes(b); os.replace(t, f)


def keep(s, P): put(s / "people.json", json.dumps(P, indent=1, sort_keys=True).encode())


def code(r, what, text):
    """The same group or phone gets the same letters, and nobody can read from them which one it is. The secret lies with the register."""
    f = r.parent / "secret.txt"
    if not f.exists(): f.write_text(secrets.token_hex(16))
    return what + hashlib.sha256(f"{f.read_text()}|{what}|{text.strip().lower()}".encode()).hexdigest()[:6]


def add(o):
    s, r = apart(o.store, o.register); private(o.incoming); R = read_register(r); (s / "pictures").mkdir(parents=True, exist_ok=True); P = people(s)
    if (s / "manifest.json").exists(): stop("the store is sealed. No more pages can be added")
    there = {hashlib.sha256(f.read_bytes()).hexdigest() for f in (s / "pictures").glob("*")}; taken = 0
    for d in sorted(x for x in Path(o.incoming).iterdir() if x.is_dir()):
        m = re.match(r"0*(\d+)$", d.name)
        if not m: print("- a folder without a number: name it like the number on the sheet, for example 017"); continue
        n, k = int(m[1]), f"{int(m[1]):03d}"; why = []; ask = R.get(n)
        if k in P["people"]: continue
        if ask is None: print(f"- {k}: not in the register"); continue
        yes = lambda c: ask[c].lower() in ("yes", "y"); why += [f"the register does not say yes to: {c[:-6]}" for c in COLUMNS[3:6] if not yes(c)] + ([] if ask["group"] else ["the register does not say which group the person belongs to"]) + ([] if ask["contact"] else ["no contact in the register, so nobody could ask for deletion"])
        fs = [f for f in sorted(d.iterdir()) if f.is_file() and not f.name.startswith(".") and f.name.lower() not in ("thumbs.db", "desktop.ini")]; scan = [f for f in fs if "scan" in f.name.lower()]
        if len(fs) != 3 or len(scan) != 1: why.append(f"{len(fs)} files, {len(scan)} of them with scan in the name. Needed: one scan and two photos")
        got, phones, ways, hard = [], [], {}, {}
        if not why:
            for i, f in enumerate(scan + [x for x in fs if x not in scan]):
                label = ("scan", "photo 1", "photo 2")[i]
                try: c, end, phone, camera = clean(f.read_bytes()); bad = []
                except (ValueError, OSError, struct.error, IndexError, SyntaxError, cv2.error) as e: bad = [str(e) if type(e) is ValueError else "the file is broken"]; c = None
                if c and hashlib.sha256(c).hexdigest() in there | {hashlib.sha256(x).hexdigest() for _, x in got}: bad = ["this very picture is in the store already"]
                if bad: why += [f"{label}: {b}" for b in bad]; P["sent back"][f"{k} {label}"] = bad[0].split(" (")[0]
                else: name = f"{k}_{label.replace(' ', '')}{end}"; got.append((name, c)); phones += [phone] if i else []; ways[name] = ("camera" if camera else "scanner") if not i else ("camera" if camera else "way unknown"); hard[name] = notes(c)
        if why: print(f"- {k}: " + "; ".join(why)); keep(s, P); continue
        for name, b in got: put(s / "pictures" / name, b); there.add(hashlib.sha256(b).hexdigest())
        P["people"][k] = {"group": code(r, "g", ask["group"]), "phone": code(r, "p", phones[0]) if phones and phones[0] else "not known", "files": [n for n, _ in got], "way": ways, "hard": hard}; keep(s, P); taken += 1; print(f"+ {k}: taken")
    print(f"{taken} new people. You can delete the incoming folders of those with a + now"); status(type("O", (), {"store": o.store})()); return taken


def status(o):
    P = people(Path(o.store)); G = Counter(p["group"] for p in P["people"].values()); ph = Counter(p["phone"] for p in P["people"].values()); n = len(P["people"])
    print(f"{n} people of {WANTED} wanted ({FLOOR} are the least) | {len(G)} groups, the largest has {max(G.values(), default=0)} (at most {MAX_GROUP}) | {len(set(ph) - {'not known'})} kinds of phones, {ph.get('not known', 0)} not known | deleted on request: {P['deleted']}")
    say = lambda c: ", ".join(f"{v} {k}" for k, v in sorted(c.items())) or "none"; all_ = [p for p in P["people"].values()]
    print("hard pictures, taken all the same:", say(Counter(h for p in all_ for x in p["hard"].values() for h in x)), "| made how:", say(Counter(f"{'scan' if 'scan' in f else 'photo'} by {w}" for p in all_ for f, w in p["way"].items())))
    print("files that could not be used and were asked for again, each counted once:", say(Counter(P["sent back"].values())))
    return n


def delete(o):
    s, r = apart(o.store, o.register); P, k = people(s), f"{o.number:03d}"
    if k not in P["people"]: stop("no pages with this number in the store")
    if (s / "judged").exists() and not (s / "judged" / "raw.json").exists(): stop("the test is running or was interrupted. Finish it with the same command, then delete")
    for f in P["people"].pop(k)["files"]: (s / "pictures" / f).unlink(missing_ok=True)
    P["deleted"] += 1; P["sent back"] = {a: b for a, b in P["sent back"].items() if not a.startswith(k + " ")}; keep(s, P)
    if (s / "manifest.json").exists(): g = s / "deleted after sealing.json"; put(g, json.dumps((json.loads(g.read_text()) if g.exists() else []) + [k]).encode())          # the sealed list stays as it was: numbers and checksums, no picture
    judged = (s / "judged").exists(); print(f"{k}: the three pictures are deleted here. Now delete the line of {k} in the register, the incoming folder, the paper, the e-mail and the copies in your backup" + (". The test has been run: its counts stay, they hold no picture and no number" if judged else ""))


def seal(o):
    s = Path(os.path.realpath(o.store)); private(s); P = people(s); G = Counter(p["group"] for p in P["people"].values()); n = len(P["people"])
    if (s / "manifest.json").exists(): stop("sealed already")
    if n < FLOOR and not o.few: stop(f"{n} people. Below {FLOOR} the test cannot allow a release. --few seals all the same, as a first look")
    big = sum(v > MAX_GROUP for v in G.values())
    if big and not o.few: stop(f"{big} groups have more than {MAX_GROUP} people. People of one class or family are alike, so the result would look safer than it is")
    fs = sorted((s / "pictures").glob("*")); want = {f for p in P["people"].values() for f in p["files"]}
    if {f.name for f in fs} != want: stop("the pictures and the list of people do not fit together")
    bad = [f for f in fs if hidden(f.read_bytes())]
    if bad: stop(f"{len(bad)} pictures still hold hidden data")
    M = {"people": n, "groups": len(G), "largest group": max(G.values(), default=0), "way": {f: w for p in P["people"].values() for f, w in p["way"].items()}, "files": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in fs}}; put(s / "manifest.json", json.dumps(M, indent=1).encode()); h = hashlib.sha256((s / "manifest.json").read_bytes()).hexdigest(); print(f"sealed: {n} people, {len(fs)} pictures. Checksum of the list, please write it into the commit of the rule:\n{h}"); return h


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="do", required=True); q = sub.add_parser("register"); q.add_argument("register"); q.add_argument("--people", type=int, default=160); q = sub.add_parser("add"); [q.add_argument(a) for a in ("incoming", "store", "register")]
    sub.add_parser("status").add_argument("store"); q = sub.add_parser("delete"); q.add_argument("store"); q.add_argument("register"); q.add_argument("number", type=int); q = sub.add_parser("seal"); q.add_argument("store"); q.add_argument("--few", action="store_true"); o = ap.parse_args(argv)
    return {"register": register, "add": add, "status": status, "delete": delete, "seal": seal}[o.do](o)


if __name__ == "__main__":
    main()
