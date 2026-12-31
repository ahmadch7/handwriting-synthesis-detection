"""V18 human study 1: fetch 180 CSAFE pages (60 writers x 3 sessions, same text) without the full 4.5 GB.

python scripts/v18_csafe_fetch.py        -> data/csafe/*.png, results/v18_csafe_writers.json

The writers are drawn by a fixed seed and split BEFORE any page is opened: 30 fit, 15 calibration, 15 evaluation.
All other CSAFE writers stay untouched. No survey data (age, gender, ...) is downloaded.
Data: Crawford, Ray, Carriquiry, Kruse, Peterson, CSAFE Handwriting Database v2, Iowa State University,
https://doi.org/10.25380/iastate.10062203.v2 , CC BY 4.0."""
import io, json, random, struct, subprocess, zipfile, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ZIPS = {1: (65793390, 1569954149), 2: (65793408, 1523661400), 3: (65793426, 1474103801)}   # file id, bytes
OUT, LIST = Path("data/csafe"), Path("results/v18_csafe_writers.json")
SEED, PAGE = "v18-csafe-1", "pLND_r01"      # the London Letter, first copy of each session


def grab(fid, a, n):
    r = subprocess.run(["curl", "-sSfL", "--retry", "5", "--retry-delay", "10", "-m", "90", "-r", f"{a}-{a + n - 1}", f"https://ndownloader.figshare.com/files/{fid}"],
                       capture_output=True)
    if r.returncode or len(r.stdout) != n:
        raise OSError(f"range {a}+{n} of {fid}: curl {r.returncode}, {len(r.stdout)} bytes {r.stderr[:200]!r}")
    return r.stdout


class Tail(io.RawIOBase):
    """The last bytes of a remote zip, enough for zipfile to read the file list."""
    def __init__(s, fid, size, n=1 << 20):
        s.size, s.a, s.p = size, size - n, 0; s.d = grab(fid, s.a, n)
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s, o, w=0): s.p = o + (0, s.p, s.size)[w]; return s.p
    def read(s, n=-1):
        if s.p < s.a: raise OSError("file list is longer than the tail that was read")
        i = s.p - s.a; d = s.d[i:] if n < 0 else s.d[i:i + n]; s.p += len(d); return d


def page(job):
    fid, m, dst = job
    if dst.exists(): return
    raw = grab(fid, m.header_offset, 30 + len(m.filename) + 600 + m.compress_size)
    nl, el = struct.unpack("<HH", raw[26:30]); body = raw[30 + nl + el:][:m.compress_size]
    data = body if m.compress_type == 0 else zlib.decompressobj(-15).decompress(body)
    if zlib.crc32(data) != m.CRC: raise OSError(f"bad checksum {m.filename}")
    dst.write_bytes(data)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(3) as ex:
        info = dict(zip(ZIPS, ex.map(lambda s: {m.filename.split("/")[-1]: m for m in zipfile.ZipFile(Tail(*ZIPS[s])).infolist()}, ZIPS)))
    name = lambda w, s: f"{w}_s{s:02d}_{PAGE}.png"
    ok = sorted(w for w in {n[:5] for n in info[1] if n} if all(name(w, s) in info[s] for s in ZIPS))
    pick = random.Random(SEED).sample(ok, 60)
    split = {"fit": sorted(pick[:30]), "cal": sorted(pick[30:45]), "eval": sorted(pick[45:])}
    LIST.write_text(json.dumps({"seed": SEED, "page": PAGE, "writers_available": len(ok), "split": split}, indent=1) + "\n")
    jobs = [(ZIPS[s][0], info[s][name(w, s)], OUT / name(w, s)) for w in pick for s in ZIPS]
    with ThreadPoolExecutor(2) as ex: list(ex.map(page, jobs))
    print(len(ok), "writers,", len(list(OUT.glob("*.png"))), "pages")
