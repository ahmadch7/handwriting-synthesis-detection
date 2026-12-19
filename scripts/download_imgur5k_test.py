"""IMGUR5K test split (Krishnan et al., CC BY-NC 4.0): fetch the images from imgur and
keep only those whose MD5 matches the dataset's hash (imgur serves a placeholder for
removed images, so a hash check is the only reliable way to know we got the real one)."""
import hashlib, pathlib, sys, time, urllib.request
d = pathlib.Path("data/imgur5k"); out = d / "images"; out.mkdir(exist_ok=True)
ids = d.joinpath("test_index_ids.lst").read_text().split()
hashes = dict(l.split()[:2] for l in d.joinpath("imgur5k_hashes.lst").read_text().splitlines() if l.strip())
ok = bad = gone = 0
for k, i in enumerate(ids):
    p = out / f"{i}.jpg"
    if p.exists(): ok += 1; continue
    try:
        req = urllib.request.Request(f"https://i.imgur.com/{i}.jpg", headers={"User-Agent": "Mozilla/5.0"})
        data = urllib.request.urlopen(req, timeout=20).read()
    except Exception as e:
        gone += 1; continue
    if hashlib.md5(data).hexdigest() == hashes.get(i):
        p.write_bytes(data); ok += 1
    else:
        bad += 1
    if (k + 1) % 50 == 0: print(k + 1, len(ids), "ok", ok, "mismatch", bad, "gone", gone, flush=True)
    time.sleep(0.3)
print("IMGUR_DONE ok", ok, "mismatch", bad, "gone", gone, "of", len(ids), flush=True)
