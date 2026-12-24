"""Real handwriting for V8 (training, calibration) and a fresh real test set.

python scripts/v8_fetch.py imgur       2,200 images of the IMGUR5K *train* split (CC BY-NC 4.0)
python scripts/v8_fetch.py notebooks   School Notebooks EN (MIT)

IMGUR5K: ids are shuffled once with a fixed seed. The first 700 are for training, the other 1,500 only for
picking the threshold (scripts/v8_build.py). Images whose MD5 differs from the dataset's hash are dropped,
because imgur serves a placeholder for removed pictures."""
import hashlib
import random
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

N_IMGUR = 2200


def imgur():
    d = Path("data/imgur5k"); out = d / "images_train"; out.mkdir(exist_ok=True)
    ids = sorted((d / "train_index_ids.lst").read_text().split())
    test = set((d / "test_index_ids.lst").read_text().split())
    assert not test & set(ids)
    random.Random("v8-imgur").shuffle(ids); ids = ids[:N_IMGUR]
    (d / "v8_ids.txt").write_text("\n".join(ids))
    want = dict(ln.split()[:2] for ln in (d / "imgur5k_hashes.lst").read_text().splitlines() if ln.strip())

    def get(i):
        p = out / f"{i}.jpg"
        if p.exists():
            return "ok"
        try:
            r = urllib.request.Request(f"https://i.imgur.com/{i}.jpg", headers={"User-Agent": "Mozilla/5.0"})
            b = urllib.request.urlopen(r, timeout=30).read()
        except Exception as e:
            return type(e).__name__
        if hashlib.md5(b).hexdigest() != want.get(i):
            return "mismatch"
        p.write_bytes(b)
        return "ok"

    n = {}
    with ThreadPoolExecutor(4) as ex:
        for k, r in enumerate(ex.map(get, ids), 1):
            n[r] = n.get(r, 0) + 1
            if k % 100 == 0:
                print(k, n, flush=True)
    print("IMGUR_DONE", n, flush=True)


def notebooks():
    d = Path("data/school_en"); d.mkdir(parents=True, exist_ok=True); z = d / "images.zip"
    base = "https://huggingface.co/datasets/sberbank-ai/school_notebooks_EN/resolve/8f4edc041879a2e0162401ee1754a7555b660c6a/"
    if not z.exists():
        urllib.request.urlretrieve(base + "images.zip", z)
    for f in ("README.md", "annotations_test.json", "annotations_train.json", "annotations_val.json"):
        urllib.request.urlretrieve(base + f, d / f)
    (d / "images").mkdir(exist_ok=True)
    with zipfile.ZipFile(z) as f:      # flat file names only, so nothing can be written elsewhere
        for m in f.infolist():
            name = Path(m.filename).name
            if name.lower().endswith((".jpg", ".jpeg", ".png")) and not name.startswith("."):
                (d / "images" / name).write_bytes(f.read(m))
    print("NOTEBOOKS_DONE", len(list((d / "images").iterdir())), flush=True)


if __name__ == "__main__":
    {"imgur": imgur, "notebooks": notebooks}[sys.argv[1]]()
