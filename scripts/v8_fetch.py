"""Real handwriting for V8 (training, calibration) and a fresh real test set.

python scripts/v8_fetch.py imgur       2,200 images of the IMGUR5K *train* split (CC BY-NC 4.0)
Needs `pip install pypdfium2` for the student pages.

python scripts/v8_fetch.py notebooks   School Notebooks EN (MIT)
python scripts/v8_fetch.py imgur_rest | imgur_val | students2      the extra data for V9
python scripts/v8_fetch.py students    lab records of 65 engineering students, phone-scanned (Mendeley cz8xsdyt22,
                                       CC BY-NC 4.0; 4 of 17 experiments, drawn at random) and 200 exam essays
                                       (Mendeley cd874w6g5k, CC BY 4.0), rendered at 200 dpi

IMGUR5K: ids are shuffled once with a fixed seed. The first 700 are for training, the other 1,500 only for
picking the threshold (scripts/v8_build.py). Images whose MD5 differs from the dataset's hash are dropped,
because imgur serves a placeholder for removed pictures."""
import hashlib
import random
import shutil
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

N_IMGUR = 2200
MENDELEY = "https://data.mendeley.com/public-files/datasets/"
UA = {"User-Agent": "hwsd-research/0.3 (student project; github.com/ahmadch7/handwriting-synthesis-detection)", "Accept": "*/*"}
# random.Random("v8-lab").sample(sorted(all 17 experiments), 4): (Mendeley file id, start of its SHA-256)
LAB_FILES = {"tools": ("ee7846cd-3dcd-481f-a083-dfa24b18ab14", "7dfd9ea0"),
             "refrigerator": ("ae43ed72-09a0-440d-aed3-5460d299c5ee", "95c9b309"),
             "rectifier": ("fe720d75-b127-422f-9a81-825538744678", "3e92f1b8"),
             "3d_printer": ("4eb984c8-414d-4b98-8b65-1793294abd4b", "07a38ca9")}
# V9: random.Random("v9-lab").sample(sorted(the other 13), 4)
LAB2_FILES = {"arc": ("61e68703-9557-433a-b8fd-482e7ae13005", "60552d72"),
              "mcb": ("e1fa529a-164b-4de4-b859-f6c073b97b38", "2942aa6b"),
              "microcontroller": ("4ee842db-46ce-4bec-bec3-effbed4288d6", "e98b687c"),
              "ac": ("1e8c77c2-19c7-4583-942d-ef8e7c93ec2a", "7fc78c0c")}


def save(url, path):
    part = Path(f"{path}.part"); part.parent.mkdir(parents=True, exist_ok=True)      # a broken download never looks finished
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f)
    part.replace(path)


def imgur(split="v8"):
    d = Path("data/imgur5k"); out = d / ("images_val" if split == "val" else "images_train"); out.mkdir(parents=True, exist_ok=True)
    ids = sorted((d / "train_index_ids.lst").read_text().split())
    test = set((d / "test_index_ids.lst").read_text().split()); val = set((d / "val_index_ids.lst").read_text().split())
    ids = [i for i in ids if i not in test]          # the published lists overlap by a few images
    random.Random("v8-imgur").shuffle(ids)
    banned = {hashlib.md5(p.read_bytes()).hexdigest() for p in (d / "images").glob("*.jpg")}   # same picture, other id
    if split == "v8":
        ids = ids[:N_IMGUR]
    elif split == "rest":                            # V9: every train image V8 did not touch
        ids = [i for i in ids[N_IMGUR:] if i not in val]
    else:                                            # the val split is a new test set for V9: drop anything ever trained on
        ids = sorted(val - test - set(ids[:N_IMGUR]))
        banned |= {hashlib.md5(p.read_bytes()).hexdigest() for p in (d / "images_train").glob("*.jpg")}
    (d / f"{split}_ids.txt").write_text("\n".join(ids))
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
        h = hashlib.md5(b).hexdigest()
        if h != want.get(i):
            return "mismatch"
        if h in banned:
            return "also in the test set"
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
        save(base + "images.zip", z)
    for f in ("README.md", "annotations_test.json", "annotations_train.json", "annotations_val.json"):
        save(base + f, d / f)
    (d / "images").mkdir(exist_ok=True)
    with zipfile.ZipFile(z) as f:      # flat file names only, so nothing can be written elsewhere
        for m in f.infolist():
            name = Path(m.filename).name
            if name.lower().endswith((".jpg", ".jpeg", ".png")) and not name.startswith("."):
                (d / "images" / name).write_bytes(f.read(m))
    print("NOTEBOOKS_DONE", len(list((d / "images").iterdir())), flush=True)


def students2():
    """Four more experiments of the same 65 students, as pages no model has judged."""
    students(LAB2_FILES, ("labrecords2",))


def students(files=None, roots=("labrecords", "ewcce")):
    import pypdfium2 as pdfium
    rng = random.Random("v8-pages")
    api = MENDELEY
    for name, (url, sha) in (files or LAB_FILES).items():
        z = Path("data") / roots[0] / f"ms_{name}.zip"
        if not z.exists():
            save(f"{api}cz8xsdyt22/files/{url}/file_downloaded", z)
        if not hashlib.sha256(z.read_bytes()).hexdigest().startswith(sha):
            raise SystemExit(f"{z}: wrong checksum")
    z = Path("data/ewcce/EWCCE-DATA.zip")
    if "ewcce" in roots and not z.exists():
        save(f"{api}cd874w6g5k/files/8362aa30-3f3c-4cda-bc0b-e885adbb0e9f/file_downloaded", z)
    for root in roots:
        out = Path("data") / root / "pages"; out.mkdir(parents=True, exist_ok=True); n = bad = 0
        for z in sorted((Path("data") / root).glob("*.zip")):
            with zipfile.ZipFile(z) as f:
                for m in sorted(f.namelist()):
                    if not m.lower().endswith(".pdf") or "__MACOSX" in m:
                        continue
                    try:
                        doc = pdfium.PdfDocument(f.read(m))
                        for i in sorted(rng.sample(range(len(doc)), min(2, len(doc)))):   # at most 2 pages per file
                            w, h = doc[i].get_size(); s = min(200 / 72, 3000 / max(w, h))
                            doc[i].render(scale=s).to_pil().convert("L").save(out / f"{z.stem}_{Path(m).stem}_p{i + 1}.png"); n += 1
                    except Exception as e:
                        bad += 1; print("skip", z.stem, Path(m).name, type(e).__name__)
        print(root, "pages", n, "unreadable files", bad, flush=True)
    print("STUDENTS_DONE", flush=True)


if __name__ == "__main__":
    {"imgur": imgur, "notebooks": notebooks, "students": students, "students2": students2,
     "imgur_rest": lambda: imgur("rest"), "imgur_val": lambda: imgur("val")}[sys.argv[1]]()
