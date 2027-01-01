"""Task AB (27): pages nobody has touched, for judging a limit that knows how soft a page is.

python scripts/v18_soft_fetch.py --second   (Task AD) the second copy of the other text, pWOZ_r02, of the same 200 writers, nothing else
python scripts/v18_soft_fetch.py      -> data/csafe_new/: of each of the 200 test writers of the blur trial another text (pWOZ_r01) and the second copy of the letter (pLND_r02), session 1
                                      -> data/bongabdo/: 111 pages by other people, Bengali (Ghosh 2023, UCI 894, https://doi.org/10.24432/C5XK7S, CC BY 4.0)
CSAFE Handwriting Database v2, Iowa State University, https://doi.org/10.25380/iastate.10062203.v2 , CC BY 4.0. One request at a time; nothing is opened here."""
import io, subprocess, sys, zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "src"))
import v18_csafe_fetch as F  # noqa: E402

if __name__ == "__main__":
    from v18_blur_trial import people
    out = Path("data/csafe_new"); out.mkdir(parents=True, exist_ok=True); info = {m.filename.split("/")[-1]: m for m in zipfile.ZipFile(F.Tail(*F.ZIPS[1])).infolist()}; n = miss = 0
    for w in people()["test"]:
        for p in (("pWOZ_r02",) if "--second" in sys.argv else ("pWOZ_r01", "pLND_r02")):
            f = f"{w}_s01_{p}.png"
            if f in info: F.page((F.ZIPS[1][0], info[f], out / f)); n += 1
            else: miss += 1
            if n % 50 == 0: print(n, "pages", flush=True)
    print(n, "CSAFE pages,", miss, "not in the collection")
    if "--second" not in sys.argv: b = Path("data/bongabdo"); b.mkdir(parents=True, exist_ok=True); z = subprocess.run(["curl", "-sSfL", "--retry", "5", "-m", "1500", "https://archive.ics.uci.edu/static/public/894/bongabdo.zip"], capture_output=True, check=True).stdout; (b / "bongabdo.zip").write_bytes(z); N = zipfile.ZipFile(io.BytesIO(z)).namelist(); print("Bongabdo", len(z) // 10 ** 6, "MB,", len(N), "files")
