"""M5 experiment 3: a second DIFFUSION generator, CONSTANT, as an unseen test.

Step 1 (hwsd venv):  python scripts/build_constant_set.py jobs
    For every M3 test pair, reuse the SAME style source and the SAME text as the One-DM
    fake, so the only thing that changes is the generator. Writes style crops and
    data/m5_constant/jobs.jsonl.
Step 2 (CONSTANT venv): scripts/constant_driver.py generates the words.
Step 3 (hwsd venv):  python scripts/build_constant_set.py assemble
    Pastes words into lines with the exact same assembly as M3 (random gaps, jitter,
    paper whitening) -> data/m5_constant/test/{real,fake}.
"""

import json
import random
import shutil
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent))
from build_fakes import assemble, to64

from hwsd.generator.base import whiten_background
from hwsd.generator.onedm import prepare_style

M3 = Path("data/m3/test")
OUT = Path("data/m5_constant")


def jobs():
    (OUT / "styles").mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in (M3 / "fake.jsonl").read_text(encoding="utf-8").splitlines() if line]
    with open(OUT / "jobs.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            style = to64(cv2.imread(str(Path("data/iam/test") / r["style_src"]), cv2.IMREAD_GRAYSCALE))
            style = prepare_style(style, soften=False)  # same ~352 px crop at a word gap as One-DM saw
            sp = OUT / "styles" / f"{r['id']}.png"
            cv2.imwrite(str(sp), style)
            f.write(json.dumps({"id": r["id"], "style": str(sp), "words": r["text"].split()}) + "\n")
    print(f"{len(rows)} jobs -> {OUT / 'jobs.jsonl'}")


def assemble_all():
    out = OUT / "test"
    (out / "real").mkdir(parents=True, exist_ok=True)
    (out / "fake").mkdir(parents=True, exist_ok=True)
    n = 0
    for d in sorted((OUT / "words").iterdir()):
        if not (d / "done.json").exists():
            continue
        words = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in sorted(d.glob("[0-9][0-9].png"))]
        words = [whiten_background(to64(w)) for w in words if w is not None]
        if not words:
            continue
        line, _ = assemble(words, random.Random(f"constant-{d.name}"))
        cv2.imwrite(str(out / "fake" / f"{d.name}.png"), line)
        shutil.copy(M3 / "real" / f"{d.name}.png", out / "real" / f"{d.name}.png")
        n += 1
    print(f"assembled {n} CONSTANT lines + matching real lines -> {out}")


if __name__ == "__main__":
    {"jobs": jobs, "assemble": assemble_all}[sys.argv[1]]()
