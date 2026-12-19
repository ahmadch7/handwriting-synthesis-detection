"""V2 fakes: One-DM lines in the styles of the NEW real writers (GNHK train/val).

For each new real line, make one fake whose style comes from a DIFFERENT real line of
the same split and whose text is n_words words from an IAM label line (n_words = the
real line's word count, 3-6), so real and fake match in style pool, length and
vocabulary. Same assembly (random gaps, jitter, whitening) as M3.

Time-boxed: stops at --deadline (local HH:MM) and whatever was made is used; v2_build
balances reals to the number of fakes. Resumable.

python scripts/v2_gen_fakes.py --deadline 11:15 [--limit N]
"""
import argparse
import datetime as dt
import json
import random
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent))
from build_fakes import SPLITS, assemble, attach_punctuation, keep_awake, load_split  # noqa: E402

from hwsd.generator.base import whiten_background  # noqa: E402
from hwsd.generator.onedm import OneDMBackend  # noqa: E402

ROOT = Path("data/v2_new")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deadline", required=True, help="local time HH:MM to stop")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    hh, mm = map(int, a.deadline.split(":"))
    now = dt.datetime.now()
    stop = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if stop <= now:
        stop += dt.timedelta(days=1)
    keep_awake()

    reals = {s: [json.loads(l) for l in open(ROOT / s / "reals.jsonl", encoding="utf-8")] for s in ("train", "val")}
    texts = [t for _, t in load_split(SPLITS["train"])]
    # Interleave 9 train : 1 val so a cut-off at the deadline leaves both splits filled.
    order = []
    tr, va = list(reals["train"]), list(reals["val"])
    while tr or va:
        order += [("train", r) for r in tr[:9]] + [("val", r) for r in va[:1]]
        tr, va = tr[9:], va[1:]

    gen = OneDMBackend(soften_style=True)
    gen._load()
    made, t0 = 0, time.time()
    for split, r in order:
        if a.limit and made >= a.limit:
            break
        if dt.datetime.now() >= stop:
            print("deadline reached", flush=True)
            break
        out = ROOT / split / "fake" / f"fake_{r['id']}.png"
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        rng = random.Random(f"v2-{r['id']}")
        pool = [x for x in reals[split] if x["page"] != r["page"]]  # style from another page/writer
        style_r = rng.choice(pool)
        style = cv2.imread(str(ROOT / split / "real" / f"{style_r['id']}.png"), cv2.IMREAD_GRAYSCALE)
        n = r["n_words"]
        words = []
        for _ in range(20):
            words = [w for w in attach_punctuation(rng.choice(texts).split()) if w and set(w) <= gen.supported][:n]
            if len(words) >= min(n, 3):
                break
        t = time.time()
        imgs = [whiten_background(gen.generate_word(style, w, seed=rng.randrange(2**31))) for w in words]
        fake, gaps = assemble(imgs, rng)
        cv2.imwrite(str(out), fake)
        with open(ROOT / split / "fake.jsonl", "a", encoding="utf-8") as log:
            log.write(json.dumps({"id": out.stem, "paired_real": r["id"], "style_src": style_r["id"],
                                  "text": " ".join(words), "gaps": gaps, "seconds": round(time.time() - t, 2),
                                  "generator": gen.name, "synthetic": True}) + "\n")
        made += 1
        if made % 25 == 0:
            print(f"[{time.strftime('%H:%M')}] made {made}  {(time.time() - t0) / made:.1f}s/line", flush=True)
    counts = {s: len(list((ROOT / s / "fake").glob("*.png"))) if (ROOT / s / "fake").exists() else 0 for s in ("train", "val")}
    print("GEN_DONE", counts, flush=True)


if __name__ == "__main__":
    main()
