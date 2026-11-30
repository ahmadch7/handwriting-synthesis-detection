"""M3: build the real-vs-fake dataset for the detector.

python scripts/build_fakes.py --train 2000 --val 300 --test 700

Output layout (one folder per split, so writers never cross splits):
    data/m3/<split>/real/<id>.png    IAM line, 64 px tall, paper whitened
    data/m3/<split>/fake/<id>.png    One-DM line in the style of a real line from the SAME split
    data/m3/<split>/fake.jsonl       provenance per fake (style source, text, seed, gaps, timing)

Design choices, each one closing a shortcut the detector could otherwise learn
instead of learning what generated ink looks like:
  - Splits come from IAM's writer-independent split. Style references for fakes are
    drawn from the same split, so test fakes imitate writers never seen in training.
  - Real lines get the same paper whitening as fakes. Otherwise "pure white paper =
    fake, grey paper = real" would be a free answer.
  - Word gaps are random (16-42 px before the final resize, ~15-38 after; measured real
    IAM word gaps at 64 px: ~14-45) with +-3 px vertical jitter. Fixed 16 px gaps and a
    perfectly flat baseline would be another free answer.
  - Fake text is 3-6 words taken from a different real line, so real and fake share
    vocabulary and length range.
  - Real lines are cropped to roughly the same number of words as fakes are long, so
    image width doesn't separate the classes either.

Resumable: existing outputs are skipped, so re-running after a crash or reboot
continues where it stopped.
"""

import argparse
import csv
import ctypes
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from hwsd.generator import OneDMBackend
from hwsd.generator.base import whiten_background

IAM = Path("data/iam")
OUT = Path("data/m3")
SPLITS = {"train": "train", "val": "validation", "test": "test"}


def keep_awake():
    """Stop Windows from sleeping while this runs (no system setting is changed;
    the request ends when the process exits)."""
    if sys.platform == "win32":
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def load_split(name: str) -> list[tuple[Path, str]]:
    d = IAM / name
    with open(d / "labels.csv", encoding="utf-8") as f:
        return [(d / r["filename"], r["text"]) for r in csv.DictReader(f)]


def to64(img: np.ndarray) -> np.ndarray:
    h, w = img.shape
    return cv2.resize(img, (max(1, round(w * 64 / h)), 64), interpolation=cv2.INTER_AREA)


def crop_words(line: np.ndarray, n_words: int) -> np.ndarray:
    """Keep roughly the first n_words of a real line by cutting at the n-th wide gap."""
    ink_cols = (line < 160).any(axis=0)
    gaps, run, start = [], 0, None
    for x, ink in enumerate(ink_cols):
        if not ink:
            run += 1
        else:
            if run >= 12 and start is not None:  # >= 12 px blank at 64 px tall ~ a word gap
                gaps.append(x - run // 2)
            run, start = 0, x if start is None else start
    if len(gaps) >= n_words:
        return line[:, : gaps[n_words - 1]]
    return line


PUNCT = set(".,;:!?'\")")


def attach_punctuation(tokens: list[str]) -> list[str]:
    """IAM labels space out punctuation ("Ponsonby , had"); handwriting doesn't.
    Glue punctuation-only tokens onto the previous word, else One-DM draws the comma
    as its own tiny word with a full word gap before it."""
    out: list[str] = []
    for t in tokens:
        if out and set(t) <= PUNCT:
            out[-1] += t
        else:
            out.append(t)
    return out


def assemble(words: list[np.ndarray], rng: random.Random) -> tuple[np.ndarray, list[int]]:
    """Paste word images with random gaps and small vertical jitter."""
    jit = 3
    h = 64 + 2 * jit
    gaps = [rng.randint(16, 42) for _ in words[:-1]]
    width = sum(w.shape[1] for w in words) + sum(gaps)
    canvas = np.full((h, width), 255, np.uint8)
    x = 0
    for i, w in enumerate(words):
        y = jit + rng.randint(-jit, jit)
        canvas[y : y + 64, x : x + w.shape[1]] = np.minimum(canvas[y : y + 64, x : x + w.shape[1]], w)
        x += w.shape[1] + (gaps[i] if i < len(gaps) else 0)
    return to64(canvas), gaps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=int, default=2000)
    p.add_argument("--val", type=int, default=300)
    p.add_argument("--test", type=int, default=700)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(OUT))
    a = p.parse_args()
    out = Path(a.out)
    keep_awake()

    gen = OneDMBackend(soften_style=True)  # IAM scans are grey -> softening skips them anyway
    gen._load()
    t_start, done_total, made = time.time(), 0, 0
    target_total = a.train + a.val + a.test

    for split, n in (("train", a.train), ("val", a.val), ("test", a.test)):
        rows = load_split(SPLITS[split])
        rng = random.Random(f"{a.seed}-{split}")
        order = rng.sample(range(len(rows)), k=min(n, len(rows)))
        (out / split / "real").mkdir(parents=True, exist_ok=True)
        (out / split / "fake").mkdir(parents=True, exist_ok=True)
        log = open(out / split / "fake.jsonl", "a", encoding="utf-8")  # noqa: SIM115 (kept open across a long loop, flushed per line)

        for k, i in enumerate(order):
            sid = f"{split}_{k:05d}"
            fake_path = out / split / "fake" / f"{sid}.png"
            real_path = out / split / "real" / f"{sid}.png"
            if fake_path.exists() and real_path.exists():
                done_total += 1
                continue
            r = random.Random(f"{a.seed}-{sid}")
            n_words = r.randint(3, 6)

            # Real: IAM line i, cropped to ~n_words, whitened like the fakes.
            real = to64(cv2.imread(str(rows[i][0]), cv2.IMREAD_GRAYSCALE))
            real = whiten_background(crop_words(real, n_words))

            # Fake: style = a different line from the same split, text = a third line.
            style_i = r.randrange(len(rows))
            style = to64(cv2.imread(str(rows[style_i][0]), cv2.IMREAD_GRAYSCALE))
            words = [w for w in attach_punctuation(rows[r.randrange(len(rows))][1].split())
                     if w and set(w) <= gen.supported][:n_words]
            if not words:
                words = [w for w in rows[i][1].split() if set(w) <= gen.supported][:n_words] or ["the"]
            t = time.time()
            imgs = [whiten_background(gen.generate_word(style, w, seed=r.randrange(2**31)))
                    for w in words]
            fake, gaps = assemble(imgs, r)
            dt = time.time() - t

            cv2.imwrite(str(real_path), real)
            cv2.imwrite(str(fake_path), fake)
            log.write(json.dumps({"id": sid, "real_src": rows[i][0].name, "style_src": rows[style_i][0].name,
                                  "text": " ".join(words), "gaps": gaps, "seconds": round(dt, 2),
                                  "generator": gen.name, "synthetic": True}) + "\n")
            log.flush()
            done_total += 1
            made += 1
            if made % 25 == 0:
                el = time.time() - t_start
                rate = el / made  # only pairs made this run, so resuming doesn't skew the ETA
                eta_h = (target_total - done_total) * rate / 3600
                print(f"[{time.strftime('%H:%M')}] {done_total}/{target_total}  "
                      f"{rate:.1f}s/pair  ETA {eta_h:.1f} h", flush=True)
        log.close()
    print("M3_DONE", flush=True)


if __name__ == "__main__":
    main()
