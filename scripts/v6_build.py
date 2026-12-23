"""Build data/v6 = V1's training data + real photos of the printed V6 kit.

python scripts/v6_build.py [--dup 4]

train: data/m5_mix/train (V1's data, 2,000 real + 2,000 fake)
       + data/v6_photo/train (photographed kit lines, both classes), each copied --dup times so the
         few hundred real photos are not drowned out by 4,000 clean lines. Every copy gets its own
         random augmentation in the data loader, so copies are not identical in training.
val:   data/m5_mix/val + data/v6_photo/val (kit pages 15-16). The 1% FPR threshold is picked here.
test:  data/v6_photo/test (kit pages 17-20: other writers, CONSTANT and font-B never trained on).
Real and fake lines on a kit page went through the same printer and camera, so "printed" or
"photographed" cannot separate the classes; only the handwriting can.
"""
import argparse
import shutil
from pathlib import Path

OUT = Path("data/v6")


def copy(src, dst, dup=1, prefix=""):
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(Path(src).glob("*.png")):
        for k in range(dup):
            shutil.copy2(p, dst / (f"{prefix}{p.stem}_d{k}.png" if dup > 1 else f"{prefix}{p.name}"))
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dup", type=int, default=4); a = ap.parse_args()
    if OUT.exists():
        shutil.rmtree(OUT)
    counts = {}
    for label in ("real", "fake"):
        counts[f"train/{label}"] = (copy(f"data/m5_mix/train/{label}", OUT / "train" / label, prefix="m5_")
                                    + copy(f"data/v6_photo/train/{label}", OUT / "train" / label, dup=a.dup))
        counts[f"val/{label}"] = (copy(f"data/m5_mix/val/{label}", OUT / "val" / label, prefix="m5_")
                                  + copy(f"data/v6_photo/val/{label}", OUT / "val" / label))
        counts[f"test/{label}"] = copy(f"data/v6_photo/test/{label}", OUT / "test" / label)
    for k, v in counts.items():
        print(k, v)
    if not counts["test/real"] or not counts["val/real"]:
        raise SystemExit("no photos of the val (15-16) or test (17-20) pages yet: photograph them first")


if __name__ == "__main__":
    main()
