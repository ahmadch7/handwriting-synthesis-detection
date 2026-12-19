"""V2 dataset = the V1 (mix) dataset + new GNHK-writer reals + One-DM fakes in those styles.

data/v2/{train,val}/{real,fake} = data/m5_mix/{train,val} + data/v2_new/{train,val}
data/v2/test = data/m5_mix/test (unchanged One-DM test, so V1 and V2 share it)
New reals are subsampled to the number of new fakes made before the deadline, so the
two classes stay balanced. Copies, not links (Windows).
"""
import json
import random
import shutil
from pathlib import Path

SRC, NEW, OUT = Path("data/m5_mix"), Path("data/v2_new"), Path("data/v2")


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    summary = {}
    for split in ("train", "val", "test"):
        for cls in ("real", "fake"):
            d = OUT / split / cls
            d.mkdir(parents=True)
            for p in (SRC / split / cls).glob("*.png"):
                shutil.copy2(p, d / p.name)
        if split == "test":
            continue
        fakes = sorted((NEW / split / "fake").glob("*.png")) if (NEW / split / "fake").exists() else []
        reals = sorted((NEW / split / "real").glob("*.png"))
        random.Random(f"v2build-{split}").shuffle(reals)
        reals = reals[: len(fakes)]
        for p in fakes:
            shutil.copy2(p, OUT / split / "fake" / p.name)
        for p in reals:
            shutil.copy2(p, OUT / split / "real" / p.name)
        summary[split] = {"new_fakes": len(fakes), "new_reals": len(reals),
                          "total_real": len(list((OUT / split / "real").glob("*.png"))),
                          "total_fake": len(list((OUT / split / "fake").glob("*.png")))}
    Path("outputs/v2").mkdir(parents=True, exist_ok=True)
    Path("outputs/v2/build.json").write_text(json.dumps(summary, indent=2))
    print("BUILD_DONE", summary, flush=True)


if __name__ == "__main__":
    main()
