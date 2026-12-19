"""V3: three generator FAMILIES in training - diffusion (One-DM), fonts (group A), and
transformer/GAN (VATr++) - with the same number of fakes as V1, so only diversity changes.

data/m7_v3/{train,val}: real = M3 reals; fake = 1/3 One-DM + 1/3 font-A + 1/3 VATr++.
VATr++ train/val fakes use the style+text of One-DM fakes that V3 does NOT train on.
data/m7_v3/test = One-DM test (as V1). Held out from training: CONSTANT (diffusion with
the SD VAE) and font group B. VATr++ test uses writers never seen in training.
"""
import json, shutil
from pathlib import Path

M3, MIX, VATR, OUT = Path("data/m3"), Path("data/m5_mix"), Path("data/m6_vatr"), Path("data/m7_v3")

def cp(files, dst):
    dst.mkdir(parents=True, exist_ok=True)
    for p in files: shutil.copy2(p, dst / p.name)

if OUT.exists(): shutil.rmtree(OUT)
summary = {}
for split in ("train", "val"):
    reals = sorted((M3 / split / "real").glob("*.png"))
    onedm = sorted(p for p in (MIX / split / "fake").glob("*.png") if not p.name.startswith("font_"))
    fonts = sorted((MIX / split / "fake").glob("font_*.png"))
    vatr = sorted((VATR / split / "fake").glob("*.png"))
    n = len(reals); k = n // 3
    cp(reals, OUT / split / "real")
    cp(onedm[:k], OUT / split / "fake"); cp(fonts[:k], OUT / split / "fake")
    vt = vatr[: n - 2 * k]
    for p in vt: shutil.copy2(p, OUT / split / "fake" / f"vatr_{p.name}")
    summary[split] = {"real": n, "onedm": k, "font": k, "vatr": len(vt)}
cp(sorted((MIX / "test" / "real").glob("*.png")), OUT / "test" / "real")
cp(sorted((MIX / "test" / "fake").glob("*.png")), OUT / "test" / "fake")
Path("outputs/m7").mkdir(parents=True, exist_ok=True)
Path("outputs/m7/build.json").write_text(json.dumps(summary, indent=2))
print("V3_BUILD", summary)
