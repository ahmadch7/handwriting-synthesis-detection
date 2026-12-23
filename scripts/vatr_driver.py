"""Fourth generator: VATr++ (Vanherle et al., 2024; MIT; hf.co/blowing-up-groundhogs/vatrpp).
A transformer generator with a convolutional (BigGAN-style) decoder: no diffusion, no
Stable Diffusion VAE. It writes the WHOLE LINE in one pass (at_once=True), so unlike the
One-DM / CONSTANT test fakes there are no pasted word seams.

Same protocol as CONSTANT: each fake reuses the style image and text of the matching
One-DM test fake (data/m3/test/fake.jsonl), so only the generator changes. Reals = the
same 700 IAM test reals. Output is VATr's native 32 px; it is resized to 64 px tall and
paper-whitened like every other fake.

Run with the VATr++ venv from the repo root:
  third_party\\vatrpp\\.venv\\Scripts\\python.exe scripts\\vatr_driver.py [--limit N]
"""
import argparse, json, os, shutil, sys, time, zlib
from pathlib import Path
import cv2, numpy as np, torch
from PIL import Image

ROOT = Path.cwd(); VATR = ROOT / "third_party" / "vatrpp"

def whiten(tile):  # same idea as hwsd.generator.base.whiten_background (kept local: separate venv)
    _, th = cv2.threshold(tile, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    paper = tile[th > 0]
    if paper.size == 0: return tile
    wp = max(float(np.percentile(paper, 10)), 1.0)
    return np.clip(tile.astype(np.float32) * (255.0 / wp), 0, 255).astype(np.uint8)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--split", default="test"); ap.add_argument("--start", type=int, default=0); ap.add_argument("--count", type=int, default=0)
    a = ap.parse_args()
    OUT = ROOT / "data" / "m6_vatr" / a.split
    IAM_DIR = {"train": "train", "val": "validation", "test": "test"}[a.split]
    # The cloned folder is itself the "vatrpp" package: import it from its parent folder.
    sys.path.insert(0, str(VATR.parent)); os.chdir(VATR.parent)
    from vatrpp import VATrPP
    import torchvision.transforms as T
    model = VATrPP.from_pretrained("vatrpp", local_files_only=True).cuda().eval()
    tf = T.Compose([T.ToTensor(), T.Normalize((0.5,), (0.5,))])
    def style_chunks(img, cw=192, n=15):
        img = img.convert("L"); img = img.resize((max(1, img.width * 32 // img.height), 32))
        arr = np.array(img); chunks = []
        for s in range(0, arr.shape[1], cw):
            c = np.full((32, cw), 255, np.uint8); part = arr[:, s:s + cw]; c[:, :part.shape[1]] = part
            chunks.append(tf(Image.fromarray(c)))
        while len(chunks) < n: chunks += chunks
        return torch.cat(chunks[:n], 0)
    os.chdir(VATR)  # its code reads files/... relative to the cwd; all our paths are absolute
    (OUT / "fake").mkdir(parents=True, exist_ok=True); (OUT / "real").mkdir(parents=True, exist_ok=True)
    if a.split == "test":
        for p in (ROOT / "data/m5_mix/test/real").glob("*.png"):
            if not (OUT / "real" / p.name).exists(): shutil.copy2(p, OUT / "real" / p.name)
    rows = [json.loads(l) for l in open(ROOT / f"data/m3/{a.split}/fake.jsonl", encoding="utf-8")]
    # train/val: use the style+text of One-DM fakes that V3 does NOT train on (no duplicate content)
    rows = rows[a.start: a.start + a.count] if a.count else rows[a.start:]
    log = open(OUT / "fake.jsonl", "a", encoding="utf-8"); made, t0 = 0, time.time()
    for r in rows:
        if a.limit and made >= a.limit: break
        out = OUT / "fake" / f"{r['id']}.png"
        if out.exists(): continue
        style = style_chunks(Image.open(ROOT / "data/iam" / IAM_DIR / r["style_src"]))
        text = "".join(ch for ch in r["text"] if ord(ch) < 128)
        torch.manual_seed(zlib.crc32(r["id"].encode()) % 2**31)
        t = time.time()
        with torch.no_grad():
            im = model.generate(gen_text=text, style_imgs=style, align_words=True, at_once=True)
        g = np.array(im.convert("L"))
        g = cv2.resize(g, (max(1, round(g.shape[1] * 64 / g.shape[0])), 64), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(out), whiten(g))
        log.write(json.dumps({"id": r["id"], "style_src": r["style_src"], "text": text, "seconds": round(time.time() - t, 2),
                              "generator": "vatr++", "native_height": int(np.array(im).shape[0]), "synthetic": True}) + "\n"); log.flush()
        made += 1
        if made % 50 == 0: print(f"{made} made, {(time.time()-t0)/made:.2f} s/line", flush=True)
    print("VATR_DONE", len(list((OUT / "fake").glob("*.png"))), flush=True)

if __name__ == "__main__":
    main()
