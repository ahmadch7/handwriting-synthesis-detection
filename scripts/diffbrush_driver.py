"""Fifth generator: DiffBrush (Dai et al., ICCV 2025; code MIT, github.com/dailenson/DiffBrush).

A diffusion model that writes a WHOLE LINE in the style of one sample line. Unlike One-DM and CONSTANT there are no
pasted words, so it closes a gap in the training data (whole-line diffusion). V8 missed CONSTANT, the diffusion
model it never saw; more diffusion variety in training is the attempt to fix that. CONSTANT itself stays test-only.

python scripts/diffbrush_driver.py --split train --count 1500      (also: --split val, --split test)
Needs third_party/DiffBrush (git clone) and third_party/DiffBrush/model_zoo/diffbrush.pt (authors' weights, see
README there), and the SD 1.5 VAE that One-DM already uses. The style sample comes from the same IAM split as the
output, and the text from another IAM line, so test fakes copy writers that no training fake copies.
Weights are loaded with weights_only=True: a downloaded checkpoint must not be able to run code."""
import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

LETTERS = " _!\"#&'()*+,-./0123456789:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
WIDTH = 1024


def jobs(split, n, iam=Path("data/iam")):
    rows = list(csv.DictReader(open(iam / split / "labels.csv", encoding="utf-8")))
    r = random.Random(f"diffbrush-{split}"); out = []
    while len(out) < n:
        a, b = r.sample(rows, 2); words = "".join(c for c in b["text"] if c in LETTERS).split()
        for p in (",", ".", ";", ":", "!", "?", ")"):                      # IAM labels put spaces before punctuation
            words = " ".join(words).replace(f" {p}", p).split()
        text = " ".join(words)
        while len(text) > 58:
            text = text.rsplit(" ", 1)[0]
        if len(text) >= 30:                                                  # the model was trained on 35-61 characters
            out.append({"id": f"{split}_{len(out):05d}", "style": str(iam / split / a["filename"]), "text": text})
    return out


def style_image(path):
    im = cv2.imread(path, 0); im = cv2.resize(im, (max(1, round(im.shape[1] * 64 / im.shape[0])), 64), interpolation=cv2.INTER_AREA)
    c = np.full((64, WIDTH), 255, np.uint8); c[:, :min(WIDTH, im.shape[1])] = im[:, :WIDTH]
    return c.astype(np.float32) / 255


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="train"); ap.add_argument("--count", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=6); ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--repo", default="third_party/DiffBrush"); ap.add_argument("--weights", default="third_party/DiffBrush/model_zoo/diffbrush.pt")
    ap.add_argument("--vae", default="stable-diffusion-v1-5/stable-diffusion-v1-5"); a = ap.parse_args()
    from diffusers import AutoencoderKL

    from hwsd.generator.base import whiten_background
    root = Path.cwd(); out = root / "data/m13_diffbrush" / a.split / "fake"; out.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs({"val": "validation"}.get(a.split, a.split), a.count) if not (out / f"{j['id']}.png").exists()]
    weights = Path(a.weights).resolve(); vae_dir = str(Path(a.vae).resolve()) if Path(a.vae).exists() else a.vae
    sys.path.insert(0, str(Path(a.repo).resolve())); os.chdir(a.repo)
    # Its constructor downloads ImageNet weights that the checkpoint then overwrites: build plain networks instead.
    import torchvision.models as tvm
    plain = tvm.resnet18; tvm.resnet18 = lambda *x, **k: plain(weights=None)
    from data_loader.base_dataset import GenerateDataset
    from models.diffusion import Diffusion
    from models.unet import UNetModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":                                                          # its loss layer calls .cuda() on creation
        torch.Tensor.cuda = lambda self, *x, **k: self
    symbols = GenerateDataset.get_symbols(type("S", (), {"letters": LETTERS})(), "unifont")
    net = UNetModel(in_channels=4, model_channels=512, out_channels=4, num_res_blocks=1, attention_resolutions=(1, 1),
                    channel_mult=(1, 1), num_heads=4, context_dim=512, nb_classes=496)
    if a.weights != "random":
        net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    net = net.to(dev).eval(); vae = AutoencoderKL.from_pretrained(vae_dir, subfolder="vae").to(dev).eval(); dif = Diffusion(device=dev)
    os.chdir(root); log = open(out.parent / "fake.jsonl", "a", encoding="utf-8"); t0 = time.time(); made = 0
    todo.sort(key=lambda j: len(j["text"]))                                   # lines of equal length share a batch, so no padding
    i = 0
    while i < len(todo):
        n = len(todo[i]["text"]); b = [j for j in todo[i:i + a.batch] if len(j["text"]) == n]; i += len(b)
        style = torch.from_numpy(np.stack([style_image(str(root / j["style"])) for j in b]))[:, None].to(dev)
        content = torch.stack([1.0 - symbols[[LETTERS.index(c) for c in j["text"]]] for j in b]).to(dev)
        torch.manual_seed(int(b[0]["id"].split("_")[1])); x = torch.randn(len(b), 4, 8, WIDTH // 8, device=dev)
        with torch.no_grad():                                                 # full precision: float16 gives NaN images
            ims = dif.ddim_sample(net, vae, len(b), x, style, content, a.steps, 0.0)
        assert torch.isfinite(ims).all(), "broken images"
        for j, im in zip(b, ims):
            g = (im.float().numpy().mean(0) * 255).clip(0, 255).astype(np.uint8); xs = np.flatnonzero((g < 160).any(0))
            if len(xs) < 50:
                continue                                                      # an empty picture is not a usable fake
            g = whiten_background(g[:, max(xs[0] - 6, 0):xs[-1] + 7]); cv2.imwrite(str(out / f"{j['id']}.png"), g); made += 1
            log.write(json.dumps({**j, "generator": "diffbrush", "steps": a.steps, "synthetic": True}) + "\n")
        log.flush(); net.eval()
        if made and i % 60 < a.batch:
            print(f"{i}/{len(todo)}  {(time.time() - t0) / i:.2f} s/line", flush=True)
    print("DIFFBRUSH_DONE", len(list(out.glob("*.png"))), flush=True)


if __name__ == "__main__":
    main()
