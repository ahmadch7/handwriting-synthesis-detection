"""Sixth generator, TEST ONLY: Emuru (Pippi et al., CVPR 2025; MIT; hf.co/blowing-up-groundhogs/emuru).

An autoregressive transformer over the latents of its own VAE, trained only on rendered fonts: no diffusion, no
Stable Diffusion VAE, a whole line at once. No detector here has trained on it or been scored on it before V9.

python scripts/emuru_driver.py --count 420
Same style lines and texts as the One-DM test fakes (data/m3/test/fake.jsonl). Uses the authors' published class from a
git clone in third_party/Emuru, so no code is downloaded from the model hub at run time."""
import argparse
import csv
import json
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
import torch

from hwsd.generator.base import whiten_background


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--count", type=int, default=420); ap.add_argument("--repo", default="third_party/Emuru"); a = ap.parse_args()
    sys.path.insert(0, a.repo)
    from models.emuru import Emuru, EmuruConfig
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    local = snapshot_download("blowing-up-groundhogs/emuru", allow_patterns=["*.safetensors", "*.json"])
    # Built by hand: the authors' class predates transformers 5, whose from_pretrained rejects it.
    Emuru.init_weights = lambda self: None
    cfg = json.loads(Path(local, "config.json").read_text()); model = Emuru(EmuruConfig(**{k: v for k, v in cfg.items() if k in (
        "t5_name_or_path", "vae_name_or_path", "tokenizer_name_or_path", "slices_per_query", "vae_channels")}))
    weights = load_file(f"{local}/model.safetensors"); weights["padding_token_threshold"] = weights["padding_token_threshold"].reshape(())
    res = model.load_state_dict(weights, strict=False); model.T5.tie_weights()
    assert not res.unexpected_keys and all("embed_tokens" in k or "lm_head" in k for k in res.missing_keys), res
    model = model.cuda().eval()
    text_of = {r["filename"]: r["text"] for r in csv.DictReader(open("data/iam/test/labels.csv", encoding="utf-8"))}
    rows = [json.loads(x) for x in open("data/m3/test/fake.jsonl", encoding="utf-8")]
    out = Path("data/m14_emuru/test/fake"); out.mkdir(parents=True, exist_ok=True); log = open(out.parent / "fake.jsonl", "a", encoding="utf-8"); t0 = time.time()
    for n, r in enumerate(rows, 1):
        f = out / f"{r['id']}.png"; src = Path(r["style_src"]).name
        if len(list(out.glob("*.png"))) >= a.count:
            break
        if f.exists():
            continue
        im = cv2.imread(f"data/iam/test/{src}", 0); im = cv2.resize(im, (round(im.shape[1] * 64 / im.shape[0]), 64), interpolation=cv2.INTER_AREA)
        im = whiten_background(im); im = im[:, :im.shape[1] // 8 * 8]
        x = torch.from_numpy(np.repeat(im[None], 3, 0).astype(np.float32) / 127.5 - 1).cuda()
        torch.manual_seed(zlib.crc32(r["id"].encode()))
        with torch.inference_mode():
            g = np.array(model.generate(style_text=text_of[src], gen_text=r["text"], style_img=x, max_new_tokens=140).convert("L"))
        xs = np.flatnonzero((g < 160).any(0))
        if len(xs) < 50:
            continue
        cv2.imwrite(str(f), whiten_background(g[:, max(xs[0] - 6, 0):xs[-1] + 7]))
        log.write(json.dumps({"id": r["id"], "style_src": src, "text": r["text"], "generator": "emuru", "synthetic": True}) + "\n"); log.flush()
        if n % 40 == 0:
            print(f"{n} tried  {(time.time() - t0) / n:.1f} s/line", flush=True)
    print("EMURU_DONE", len(list(out.glob("*.png"))), flush=True)


if __name__ == "__main__":
    main()
