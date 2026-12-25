"""Does the page model call ordinary printed text "AI handwriting"? python scripts/printed_text_check.py [model.onnx threshold name]
One page of the MIT licence text per computer font found on this machine, lightly blurred like a scan. results/printed_text.json"""
import json
import random
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hwsd.detector.infer import Detector

FAMILIES = ("liberation", "dejavu", "carlito", "gelasio", "caladea", "opensans")      # free twins of Arial, Times, Calibri, Cambria, Georgia, Verdana


def main():
    det = Detector(sys.argv[1], threshold=float(sys.argv[2])) if len(sys.argv) > 2 else Detector().page_model()[0]
    words = Path("LICENSE").read_text(encoding="utf-8").split() * 9; r = random.Random(0); out = {}
    fonts = {Path(f) for f in subprocess.run(["fc-list", "--format", "%{file}\n"], capture_output=True, text=True).stdout.split("\n") if f.endswith(".ttf")}
    from hwsd.preprocess import page_lines
    for f in sorted((f for f in fonts if any(k in f.name.lower() for k in FAMILIES)), key=lambda f: f.name):
        im = Image.new("L", (1700, 2200), 255); d = ImageDraw.Draw(im); ft = ImageFont.truetype(str(f), 34); k = r.randrange(150)
        for y in range(160, 1500, 52):
            line = words[k]; k += 1
            while d.textlength(line + " " + words[k], font=ft) < 1350:
                line += " " + words[k]; k += 1
            d.text((160, y), line, font=ft, fill=25)
        g = cv2.GaussianBlur(np.array(im), (0, 0), 0.8); g = np.clip(g * 0.96 + np.random.default_rng(0).normal(0, 2, g.shape), 0, 255).astype(np.uint8)
        ls = page_lines(g, rescue=True)
        if len(ls) >= 4:
            out[f.name] = round(float(np.mean([det.score_line(x).score for x in ls])), 3)
    flagged = [n for n, s in out.items() if s >= det.threshold]; print(len(out), "fonts,", len(flagged), "flagged:", flagged)
    f = Path("results/printed_text.json"); old = json.loads(f.read_text()) if f.exists() else {}; name = sys.argv[3] if len(sys.argv) > 3 else "online"
    f.write_text(json.dumps({**old, name: {"threshold": det.threshold, "fonts": len(out), "flagged": len(flagged), "page_scores": out}}, indent=1))


if __name__ == "__main__":
    main()
