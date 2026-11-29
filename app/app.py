"""Gradio app: Generate tab + Detect tab.

python app/app.py  ->  http://127.0.0.1:7860
"""

from __future__ import annotations

from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch

from hwsd.detector.dataset import CROP_W
from hwsd.detector.model import build_detector
from hwsd.generator import OneDMBackend
from hwsd.preprocess import preprocess_photo

CKPT = Path("checkpoints/detector.pt")
_detector = None


def get_detector():
    global _detector
    if _detector is None:
        if not CKPT.exists():
            return None
        m = build_detector(pretrained=False)
        m.load_state_dict(torch.load(CKPT, map_location="cpu"))
        _detector = m.eval()
    return _detector


def run_generate(style_img: np.ndarray, text: str):
    if style_img is None or not text.strip():
        return None, "Upload a style photo and type some text."
    lines = preprocess_photo(cv2.cvtColor(style_img, cv2.COLOR_RGB2BGR))
    if not lines:
        return None, "No handwriting found in the photo."
    try:
        res = OneDMBackend().generate_line(lines[0], text)
    except (NotImplementedError, FileNotFoundError) as e:
        # Show the preprocessed style line so the pipeline is still demoable pre-M2.
        return lines[0], f"Generator not wired up yet ({e}). Showing the extracted style line."
    return res.image, res.provenance_json()


def run_detect(img: np.ndarray):
    if img is None:
        return "Upload an image."
    model = get_detector()
    if model is None:
        return f"No trained detector at {CKPT}. Run scripts/train_detector.py first."
    lines = preprocess_photo(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    if not lines:
        return "No handwriting found."
    scores = []
    for line in lines:
        # Slide a CROP_W window across each line and average: long lines get judged
        # on all their content, not just the first 256 px.
        w = line.shape[1]
        if w < CROP_W:
            line = np.hstack([line, np.full((line.shape[0], CROP_W - w), 255, np.uint8)])
            w = CROP_W
        for x0 in range(0, w - CROP_W + 1, CROP_W // 2):
            crop = line[:, x0:x0 + CROP_W]
            t = torch.from_numpy(crop).float().div(255).unsqueeze(0).unsqueeze(0)
            with torch.no_grad():
                scores.append(torch.sigmoid(model(t)).item())
    p = float(np.mean(scores))
    return (f"P(synthetic) = {p:.2f} over {len(scores)} patches from {len(lines)} lines.\n"
            "This is a probability, not proof. Treat anything below 0.9 as inconclusive.")


with gr.Blocks(title="Handwriting Synthesis & Detection") as demo:
    gr.Markdown("# Handwriting Synthesis & Detection")
    with gr.Tab("Generate"):
        style = gr.Image(label="Photo of your handwriting", type="numpy")
        text = gr.Textbox(label="Text to render")
        btn = gr.Button("Generate")
        out_img = gr.Image(label="Output")
        out_info = gr.Textbox(label="Provenance / status")
        btn.click(run_generate, [style, text], [out_img, out_info])
    with gr.Tab("Detect"):
        inp = gr.Image(label="Handwriting to check", type="numpy")
        btn2 = gr.Button("Analyze")
        verdict = gr.Textbox(label="Result")
        btn2.click(run_detect, [inp], [verdict])

if __name__ == "__main__":
    demo.launch()
