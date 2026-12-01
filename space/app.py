"""Public demo (Hugging Face Space): DETECTION ONLY.

The generator is deliberately left out of the public demo:
  - a public "write anything in anyone's handwriting from one photo" tool is exactly
    the misuse this project is meant to counter;
  - it needs a GPU and the One-DM + Stable Diffusion VAE weights.
The full app with both tabs is app/app.py in the repo.
"""

import cv2
import gradio as gr
import numpy as np

from hwsd.detector.infer import Detector, overlay

det = Detector(device="cpu")

INTRO = """# Is this handwriting AI-generated?
Upload a photo or scan of handwriting. The model scores each line, gives a verdict, and
shows a heatmap of the strokes that pushed the score toward "AI".

**Trained on:** human handwriting (IAM database, used under its non-commercial research
terms) vs. fakes from a diffusion model (One-DM) and handwriting fonts.
**Tested on generators it never saw:** catches 80% at 0 false positives on held-out
fonts (AUC 0.994). Generalisation to other AI tools is not guaranteed.

**This is a statistical signal, not proof.** The threshold is set so that at most ~1% of
real handwriting gets flagged, which means some fakes get through on purpose.
Never use it as the only evidence against a person."""


def analyze(img):
    if img is None:
        return "Upload an image.", []
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if img.ndim == 3 else img
    v = det.analyze(bgr)
    md = (f"## {v.label}\nScore **{v.score:.3f}** (0 = human, 1 = AI) over {len(v.lines)} "
          f"line(s); flagging threshold **{v.threshold:.3f}**.")
    return md, [(overlay(r), f"line {i + 1}: {r.score:.3f}") for i, r in enumerate(v.lines)]


with gr.Blocks(title="AI handwriting detector") as demo:
    gr.Markdown(INTRO)
    with gr.Row():
        inp = gr.Image(label="Handwriting photo or scan", type="numpy")
        with gr.Column():
            out_md = gr.Markdown()
            out_gal = gr.Gallery(label="Per-line heatmaps", columns=1, height="auto")
    gr.Button("Analyze", variant="primary").click(analyze, inp, [out_md, out_gal])
    gr.Markdown("Code and full write-up: private repo (link added when public). "
                "Made by Ahmad Chahoud, Electronic Systems Engineering, Conestoga College.")

if __name__ == "__main__":
    demo.launch()
