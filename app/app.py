"""Handwriting Synthesis & Detection -- demo app.

python app/app.py   ->  http://127.0.0.1:7860

Generate tab: one photo of someone's handwriting + text -> One-DM writes the text in
that style. Every output is labelled AI-generated, carries a provenance record, and
is immediately run through the detector, so the demo shows both sides at once.

Detect tab: a photo or scan of handwriting -> probability it was AI-generated, a
verdict using the threshold chosen on validation for <=1% false positives, and a
Grad-CAM heatmap per line showing which strokes drove the score.
"""

from __future__ import annotations

import json

import cv2
import gradio as gr
import numpy as np

from hwsd.detector.infer import Detector, overlay
from hwsd.preprocess import preprocess_photo

_detector: Detector | None = None
_generator = None


def detector() -> Detector:
    global _detector
    if _detector is None:
        _detector = Detector()
    return _detector


def generator():
    global _generator
    if _generator is None:
        from hwsd.generator import OneDMBackend
        _generator = OneDMBackend(soften_style=True)
    return _generator


def pick_style_line(lines: list[np.ndarray]) -> np.ndarray:
    """Use the line with the most written columns: more letters = more style to copy
    (measured in M2: a full notes line beat a short pangram fragment)."""
    return max(lines, key=lambda ln: int((ln < 128).any(axis=0).sum()))


def run_generate(photo: np.ndarray | None, text: str, seed: float):
    if photo is None or not text or not text.strip():
        return None, None, "Upload a photo of handwriting and type some text.", ""
    bgr = cv2.cvtColor(photo, cv2.COLOR_RGB2BGR)
    lines = preprocess_photo(bgr)
    if not lines:
        return None, None, "No handwriting lines found in that photo.", ""
    style = pick_style_line(lines)
    gen = generator()
    try:
        res = gen.generate_line(style, text.strip(), seed=int(seed))
    except ValueError as e:  # unsupported characters
        return style, None, f"Can't write that text: {e}", ""
    verdict = detector().analyze(res.image, kind="line")   # our own output is always one clean line
    res.provenance.update({"detector_score": round(verdict.score, 4), "detector_label": verdict.label})
    note = (f"**AI-generated sample.** Detector on this output: **{verdict.label}** "
            f"(score {verdict.score:.3f}, threshold {verdict.threshold:.3f}).")
    return style, res.image, note, json.dumps(res.provenance, indent=2)


def run_detect(img: np.ndarray | None):
    if img is None:
        return "Upload an image.", []
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if img.ndim == 3 else img
    v = detector().analyze(bgr)
    if v.score is None:
        return f"## {v.label}\nTry a sharper, evenly lit photo.", []
    md = (f"## {v.label}\n{v.note}\n\n"
          f"Score **{v.score:.3f}** (0 = nothing found, 1 = AI) over {len(v.lines)} line(s). "
          f"Flagging threshold **{v.threshold:.3f}**, chosen so that at most 1% of real "
          f"handwriting in validation was flagged.\n\n"
          f"This is a statistical signal, not proof. Treat it as a reason to look closer "
          f"or talk to the student, never as the only evidence.")
    gallery = [(overlay(r), f"line {i + 1}: {r.score:.3f}") for i, r in enumerate(v.lines)]
    return md, gallery


with gr.Blocks(title="Handwriting Synthesis & Detection") as demo:
    gr.Markdown("# Handwriting Synthesis & Detection\n"
                "A one-shot handwriting generator and a detector for AI-generated handwriting.")
    with gr.Tab("Detect"):
        with gr.Row():
            d_in = gr.Image(label="Photo or scan of handwriting", type="numpy")
            with gr.Column():
                d_md = gr.Markdown()
                d_gal = gr.Gallery(label="Heatmap: what pushed the score toward 'AI'", columns=1, height="auto")
        gr.Button("Analyze", variant="primary").click(run_detect, d_in, [d_md, d_gal])
    with gr.Tab("Generate"):
        with gr.Row():
            with gr.Column():
                g_photo = gr.Image(label="One photo of the writer's handwriting", type="numpy")
                g_text = gr.Textbox(label="Text to write", value="The quick brown fox jumps")
                g_seed = gr.Number(label="Seed (variation)", value=0, precision=0)
                g_btn = gr.Button("Generate", variant="primary")
            with gr.Column():
                g_style = gr.Image(label="Style line picked from the photo", type="numpy")
                g_out = gr.Image(label="Generated (AI) handwriting", type="numpy")
                g_note = gr.Markdown()
                g_prov = gr.Code(label="Provenance record", language="json")
        g_btn.click(run_generate, [g_photo, g_text, g_seed], [g_style, g_out, g_note, g_prov])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
