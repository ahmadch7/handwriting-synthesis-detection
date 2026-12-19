"""Public demo (Hugging Face Space): DETECTION ONLY.

The generator is deliberately left out: a public "write anything in anyone's handwriting
from one photo" tool is exactly the misuse this project is meant to counter.
The detector is installed from the public repo and runs on onnxruntime (CPU, no PyTorch).
"""
import cv2
import gradio as gr

from hwsd.detector.infer import Detector, overlay

det = Detector()
REPO = "https://github.com/ahmadch7/handwriting-synthesis-detection"

INTRO = f"""# Is this handwriting AI-generated?
Upload a photo or scan of handwriting. The model splits it into lines, scores each one,
gives a verdict, and shows a heatmap of the strokes that pushed the score toward "AI".

**This is a statistical signal, not proof.** The threshold is set so that real handwriting
is almost never flagged, which means some fakes get through on purpose. Never use it as
the only evidence against a person. Results, method, limitations and the paper: [{REPO}]({REPO})."""


def analyze(img):
    if img is None:
        return "Upload an image.", []
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if img.ndim == 3 else img
    v = det.analyze(bgr)
    md = (f"## {v.label}\nScore **{v.score:.3f}** (0 = human, 1 = AI), mean over {len(v.lines)} "
          f"line(s). Flagging threshold **{v.threshold:.3f}**.")
    return md, [(overlay(r), f"line {i + 1}: {r.score:.3f}") for i, r in enumerate(v.lines)]


with gr.Blocks(title="AI handwriting detector") as demo:
    gr.Markdown(INTRO)
    with gr.Row():
        inp = gr.Image(label="Handwriting photo or scan", type="numpy")
        with gr.Column():
            out_md = gr.Markdown()
            out_gal = gr.Gallery(label="Per-line heatmaps", columns=1, height="auto")
    gr.Button("Analyze", variant="primary").click(analyze, inp, [out_md, out_gal])
    gr.Markdown("Made by Ahmad Chahoud, Electronic Systems Engineering, Conestoga College. "
                "Images you upload are processed in memory and not stored.")

if __name__ == "__main__":
    demo.launch()
