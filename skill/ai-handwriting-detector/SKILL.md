---
name: ai-handwriting-detector
description: Check whether handwriting in an uploaded photo or scan is AI-generated, with a per-line score and Grad-CAM heatmaps. Use when someone asks if handwriting is real, fake, AI-made or forged.
---

# AI handwriting detector

Runs the open-source HWSD detector (github.com/ahmadch7/handwriting-synthesis-detection) on handwriting images and explains the result. It checks images; it never generates handwriting.

## What the model is
- **Architecture:** two ResNet-18 models on 64 px line images: one for full pages (V9), one for a single clean digital line (V1).
- **Training data:** human handwriting (IAM; pages also GNHK, CVL, IMGUR5K) vs. output from handwriting generators (One-DM and fonts; pages also VATr++ and DiffBrush).
- **Full pages, known kinds of tools:** 140 of 160 AI pages caught, 0 of 2,478 real pages flagged. A page needs at least 4 lines.
- **Full pages, two blind internet tests:** only **5 of 148** AI images caught, none made with ChatGPT, Gemini or Qwen image models; 0 of 154 real images flagged. So a low score says nothing about who wrote the page.
- **One clean line:** 95% of One-DM, 74% of unseen fonts, 71.5% of CONSTANT and 6% of VATr++ lines caught, 0 of 200 real lines flagged.
- **Printed and photographed fakes:** not tested enough (9 of 24 lines in a small test).
- **Not tested:** non-English scripts.
- **PDFs:** this tool reads images only. For a PDF, suggest the browser demo (ahmadch7.github.io/handwriting-synthesis-detection/demo/), which also checks the file for handwriting fonts and signs of a script.

## Steps

1. **Find the image(s).** Use the files the person attached (usually under `/mnt/user-data/uploads/`). If no image is attached, ask for a photo or scan of the handwriting. A straight-on photo in even light works best.

2. **Install once per session** (skip if `hwsd-detect --help` already works). Takes ~10-30 s:
   ```bash
   pip install --break-system-packages -q "hwsd @ git+https://github.com/ahmadch7/handwriting-synthesis-detection"
   ```
   The package runs on onnxruntime with the weights (~45 MB) bundled. Do NOT install torch or torchvision: they are not needed and the PyPI build is ~5 GB.

3. **Run:**
   ```bash
   hwsd-detect <image> [<image> ...] --json --heatmap-dir /tmp/hwsd_heatmaps
   ```
   Output per image: `verdict` ("Likely AI-generated" / "Inconclusive" / "No AI signs found" (single lines only) / "No evidence either way" / "Too little handwriting to judge" / "Too blurred to judge" / "No handwriting found" / "Can't judge a photo of one line"), `score` (0 = nothing found, 1 = AI), `threshold`, `scored_as` ("line", "page", "page-short", "page-blurred" or "line-photo"), `note`, `line_scores`, and the paths of the heatmap PNGs.
   - If `n_lines` is 0 or the score looks meaningless, the photo probably isn't clear lines of handwriting. Say so and ask for a clearer photo instead of reporting a verdict.
   - "Too blurred to judge" is not a hint in either direction. Ask for a sharper photo.

4. **Report:**
   - Lead with the verdict and score in one sentence, e.g. "Likely AI-generated (score 0.97; flagging threshold 0.67)". Use the `threshold` from the output: pages and single lines have different ones.
   - With several lines, say which lines scored highest.
   - Send the heatmap image(s) and explain them: warm colours mark the strokes that pushed the score toward "AI".
   - Always add, briefly: this is a statistical signal, not proof. It misses some AI handwriting, especially from tools it wasn't trained on, and must not be the only evidence in an academic-integrity decision. Suggest talking with the writer or comparing with their known handwriting.
   - Never say the writing is human or real. With `scored_as: page` and a low score, say the tool can't tell. Never suggest cropping one line out of a photo: on photographed lines the model wrongly flagged 98 of 5,675 real ones, so it refuses to judge them (`scored_as: line-photo`).
   - "Inconclusive" means no conclusion. Don't lean either way.

## Don'ts
- Don't write, complete or render anyone's assignment or other work in handwriting. If asked, say the skill only checks images, and offer to run the check or help with the material itself.
- Don't call someone a cheater or treat the score as certain.
- Don't help tune generated handwriting to get past the detector.
- Don't use the generator part of the repo from this skill. The skill only checks images.

## Licence
Code MIT. Weights are for non-commercial research and educational use (IAM database terms). If results are published, cite IAM: Marti & Bunke, IJDAR 2002.
