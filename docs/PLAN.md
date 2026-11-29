# Build Plan

Hardware assumed: desktop with RTX 2060 (6 GB VRAM), Ryzen 7 5700X, 16 GB RAM. Google Colab (free T4) as backup for anything that runs out of VRAM.

## Core decision: don't train the generator from scratch

Training a one-shot handwriting diffusion model from scratch takes multiple high-end GPUs for days. You don't have that and it isn't where the learning value is. Use a pretrained one-shot model (One-DM, ECCV 2024, or CONSTANT, WACV 2026) as the generator backend and put your own ML work into:

- the preprocessing pipeline (real-world phone/iPad photos are messy; research models expect clean IAM-style crops),
- the detector (you design, train, and evaluate it end to end),
- the evaluation (how well does the detector generalize to a generator it never saw?).

That last question is the part that makes this a real ML project instead of "I ran someone's repo."

## Milestones

### M0 - Setup (1 evening)
- Python 3.11 venv, PyTorch with CUDA 12.x, `pip install -e ".[dev]"`, `pytest` passes.
- Request access to the IAM Handwriting Database (free registration, academic use).

### M1 - Preprocessing (1 week)
`hwsd.preprocess`: photo -> grayscale -> denoise -> adaptive threshold -> deskew -> split into text lines -> crop to tight bounding box -> resize to fixed height (64 px).
- Test on your own iPad/paper photos, not just IAM.
- Done when: 10 of your own photos produce clean line crops with no manual fixing.

### M2 - Generator integration (1-2 weeks)
- Clone One-DM into `third_party/`, download its pretrained weights, get its demo running on the 2060.
- Implement `OneDMBackend.generate()` in `hwsd/generator/onedm.py` so it takes our preprocessed style image + text and returns a PIL image.
- Assemble words into lines/paragraphs (One-DM outputs words; you handle spacing and baseline).
- Every output gets a provenance JSON sidecar (model, seed, timestamp).
- Check One-DM's license before redistributing any weights.

### M3 - Dataset for the detector (1 week)
- Real: IAM line images + your own and classmates' handwriting (with permission).
- Fake: run the generator over IAM writers' style samples with random text. Aim for ~5k real / ~5k fake to start.
- Hold out entire **writers** for the test split, not random images, or the detector memorizes writers and the accuracy number is a lie.

### M4 - Detector v1 (1-2 weeks)
- Baseline: ResNet-18 pretrained on ImageNet, fine-tuned for binary real/fake (already in `hwsd/detector/model.py`).
- Metrics: accuracy, ROC-AUC, and accuracy at a fixed 1% false-positive rate. The FPR number matters most: a detector that flags real students as AI is worse than useless.
- Done when: test AUC reported on held-out writers, confusion matrix and failure examples saved.

### M5 - Generalization study (the resume-worthy part, 2 weeks)
- Train on One-DM fakes, test on fakes from a second generator (CONSTANT or a simple font-based renderer). Report the drop.
- Try fixes: high-frequency/noise-residual input branch, JPEG and phone-photo augmentation, patch-level classifier with voting.
- Write up results in `docs/RESULTS.md` with tables and plots.

### M6 - App + polish (1 week)
- Gradio app: Generate tab (upload style photo + type text) and Detect tab (upload image -> probability + heatmap via Grad-CAM).
- Deploy a demo to Hugging Face Spaces (CPU is fine for the detector).
- README with results table and demo GIF.

## Resume line (once M5 is done)

"Built a one-shot handwriting synthesis pipeline (diffusion, PyTorch) and a forensic CNN detector for AI-generated handwriting; evaluated cross-generator generalization on held-out writers (AUC X.XX, TPR Y% at 1% FPR); deployed as a Gradio web app."

Fill X and Y with real numbers. No numbers = weak line.

## Learning resources
- fast.ai Practical Deep Learning, lessons 1-4 (transfer learning, the core of the detector)
- PyTorch "Training a Classifier" tutorial
- Lilian Weng, "What are Diffusion Models?" (blog) — enough theory to explain One-DM in an interview
- The One-DM paper, Sections 3-4
