# Handwriting Synthesis & Detection (HWSD)

Two sides of one problem, in one repo:

1. **Generator** — render any text in a person's handwriting style from **one** photo of their writing (one-shot style transfer, diffusion-based).
2. **Detector** — a forensic classifier that tells whether a handwriting image was written by a human or produced by a generator like #1.

The generator exists so the detector has a realistic adversary to train against. Every generator output is tagged with a provenance record so the detector side always has ground truth.

## Status

| Part | State |
|---|---|
| Photo -> clean line image preprocessing | Working (`hwsd.preprocess`) |
| Detector model + training + eval | Working skeleton, needs data (`hwsd.detector`) |
| Generator (One-DM wrapper) | Interface defined, backend integration is Milestone 2 (`hwsd.generator`) |
| Web app (Gradio, two tabs) | Working shell (`app/app.py`) |

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -e ".[dev]"
pytest                            # sanity tests
python app/app.py                 # opens http://127.0.0.1:7860
```

Train the detector once you have data in `data/real/` and `data/fake/`:

```bash
python scripts/train_detector.py --data data --epochs 10 --out checkpoints/detector.pt
```

## Repo layout

```
src/hwsd/
  preprocess/    photo -> deskewed, binarized, cropped text-line images
  generator/     one-shot style generator (wraps One-DM)
  detector/      real-vs-synthetic classifier: model, dataset, train, infer
app/             Gradio UI: "Generate" tab + "Detect" tab
scripts/         CLI entry points (train, build dataset, evaluate)
configs/         YAML configs
docs/PLAN.md     full build plan and milestones
tests/           pytest
```

See [docs/PLAN.md](docs/PLAN.md) for the roadmap.

## References

- Dai et al., *One-DM: One-Shot Diffusion Mimicker for Handwritten Text Generation*, ECCV 2024 — https://github.com/dailenson/One-DM
- Le et al., *CONSTANT: One-Shot Handwriting Generation*, WACV 2026 — https://github.com/duylebkHCM/CONSTANT
- Carrière et al., *Beyond Human Forgeries: Detecting Diffusion-Generated Handwriting*, ICDAR 2023 Workshops
- IAM Handwriting Database — https://fki.tic.heia-fr.ch/databases/iam-handwriting-database
