# Blind internet test (protocol, written Dec 24, 2026, before any image was collected or scored)

Question: how do the shipped detector (V1, black-and-white page path and clean-line path) and V9 do on handwriting picked from the internet by someone else?

1. **Collector** (an AI agent) gathers images and never sees a detector score. Real: photos or scans of handwriting by people. AI: images made by handwriting generators, image models or text-to-handwriting tools. It draws items at random from each source instead of choosing them, skips anything used for training or testing in this repo, and records source, licence and why the label is believed.
2. Files get random names in `data/blind/items`. The answers go to `data/blind_key/key.csv`, and its SHA-256 is recorded before scoring.
3. **Tester** (a second agent) gets only the items. It is not told how many are AI, and it never opens the key. It runs the frozen models and writes one row per image.
4. Verdicts and answers are joined afterwards. V9's threshold is the one from its own calibration and is not changed.
5. Everything is reported: wrong verdicts in both directions, and images the tools refuse to judge. No image is removed after scoring. If a label turns out to be wrong, both results are given.

Limits: the set is small and depends on what is findable. Images stay on Ahmad's PC and are not republished.

## Log
- Dec 24, 2026: 121 images collected (62 real, 59 AI). SHA-256 of `key.csv`, recorded before scoring: `12f436690a8ae900812e27d64e8ad362813d3d1e34ee65f18ed325dd70df0996`. V9 was already trained and its thresholds fixed (`results/v9_pages.json`).
- Dec 24, 2026, result. Verdicts were locked (SHA-256 starting `53110704`) before the key was opened. `results/blind_test.json` has the counts per source.

| | V1, the detector that was online | V9 |
|---|---|---|
| AI images flagged | 0 of 59 | 5 of 59 (31 missed, 23 no verdict) |
| Real images flagged | 0 of 62 | 0 of 62 (42 no evidence, 20 no verdict) |
| AUC over all scored images | 0.49 | 0.73 |

V9 caught 2 of 5 Handwriting-Transformers images and 3 of 7 multi-line images the collector made with HiGAN+ and ink-diffusion. It missed every GPT-image, Nano Banana, Qwen, OpenHand-Synth, HandwritingAgent and Graves RNN image. The highest real score was 0.537, against a threshold of 0.673.

The released package (0.5.0, default settings) was then run on the same images: same result, 5 of 59 and 0 of 62, no page verdict changed (`scripts/shipped_check.py`, `results/shipped_check.json`).

**This set is now used up.** It may not train or tune any later model, and a later model needs a fresh blind set.

# Second blind internet test (for V10)

Same protocol, new images, a different collector. The first set is not used again.

- Dec 24, 2026: 181 images collected (92 real, 89 AI, from 41 sources). SHA-256 of `key.csv`, recorded before V10 was trained and before any scoring: `06761dfd9435840bbecf15398440eaecf5bc0f66e5d8e93e10864990e03d6feb`. The collector never saw the training folders; the training side knows only these counts. Training pages that look like a blind image are removed by a script that prints only how many.
- Known limit, from the collector: many AI items are staged desk photos and most real items are plain scans, so the scene could give the answer away. The detector sees only cut-out lines, not the scene.

- Dec 24, 2026, result. V10 had passed its own rule before the test. The tester ran the frozen models without the key; verdicts locked with SHA-256 `0438dc78e7d2287e743ca31f5d8e4899a31d3f6aa0f4d647ce35164cbc37f7be`, then joined once. `results/blind_test2.json` has the counts per tool and source.

| | V9, online | V10 |
|---|---|---|
| AI images flagged | 0 of 89 (52 missed, 37 no verdict) | 5 of 89 (55 missed, 29 no verdict) |
| Real images flagged | 0 of 92 (13 no verdict) | 0 of 92 (8 no verdict) |
| AUC, 130 pages both could read | 0.55 (95% interval 0.43 to 0.65) | 0.88 (0.81 to 0.93) |
| AUC, 79 pages from unlinked sources | 0.66 (0.53 to 0.80) | 0.87 (0.79 to 0.93) |

V10 caught 3 of 10 images from ChatGPT's own pages and 2 of 12 from one Nano Banana site. **Not independent:** the collectors worked separately, so several sources ended up on both sides (other pictures; look-alikes were removed from training by script). All 5 catches are from such sources. From unlinked sources V10 caught 0 of 29 AI images and flagged 0 of 58 real ones. The tester also judged 40 images by eye before scoring: 19 of 20 AI and 20 of 20 real correct.

V10 is not online: a later check showed that it calls 12 of 50 printed computer fonts AI handwriting.

**This set is now used up too.**

# Third blind internet test (not run yet)
Same protocol, plus a group of pages without handwriting. Collection started on Dec 24, 2026 for V11 and is not finished; no key has been frozen and no model has scored it. V11 and V12 failed their own rules first, so the set is kept for the next model that passes one (`scripts/blind_test3.py`).
