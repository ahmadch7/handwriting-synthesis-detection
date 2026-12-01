# Licence for the bundled detector weights

`src/hwsd/weights/detector_mix.onnx` (an ONNX export of `detector_mix.pt`) was trained on:
- line images from the **IAM Handwriting Database** (Marti & Bunke, 2002), which may be used for non-commercial research purposes only;
- handwriting generated locally with **One-DM** (MIT licence), decoded with the **Stable Diffusion 1.5 VAE** (CreativeML OpenRAIL-M);
- text rendered with handwriting fonts from **Google Fonts** (SIL Open Font License / Apache 2.0).

Because of the IAM terms, **the weights may be used for non-commercial research and educational purposes only.** If you use them in published work, please cite the IAM database:

> U. Marti and H. Bunke. The IAM-database: An English Sentence Database for Off-line Handwriting Recognition. IJDAR 5, 39–46, 2002.

No IAM images, generated datasets, or third-party model weights are distributed in this repository. The CONSTANT model (used only as an evaluation set) is not redistributed in any form.

The detector's output is a statistical signal, not proof that anyone used AI. Do not use it as the sole basis for an academic-integrity decision.
