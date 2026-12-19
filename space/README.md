---
title: AI Handwriting Detector
emoji: 🔎
colorFrom: gray
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
license: other
---

Detects AI-generated handwriting and shows which strokes drove the decision (Grad-CAM).
ResNet-18 trained on IAM handwriting (non-commercial research use) vs. fakes from several
handwriting generators. Code, results, limitations and the technical report:
https://github.com/ahmadch7/handwriting-synthesis-detection

Non-commercial research and educational use only, following the IAM database terms.
The output is a statistical signal, not proof of misconduct.