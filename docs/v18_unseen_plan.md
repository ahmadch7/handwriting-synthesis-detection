# V18 Task P: a small trial of the decoder idea on open human pages

Written before any decoder or reader of this trial was trained. Code: `scripts/v18_decoder_trial.py`.

**Idea.** Most image tools end with a decoder that enlarges a small hidden picture. If a human page is sent through such a decoder, text, pen and paper stay the same and only the decoder's trace is new. A reader trained on "page against its own copy" cannot learn page style, texts or tools' favourite papers. The question is whether the trace of some decoders teaches it to see others.

**What is done.** Four small autoencoders are trained here from nothing on pages of 60 people. They differ in how they enlarge: nearest, transposed, shuffle, bilinear. A small reader learns "human page against copy" from pages of 100 other people, knowing one or three decoders. It is judged on 80 further people and on the decoders it never saw. Windows are cut at the same places on the page and its copies. Two forms: clean, and after `degrade()`.

**Reading, fixed now.** Number: AUC per page (0.5 = coin flip), mean of two readers.
- The idea survives here if, after `degrade()` and with three decoders known, the WORST unseen decoder reaches 0.80.
- More decoders help if, after `degrade()`, three known decoders give at least 0.05 more on unseen ones than one.
- If the clean form works and the degraded one does not, the trace is too fine for phone photos and web pictures, and the idea is not worth a run on the PC.

**What it cannot show.** These decoders are tiny and blur more than those of FLUX or Stable Diffusion, so they may be easier to see. No picture here is made by an image tool. A pass means "worth one run on the PC", never "it finds AI". A failure is stronger evidence than a pass.

**Changed before any training, for time only:** the readers get 700 steps of 32 windows, each a random 96-pixel part, instead of 1,500 steps of 64 whole windows; the decoders 2,000 steps instead of 2,500. Timed on random noise and on 60 steps of one decoder that was thrown away. The reading stays the same.
