# Handwriting Synthesis & Detection (HWSD)

A one-shot handwriting **generator** (writes any text in a person's style from one photo of their handwriting) and a **detector** that tells human handwriting from AI-generated handwriting, with a heatmap showing why.

The generator exists to give the detector a realistic adversary to train against. Every generated sample is labelled and carries a provenance record.

**Try it in your browser:** [ahmadch7.github.io/handwriting-synthesis-detection/demo](https://ahmadch7.github.io/handwriting-synthesis-detection/demo/) (the model runs locally in the page; images are never uploaded).

**Technical report:** [Catching AI-Generated Handwriting: Cross-Generator Generalisation, Shortcuts, and False Alarms on Real Writers](paper/hwsd.pdf) (LaTeX source in [`paper/`](paper/)).

![Detector on a real line and an AI-generated line, with Grad-CAM heatmaps](docs/figures/detect_examples.png)

![Generator output: each STYLE IN line is a real handwriting sample, the lines under it are new text written in that style](docs/figures/generator_samples.png)

## Where it stands
| What you give it | AI caught | Real writing flagged |
|---|---|---|
| Full page, AI tools like the ones it learned from (V9) | 140 / 160 pages | 0 / 2,478 pages |
| Full page, **two blind tests on images from the internet** (V9) | **5 / 148** | 0 / 154 |
| One clean digital line (V1) | 95% One-DM, 74% unseen fonts, 6% VATr++ | 0 / 200 lines |

Fourteen detectors were trained and one more was blended from two of them; two are in use, eleven failed the rules written before their tests, one was the first version, and V10 passed its rule but was held back. The sections below tell that story in order, so "the shipped detector" in the older ones means V1.

## Results

The detector is a ResNet-18 trained on 64 px line images. Train, validation and test use **different writers** (IAM's writer-independent split). The flagging threshold is chosen on validation so that at most 1% of real handwriting is flagged, then applied to test without re-tuning.

| Detector | Test set | AUC | Fakes caught | Real flagged |
|---|---|---|---|---|
| 8 simple image statistics, no CNN (baseline) | One-DM, unseen writers | 0.906 | – | – |
| CNN trained on One-DM fakes | One-DM, unseen writers | 0.9999 | 99.4% | 0.57% |
| CNN trained on One-DM fakes | **unseen generator** (6 held-out handwriting fonts) | 0.879 | **25.7%** | 0.57% |
| CNN trained on One-DM + 7 fonts | One-DM, unseen writers | 0.9999 | 97.6% | 0.0% |
| CNN trained on One-DM + 7 fonts | **unseen generator** (6 held-out fonts) | **0.994** | **80.3%** | **0.0%** |
| CNN trained on One-DM fakes | **unseen diffusion model** (CONSTANT, WACV 2026) | 0.995 | 84.3% | 0.57% |
| CNN trained on One-DM + 7 fonts | **unseen diffusion model** (CONSTANT) | 0.990 | 77.3% | 0.0% |

Out-of-distribution check on the author's own handwriting (356 lines from phone and iPad photos, never used in training): the final detector flagged **0 of 356**. These lines went through the same black-and-white cleanup as full pages, so the correction below applies to them too.

### False alarms on real handwriting from strangers

A detector for teachers is only usable if it almost never accuses a real writer, so the final detector was run, unchanged, on four sets of real handwriting it never saw in training. Each was scored the way the app scores (whole photo -> line split -> 256 px windows), at the same 0.94 threshold. GNHK lines are the exception: they were cut with the dataset's own outlines, not the app's line splitter. Per-model numbers for every table on this page are in `results/all_models.json`.

| Real handwriting (never trained on) | Source | Pages flagged as AI | Lines flagged as AI |
|---|---|---|---|
| GNHK test split: phone photos of notes from Africa, Asia, Europe, N. America | Lee et al. 2021 | 0 / 172 | 1 / 2,068 |
| CVL: scanned pages, 310 writers (texts 1-2 each) | Kleber et al. 2013 | 0 / 620 | 0 / 3,931 |
| IMGUR5K test: photos of handwriting posted to imgur | Krishnan et al. 2021 | 0 / 819 | 2 / 4,821 |
| Friends: tablet ink and phone photos (3 people) | collected with consent | 0 / 12 | 0 / 235 |
| **Total** | | **0 / 1,623** | **3 / 11,055 (0.03%)** |

Two of the three flagged lines are not handwriting lines at all: the line splitter cut an underline and a slice of a giant marker letter out of photos of signs. (Scored this way, sliding windows over the whole line, CONSTANT is caught 69% of the time rather than the 77% in the table above, which used one centre crop per line.)

### Correction: on full pages, the shipped detector catches almost nothing
The catch rates in the first table are for clean single-line images. The false-alarm table is for whole pages, which first go through the black-and-white cleanup (`preprocess_photo`). Those two numbers must not be read together. When 200 test fakes per generator were placed on a white page and scored the way an upload is (`scripts/page_path_eval.py`, `results/page_path.json`):

| Generator | Caught as a line image | Caught on a page |
|---|---|---|
| One-DM | 95% | **0%** |
| Held-out fonts | 74% | **0%** |
| CONSTANT | 71.5% | **0%** |
| VATr++ | 6% | **0%** |

Thresholding alone is enough to do it. The model was trained on grey lines and reads crisp black-and-white ink as human, so part of the reason no real page is flagged is that hardly anything on a page is. This was found when a worksheet typed in Caveat, a font the model was *trained* on, scored 0.06. More font data would not fix it: training and scoring have to use the same kind of image. V6 and V7 (grey photos, below) are attempts at that. V7 catches most fake pages but still flags too many real ones.

Scoring grey pixels and averaging pages with 4 or more lines (`scripts/grey_page_rule.py`, `results/grey_page_rule.json`) caught 25 of 40 One-DM pages, but flagged 3 of 1,324 real pages, so it failed the zero-false-accusation rule and is not used.

The [browser demo](https://ahmadch7.github.io/handwriting-synthesis-detection/demo/) accepts PDFs and reads the file before running the model. When most of a page is typed in a known handwriting font, it reports one of three levels of evidence:

- **Made with an AI tool:** the file's "made with" fields also name one.
- **Likely made by AI or a script:** the lines are also tilted by different fractions of a degree, which scripts add to look human.
- **Typed in a handwriting font:** not handwritten, and nothing shows who typed it.

Anything weaker is only a note and never the verdict: a heading or signature in a handwriting font, a worksheet question on a page with pen strokes, a tool name on a scanned page, or an AI-labelled picture inside a PDF. A code review on Dec 23 found that the first version accused writers in exactly those cases, and that photos above about 16 megapixels were not scored properly on the first try. Both are fixed. An image file that carries the IPTC / Content Credentials label is reported as "Labelled as AI-generated".

This only works on the original file, not on a scan or screenshot, and it cannot tell an AI's script from a person's. It was checked on 4 PDFs typed the normal way and 8 real handwritten PDFs with no false alarms, which is a small test.

**Security.** All libraries are hosted in `demo/vendor` and a Content-Security-Policy blocks the page from contacting any other site, so an uploaded file cannot be sent anywhere. OpenCV.js is patched to run without `eval` (`scripts/patch_opencv_csp.py`).

### V2 experiment: more training data from the same generator did not help
V2 added 1,678 GNHK lines from new writers and 1,678 One-DM fakes in those writers' styles, then re-picked the threshold on validation (`scripts/v2_*.py`, overnight on the 2060).

| | V1 (shipped) | V2, 1% FPR threshold | V2, zero-false-alarm threshold |
|---|---|---|---|
| One-DM caught | 96.1% | **99.7%** | 98.7% |
| Unseen fonts caught | 77.0% | 77.4% | 71.7% |
| CONSTANT caught | 69.4% | 69.1% | **56.6%** |
| Real lines flagged (11,411) | 3 | 9 | 2 |

V2 got better only on the generator it was trained on. Made as strict as V1, it lost 13 points on the unseen diffusion model: more One-DM data made the detector *more* One-DM-specific. Two other fixes were tested and rejected for the same reason: ignoring short lines (fakes are short too, so catch fell 10+ points) and requiring at least three ink blobs per line (removes 2 false alarms but skips up to 5% of joined-up script fakes). V1 stays the shipped model. The way forward is more *kinds* of generator, not more samples from one.

### Fourth generator: VATr++, and two models that did not ship
VATr++ (Vanherle et al., 2024; MIT) is a transformer generator with a GAN-style convolutional decoder: no diffusion, no Stable Diffusion VAE, and it writes whole lines in one pass, so its fakes have no pasted word seams. It was run with the same style images and texts as the One-DM test fakes (`scripts/vatr_driver.py`).

| Test generator (centre crop) | One-DM only | **Shipped (One-DM + fonts)** | V3: + VATr++ | V3b: V3 + resolution augmentation | V3c: V3, sharpness-matched reals |
|---|---|---|---|---|---|
| One-DM | 99.4% | 97.6% | 97.1% | 88.4% | 88.0% |
| Held-out fonts | 25.7% | 80.3% | 93.9% | 75.0% | 71.7% |
| CONSTANT (held out) | 84.3% | 77.3% | 83.3% | 59.0% | 60.0% |
| VATr++ | 40.0% | **14.3%** | 99.9% | 83.7% | 90.1% |
| Real pages flagged (1,623) | - | **0** | 2 | 2 | 8 |
| Real lines flagged (11,411) | - | **3** | 210 | 3 | 177 |

- **The shipped detector mostly misses VATr++** (14%, AUC 0.905). Training on diffusion + fonts did not teach it what a GAN/transformer generator leaves behind.
- **V3 (three generator families) looked better on every generator, then failed on real data:** 188 IMGUR5K lines and one CVL page flagged. VATr++ draws at 32 px and the training fonts are blurred, so two thirds of V3's fakes were softer than real scans and the model learned "blurry = AI". The 8-statistic shortcut audit had no sharpness statistic, so it missed this.
- **V3b fixed the shortcut** by randomly lowering the resolution of real *and* fake lines during training (`--res-aug 0.5`), but lost 9-18 points on One-DM and CONSTANT and still flagged 2 single-line web photos as whole pages.
- **The audit now measures image quality** (sharpness and high-frequency detail, `scripts/shortcut_check.py`). Run on the shipped detector's own training data, sharpness *alone* separates real from fake at AUC 0.80: every kind of fake is softer than scanned IAM lines. The shortcut was there from the start.
- **V3c removed it from the data** (`scripts/build_v3c.py`): each real training line is shrunk and regrown to a sharpness drawn from the fakes, fakes untouched. The audit then reads chance (sharpness AUC 0.506). V3c caught 90% of VATr++ but less of everything else, and flagged 8 real pages: both models trained without the sharpness cue (V3b, V3c) got worse, so part of V3's accuracy was sharpness.
- **Why the shipped model still looks good on real photos:** the app binarises photos, so every real line it scores is crisp ink, which the detector reads as human. The flip side is a risk to test next: a fake that is printed and re-photographed is binarised into crisp ink too.
- **Real print test (the most important limitation).** The 40-line test sheet was printed on a home printer and photographed with a phone. Through the app, **every line scored 0.002 or less: no AI line was caught** (and no real line was flagged). Binarising the photo erases whatever the detector relies on. Scoring the grey pixels of the same lines instead separated them well (7 of 9 fakes caught, 1 of 11 real lines flagged, AUC 0.96, on the 20 lines that could be matched exactly), so the signal survives printing, but the shipped pipeline throws it away. Results: `results/print_test_real.json`.
- **Grey-pixel scoring did not fix it.** An optional grey mode (`Detector.analyze(img, mode="grey")`) and a fifth model (V5, trained on simulated captures kept grey) were tested with thresholds set only on GNHK training photos and a rule fixed in advance. To keep real phone photos unflagged the threshold has to sit between 0.9993 and 1.0000, and then 0-2 of 20 printed fakes are caught. Photographed real handwriting and photographed print-outs of AI handwriting overlap for V1 to V5. Detecting printed fakes needs real photographed training data, not simulation. Results: `results/grey_mode.json`.
- **Printed and re-photographed fakes** (simulated: `scripts/sim_rephoto.py`, 350 lines laid out on pages, then perspective, defocus, uneven light, noise, phone resolution and JPEG). With the app's cleanup applied, the shipped detector catches 0%. (Corrected Dec 22: this line first said the catch rate only halved, 96% -> 68% for One-DM. Between 50% and 84% of those crops had skipped the cleanup, because the app treats short, wide images as ready-made lines.) Scoring the grey photo pixels instead flags 25% of real lines, so that is not a fix.
- **V4 trained on that capture chain** (`--photo-aug 0.5`, both classes): better on the first, mixed version of the simulated photos (AUC 0.73 -> 0.90, One-DM 80%) but 189 IMGUR5K lines and 5 real pages flagged. Binarising the training fakes exposes faint seams between pasted words, which is likely what it learned; VATr++ (no seams) barely moved.
- The rule set before the experiments was "ship only if it catches more without flagging more real writing". None of the nine candidates before V9 (V2, V3, V3b, V3c, V4, V5, V6, V7, V8) did.
- **V6, real photographed training data, did not pass either.** A 20-page kit (`scripts/v6_make_kit.py`, half real and half AI on every page) was printed and photographed with one phone; all 240 lines were recovered. On 4 held-out pages V6 caught 21 of 24 printed AI lines at its validation threshold and flagged 2 of 24 real ones (AUC 0.96, V1 0.90; lines cut at their known position). That threshold is slightly optimistic: validation pages 15-16 reuse text lines from the training pages, printed again. The held-out test pages share nothing with training. Scored through the app's own line finding instead, V6 caught 17 of 24 and flagged 1 (`results/kit_app_path.json`). At the threshold that keeps other people's phone photos safe, it caught 1 of 24 and still flagged 21 of 13,418 real lines and 1 page. A whole-page average failed as well (2 of 1,324 real pages flagged). Both rules were fixed before the results: `results/v6_photo.json`, `results/grey_page_rule_v6.json`. The likely gap is real pen writing photographed by many people, which V6 never saw in training.
- **V7, the same plus photographed pen writing from strangers, is the best model so far and still did not pass.** It adds 1,392 real lines from half of GNHK's training photos, cut out by the app's own line finder, and as many extra fakes (`scripts/v7_build.py`). The other half of those photos only set the thresholds. Both rules were fixed before training.

| Grey scoring, threshold set on GNHK training photos | V1 | V6 | V7 |
|---|---|---|---|
| Threshold needed to protect real phone photos | 0.99995 | 0.99998 | **0.910** |
| Printed kit fakes caught there (24 lines, exact crops) | 1 | 1 | **15** |
| Real lines flagged (13,416) | 15 | 21 | 34 |
| Real pages flagged (1,657) | 0 | 1 | 1 |
| *Whole-page rule:* fake pages caught (160) | 54 | 35 | **153** |
| *Whole-page rule:* real pages flagged (1,324) | 3 | 2 | **23** |

  Real lines from other people's phone photos scoring above 0.5 fell from 22-25% (V6) to about 2%, so the missing data was the right guess. What fails now is transfer: 22 of the 23 wrongly flagged pages are CVL scans and IMGUR5K web photos, and the threshold was set on GNHK phone photos only. Raising it after seeing those results would be tuning on the test set, so it was not done. The kit result also shrinks when the app has to find the lines itself: 8 of 24 caught, 0 of 24 real flagged. Results: `results/v7_photo.json`, `results/grey_page_rule_v7.json`, `results/grey_table.json`, `results/kit_app_path.json`. The next model needs scans and web photos in both training and calibration, and a new real test set, because these ones have now judged ten models.

### V8: close, but one real writer flagged
V8 fixes both weak points of V7. Every training line, real or fake, is laid out on a page and cut out again by the app's own page code, so "neatly cropped" no longer means AI. Phone photos, scans (CVL) and web photos (IMGUR5K) are used for training and, on separate pages and writers, for the threshold. The rule was committed before training (`scripts/v8_eval.py`). It also has a **new real test set that no earlier model had seen**: phone-scanned lab reports from 65 engineering students, 200 exam essays and 90 school notebook pages.

| Whole pages, same path and same calibration pages | V7 | V8 |
|---|---|---|
| New real pages flagged (students) | 0 / 488 | **0 / 488** |
| Older real pages flagged | 0 / 1,301 | **1 / 1,301** |
| AI pages caught, clean | 27 / 160 | **110 / 160** |
| AI pages caught, simulated phone photo | 18 / 160 | **103 / 160** |
| of the clean ones: One-DM, unseen fonts, CONSTANT, VATr++ (40 each) | 25, 2, 0, 0 | 40, 30, **1**, 39 |

**It fails the rule and is not shipped.** The rule allows no real page to be flagged, and one was: a photo of someone's calligraphy practice. Regular, flowing penmanship is what V8 confuses with AI; the highest calibration pages are the same kind. It also misses CONSTANT, the diffusion model it never trained on, and by line it caught only 5 of 24 printed kit fakes. The phone photos of AI pages are simulated with the same kind of effects as in training, so that row is weak evidence. Results: `results/v8_pages.json`.

### V9: passed the page rule, now used for full pages
V9 adds a fourth trained-on generator (DiffBrush), more web photos, and lines whose neighbours touch them, in both classes. The rule is V8's, word for word, committed before training. The real test pages are V8's plus 689 judged pages that no model had seen.

| Whole pages, same calibration pages for both | V8 | **V9** |
|---|---|---|
| Real pages flagged | 0 / 2,478 | **0 / 2,478** |
| AI pages caught, clean | 70 / 160 | **140 / 160** |
| AI pages caught, simulated phone photo | 67 / 160 | **134 / 160** |
| of V9's clean ones: One-DM, unseen fonts, CONSTANT (never trained on), VATr++ | | 40, 34, 26, 40 of 40 |
| Emuru, a newer generator never trained on | | **0 / 40** |

The margin is narrow: the highest real page scored 0.631 and the threshold is 0.673. Pages with fewer than 4 readable lines get no verdict and are not in these counts. (V8 flags nobody here because the larger calibration set raises its threshold from its own test, which also costs it AI pages.) V9 failed the separate rule for single lines (28 of 29,520 real lines flagged, 9 of 24 printed fakes caught), so V1 still judges clean digital lines. Results: `results/v9_pages.json`.

### Blind internet test: most AI handwriting out there is still missed
One agent collected 121 images from the internet and wrote down the answers; a second agent, without the answers, ran the frozen models. The answer key's hash was committed before scoring ([protocol and log](docs/blind_test.md)).

| 62 real and 59 AI images | V1 | V9 |
|---|---|---|
| AI images flagged | 0 / 59 | **5 / 59** |
| Real images flagged | 0 / 62 | **0 / 62** |

This is the number to remember. V9 recognises the kinds of generators it was trained on. It caught **none** of the images made with GPT, Gemini (Nano Banana) or Qwen image models and none from pen-stroke models such as OpenHand-Synth. For 43 of the 121 images it gave no verdict: 20 show a single line, which the page model does not judge, and on 23 pages or blocks it found fewer than 4 lines. It ships because it is better than V1 on pages and accused nobody, and the demo shows these numbers next to every result.

### V10: passed its rule, and still not shipped
V10 was built from the weak points of the blind test. Rule, data split and the test scripts were committed before training (`scripts/v10_eval.py`).

- **Blur check (January 1, 2027).** A flag on a page with soft strokes is withheld: the demo and the package say "Too blurred to judge" and ask for a sharper photo. Without it V9 flagged real writers when the picture was a little out of focus: on letter pages of 474 adults (CSAFE) no sharp scan, but 32 of 282 pages blurred by 0.7 pixels (of a 1,024-pixel page) and 33 of 106 blurred by 1 pixel. With it 4 and 0 are left, and every other answer stays as it was. The price: on practice pages it keeps 95% of the AI pages V9 catches. The blur was made by a program; shaky phone photos have not been counted.
- **Line finder.** Pages with fewer than 4 lines, or tilted more than 10 degrees, get a second try that handles faint pencil, crowded lines and tilted sheets. On 57 calibration pages of notes that V9 could not read, it reads 53. Pages that already worked are read exactly as before.
- **New AI data.** 72 pages from image models (Flux, GPT-image, Seedream, Qwen-Image) and lines from two pen-stroke generators. Google's image models were kept for testing only.
- **New real data.** 498 more pages, and tablet handwriting of 118 real writers drawn by the same renderer as the pen-stroke fakes, so that clean digital ink is not a sign of AI.

| Same pages, same calibration for both | V9 | **V10** |
|---|---|---|
| Real pages flagged | 0 / 3,641 | **0 / 3,641** |
| Highest real page / threshold | 0.631 / 0.733 | 0.589 / 0.674 |
| AI pages caught, clean | 128 / 160 | **134 / 160** |
| AI pages caught, simulated phone photo | 123 / 160 | **127 / 160** |
| Pen strokes from an unseen generator, clean / photo | 0 / 0 of 40 | **11 / 20 of 40** |
| Google image-model pages (never trained on) | 0 / 38 | **1 / 38** |

It passes the rule, but the goal of catching half of the Google pages was missed by far. V9's AI counts are lower than in its own section because the larger calibration set raises its threshold.

**Why V9 stays online.** After V10 had passed, I checked something the rule does not cover: ordinary printed pages. V10 calls **12 of 50** common computer fonts "AI handwriting", V9 calls none of them that (`scripts/printed_text_check.py`, `results/printed_text.json`). A teacher who scans a typed worksheet would get a wrong answer, and the gain below is too small to pay for that. The next rule includes printed pages. Results: `results/v10_pages.json`.

### Second blind internet test
New images, a new collector, a different tester, key fingerprint committed before training ([log](docs/blind_test.md)).

| 92 real and 89 AI images | V9 (online) | **V10** |
|---|---|---|
| AI images flagged | 0 / 89 | **5 / 89** |
| Real images flagged | 0 / 92 | **0 / 92** |
| How well scores separate the two (AUC, 0.5 = chance) | 0.55 | **0.88** |
| The same, only sources with no link to V10's training | 0.66 | **0.87** |

**All 5 catches come from websites that also gave V10 training or calibration pages. On the unlinked sources it caught 0 of 29.** V10 sees a difference between real and AI pages it never saw before, but the threshold that keeps every real writer safe is still too high to act on it. For comparison, an AI agent judging 40 of the images by eye got 39 right.

### V11 and V12: printed text solved, still not shipped
V11 starts from V10 and learns two new things: printed text is "not AI handwriting" (339 pages in computer fonts, 332 real printed or odd pages), and what more AI tools look like (113 new pages, only 45 of them from image models such as ChatGPT and Gemini). The rule now also asks for printed pages and for real handwriting in Arabic, Russian and Bengali. It was committed before training, after a code review by a separate agent found, among other things, the same font design in training and test. (`scripts/v11_build.py`, `scripts/v11_eval.py`)

V11 failed: it became suspicious of neat, clean student writing. V10 has the opposite fault, so V12 averages the weights of the two (60% V11). The mix was chosen on calibration and validation pages only, by a recipe committed beforehand (`scripts/v12_mix.py`).

| Same pages, same calibration for all | V9 (online) | V10 | V11 | **V12** | Rule |
|---|---|---|---|---|---|
| Real handwritten pages flagged, of 3,727 | 0 | 0 | 1 | **1** | 0 |
| Printed and odd pages flagged, of 602 | 1 | 0 | 0 | **0** | at most 3 |
| AI pages caught, clean, of 160 | 71 | 56 | 73 | **113** | 130 |
| AI pages caught, simulated phone photo, of 160 | 71 | 56 | 70 | **107** | 124 |
| Image-model pages from sources not in training, of 44 | 0 | 0 | 1 | **2** | 9 |

**V12 fails and V9 stays online.** The flagged page is a German student's page in clean black pen (0.746, limit 0.744). A near miss on that page changes nothing, because the last three rows fail too. No further mix was tried: picking one until the same test passes would only fit the test.

The counts of V9 and V10 are low here because each model's threshold comes from its own highest calibration page, and for both that page is now a computer font. At the threshold it is online with, V9 flags 3 of 369 pages in computer fonts (Orbitron, Sulphur Point, Manjari), 0 of 490 real printed pages and 0 of 182 real pages in other scripts.

What is worth keeping: a model that no longer confuses print with handwriting, and signs that image models can be told apart. On 30 ChatGPT and Google pages the AUC is 0.95 for V12 and 0.44 for V9. Of 4 pages made with the same prompt as six training pages, V12 catches 3. Results: `results/v11_pages.json`, `results/v12_pages.json`, `results/v12_choice.json`.

### Next: V13
1. **Neat, clean real writing** in the training data. That is what V11 and V12 get wrong.
2. **More pages from ChatGPT and Gemini.** Of about 440 collected pictures most were chalkboards, drawings or in scripts the real training pages do not cover; only 45 image-model pages were usable.
3. **The third blind test.** It was started but judged nothing, so it is still fresh for the next model that passes a rule.

### Correction: photos of a single real line were wrongly flagged
The table at the top says 0% of real lines are flagged. That holds for clean digital lines. A code review on Dec 24 asked what happens when someone photographs a page and crops out one line. Such an image skips the black-and-white cleanup, and the shipped detector flagged **98 of 5,675** lines cropped that way from real pages (44 of 798 from exam essays; some of those crops are printed question text). The model learned lines on pure white paper, and every flagged photo but two had grey paper. The demo, the package and the Claude skill now give no verdict on a single line unless its paper is pure white. That leaves 2 of 5,675 and loses none of the AI test lines (`scripts/line_crop_check.py`; the crops are drawn at random, and a second draw gave 100 before and 2 after).

![Fakes caught per generator](docs/figures/catch_by_generator.png)

### What the numbers say
1. **Catching fakes from the generator you trained on is the easy part.** A logistic regression on 8 image statistics already reaches AUC 0.906 on One-DM fakes.
2. **A detector trained on one generator learns that generator's fingerprint.** On fakes from a generator it never saw, detection fell from 99% to 26%.
3. **Training on two different generator families mostly fixes this.** Unseen-generator detection rose to 80% with zero false positives (AUC 0.879 → 0.994).
4. **"Unseen" depends on how different the generator is.** The One-DM-only detector still caught 84% of fakes from CONSTANT, a newer diffusion model it never saw, but only 26% of font fakes. The likely reason: One-DM and CONSTANT both decode their images with the same Stable Diffusion VAE, so they share a fingerprint, while fonts don't use a VAE at all. Mixed training trades a little of that diffusion-specific sensitivity (84% → 77%) for zero false positives and robustness to non-diffusion fakes.

## Method

**Generator.** [One-DM](https://github.com/dailenson/One-DM) (ECCV 2024), a latent diffusion model conditioned on one style image, its high-frequency (Laplacian) edge map, and the target text as glyph images. It runs locally on an RTX 2060: about 1.8 s per word and 1.7 GB of GPU memory. Engineering added in this repo:
- **Photo cleanup** (`hwsd.preprocess`). Turns phone and iPad photos into clean line crops: evens out lighting, removes ruled lines and iPad grids by morphological opening, detects spiral-binding holes, deskews using a projection-profile search, and splits lines.
- **Edge map.** One-DM ships its edge maps precomputed without saying how. The recipe used here (Laplacian, then Otsu threshold) was reverse-engineered and overlaps the originals by 97–99.7%.
- **Ink matching.** The style ink is remapped to IAM's grey level. Clean black ink is outside what the model was trained on.
- **Paper whitening.** Each generated word's paper is whitened so pasted words don't sit in visible grey boxes.

**Dataset (`scripts/build_fakes.py`).** 3,000 real/fake pairs: 2,000 train, 300 validation, 700 test. Each fake copies the style of a real writer from the *same* split, so the test fakes imitate writers the detector never saw.

**Shortcut audit (`scripts/shortcut_check.py`).** Before training, a logistic regression on 8 simple statistics (width, brightness, ink amount, paper whiteness and so on) checked whether the data gave the answer away. The first version did: **AUC 0.98**. Generated text filled more of the image height and used heavier ink. Fixes applied to real and fake alike:
- paper whitening on both classes;
- random word gaps and baseline jitter;
- word counts matched between real and fake;
- text-height normalisation;
- random stroke-width changes during training, so a heavy pen isn't treated as evidence of AI.

**Detector (`hwsd.detector`).**
- **Model:** ImageNet ResNet-18 with the first convolution collapsed to one grey channel.
- **Training:** AdamW, cosine learning-rate schedule, mixed precision, 12 epochs (about 5 minutes on the 2060).
- **Inference:** 256 px windows overlapping by 50%, averaged per line.
- **Explanation:** a Grad-CAM heatmap from the last convolutional block.

**Third generator: CONSTANT (`scripts/constant_driver.py`, `scripts/build_constant_set.py`).** A newer one-shot diffusion model (Le et al., WACV 2026). It runs in its own Python 3.10 environment and is used only as an unseen test set. Each CONSTANT fake reuses the *same* style image and text as the matching One-DM test fake, so the generator is the only thing that changes. Its English vocabulary is letters only, with at most 10 characters per word, so punctuation is dropped and longer words are left out. Three fixes were needed to run the released code on Windows: the VAE path, a trailing newline in the vocabulary file, and `eval()` returning None.

**Second generator (`scripts/build_font_fakes.py`).** 13 handwriting fonts from Google Fonts (OFL/Apache licences), each rendered to look scanned: grey ink, blur, rotation, uneven baselines and random gaps. They're split into a training group (7) and a test-only group (6).

## Limitations
- **Almost all AI handwriting on the internet is missed:** 5 of 148 images caught in two blind tests, none from ChatGPT, Gemini or Qwen image models. A low score means nothing.
- **Generator quality.** One-DM misspells some words and garbles long ones (e.g. "handwriting"), and the copied style is only a moderate likeness of the writer.
- **Possible word-seam signal.** Grad-CAM on generated lines sometimes focuses on the joins between generated words. VATr++ writes whole lines with no seams and, once trained on, is caught 99.9% of the time, so seams are not the main signal, but whole-line *diffusion* fakes (DiffBrush) have only been tested after training on them.
- **Photos of one line are not judged** (see the correction above).
- **Trade-off.** The validation-chosen threshold is cautious (0.94 for the final model). It flags no real writing but lets some fakes through: 5 of 8 fakes in the author's style were caught.
- **Test generators.** Four generator families were tested: two diffusion models that share the Stable Diffusion VAE, fonts, and VATr++ (GAN/transformer). **The line model (V1) catches only 14% of VATr++ fakes.** Pen-plotter / robot-written fakes are untested.
- **Shared assembly.** CONSTANT and One-DM words were pasted into lines by the same code, so any artifact from that step is shared by both. This could inflate the CONSTANT result.
- **Printing and scanning.** V9 catches simulated phone photos of AI pages, but on real photos of a printed kit it caught 9 of 24 lines. Real printed pages are barely tested.
- **Line splitting on non-note photos.** Photos of signs or huge marker text can be cut into fragments (an underline, half a letter) that the classifier scores as AI. Pages are averaged over all lines, so no whole page was flagged, but single-line flags on such photos should be ignored.

## Public demo
**Browser demo (`demo/index.html`, GitHub Pages).** The same ONNX models and the same preprocessing, ported to JavaScript (OpenCV.js + onnxruntime-web), run entirely in the visitor's browser, so handwriting is never uploaded. On 15 test images its line scores match the Python package to within 0.006, with identical line splits and verdicts. A Gradio version for Hugging Face Spaces is in `space/` (Gradio Spaces now need a paid plan). The generator is left out of every public demo on purpose. Licences:
- **IAM:** non-commercial research use, so the demo is non-commercial and ships no IAM images.
- **One-DM:** MIT.
- **Stable Diffusion VAE:** CreativeML OpenRAIL-M.
- **Fonts:** OFL/Apache.
- **CONSTANT:** no licence file in its repo, so it's used locally for evaluation only and nothing from it is redistributed.
- **VATr++:** MIT; used locally for evaluation and the V3 experiments.

## Responsible use
The detector's output is a statistical signal, not proof. The app says so, and the threshold favours missing a fake over accusing an honest writer. The generator is meant for research and for training detectors. Its outputs are labelled as AI-generated and saved with a provenance record.

## Use it

**In Claude (easiest).** Add the skill in [`skill/ai-handwriting-detector/SKILL.md`](skill/ai-handwriting-detector/SKILL.md) to Claude, then attach a photo of handwriting and ask "is this AI-generated?". Claude installs the detector, runs it, and returns the verdict, the score and heatmaps, with the caveats.

**From the command line** (CPU only, no PyTorch: the package runs the detector on onnxruntime and installs in about 10 seconds; the weights ship inside it):
```bash
pip install "hwsd @ git+https://github.com/ahmadch7/handwriting-synthesis-detection"
hwsd-detect photo.jpg                         # verdict + score
hwsd-detect photo.jpg --json --heatmap-dir out  # JSON + Grad-CAM heatmaps per line
```

**As a web app:** see "Run it" below (`python app/app.py`).

## Run it

```bash
python -m venv .venv && .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[dev,gen]"
pytest
python app/app.py            # http://127.0.0.1:7860 (Detect + Generate tabs)
```

Rebuilding the experiments (needs One-DM in `third_party/` via `SETUP_M2.bat`, and IAM via `scripts/download_iam.py`):

```bash
python scripts/build_fakes.py --train 2000 --val 300 --test 700   # ~5 h on an RTX 2060
python scripts/shortcut_check.py --data data/m3 --normalize
python scripts/train_detector.py --data data/m3 --epochs 12
python scripts/build_mix.py
python scripts/train_detector.py --data data/m5_mix --epochs 12 --out checkpoints/detector_mix.pt --metrics-out outputs/m5/mix_metrics.json
python scripts/eval_detector.py --data data/m5_fontB --name mix_on_fontB --ckpt checkpoints/detector_mix.pt --m4-metrics outputs/m5/mix_metrics.json
```

## Layout
```
src/hwsd/preprocess/   photo -> clean 64 px line crops
src/hwsd/generator/    One-DM backend, line assembly, provenance
src/hwsd/detector/     model, dataset (+ shortcut fixes), training, inference + Grad-CAM
app/app.py             Gradio demo
scripts/               dataset building, shortcut audit, training, evaluation
docs/PLAN.md           original milestone plan
```

## Licence
Code: [MIT](LICENSE). Bundled detector weights: non-commercial research and educational use only, following the IAM database terms. See [MODEL_LICENSE.md](MODEL_LICENSE.md).

## References
- Kotani, Tellex & Tompkin, *Generating Handwriting via Decoupled Style Descriptors* (BRUSH dataset), ECCV 2020.
- Dai et al., *One-DM: One-Shot Diffusion Mimicker for Handwritten Text Generation*, ECCV 2024.
- Le, Pham, Vo, Mai & Tran, *CONSTANT: Towards High-Quality One-Shot Handwriting Generation with Patch Contrastive Enhancement and Style-Aware Quantization*, WACV 2026. Code: github.com/duylebkHCM/CONSTANT.
- Carrière et al., *Beyond Human Forgeries: An Investigation into Detecting Diffusion-Generated Handwriting*, ICDAR 2023 Workshops.
- Marti & Bunke, *The IAM-database*, IJDAR 2002 (line images via Teklia/IAM-line).
- Selvaraju et al., *Grad-CAM*, ICCV 2017.
- Vanherle, Pippi, Cascianelli, Michiels, Van Reeth & Cucchiara, *VATr++: Choose Your Words Wisely for Handwritten Text Generation*, arXiv:2402.10798, 2024.
- Lee, Chung & Lee, *GNHK: A Dataset for English Handwriting in the Wild*, ICDAR 2021 (CC BY 4.0).
- Kleber, Fiel, Diem & Sablatnig, *CVL-DataBase*, ICDAR 2013 (CC BY-NC 4.0).
- Krishnan et al., *TextStyleBrush* / IMGUR5K handwriting dataset, 2021 (CC BY-NC 4.0).
- Dinesh K. P., *A Multi-Session Smartphone-Scanned Handwriting Corpus for Open-Set Writer Identification*, Mendeley Data, 2026, doi:10.17632/cz8xsdyt22.1 (CC BY-NC 4.0).
- Aladdin et al., *EWCCE-DATA: English Writing Corpus Collection and Evaluation*, Mendeley Data, 2026, doi:10.17632/cd874w6g5k.1 (CC BY 4.0).
- Dai et al., *Beyond Isolated Words: Diffusion Brush for Handwritten Text-Line Generation* (DiffBrush), ICCV 2025.
- Pippi et al., *Zero-Shot Styled Text Image Generation, but Make It Autoregressive* (Emuru), CVPR 2025.
- Sber AI, *School Notebooks Dataset (EN)*, Hugging Face (MIT).
