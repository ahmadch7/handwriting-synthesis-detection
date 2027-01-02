# V18 Task P, idea 2: does a frozen general network see unseen tools better than our trained reader?

Written January 1, 2027, before the script was run on any page. Code: `scripts/v18_frozen_test.py`, tests: `tests/test_v18_frozen.py`. No AI page of an image tool was measured here; the real test is for the PC.

**Why.** Our reader is trained end to end and learns the tools it is shown. Zhou et al. (arXiv 2602.01738) keep a large network frozen and train only a linear layer. Their own counter-test says where the skill comes from: the same network trained on satellite pictures fails, so it works because its training pictures already held AI pictures. Déjà VAE (arXiv 2611.31036) finds that the middle layers hold traces the last layer has lost. So both are read here.

**Doubt, said first.** These networks know photos. Nobody has shown this on 64-pixel grey handwriting. TextFake (arXiv 2606.01050) found that detectors drop from 86.7% to 51.8% on average when a picture is full of text.

## The test
- Pages: the lists the PC already has (`v18_train.py` format), rows with `what = page`. Older line data is not used. Cutter: V9's with the second try, as today's readers.
- Each page once as it is and once as sent by chat (`recapture`), on both sides. 64-pixel lines are cut into 224-pixel windows, three under each other make one 224 x 224 picture. Nothing is enlarged or squeezed. At most 8 pictures a page.
- Frozen networks: **PE-Core-B16** (Apache-2.0), the main one; DINOv3-S16 (own licence), reported; ResNet-18 from ImageNet, the **control**: same lines, same head, but a network that saw no AI pictures (it was trained on ImageNet only).
- Head: logistic regression on the page's mean features, last layer and middle layer together, strength fixed at C = 0.01. Every source weighs the same inside its side. Nothing is tuned.
- Whole families are left out, one run each. Limit: 1% of the real practice pages, set for each run over as-is pages. An AI page with fewer than 4 lines is missed.

## Reading, fixed now
The number that counts is the **worst left-out source** with at least 20 practice pages, pages as they are, at 1%.
- **Go on** if PE-Core's worst left-out source is at least 10 points above today's readers on the same pages AND at least 5 points above the ResNet-18 control.
- **Wrong** if either fails. Then frozen features are no answer here, and no larger network is tried "to be sure".
- **Only the control clause fails:** the gain comes from the simple head, not from the big network. Then try a linear head on our own reader, nothing bigger.
- **Safety, stronger than the gain:** real practice pages blurred by 1 pixel (on a 1,024-pixel page) may be flagged at most 2 points more often than sharp ones.
- DINOv3 cannot rescue a failed PE-Core. It may only be named for a second test on new pages.

## Limits
One head, one seed for the windows, groups of 24 to 108 pages: one page is 1 to 4 points. The 90% range (people and prompts drawn again 1,000 times) is printed next to every number.

**Added January 2, 2027, before any run with real weights:** the paper's networks are larger (PE at ViT-L size, DINOv3 partly at 7B). A failure here refutes the small versions. By the rule above it is still the end for V18, because nothing larger is planned for the browser.
