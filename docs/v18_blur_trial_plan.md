# Task Y (24): does random blur cure "soft means AI", what does it cost, and does it open a door? Rules before the first reader

**DRAFT, NOT IN FORCE. Paused on the owner's word. No reader has been trained.**

January 1, 2027. Script: `scripts/v18_blur_trial.py`. Open scans (CSAFE), processor only, no outside weights, no private page. It picks an arm for ONE test on the PC; it proves nothing about V18.

**Pages.** 415 writers who trained no decoder: 120 to train, 95 for the limit, 200 to judge. Of each person, on the same sheet of paper: the written page, a decoder copy (one of my four small decoders), and a page put together from their own single letters. Each as a scan and as a phone photo (`photo()`, the same desk, light and camera for the three). People without enough separate letters drop out of all three.

**The mistake, built like the real one.** Artificial training pages are softened before they are photographed until their lines have the spread of the PC's FLUX.1 lines: softest tenth 0.08, median 0.30 (`stroke_sharpness`). (To be filled in: the calibration was stopped before it gave a number.) Test pages are not softened: like web FLUX and Qwen, they are sharp until the grid blurs them.

**Readers.** The real training script with a small network (86,000 numbers, from random), 3,000 steps of 32, `--balance family`. Every arm holds today's recipe: resolution loss 3 in 10 on both sides, photo simulation 3 in 10, average of the weights. Same pages, steps and three seeds.

| Arm | |
|---|---|
| control | artificial pages as sharp as they came: no mistake built in |
| today | the mistake, nothing done |
| few pages | H3: as today, but 119 artificial pages, each line drawn about 18 times instead of 4 to 5 |
| stronger loss | H1: as today, resolution loss down to 20 to 80% of the size (today 40 to 80%), 6 lines in 10 (today 3), both sides |
| real | human lines from pages blurred by 0 to 1.2 pixels |
| both | both sides, the same draw |
| match | as both; then in each batch every artificial line is paired with a human line of the same kind (scan with scan, photo with photo), after all treatment except contrast and grain, and the sharper of the two is softened until both are equal |

Today, real, both and match once more **without pasted letters in training**: does the cure only work against the kind it has seen?

**Judged** on a grid: 0, 0.4, 0.7, 1 and 2 pixels (of a 1,024-pixel page) x raw, as sent by chat, JPEG 75; human scans and photos apart. In percent of the pages with an answer (at least 4 lines); pages without one are counted apart. Limit: 5% of the unblurred human pages of the 95 other people. The limit from a mix of blurs is only reported.

**Rules**, pages as sent by chat, mean over the seeds, both artificial kinds averaged; 90% ranges over people are printed beside them.
- *Mistake there:* today flags at least 15% of human pages at 1 px. If not: the stronger form (9 in 10 artificial pages blurred by 0.4 to 1.2 px, 1 in 10 human ones), once. If that fails too: stop.
- *Cured:* at 1 px at most 8% flagged, at 2 px at most 10%. Fewer than 30 answered pages at 2 px: that part is not decided, and said so.
- *Price:* artificial pages, average over 0 to 1 px, at most 5 points below today; sharp ones alone at most 5 points below.
- *Door:* artificial pages at 1 px caught at most 10 points less than sharp ones.
- *Choice:* the first of real, both, match that passes all three. None: no blur switch in V18.
- *Proves it wrong:* the mistake returns at 2 px; or the arm passes with both kinds known but not when pasted letters were left out; or the seeds disagree about which arm wins.

**What I expect** (human pages flagged at 1 px, as sent by chat; written before any reader):

| control | today | few pages | stronger loss | real | both | match |
|---|---|---|---|---|---|---|
| 8% | 25% | 30% | 15% | 2% | 7% | 5% |

H1 (too weak) mostly right: the same blur on both sides helps once it reaches as far as the pages to be judged, because softness then is common on the human side too. H2 (cannot work) wrong in its strong form: I expect "both" to remove at least half of the excess, not all. H3 (few pages) a small part, about 5 points. "Real" cures best and opens the door: I expect it to lose 15 points on artificial pages at 1 px. My guess for the winner: match.
