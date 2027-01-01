# Task Y (24): does random blur cure "soft means AI", what does it cost, and does it open a door? Rules before the first reader

January 1, 2027. Script: `scripts/v18_blur_trial.py`. Open scans (CSAFE), processor only, no outside weights, no private page. It picks an arm for ONE test on the PC; it proves nothing about V18.

**Pages.** 415 writers who trained no decoder: 120 to train, 95 for the limit, 200 to judge. Of each person, on the same sheet of paper: the written page, a decoder copy (one of my four small decoders), and a page put together from their own single letters. Each as a scan and as a phone photo (`photo()`, the same desk, light and camera for the three). People without enough separate letters drop out of all three.

**The mistake, built like the real one.** Artificial training pages are softened before they are photographed until they stand to the human lines as the PC's FLUX.1 lines do to its real ones (`stroke_sharpness`): softest tenth half as sharp, median 0.81 of it, an AI line softer in 62 of 100 pairs. Not the PC's absolute numbers: my pages are smaller, so my human lines have a softest tenth of 0.16 as on the PC but a median of 0.27 instead of 0.37. **Corrected before any reader:** half of the artificial pages blurred by 0 to 2 pixels looked right on 24 people, but in the lines as really cut and drawn only 56 to 58 of 100 were softer, because very soft pages give few lines. Now 7 in 10 pages are blurred by 0 to 2 pixels: softest tenth 0.068 (goal 0.059), median 0.193 (0.191), AI softer 61.6% (62); human lines there 0.118 and 0.236. Test pages are not softened: like web FLUX and Qwen, they are sharp until the grid blurs them.

**Readers. CHANGED before any test page was judged or looked at (five had been cut).** The planned small network from random numbers learned nothing in 1,300 steps (loss 0.693, a coin), and four better small ones not much more; seen on training people, control arm only. Instead: V9's public weights, which every real reader starts from. Its layers stay fixed; of every window the mean and the spread of the channels after each of the four stages (1,920 numbers) go into a small head (256 cells) that is trained. On 20 training people held out it tells pasted letters from real lines at 0.78 and decoder copies at 0.60 from ONE window. Windows, batches and arms come from the real training script (`--balance family`), 24,000 windows a reader, drawn 10 times, weights averaged, **four seeds**. What this cannot show: how the lower layers would change in a real training. So, only reported: today, real, both and match once more with V9's last two stages trained too, one reader each.

Every arm holds today's recipe: resolution loss 3 in 10 on both sides, photo simulation 3 in 10, average of the weights. Same pages and steps.

| Arm | |
|---|---|
| control | artificial pages as sharp as they came: no mistake built in |
| today | the mistake, nothing done |
| few pages | H3: as today, but 119 artificial pages, so each line is drawn about four times as often |
| stronger loss | H1: as today, resolution loss down to 20 to 80% of the size (today 40 to 80%), 6 lines in 10 (today 3), both sides |
| real | human lines from pages blurred by 0 to 1.2 pixels |
| both | both sides, the same draw |
| match | as both; then in each batch every artificial line is paired with a human line of the same kind (scan with scan, photo with photo), after all treatment except contrast and grain, and the sharper of the two is softened until both are equal. The way of softening is drawn (Gaussian, out-of-focus disc, made small and large again); half of the pairs then get one more softening, the same for both lines, so that "has been filtered" is no sign of the human side |

Today, real, both and match once more **without pasted letters in training**: does the cure only work against the kind it has seen?

**Judged** on a grid: 0, 0.4, 0.7, 1 and 2 pixels (of a 1,024-pixel page) x raw, as sent by chat, JPEG 75; human scans and photos apart. As sent by chat also two other ways to be as soft as 1 pixel: out of focus, and made small and large again. The matching knows the Gaussian, so the door must be tried with another key. In percent of the pages with an answer (at least 4 lines); pages without one are counted apart. Limit: 5% of the unblurred human pages of the 95 other people. The limit from a mix of blurs is only reported.

**Rules**, pages as sent by chat, mean over the seeds, both artificial kinds averaged; 90% ranges over people are printed beside them.
- *Mistake there:* today flags at least 15% of human pages at 1 px. If not: the stronger form (9 in 10 artificial pages blurred by 0.4 to 1.2 px, 1 in 10 human ones), once. If that fails too: stop.
- *Cured:* at 1 px at most 8% flagged, at 2 px at most 10%. Fewer than 30 answered pages at 2 px: that part is not decided, and said so.
- *Price:* artificial pages, average over 0 to 1 px, at most 5 points below today; sharp ones alone at most 5 points below.
- *Door:* artificial pages caught at most 10 points less than sharp ones, at 1 px and in both other ways.
- *Choice:* the first of real, both, match that passes all three. None: no blur switch in V18.
- *Proves it wrong:* the mistake returns at 2 px; or the arm passes with both kinds known but not when pasted letters were left out; or the seeds disagree about which arm wins.

**Does the matching really match?** Printed before training, decides nothing: how many pairs are of the same kind (at least 9 in 10, or the script stops), on which side lines were softened, and how often the AI line is softer than its partner by `stroke_sharpness` and by a second measure the matching does not use (share of fine detail in the spectrum). Both should be near 0.50.

**For the PC:** the column `kind` must say how an AI page LOOKS: `phone` for a photo of a page, `scan` for a flat one. Never `web` or empty.

**What I expect** (human pages flagged at 1 px, as sent by chat; written before any reader):

| control | today | few pages | stronger loss | real | both | match |
|---|---|---|---|---|---|---|
| 8% | 25% | 30% | 15% | 2% | 7% | 5% |

H1 (too weak) mostly right: the same blur on both sides helps once it reaches as far as the pages to be judged, because softness then is common on the human side too. H2 (cannot work) wrong in its strong form: I expect "both" to remove at least half of the excess, not all. H3 (few pages) a small part, about 5 points. "Real" cures best and opens the door: I expect it to lose 15 points on artificial pages at 1 px. My guess for the winner: match.

## Second reading, added before any number was seen (the PC's reviews of 01:04, 01:20 and 01:51)

The rules above stay and are reported first. Beside them, in code and tested on invented numbers (`second_reading`):

- **Which kinds can decide.** Price and door count a kind only if the *control* catches at least 30% of its sharp pages at the 5% limit, as sent by chat. None: the trial says nothing about price and door. The two kinds are printed apart everywhere.
- **Price 2.** Sharp artificial pages at most 5 points below *today*, and the average over 0 to 1 pixel at most 5 points below the *control*. (Today catches soft artificial pages because of the mistake; a cured arm must lose there.)
- **Seeds.** Every rule in the mean and in at least 3 of the 4 seeds.
- **2 pixels.** Fewer than 30 answered human pages: not decided.
- **Left out.** The arm trained without pasted letters must be cured and keep the door shut for pasted letters alone.
- **Match** counts as matched only if both measures of softness give 0.45 to 0.55. Measured in the training windows: 0.49 and 0.46. Without pasted letters its windows are made again from the start, so that no human partner stays behind.
- **If the two readings name different arms, nothing is proposed.**

Also printed: how V9 itself, untouched, flags the human test pages at each blur.

**What I would not carry over to the PC.** "No arm cures" may only mean "not with V9's fixed layers", because V9 has the mistake itself and a small head can only weigh what V9 measures. "Real opens the door" and "the mistake needs few pages" I would carry over as warnings, not as findings. An arm that works here is a candidate, no more.

**Do I still believe my table?** It was written for another network. With V9 below, which already takes soft for AI, I now expect more: control 15%, today 30%, few pages 33%, stronger loss 25%, real 4%, both 10%, match 8% of human pages flagged at 1 pixel. Lost on artificial pages at 1 pixel against sharp ones: real 20 points, both 8, match 6. Sharp pages caught less than today: real 3, both 4, match 6.

**How a real AI picture gets its kind, one rule for a script:** take the brightness of the paper (the 41-pixel median of the page, as in `even_ink`) on a grid. If its darkest tenth is at most 0.90 of its brightest tenth, or a dark border touches the edge of the picture, it is `phone`, else `scan`. This is a proposal and has not been tested on real AI pages.
