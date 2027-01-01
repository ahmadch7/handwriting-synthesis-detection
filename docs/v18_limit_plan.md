# Task AB (27): a limit that knows how soft the page is

January 1, 2027. I have NOT read the PC's V18_Soft_Limit_Plan.txt. I have read the summary of its result in the task file (four classes, 1 pixel 17.3 to 2.5%, sharp AI pages 73.9 to 63.8%), and the go-between's table with the true blur.

## Part 1, simulation: assumptions, before the first run (`scripts/v18_limit_sim.py`)

**World.** Softness x runs from 0 (sharp) to 1 (as after 1 pixel of blur). Unblurred pages: 45% scans, x around 0.10 (spread 0.06); 55% phone photos, x spread evenly from 0.05 to 0.7. Blur adds 0.25, 0.5, 0.8 to x (capped at 1.1). Score of a human page: centre -2 + 2.5 x^1.5, spread 1 + 0.3 x, 80% of the spread belongs to the person. AI pages: 3.0 higher at x = 0, 2.0 higher at x = 1, spread 1.3 times as large. Two worlds: *normal*, and *heavy tail*: phone photos with a t-distribution (4 degrees of freedom) instead of a normal one.

**Ways to set the limit**, all from the same people, each page seen unblurred and with three blurs, goal 1%:
- *one*: a single limit from the unblurred pages (today)
- *classes*: four classes of softness (borders 0.25, 0.5, 0.75), the 1% point of each
- *line*: a straight line through the four class limits, weighted by their people
- *model*: a smooth centre (square curve) and a smooth spread (line) over softness, and the 1% point of all standardised pages together
- *model, two tails*: as model, the 1% point for scans and photos apart
All but *one* are made monotone: never lower for a softer page.

**Counted** on 20,000 unseen people, 400 repeats: the true false-alarm rate in each class (range that holds 9 of 10 repeats), how often it lies between 0.5 and 2%, and AI pages caught, sharp and at 1 pixel, compared at the false-alarm rate really reached. People: 50, 100, 200, 300, 400.

**Answers wanted:** a. people needed for one limit (exact formula, and when one page is blurred four ways); b. which way needs the fewest people, and how wrong it gets in the heavy world; c. how much AI catch is lost by bad luck of a too strict limit, in this world and with the PC's 140 saved page scores; d. starting from 168 people like the PC's half pool, 300 more as sharp scans, as soft photos, or half and half.

**Proves it wrong:** at 300 people the best smooth way is no better than classes, or it flags more than 2% in a class on average.

## Part 2, real scores: rules, before any of the new pages is opened

The simulation (results/v18_limit_sim.json) chose the way: **model**. A smooth centre (square curve) and a smooth spread (line) of the human scores over measured softness, one tail from all standardised pages, never lower for a softer page. Its weakness there: many more scans than photos and a heavier tail on photos.

**Readers** as they are, nothing is trained: today, real, both, match, control (four seeds each), and V9 untouched. Score = mean of the line scores, as its logit. **Softness** is MEASURED: `page_sharpness` of the lines the reader sees. The true blur is used nowhere in the limit.

**Learned** on the 95 limit people only: human pages, scan and photo, as sent by chat, unblurred, 0.4, 0.7, 1 and 2 pixels, out of focus, made small and large again. Goal 5%, as in the blur trial. **No verdict** below the sharpness that fewer than 30 of the 95 people reach with any of their pages ("too blurred to judge").

**Judged** on pages nobody has touched: of the 200 test writers another text (WOZ), and pasted letters made from the second copy of their letter with another text. New pages, not new people. Scans and photos, the same seven kinds of softness, as sent by chat. **New people:** Bongabdo, 111 pages by other writers in Bengali (CC BY 4.0), human side only, reported apart, no rule, because the script is foreign to every reader.

Compared with (A) one limit for all, from the unblurred pages, and (B) the same plus "no flag on a blurred page" (sharpness under the median of the limit people's pages at 0.7 pixel).

**Rules** for each reader, mean over the seeds, in percent of the pages with a verdict:
1. Human pages flagged at most 7% at 0, 0.4, 0.7 and 1 pixel and for both other ways of softening, scans and photos each on their own (12 numbers, all must hold).
2. At 0.7 pixel at least 80% of the human pages with 4 lines still get a verdict.
3. Sharp pasted pages: caught at most 3 points less than with (A). Beside it the comparison at the same false-alarm rate reached on these pages.
4. At 1 pixel pasted pages are caught at least half as often as sharp ones (no verdict = missed).

**Proves it wrong:** unblurred pages that are soft by themselves (sharpness under the median of the limit people's 0.7-pixel pages: pencil, pale pen, small writing, a soft photo) are flagged at least 5 points more often than blurred pages of the same measured softness, or lose their verdict at least twice as often. At least 30 such pages, or it is not decided. Also shown: the palest quarter and the smallest-written quarter of the pages.

**What I expect** (match / today / real): human pages at 1 pixel 5 / 6 / 3% flagged, pasted at 1 pixel 45 / 30 / 27%, sharp 52 / 45 / 74%. Rule 1 fails somewhere by a point or two, because 12 numbers must all hold and 95 people place a limit badly. Made small and large again is the likeliest place.

**Bongabdo (condition of the PC, 05:11): from January 1, 2027 this collection counts as USED. It can never be part of a sealed test.** Its rules (report only, apart) were committed in d6dc8ea before a page was opened. BN-HTRd, PromitoLipi and BanglaHand are reserved for the sealed test and were not fetched or looked at.

## Part 3, simulation again in worlds the model does not know: assumptions, before the run (`scripts/v18_limit_sim2.py`)

Asked by the PC (05:10, 05:16, 05:33). Everything as in part 1, and:
- *step*: the centre of the human scores is flat (-2) up to softness 0.55 and then jumps by 1.5, as if the cutter began to lose lines there. AI pages jump with it.
- *measured*: in every world softness is also given with an error (normal, 0.1), and 1 page in 10 LOOKS softer than it is by 0.4 (pencil, pale pen, small writing) and keeps its score. The limit is learned and used on the measured softness; rates are counted by measured class, and for those odd pages apart.
- Worlds: normal, heavy tail, step, step with heavy tail, each exact and measured; 168, 300 and 400 people.

**How many soft phone photos?** Starting pool as on the PC: 335 people, 44% scans and web pages, 56% photos, each also blurred by program. Added: N other people with ONE photo that is soft by itself (softness 0.4 to 0.9). Counted only on unseen naturally soft photos. N = 0, 50, 100, 200, 300, 400, 600. Two cases: program blur is like real softness, or real soft photos score 0.5 higher than program blur says (dark, shaken). *Sets the limit*: the smallest N with a true rate of 0.5 to 2% in 9 of 10 cases in every world, by the better way. *Checks it*: people needed so that a limit with a true rate of 1% is confirmed to be at most 3% (and 2%), 95% sure, in 8 of 10 tries (exact formula).

**I expect:** classes win in the step worlds from 300 people on; measured softness costs the model more on the odd pages; about 300 soft photos to set, 300 to check.

## Part 4, simulation: from how many people on is the cut-off safe? Assumptions, before the run

Asked by the PC (05:37). The judged pages showed that the cut-off "30 people" comes too late at 2 pixels; nothing is tuned on them. `scripts/v18_limit_sim3.py`.

World as in part 3, with a fifth picture of each page at 2 pixels (softness + 1.6, up to 1.9) and with pages that give no answer: everybody answers up to softness 0.5, then the chance falls in a straight line to 10% at 1.9. Four worlds: *normal*; *flat* (scores stop climbing at softness 1); *steep* (from softness 1 on they climb twice as fast); *step* (a jump of 1.5 at softness 1.2, where the cutter begins to cut slices). Softness measured with an error of 0.1. Smooth model, goal 5% and 1%, 95, 200, 300 and 500 people.

Cut-off: no verdict under the sharpness that fewer than K people reach, K = 10, 20, 30, 50, 80, 120, and as shares of the people, 30%, 50%, 70%.

**Safe** means: among human pages with a verdict that lie in the softest tenth of the softness range still allowed, the true rate is at most 1.5 times the goal on average and at most 3 times the goal in 9 of 10 repeats, in all four worlds. Reported with it: how many pages at 1 pixel lose their verdict.

**I expect:** not a number of people but a share: about half of the people must have a page that soft.
