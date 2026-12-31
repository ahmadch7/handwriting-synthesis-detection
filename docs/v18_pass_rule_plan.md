# V18 Task V: can a bad detector pass the V18 rule by luck?

Written before any count was made. Checks section 7 of `reports/V18_CLOUD_Training_Plan_2.txt`. Code: `scripts/v18_pass_rule.py`, numbers: `results/v18_pass_rule.json`. No page, no score and no sealed file is used, only made-up detectors whose true quality is set by hand.

## Detectors, fixed now
"People" = share of new people who would have at least one of 3 pages flagged. "New tools" = catch on a typical (median) image tool never seen in training.

| Name | People | Phone people | After 2 px blur | Older tools (clean / photo of 160, expected) | New tools | Pasted letters |
|---|---|---|---|---|---|---|
| bad: accuses people | 3% | 3% | as people | 151 / 149 | 75% | 75% |
| bad: accuses phone photos | 0.1% | 5% | as people | same | 75% | 75% |
| bad: flags blurred pages (V9 today: 10 of 140) | 0.1% | 0.1% | 7% | same | 75% | 75% |
| bad: blind to new tools (V17: 11%) | 0.1% | 0.1% | as people | same | 11% | 60% |
| bad: weak on new tools | 0.1% | 0.1% | as people | same | 25% | 60% |
| V9 trained again | 0.1% | 0.1% | 7% | 140 / 134 | 3% | 35% |
| good | 0.1% | 0.1% | as people | 151 / 149 | 60% | 60% |
| very good | 0.03% | 0.03% | as people | 151 / 149 | 75% | 75% |

## Assumptions
1. **Pages of one person are alike.** A page's score is a person part and a page part; the person part holds 80% of the variance (study 1: 76 to 94% for handwriting measurements). Also 50% and 95%.
2. **Tools differ much more than pages.** Catch per tool: spread of 1.35 on the log-odds scale, taken from the four measured groups 29, 39, 78 and 87%. Four values say little: also 0.8 and 2.0. Pages of one tool are close to one observation about "unseen tools".
3. Old real pages: 3,727 pages of about 1,900 people. New real pages of point g: 750 of 250 people. Pages without handwriting: 602, two per design. Image-model pages of point d: 7 own and 39 others from 8 sources. Pasted letters: 80 people. Point i: 6 pages, one person, one tool. **These group sizes are partly guesses**; the lists are on the PC.
4. V9's counts for "more than V9": 140 / 134 (its limit online). With the limit of the V12 test it was 71 / 71; that reading is shown too. V9 on pasted letters: 35%, a guess. On points d and i: 0.
5. Two views, because the old pages have judged many versions: **fresh** (all points count) and **worn** (a to d, g and i are passed for free, since a version that failed them was changed until it passed). The truth lies between.
6. Sealed test as planned: 100 people, 3 pages each, half of the people with phone photos; one tool, 80 prompts.

## Reading, fixed now
- Wanted: every bad detector passes in under 5% of the cases, in the worn view too.
- A point **decides** if, without it, some bad detector passes at least 5 points more often. It **adds nothing** if that is under 1 point for all bad detectors, in both views.
- Also counted: how often good detectors fail each point; people needed by true rate; what 0 of 20, 50, 100 allows (one-sided 95%).
- Tried as additions, each against bad and good: a second and a third never-seen tool, both kinds of photo from every person, a lead over V9 that is more than luck. Whatever is proposed must not lower a to i.

Point n (browser = Python) is about software, not about quality. It is counted apart.

**Added after the first count, and marked "added" in the numbers.** The first list of bad detectors had none that forgets older tools (V12: 113 of 160), flags printed pages or loses pasted letters. Without them points b, c and h look useless, which would be an unfair answer. The three were added, with nothing else changed. Also added: leaving out groups of points together (j and k use the same pages), the sealed test for 50 to 300 people, and how many never-seen tools it takes to tell 25% from 60%.
