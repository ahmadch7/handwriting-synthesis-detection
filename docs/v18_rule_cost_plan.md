# What points j, k and p cost a GOOD detector: assumptions, before the count

January 1, 2027. Script: `scripts/v18_rule_cost.py`. 20,000 made-up tests each, with 100 and with 150 people, one scan and two photos a person.

**Good** means: 1 in 1,000 people is flagged by at least one of their three sharp pictures. A score is a person part (80% of its spread) plus a picture part (20%), both normal; the limit is set so that this rate comes out.

| | friendly | cautious |
|---|---|---|
| blur moves the score (in units of its spread, at 0.4 / 0.7 / 1 / 2 pixels) | 0 | +0.1 / +0.2 / +0.3 / +0.4 |
| how alike one picture's scores are from one blur step to the next | 0.95 | 0.80 |
| pictures with an answer, unblurred: scan / photo | 97% / 95% | 86% / 81% |
| at 0.4 / 0.7 / 1 / 2 pixels, share of those that still get one | 100 / 98 / 95 / 60% | 95 / 90 / 85 / 40% |
| how alike the pictures of one person are in getting an answer | 0.5 | 0.5 |

The cautious answer rates are those of the PC's practice pages (35 of 189 phone photos and 20 of 146 scans and web pages had fewer than 4 lines). The sheet asks for 10 to 15 lines, so the truth should lie between. Blur values are guesses; the blur trial (Task 24) has no result yet.

**Points.** j: nobody flagged on sharp pictures. k: nobody flagged at any of the four blurs. p: at least 90 of 100 people have an answer for the scan, and at least 90 of 100 for the photos (one of the two is enough). Shown one by one and together. Also for a detector ten times better (1 in 10,000), to see which point costs most.

## Correction, January 1, 2027, before the second count

The 86% for scans was built on a wrong number. The PC looked: all 20 unread scans hold ONE short sentence; of the 126 scans and web pages with a full text, 126 got an answer. New cautious case: scan **97%** (0 of 126 missing allows up to 2.4% missing), photos as before (81%), everything else unchanged. The first count stays in the results, marked.
