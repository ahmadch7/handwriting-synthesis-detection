# Task AH (31): shares and rounds that can be kept. Assumptions and rule, before the calculation

January 1, 2027. Script: `scripts/v18_shares.py`. The training plan itself is not changed; this prepares the owner's decision.

**Given by the PC:** usable lines a round at 8 lines a page: F1 1,733 (239 pages), F2 4,635 (643), F3 24 (3), F4 896 (120), F5 26,707. Wanted soon: F3 with 80 fast, 40 full-step and 60 messy pages, so 183 pages at 7.4 usable lines = about 1,350. Training stays 48,000 lines x 4 = 192,000 draws, half of them AI.

**What is counted.** Not rounds: a round is bookkeeping. What a reader feels is **how often one page is drawn in the whole training**. A page has up to 24 different lines (three views, 8 each), so draws of a line = draws of a page / 24 (about 22 usable). Compared with today's readers: run A (763 pages of its own tools, 32,000 draws) and run B (119 pages, 32,000 draws).

**Ways:** A equal shares, as many lines a round as the smallest family gives; B small families give all, nobody over 30% of the AI side; and any third way the numbers suggest. Each with one family left out: how far do the draws of a page in the OTHER families change? "Comparable" = at most 1.25 times between any two runs.

**Small trial, on the blur trial's saved windows** (arm *control*: no blur mistake built in; decoder copies and pasted letters; heads on V9's fixed layers; four seeds). The artificial side is cut down to 20, 50, 100, 200 and all (about 400) pages, always 12,000 draws, human side unchanged. Judged on the blur trial's 200 test people, pages as sent by chat, sharp, 5% limit from the 95 others. These people have judged often: the curve is worth something, single points are not.
- *Repeating hurts* if 100 pages catch at least 5 points less than 400 at the same number of draws, 90% range over people above 0.
- *It does not matter* if the gap is under 2 points and the range includes 0. In between: open.

**What would prove the recommendation wrong:** on the PC, two readers of the recommended way catch left-out tools at least 5 points worse than two readers of today's recipe with the same pages; or a page drawn more than twice as often as in run A makes a reader know its training pages (training loss falls, left-out catch falls).

**I expect:** each doubling of pages gains 3 to 5 points; so repeating hurts.

## Added after the calculation and the first small trial, before the second

First small trial, seen: with 100 pages instead of about 400, at the same 12,000 draws, 7.3 points less are caught (90% range 0.2 to 12.2): "repeating hurts" by the rule above. But A and B have the SAME pages and differ only in the shares, so it does not choose between them. It tells what new pages are worth.

**Second small trial: a small family beside a big one.** Same windows. One kind (copies, then pasted letters) is cut down to 50 pages, the other keeps its 230 or so. *Equal*: 6,000 draws each, a small family's page is drawn about 120 times (F4 under A: 160). *By pages*: the small one gets 20%, its page is drawn 48 times (F4 under B: 72). Four seeds each way, both cases averaged, same people and limit as above.
- One way wins if the mean catch on both kinds is at least 3 points higher and the 90% range over people excludes 0. Otherwise: no difference seen, and the runs with one family left out decide, because they must be comparable.
- Reported apart: what the small family wins and what the big one loses.

**I expect** no difference in the mean: what the small family gains under equal shares, the big one loses.
