# V18 Task G: the same picture conditions for real and AI pages

Written before the evaluation. Code: `scripts/v18_degrade.py`, evaluation: `scripts/v18_degrade_study.py`, tests: `tests/test_degrade.py`.

**Why.** V9 learned "soft means AI" because its AI lines were softer than its scans. In the source tests picture size, file format and photo against scan told the makers apart. A network will use such signs whenever they are there.

**What.** `degrade(gray, rng)` treats every page the same way and is never told the class: detail is cut to that of a picture 800 to 1,024 pixels long, then blur (0 to 3 pixels) or camera shake (up to 9 pixels, both on a 300 dpi scale), output size 1,000 to 2,000 pixels, uneven light, shadow, contrast, noise, JPEG 40 to 95. 15% of the pages get size and JPEG only.

**The test.** 175 people (Task E), human pages only. Each page once as the scan and once in the size of an AI picture. A small model with the 33 numbers of the source test tries to tell the two apart on people it has not seen.
1. Before `degrade` it succeeds at least 95% of the time. Otherwise the test is blind.
2. After `degrade` at most 60% (a coin flip is 50%).
3. At most 50 ms on 95% of 300 dpi scans, one free core.
4. At least 95% of the pages still give 4 lines, with the options meant for V18 (levelling, second try, real holes only).
5. Handwriting stays readable at the strongest setting. I read the first line of 12 random pages.

**What it cannot do.** It hides how a picture was taken or saved, not what is in it. A real phone photo has a desk, folds and perspective that a scan has not. Real photos are still needed on the real side.
