# V18 Task I: phone photos for both classes

Written before the evaluation. Code: `scripts/v18_photo.py`, evaluation: `scripts/v18_photo_study.py`, tests: `tests/test_photo.py`.

**Why.** On the PC a simple model still takes 21 of 186 real phone photos for AI after `degrade()`, but only 2 of 239 scans.

**What.** `photo(page, rng)` photographs any page the same way and is not told the class: on a desk (plain, wood, cloth, speckled, tiles) or held by a thumb, border visible in 60%, perspective, curled or folded paper, lamp and shadow, blur or shake, noise, the phone's own smoothing and sharpening, tint, JPEG. Detail is cut first, as in Task G. Desks and hands are drawn by formula, no outside pictures.

**A problem found on the way, and its repair.** Photos of EMPTY paper gave "lines of writing" in 28 of 100 cases: the grain of the desk. The main cause was my own levelling step (Task B), which makes a desk black when there is no ink. Two changes to `page_lines()`, both only with options that are off by default:
- Levelling now comes last, after the second try, and its strips must look like pen marks.
- New option `paper=True`: `find_paper()` looks for the sheet first, and everything around it becomes empty paper. When no clear sheet is seen, nothing is changed.

**The options for V18 are now** `page_lines(page, rescue=True, level=True, real_holes=True, paper=True)`. V9 is not touched.

**Development:** 60 people of study 1. **Evaluation:** the 175 people of Tasks E and G, each page once as a scan and once in the size of an AI picture, and 200 photos of empty paper. Human pages only. There are no unused CSAFE people left; for this question their pages are new.

1. Before `photo` a simple model tells the two origins apart at least 95% of the time.
2. After it at most 60% (a coin flip is 50%).
3. At least 90% of the photos give 4 lines.
4. Photos of empty paper give 4 lines in at most 5%. (3 of 100 on development pages.)
5. The number of lines is within 30% of the flat page on at least 80% of photos.
6. At most 150 ms on 95% of 300 dpi scans, one free core.
7. Finding the paper removes more than 10% of the true page in at most 2% of photos.

**Limits known in advance.** Drawn desks are simpler than real ones: no pens, cups, second sheets or patterned table cloths. An AI picture that already shows a desk gets a second one around it, and so does a real photo. Whether real phone photos are taken for AI less often can only be measured on the PC.
