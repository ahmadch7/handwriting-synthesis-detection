# V19 task 58: pasted letters as a second check

Code: `scripts/v19_letters.py` (the voter), `scripts/v19_letters_study.py` (pages and study). Part 1 was written and committed before any page of the judging people was measured.

**Question.** A program cuts a few examples of every letter from one person's real writing and sets a text with them. Every stroke is real, so the readers see nothing wrong. Does comparing the letters inside the page find it, and does it leave honest people alone?

**Method.** Level the ink, lift ruling, cut out separate letter-like marks. Compare every pair of marks: shift, size, width, slant, tilt, stroke width and ink are taken out (tangent distance), and the rest is divided by the sharpness of the picture. So the number says how far two strokes lie apart, and blur hardly changes it. Three numbers a page: the closest tenth, the closest quarter, and the gap (nearest mark against fifth nearest: a hand gives a continuum, pasting gives tight groups). They are added with fixed weights (0.5, 0.5, 0.4 in standard deviations of honest pages). Fewer than 80 marks: no answer. In the value, 0 is the middle honest page and 1 is one standard deviation.

*Changed before judging, after looking at build and limit people only:* 40 marks were too few (the highest honest pages were the shortest ones), and weights fitted by regression leaned on one number only.

**People (CSAFE, CC BY 4.0), by lot and by person** (`results/v19_letters_writers.json`)

| Group | People | Use |
|---|---|---|
| build | 200 | all people of V18's letter studies; method, weights |
| limit | 120 | with build: the limit |
| small judging | 30 | part 1, then used up |
| full judging | 125 | part 2 |

The 150 judging people were never used to compare letters while this voter was built. Honest remark: in January V18's tool that leaves out print was judged on them too; nothing was fitted to them there.

**Pasted pages.** The letters are cut from the same person's scans (aligned with the known text), so paper, pen and ink are real. 1, 3 or 10 examples a letter (fewer when a letter is rare). Other texts than the person copied. Base line, gaps, word gaps and line starts move; some letters touch; the paper is another place of the person's own scan, so its grain never repeats. "Exact": the same pixels each time. "Bend 4": each copy gets its own size (4%), slant (3%), tilt (1.5 degrees), stroke width, ink, and a smooth bending of 4% of its size (root mean square). Only people whose letters can be cut (at least 9 of 10 common letters, 60 letters in all) can be pasted.

## Part 1: FIRST NUMBER (small judging)
30 people, all their pages, as is, simulated phone photo (`v18_photo.py`), blur of 1 pixel of a 1,024 pixel picture. Pastes: 1, 3, 10 examples; exact and bend 4; 8 and 15 lines; the same three captures.

**Limit:** highest honest page of the 320 build and limit people in these captures, plus a tenth of the distance between that page and the median page.

Rule:
1. 0 of 30 people flagged, on any page in any capture.
2. Exact copies: at least 95% caught, for 1, 3 and 10 examples (all captures together).
3. Bend 4: at least 80% caught with 1 and with 3 examples, at least 60% with 10.

**It would be useless** if an honest person is flagged, or exact copies are caught less often than 90%, or bend 4 with 10 examples less often than 40%.

Not in part 1: printed text, joined writing, other captures, real photos, short pages. They belong to part 2, whose rule is written below before it is judged.
