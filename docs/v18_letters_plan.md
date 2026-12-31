# V18 human study 2: how do one person's letters vary inside a page?

Written and committed before any calibration or evaluation page was measured. Code: `scripts/v18_letters.py`.

**Question.** Study 1 showed that unusual people stay unusual, so "unlike other people" is no evidence. This study compares a page only with itself: does the same letter vary the way a hand varies?

**Method.** Level the ink, cut out separate letter-like marks, remove size, width and slant from each, and compare all marks of the page with each other. No text recognition, no weights. The main number is `closest_quarter`: a quarter of the marks have a twin on the page at least this similar (0 = identical, about 1 = unrelated).

**Data.** CSAFE v2 (CC BY 4.0) and UJI Pen Characters v2 (CC BY 4.0). All of it is development data for this project; no final test can be made from it.

| Group | People | Use |
|---|---|---|
| Study 1 writers, UJI training writers, 8 fonts | 60, 40 | building the method and choosing the limit |
| 40 other CSAFE writers | 40 | calibration: may only lower the limit |
| 100 other CSAFE writers, UJI test writers, 12 other fonts | 100, 20 | one evaluation |

**Seen on the development pages.** Lowest of 60 people in eight captures 0.16; highest font or pasted page 0.07. **Limit: 0.10**, or 0.8 times the lowest calibration page if that is lower. Pasted letters that are each bent at random by 4% of the letter height reach about 0.10, by 10% about 0.23. So this can only find near-exact copies, not everything a program can do.

**Captures, same for human and artificial pages:** as is, scan noise, blur, half size with JPEG, small (longest side 1,000 pixels), two kinds of simulated phone photo, faded.

## Pass rules
1. **No person** of the 100 is flagged on any page in any capture (two long texts, one short one).
2. At least 95% of the pages in 8 unseen fonts with separate letters, of pages with pasted UJI letters, and of pages pasted from real scanned ink are flagged, for every kind and every capture. A page that cannot be measured counts as missed. Fonts with joined letters are reported separately.
3. At least 90% of the long human pages can be measured.
4. `closest_quarter` of the same human page moves by at most 0.05 (median) in every capture except "small", which is reported.
5. On pages with known text, at least 75% of the matched pairs are the same letter.
6. At most 3 seconds a page.

## Questions about people, answered with a sign test over persons
Is the base line smooth rather than random (`base_wander` above 0)? Are copies close together more alike (`nearby_alike` above 0)? Does the next letter matter (`neighbour_effect` above 0)? Do size and slant drift down the page (`size_drift`, `slant_drift` not 0)? On the development pages the first looked clear, the second weak, and I saw no drift.

## Limits known in advance
- Nothing here has been measured on AI pages from image models. The PC does that.
- Joined writing gives few separate marks. Such pages are "not measured", never "artificial".
- "Not flagged" is no evidence of a human writer.
- The phone photos are simulated, and the artificial pages are my own.
- The new writers may include some of the 12 people of blind test 2, which is used up; their numbers are not known here.
