# V18 Task D: leave out printed text before comparing letters

Written before any page of the evaluation below was measured. Code: `scripts/v18_print.py`, evaluation: `scripts/v18_print_study.py`.

**Why.** On the project PC the letter comparison flagged 17 real form pages, only because of their printed header. Printed letters are exact copies. Forms and worksheets are normal at school.

**Idea.** A region is print when at least 35% of its comparable marks have a near-identical twin on the page. It is taken out only if the rest of the page looks like a hand by itself: at least 10 comparable marks, at most 15% of them with a twin. A pasted page is copies everywhere, so there nothing is taken out and it stays flagged. If too little handwriting is left, the answer is "cannot be judged", never "copied".

**Also new.** `letter_px`, the height of the letters in pixels. A check after study 2 (12 development writers) found scanned pasted letters on 10 of 12 pages at 26 pixels, 7 of 12 at 16 and 0 of 12 at 10. Below about 26 pixels "varies" says little.

**Development pages:** 3 study 1 writers, 4 UJI training writers, 6 print fonts.
**Evaluation:** the 100 people of study 2 (their pages without print were measured there), 8 unseen print fonts, 8 handwriting fonts, 20 UJI test writers, 30 pages pasted from scanned ink. Layouts: header, header and footer, worksheet questions between the written rows, a printed label column. Print sizes of 34, 44 and 56 pixels. The print is added digitally. **The real test is the Firemaker pages on the PC.**

## Rules
1. No person is flagged, in any layout and capture (as is, scan noise, half size, phone photo), including one-sentence answers under a printed header.
2. The answer is the same with and without print on at least 98% of pages, in every layout.
3. `closest_quarter` changes by at most 0.03 on 95% of pages, in every layout.
4. At least 95% of the font and pasted pages are flagged, with and without a printed header.
5. Print is taken out of at most 2% of the pages that have none.
6. At most 3 seconds a page on one free core.

## Known limits
- A page printed or typed from top to bottom is "copied" too. This check must not be the only reason to call a page AI.
- A pasted heading over real handwriting is taken for print and left out.

---
# Version 2 (written before any page of its 100 new people was measured)

**Version 1 failed** (results/v18_print.json, 4 of 6 rules): 2 of 100 people were flagged, on 4 of 1,200 pages, all in the half-size or phone captures. On full-size pages nobody was flagged and every answer was the same with and without print. It also needed up to 3.2 seconds.

**Causes and changes**
1. *Joined writing.* When a person joins all letters, the only marks that can be compared are the printed ones, so "all comparable marks are copies" was true. Now all ink counts, joined words too: "copied" needs copies in at least 70% of the page's ink, otherwise the answer is "cannot be judged".
2. *Light pencil next to dark print.* The page was levelled by its darkest ink, the print, and the pencil vanished. Now the print is taken out first and the rest is levelled again.
3. *Letters at the margins.* `binarize()` deletes small marks stacked near the page edge as punched holes. This step has its own mask without that rule.

**New people:** 100 CSAFE writers not measured in any V18 study here (results/v18_print_writers.json). Fonts and UJI writers are the ones of version 1. **Rules 1 to 6 as above**, with the extra capture "small" in rule 1, and rule 4 now also in half size and phone captures. The four failed pages of version 1 were used to find the causes.

---
# Version 3 (written before its evaluation)

**Version 2** flagged nobody (0 of 100 people), passed 3 of 6 rules, and on the PC missed 17 of 100 pasted pages: 65 to 73% of the ink was taken out as print and the letters left over looked like a hand.

**Reproduced here** with pasted pages on which 20 to 60% of the letters have no twin, many touch and the rows are uneven. The PC suggested asking whether removed and remaining marks are direct neighbours. That did not separate them, because a removed block takes its neighbours along. Two other signs did, on 60 development people and 60 pasted pages:
- *Letters left over that still have a twin.* Real forms: up to 0.13. Pasted pages: 0.11 to 0.31.
- *Removed marks on both sides of the letters left over.* Print has rows of its own or a column on one side.

**Change.** More than 15% twins left, or more than 10% together with copies on both sides: nothing is taken out. Between 10 and 15% without the second sign: "cannot be judged". "Copied" still needs copies in 70% of the ink, or 60% when both signs are there. In a first try 40% was enough, and one development person was flagged at 46 to 50%.

**Evaluation:** 100 CSAFE people whose letters were not measured before (they were used in Task E for sharpness only), the fonts and UJI test writers of versions 1 and 2, and 240 difficult pasted pages.

1. No person is flagged in any layout or capture.
2. The same answer with and without print on at least 90% of pages, every layout. Lower than before on purpose: when in doubt the answer is now "cannot be judged".
3. Of the difficult pasted pages that the comparison finds when nothing is taken out, at least 90% are still found.
4. At least 95% of the simple fonts and pasted pages are flagged, every kind, with and without header, every capture.
5. Print is taken out of at most 2% of the pages without print.
6. At most 3 seconds a page on one free core.

---
# Version 4: ruled and squared paper (written before its evaluation)

**Version 3** passed 5 of 6 rules here but still missed the same 17 pasted pages on the PC. The PC found the cause: all 17 are on squared paper. The letters are taken out as copies, and pieces of the grid are then judged as if they were a hand. Version 2 had made this worse, because the page is levelled again after the letters are gone, and then the grid is the darkest thing left.

**Reproduced here:** on a dark grid version 3 found 1 of 14 pasted pages, on plain paper 14 of 14.

**Change.** Before anything else, long thin straight pieces that are nearly level or upright are looked for at three darkness levels. If they add up to many page widths, the page is ruled. Then everything as light as the lines becomes paper white, so crossings and broken pieces go too. Only when the lines are nearly as dark as the ink, just the long pieces are taken out. Pages without ruling are not touched.

**Development:** 60 people of study 1, 20 UJI training writers, five kinds of drawn paper (lined, grey, dark and broken grid, dotted), squares of 1.1 to 2 letter heights, turned by up to 0.8 degrees. A smoothing step was tried and made it worse; it is not used.

**Evaluation:** the last 75 CSAFE people whose letters had not been compared, 20 UJI test writers, the same papers with other seeds, as they are, as phone photo and in half size, and 225 form pages with a printed header.
1. No person is flagged on any paper or in any capture.
2. Pasted pages are found on every paper: 95% as they are; 80% in photos and half size. The dark grid in photos is reported but not in the rule: on development pages only 6 of 14 were found, because the lines are as dark as the ink there.
3. Pages without ruling give exactly the numbers of version 3.
4. People get the same answer with and without ruling on at least 95% of pages.
5. At most 3 seconds a page on one free core.
