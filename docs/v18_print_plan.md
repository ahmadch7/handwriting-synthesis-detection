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
