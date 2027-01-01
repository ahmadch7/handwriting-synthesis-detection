# Worksheets: print and handwriting on one page. Rules before the first judging page

January 1, 2027. The owner's order ("Start worksheets"). Script: `scripts/v18_worksheet.py`. Off: nothing calls it, V9 and the live site are not touched.

**Seen on build pages.** V9 gives every printed line 0.00 and takes the mean of all lines. Few small printed rows do no harm today: the line finder drops them as slivers. When print is the larger part (a form, a reading passage), it is judged instead of the handwriting: on 10 real forms 10 to 24 of 15 to 33 lines were print, and the one AI page of the site fell from 1.00 to 0.45 and 0.52 with 11 to 13 printed lines above it: missed.

**Repair.** Each line gets eleven numbers (letters on one exact line, of two or three exact heights, upright strokes, even stroke width, density) and one formula says print or hand. A page is touched only with at least TWO surely printed lines (1% of handwritten lines of left-out people count as sure); then unsure lines of the same letter size go too. Fewer than 4 lines left: the print is painted as paper and the finder looks again, also for pale ink (task 32).

**Who.** Built on 120 CSAFE people, 7 CREMMA people and six fonts. Judged on: *real forms* of 14 other CREMMA people (52 pages, pen and pencil); *made by program*: the blur trial's 200 test people with four fonts never used before (Calibri and Cambria look-alikes, FreeSerif, Inter). Not first use: the 14 people judged task 32 (written part only), the 200 judged tasks 24, 29, 32. **The printed form is the same one in building and judging** (only one real form exists here), so the forms test new hands, not new print.

**Rules**
1. Real forms: of the lines that are left at most 5% are print; at least 90% of the handwritten lines the finder has today are still there.
2. Program worksheets, scans, each layout: of the lines that are left at most 10% are print. (Passage is the one that matters; header and questions are mostly safe today.)
3. Pages without print: at most 1 in 100 changes, scans and stand-in photos each on their own. The 29 "very neat" people of task 30c apart, whoever of them did not build.
4. V9 flags at most 1 in 100 people on repaired worksheets (passage, scan and photo; real forms).
5. AI page with print on it: caught with each of the four new fonts under "passage". One page: shows, does not prove.

**Reported:** photos, labels at the side, pencil under a printed header, pages that end with fewer than 4 lines ("too little handwriting" instead of an answer that was about the print).
**A risk found while testing:** letters pasted from copies stand as exactly as print. A page of them would lose its lines. Such a page is marked "only print" and must never be told "no handwriting". Judged: 100 pasted pages and 100 decoder copies of test people.
6. At most 5 in 100 decoder copies and 5 in 100 pasted pages fall under 4 lines through the filter.

**Proves it wrong:** rule 3, or neat print handwriting taken for print in more than 1 of 20 lines.

**I expect** rules 1, 2, 4, 5 to hold, rule 3 to hold for scans and to be close for neat writers, and photos to keep a third of their printed lines.
