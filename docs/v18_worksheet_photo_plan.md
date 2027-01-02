# The worksheet filter on photos. Rules before the first judging page

January 2, 2027. The owner's task 39 (on my list 42). Script: `scripts/v18_worksheet_photo.py`. Off: nothing calls it; V9, the live site and the first filter (`v18_worksheet.py`) are not touched. "Photo" means a stand-in made by program (`v18_photo.py`), never a real phone photo.

**Why the first filter failed on photos.** (1) It lays ONE straight line under the letters; curled paper bends print. (2) Blur glues small letters together; then there is nothing left to count. (3) On about one photo in five the line finder sees fewer than 4 lines at first and looks again for pale ink (task 32). The first filter never saw the lines of that second look.

**The repair: one second look at each line.** The line is enlarged and laid on a curved baseline, and measured again: the eleven old numbers, and seven that need no single letters (how sharply the ink ends at the baseline and at the top of the small letters). Then each line is judged with its neighbours and its page. Two surely printed lines open a page, as before; otherwise nothing changes. The lines of the look for pale ink are judged too.

**Who built.** The 120 "train" people of the blur trial and 7 form people, six build fonts: the same as the first filter. Each page once as scan, twice as photo. Limits were chosen on them, with their people AND fonts left out of the fit: 1 of 240 photos and 0 of 120 scans without print change; print left on photos 8.6% (passage), 6.2% (header), 6.1% (questions); handwriting lost on photos 0.2%. I tried about ten versions on these people, so the numbers are a little too good.

**Who judges.** 155 people: the 95 "limit" and the 60 decoder people of earlier trials, page `pLND_r01`. They built nothing here, but they are NOT new to the project. Four fonts never used for the filter: FreeSans, Loma, Liberation Mono, DejaVu Sans Mono (two have letters of equal width; FreeSans resembles a build font). Neat writers apart: the 23 people both raters called very neat and who did not build; 17 of them judged the first filter, 6 are among the 155. Each of their photos is made three times. Real forms: the 52 pages of the 14 people of the first judging: **same form, same people as before.** One photo and one scan of each layout, two photos of the page without print. First filter and no filter run on the same pages.

**Rules**
- a. Photos with print; passage, header, questions each on its own: of the handwritten or printed lines left at most 10% are print.
- b. Pages without print: at most 1 in 100 changes. Photos (310) and scans (155) each on their own.
- c. Photos with print: at most 2 in 100 handwritten lines are taken out.
- d. Neat writers: at most 1 in 100 of their handwritten lines is taken out; scan and photo, sheets with print and pages without, each on its own (4 checks).
- e. Scans with print, all three layouts together: not more print left, and not more handwriting lost, than with the first filter.
- f. Real forms: not more print left and not fewer handwritten lines left than with the first filter.

**It passes only if all hold.** If a, b, c or d fails on photos, a worksheet on a photo gets "please scan it". Nothing is adjusted after the judging.
**Reported, no rule:** the one AI page of the site under a passage, photographed 12 times (4 fonts): V9's score without a filter, with the first and with the new one. One page shows; it does not prove.
**Proves it wrong:** neat writers losing lines on photos (d).
**I expect** b, c, e to hold; a to hold for header and questions and to be close for the passage (new fonts, and lines so blurred that nobody can measure them); d to be close on photos: one build person of the 6 neat ones lost a line.
**Not judged:** real phone photos, pages of pasted letters (the known risk of the first filter is the same here: "only print" must never be said as "no handwriting"), false alarms of V9 after the filter.
