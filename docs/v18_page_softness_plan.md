# Task AD (29): how soft is a whole page, before it is cut? Rules before the first number on a judging page

January 1, 2027. Script: `scripts/v18_page_softness.py`, one function: picture in, number out (`page_softness`), and `too_blurred`.

**What it does.** Keeps dark things thinner than a marker (a closing removes shadows, desk and large dark areas). At the steepest points of the darkest strokes it takes, in each of six directions, how steep the edge is for the depth of its ink and how much of that is left after two known extra blurs (1.5 and 3 pixels). The softest direction counts, because a shaken photo is soft in one direction only. A short formula (15 numbers) turns this and the stroke width into pixels of blur on a 1,024-pixel page. Too few strokes: "cannot measure".

**Who.** *Built* on 180 CSAFE writers (the 120 training people of the blur trial and the 60 who trained its decoders). *Line set* on the 95 limit people of the blur trial. *Judged* on its 200 test people, on a page nobody has opened: the second copy of the other text (WOZ, r02). For ALL of them this is not the first use in the project (blur trial, soft limit, and Task E's blur check for some); new pages, not new people. w0406 and w0468 share one file in another text; both stay, their WOZ pages differ.

**Stand-ins, named as such.** "Phone photo" is my program `photo()`, not a phone. It blurs by itself: a picture counts as an *ordinary, unblurred* photo only if its own blur and shake together are at most 0.5 pixel; the others are reported apart. Pencil, pale, thin and thick pens are made by program from ball-pen scans; papers and printed headers too.

**Three ways of blurring, equally strong** = the same spread: Gaussian of s pixels; out-of-focus disc with radius 2s; shake along a line of length 3.46 s, in one of four directions (0, 45, 90, 135 degrees), drawn for each person. All in pixels of a 1,024-pixel page. Each page raw, as sent by chat, and as JPEG 75.

**The line** is set once, on the 95 people: where the worse of the two errors, measured in units of its allowance (5% and 10%), is smallest.

**Rules** (of the PC, unchanged; all must hold):
1. Called too blurred: at least 90% of the pages with 1 or 2 pixels of blur, for each of the three ways (scans and photos together, and each way also apart for raw, chat and JPEG 75).
2. Called too blurred: at most 5% of the unblurred pages, scans and ordinary stand-in photos each on their own, raw, chat and JPEG 75 each on their own.
3. On the same page the number rises from 0 to 0.7, from 0.7 to 1 and from 1 to 2 pixels in at least 95% of the pairs, for each way.
4. Pages it cannot measure are counted apart. More than 2% of the unblurred pages: failed.

0.35 and 0.7 pixels are reported. Reported apart: pencil, pale, thin, thick pens; lined, grey-squared, dark-squared, dotted paper; the same strokes on another paper; the same page at 1,000, 1,600 and 2,800 pixels. If 90% and 5% cannot both be reached, the curve between them is shown and nothing is bent.

**The old blur check** (limit 0.24 on the lines V9 reads, Task E) on the same pages, as sent by chat, in the same table.

**Proves it wrong:** an unblurred page with a thick or thin pen, or on another paper, is called blurred in more than 10%; or a blurred one is missed in more than 20%; or shake is caught at least 15 points less than the Gaussian.

**What I have seen so far:** only build people. At 5% false calls on sharp pages, left-out build people with 1 pixel or more were called in 98%; sharp stand-in photos were called more often (11%) than scans (2%); shake was the weakest (94%). **I expect** rule 1 to hold, rule 2 to fail for photos by a few points, rule 3 to hold, and the old check to stop a third of the ordinary photos.

## Addition, before a judging page was opened
On the 95 people of the line the first version failed: at its best line 15% of sharp pages called, 73% of blurred ones caught. Cause, seen on the pictures: it measured the DESK. On a speckled table (drawn by program) soft blotches were taken for strokes, and 10 of 11 sharp photos counted as too soft. Now areas where nearly everything is a bit dark are left out (writing is sparse, a table top is dense): `sparse`, limit 0.45, chosen on 70 build people (speckled: 25% falsely called before, 0 after; no page lost; 0.30 lost pages). Formula and line are fitted again on the same people. The rules stay. The report names the first version.
Also counted in the report: sharp stand-in photos by kind of desk.
