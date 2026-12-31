# V18 Task L: the browser demo must cut the same lines as Python

Written before the comparison on the evaluation pages. Code: `demo/app.js` (`findHoles`, `dropRealHoles`, `levelInk`, `penMarks`, `findPaper`, `onlyPaper`, `pageLines`). Test: `tests/browser/lines_make.py` and `tests/browser/lines_check.mjs`.

The four steps are read from `detector_pages.json` (`rescue`, `level`, `real_holes`, `paper`). None is set there, so **V9 works as before**, in Python and in the browser.

**Development:** 28 pages of 4 people. **Evaluation:** 168 pages, 24 of each kind (scan, `degrade`, `photo`, ruled or squared paper, faint ink, drawn holes, empty paper on a desk), pages of the 100 evaluation people of study 2, new random seeds. Six settings: V9, each step alone, all four.

Rules, for all four steps together:
1. The same number of lines on at least 98% of pages.
2. Lines at most 3 grey levels (of 255) apart on average, for 95% of the lines on those pages.
3. With V9's settings the new `app.js` cuts lines that are byte for byte those of the old one, on every page.

Reported next to it: each step alone, each kind of page, and the time a page takes.
