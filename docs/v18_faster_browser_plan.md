# V18 Task U: the same lines in the browser, at most half the time

Written before any change to `demo/app.js` and before any timing. Compared with the `demo/app.js` of commit d67b9ef ("old").

**Idea.** Only the way of computing may change, never a result. So the test is not "similar lines" but **the same bytes**, for all six settings (V9, each step alone, all four), not only for V9.

**Pages.** The CSAFE scans of Task L cannot be fetched from here (the site is closed to this machine). Stand-ins: `tests/browser/pages_make.py` draws scans of 2550 x 3300 pixels in handwriting fonts, with every word moved, turned and bent. `lines_make.py` then makes the same seven kinds as in Task L (scan, `degrade`, `photo`, ruled or squared paper, faint ink, drawn holes, empty paper on a desk).
- Development: 28 pages, seed 0.
- Evaluation: 168 pages, 24 of each kind, other seeds, opened once at the end.

**Rules**
1. The new lines are byte for byte the old ones, for all six settings, on every evaluation page.
2. With all four steps on, the typical page (median) and the slowest page each take at most half the old time. Old and new are timed one after the other on the same page, in one tab, with nothing else running. The faster of two runs counts, for both.
3. The three rules of `docs/v18_browser_lines_plan.md` pass on the evaluation pages: same number of lines as Python on 98% of pages, lines at most 3 grey levels apart for 95% of lines, V9's lines byte for byte as before.
4. The existing tests pass, and nothing is switched on: `detector_pages.json` is not touched.

**Limits.** Stand-in pages are cleaner than real ones. The PC should repeat rule 3 on the CSAFE pages of Task L. Times are those of this machine; only the ratio carries over.

---
# Repeat on real scans (written January 1, 2027, before any real scan was fetched here)

The site with the CSAFE scans was opened to this machine after the report. `demo/app.js` stays as frozen in 72402b4; it is not changed whatever comes out.

**Pages.** Exactly those of Task L: `lines_make.py DIR results/v18_letters_writers.json eval 24 1`, 168 pages from the scans of the 100 evaluation people of study 2. Only the one page per person that is needed is fetched.

**Rules.** Rules 1, 2 and 3 above, unchanged: same bytes in all six settings, median and slowest page at most half the time on a quiet machine, and the three rules of Task L. If one fails here, Task U has failed, whatever the stand-in pages said.
