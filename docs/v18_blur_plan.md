# V18 Task E: no verdict on a blurred page

Written before a page of the evaluation people was scored. Code: `stroke_sharpness()` in `src/hwsd/detector/lines.py`, `strokeSharpness()` in `demo/app.js`. Limit: `min_sharpness` in `src/hwsd/weights/detector_pages.json`. Evaluation: `scripts/v18_blur_study.py`.

**Why.** V9 as it is online called 15 of 95 real pages AI when they were blurred by 2 pixels. The project PC found the same on other scans (8 of 167). V9 learned AI lines that are softer than scans, so it takes blur for a sign of AI.

**What.** Measure how steep the stroke edges are in the 64-pixel lines the model sees, relative to the ink depth (75% point, median over lines). Below the limit the answer is "Too blurred to judge" and a request for a sharper photo. No score, no line scores and no heatmap are shown. It can only take a verdict away. Single digital lines are not touched.

**Choosing the limit.** 60 people of study 1, 17 simulated captures. Of four measures this one separated best. The sharpest wrongly flagged page had 0.262, the least sharp clean scan 0.294. **Limit 0.27.** A milder limit of 0.24 would have missed one of 32 false flags; it is reported next to it.

**Known cost.** At 0.27, 23 of 53 simulated phone photos lost their verdict on the development pages. AI pictures are often soft too, so V9 will catch fewer. Both must be measured on real photos and AI pages on the PC before the owner decides.

## Rules
People: all 175 CSAFE writers that no earlier cloud study had measured (results/v18_blur_writers.json), one page each, 17 captures.
1. At most 1% of the sharp pages (the scans as they are) lose their verdict.
2. No person is called AI in any capture.
3. A verdict is never added or changed (`tests/test_blur.py`).
4. The browser demo gives the same answer as the Python package on every test picture (`tests/browser/blur_check.mjs`): same verdict, score within 0.02, sharpness within 0.01.

**Not on the live site.** This is on a branch. Merging it into main would switch it on for the website and the package.
