# V18 Task B: ink levelling in front of the line finder (option, off by default)

Written before the run on the 100 evaluation writers. Code: `page_lines(..., level=True)`, check: `scripts/v18_level_check.py`.

**Problem.** The page cleanup cuts ink at a fixed 60% of the paper brightness, so pages in faint ink give no lines and no verdict.
**Change.** Only when fewer than 4 lines are found: even out the light, stretch the ink until the darkest strokes are black, and look again. A page that already has 4 lines is never touched, so no existing verdict can change.
**Not the live site.** The option is off, the settings file of V9 is unchanged, and the browser demo (JavaScript) does not have it.

**Pages.** 200 long pages of 100 people (the evaluation writers of study 2, real scans) and seven simulated captures of each. Eight study 1 pages were looked at before.

**Rules**
1. No page that V9 already judges changes its score.
2. On pages at half ink strength, levelling gives a verdict for at least 80% of those without one.
3. V9 with levelling flags no person that it does not flag today, in any capture.
4. Blank, ruled and shaded empty paper still gives no lines (`tests/test_level.py`).

**Limits known in advance.** Simulated faint pages, one scanner, no pencil on rough paper, no photos from real phones. The project's own real pages and its 602 pages without handwriting must be run on the PC before this could go online: new verdicts are also new chances for a false alarm.
