# Faster lines in the browser for V9

Written before the change to `demo/app.js` and before any timing on this branch. Branch `claude/v9-faster-lines`, from `main` at efdbe7f (0.5.3). **Not online.** Merging it into `main` publishes it, and that is the owner's decision.

**What.** The parts of V18's Task U (branch `claude/optimistic-planck-2jcjjy`) that V9 uses, and nothing else:
- the search for the slant reads the picture once, not once per pixel
- ruled lines are found by counting runs, the paper with two looks per pixel
- the paper is worked out once per page, not twice

Not taken over: V18's new line steps (they do not exist on `main`), and the shortcuts inside the second try, because V9's settings file does not switch the second try on.

**Pages.** The 168 pages of V18's Task L, made from the CSAFE scans of 100 people. The same code has already passed on them on the V18 branch, so this is a check of the move, not a fresh test.

**Rules**
1. Lines byte for byte those of `main`, on every page, with V9's settings. The same with the second try switched on, because it uses the shared parts too.
2. The whole answer is the same as on `main` on every page and on the demo's three sample files: verdict, page score and every line score to the last digit, sharpness, and the texts.
3. With V9's settings the typical page (median) and the slowest page each take at most half the time for the lines. One tab, nothing else running, the faster of two runs for both.
4. The Python tests pass. No model file, settings file or Python file is touched.

If one fails, the branch is not offered for merging. The time of the whole answer is reported too, without a rule.
