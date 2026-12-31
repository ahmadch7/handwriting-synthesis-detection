# V18 Task F: a page cleanup that removes real holes and keeps the letters

Written before the evaluation pages were measured with it. Code: `find_holes()` and `drop_real_holes()` in `src/hwsd/preprocess/pipeline.py`, used by `binarize(..., real_holes=True)` and `page_lines(..., real_holes=True)`. **Off by default. V9 keeps `drop_binding_holes()`**, because that is what it was tested with.

**Problem.** `drop_binding_holes()` removes marks when 12 small ones stand near a page edge. The first and last letters of a full page do that too: on 36 development pages it deleted 15% of the ink (at most 24%).

**Change.** Holes made by a machine are solid, of one size, on one straight line and evenly spaced. A binding needs at least 8 such marks over 30% of the page height. A ring binder needs 2 to 7 large solid circles on one line. Only what lies inside these places is removed; a hole that touches a letter is cut out of it.

**Development:** 36 pages of study 1 with six kinds of drawn holes. **Evaluation:** 200 pages of the 100 evaluation people of study 2 without holes, and 600 with drawn holes with other random seeds (round and square spirals, slots, torn spirals, two and four ring holes; dark to medium desk, up to 2 degrees tilt, left or right).

1. Full pages without holes: no page loses more than 0.5% of its ink.
2. Pages with holes: at most 0.5% of the writing is lost on 95% of pages.
3. At least 95% of the spiral and slot holes that the cleanup sees as ink are removed.
4. At least 70% of the ring binder holes are removed. The old rule was never meant for them.
5. Not more pages with fewer than 4 lines than with the old rule.

**Limits known in advance.** The holes are drawn. Metal wire, shadows and photos at an angle are not in it. Holes on white backing are not dark and are not looked for. The browser demo does not have this option.
