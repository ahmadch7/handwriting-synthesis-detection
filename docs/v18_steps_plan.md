# V18 Task M: which line steps are needed?

Written before the measurement. Code: `scripts/v18_steps_study.py`.

Four options of `page_lines()` are planned for V18: `rescue`, `level`, `real_holes`, `paper`. Each one must also run in the browser, where it can go wrong. So each has to earn its place.

**Pages:** 100 people, one page each, in five forms (scan, `degrade`, `photo`, faint ink at 30 to 55%, lined, squared or dotted paper), and 100 photos of empty paper. Eleven sets of steps: none, each alone, all, all but one, and rescue with real holes.

**Measured:** pages with at least 4 lines; pages with the right number of lines (within 20% of the clean scan); length of text found, relative to the clean scan with `real_holes`; empty photos that give 4 lines.

**A step is needed** if taking it out of the full set costs, in any form, at least 3 points of pages with 4 lines, 5 points of pages with the right number of lines, or 3% of the text length, or if it adds at least 3 points of false lines on empty paper. Otherwise it is left out.

A step that is only needed for one rare form is recommended with that remark. I wrote three of the four steps, so the rule is fixed before the numbers.
