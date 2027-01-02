# Task 46: strokes of the real page that stayed in an AI page, line by line. Rules before the judging

January 2, 2027. Script: `scripts/v18_kept_lines.py`. An image tool is shown a real page and writes another answer in that hand. Sometimes it keeps real writing. A page with more than 20% kept writing is thrown out; below that, single lines with real strokes would be called "AI" in training. This finds those lines.

**Method** (numpy and OpenCV, one processor)
1. Both pages become ink without paper, shadows and ruling (ruling = what stays dark along a stretch longer than any stroke). A line of writing is made at most 56 pixels high.
2. The AI line is cut into overlapping pieces about 1.6 line heights wide (three or four letters). A box much taller than a line is looked at in bands.
3. Each piece is looked for on the real page, first coarse, then to a part of a pixel: sizes 0.875 to 1.125, up to 70 pixels from the place the size explains. Every piece may have moved on its own.
4. Laid on the best place, a column of writing fits at a correlation above 0.80. A run of fitting columns counts only if it is at least 0.8 line heights long AND fits as a whole at 0.98 (short) to 0.955 (long). So a single letter that happens to fit counts for nothing.
5. Share of a line = ink in such runs / all its ink. **Limit: 0.15. At or above it a line is called copied.**

**Pages.** By program: a page in one hand (UJI Pen Characters 2, 60 people, CC BY 4.0), and an "AI page" in the SAME hand with another text, same pen, slant, size and row distance. Then pieces of the real rows take the place of the new words: one row with 33 to 50% of its ink, one with 50 to 85%, one whole row, and one row with a single word. The other 5 to 8 rows are clean. Who wrote each pixel is known. Every letter is one of the person's two samples, drawn at random, bent anew and trembling: the hand repeats itself but not exactly. Lines are cut by `page_lines`; the truth is counted inside the same box.

**Who builds, who judges.** 42 hands and two thirds of the open answers (data/v18_student_texts.json, English) to build; the other 18 hands and the other third of the answers to judge. Real scans (CSAFE, `*_s01_pLND_r01.png`): every second person to build, the others to judge. All limits above were chosen on the build side.

**Conditions**, each alone, 36 pages each (two a hand): nothing moved; shift up to 30 pixels; size 0.9 to 1.1 (about the corner or the middle); pieces moved apart (each on its own up to 30 pixels sideways, up to a fifth of the row distance up or down); ink darker or lighter (0.5 to 1.5); blur or JPEG; the same ruled or squared paper on both pages; AI page smaller (0.6 to 0.85); all together. Clean only: the same words by the same hand, nothing moved and all together. Real ink: pieces of a real scan carried over, all together; a real scan against itself with its rows exchanged (the same person's own rows, other words, real ink).

**Rules**
| | |
|---|---|
| 1 | at least 95% of the copied lines (30% of the ink or more carried over) are found, in EVERY condition |
| 1b | at least 95% of those with only 30 to 50%, all conditions together (about 12 to 30 a condition are too few alone) |
| 2 | at most 2% of the clean lines are lost, in EVERY condition, the same words by the same hand included. Clean: below 2% of the ink, because a loop of the next row may reach into the box |
| 3 | the share is within 10 points of the truth for 90% of the lines with something carried over, all conditions together. Clean lines are left out of this rule, they would make it easy |
| 4 | at most 5 seconds a page |

Lines with 2 to 30% carried over (mostly one word) are counted apart, without a rule: how many are seen at all, how many are called copied.

**Reported without a rule**, to know where it ends: the kept strokes redrawn a little or more (smooth bending of 3% and 8% of the letter height), the AI page turned by 1 to 2 degrees, the same words by a hand that has only ONE form of each letter.

**Why these limits** (build side, last rounds, 42 pages a condition). A run must fit at 0.98 to 0.955:
| lowest fit, short to long run | copied lines missed when redrawn by 3% | clean lines lost: same words by the same hand, all together | the same words, one form a letter |
|---|---|---|---|
| **0.98 to 0.955 (chosen)** | 6 of 134 | 0 of 336 | 4 of 435 |
| 0.97 to 0.945 | 2 of 134 | 4 of 336 | 13 of 435 |
| 0.96 to 0.935 | 0 of 134 | 12 of 336 | 43 of 435 |

**What I expect.** On the build side no copied line was missed and none of the clean ones lost in the last round. So I expect to pass. Weakest: small one-word pieces, redrawn strokes, real scans with rows that run into each other.

**What proves it wrong.** One condition with more than 5% missed, or the same words by the same hand above 2%: then it is not fit for cleaning training pages. What the judging CANNOT prove: how real tools change the strokes they keep. No page of a real tool was seen here.

**Once.** `judge` refuses a second run. Nothing is changed afterwards; looking at failures afterwards is allowed and will be said.
