# V18 training script: which switches are tested before V18, in which order

January 1, 2027, third version, after the PC's reviews; before any of these trainings. Script: `scripts/v18_train.py`. Training and practice pages only.

**Control = the script without a switch = today's recipe** (`--balance today`: 26,000 real, 14,000 older AI, 8,000 lines of the run's own tools, the same in 4 rounds). Every gain is measured against a control trained by the same script, never against older readers. Test 0 is the one exception.

| | Test | Arms | Goes in if |
|---|---|---|---|
| 0 | **Is the script right?** | Today's run A: `--own flux2 zimage --leave-out-source flux1 "web flux"`: **Z-Image in**, FLUX.1 and web FLUX out | Against the scores of today's readers A on the 48 Qwen pages, page by page: another verdict on at most 5 pages and a mean difference of at most 0.7 (today's two seeds: 2 to 3 pages, 0.46). Web FLUX (30%) and FLUX.1 (42%) within 8 points. Old limit: all 441 real pages counted. If not: find the mistake, run nothing else. |
| - | **New baseline** | FA: F1 out (FLUX.1, Z-Image, web FLUX). FC: F3 out (Qwen and all it drew or redrew) | No test. From here on the limit is 1% of the **answered** real pages. |
| 1 | **Blur** | Task 24 picked none (reports/V18_CLOUD_Blur_Trial.txt): "real" cures but opens the door, "both" and "match" cure only half. `--blur` stays off unless the PC's own test on real readers decides otherwise | On answered practice pages blurred by 0.7 and 1 pixel: flagged at most 2% of scans and web pages, at most 5% of phone photos. Gain not under -3 points. AI pages blurred by 1 pixel: at most 10 points less than sharp ones. |
| 2 | **Fixed shares** | `--balance family` | Gain at least 5 points, 90% range above 0, web FLUX not lower, no more real phone photos flagged. |
| 3 | **Worst family** | `--worst` | Only if 2 went in. Worst group +5 points, known tools at most -5, real pages not more. |

**Gain** = average of web FLUX (62 pages), FLUX.1 (24) and Qwen (48) as they are, each left out of training; under 4 lines = missed. Two readers an arm. Ranges are drawn over **texts** for our own pages and over the **person who made them** for web FLUX, never over pages. Real side: scans, web pages and phone photos apart, people next to pages. One try each; the winner is the start of the next test.

Messy homework and Mage-Flow are new pages, not switches: they go into both arms of every test after test 0.

**Real side.** With `--balance family` the script stops if under a third of the real lines are phone photos or a line would be drawn more than 20 times. Small families need smaller shares or more pages, not `--repeat-ok`.

**Time**, 3,000 steps of 64: V17 trained at 540 lines a second, so **6 minutes a reader**, about 9 if preparing the lines is the brake. Test 0 about 20 minutes, every arm after it (2 runs, 2 readers) 25 to 35. All together 2.5 to 3.5 hours plus judging. Cutting once: 2.2 seconds a page and core.

**What this can carry.** The 48 Qwen pages hold 27 texts; one web FLUX page is 1.6 points, one FLUX.1 page 4. A true gain of 5 will often not be seen, and these pages have been judged many times. The tests choose settings; they prove nothing about V18.
