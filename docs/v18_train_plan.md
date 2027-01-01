# V18 training script: which switches are tested before V18, in which order

January 1, 2027, second version, after the PC's review; still before any of these trainings. Script: `scripts/v18_train.py`. Training and practice pages only.

**Control = the script without any switch = today's recipe** (sources in turn, 2,500 lines of each at most; resolution loss 0.3, photo simulation 0.3, average of the weights 0.999, rate 0.0002 down once a round). Every gain is measured against the control, never against older readers.

**Every test:** the same cut lines in both arms, two readers an arm. Run **A** leaves out F1 (FLUX.1, Z-Image, web FLUX), run **C** leaves out F3 (Qwen and all it drew or redrew). Judged on web FLUX (62 pages), FLUX.1 (24), Qwen (48), as they are; limit at 1% of the real practice pages that got an answer; under 4 lines = missed. "Gain" = average of the three groups, its 90% range drawn over TEXTS and readers, not pages. One try each. The winner is the start of the next test.

| | Test | Switch | Goes in if |
|---|---|---|---|
| 0 | **The script itself** | none | Run A within 10 points of today's readers on web FLUX (30%) and FLUX.1, run C on Qwen (83%). If not: find the mistake, run nothing else. |
| 1 | **Fixed shares** | `--balance family` | Gain at least 5 points, 90% range above 0, web FLUX not lower, no more real phone photos flagged. |
| 2 | **Worst family** | `--worst` | The worst of the three groups +5 points, known tools at most -5, real pages flagged not more. Only if test 1 passed. |
| 3 | **Blur** | the arm Task 24 picks | **Off until Task 24 has answered.** Then: real practice pages blurred by 0.7 and 1 pixel flagged at most 2%; gain not under -3; AI pages blurred by 1 pixel caught at most 10 points less than sharp ones (the door). |

Messy homework and Mage-Flow are new pages, not switches: they go into both arms of every test.

**Real side.** With `--balance family` the script stops if under a third of the real lines are phone photos, or if a line would be drawn more than 20 times. Small families need smaller shares or more pages, not `--repeat-ok`. At 48,000 lines and 4 rounds a source with a share of 1/12 of its side needs at least 400 lines, about 17 pages.

**Time**, 3,000 steps of 64: V17 trained at 540 lines a second, so **6 minutes a reader**; about 9 if preparing the lines is the brake. An arm (2 runs, 2 readers) 25 to 35 minutes, all four tests 2 to 3 hours plus judging. Cutting once: 2.2 seconds a page and core.

**What this can carry.** One web FLUX page is 1.6 points, one FLUX.1 page 4; the Qwen pages hold only about 27 texts. A true gain of 5 will often not be seen. These pages have been judged many times. So the tests choose settings; they prove nothing about V18.
