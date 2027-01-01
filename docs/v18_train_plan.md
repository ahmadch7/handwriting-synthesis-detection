# V18 training script: which switches are tested before V18, in which order

Written January 1, 2027, before any of these trainings. Script: `scripts/v18_train.py`. Practice and training pages only. Decoder copies, the new line cutter and the photo conditions are out.

**Every test:** the same lines for both arms (cut once), two readers an arm, last step, `--lr` and `--weight-decay` as in the PC's left-out readers. Two runs: **A** leaves out F1 (FLUX.1, Z-Image, all web FLUX pages), **C** leaves out F3 (Qwen, with its homework). Judged on web FLUX (62 pages), FLUX.1 (24) and Qwen (48) as they are, limit at 1% of the real practice pages; fewer than 4 lines is missed. "Gain" = average of the three groups. The winner of a test is the start of the next one. One try each.

| | Test | Switch | Goes in if |
|---|---|---|---|
| 0 | **The script itself** | `--balance lines` | Run A lies within 10 points of today's readers on web FLUX (30%) and FLUX.1 (42%), and on known tools. Otherwise look for the mistake; nothing else is run. |
| 1 | **Blur, safety first** | `--blur real` | Real practice pages blurred by 0.35, 0.7 and 1 pixel (on 1,024): flags fall to half or less and to at most 2%. Gain not under -3. AI pages with the same blur: at most 5 points less caught than without the switch. If only the last point fails: `--blur both`, once. |
| 2 | **Fixed shares** | `--balance family` | Gain at least 5 points, 90% range above 0, web FLUX not lower, no more real phone photos flagged. |
| 3 | **Worst family** | `--worst` | The worst of the three groups gains at least 5 points, known tools lose at most 5, real pages flagged not more. |

If test 1 finds no flags to halve without the switch (under 2% at every blur), it is not needed: leave it off.

**Why this order.** 0 finds my mistakes before they look like results. 1 is about false accusations. 2 and 3 are about catching more, and 3 only makes sense with fixed shares.

**Time** for 48,000 lines and 4 rounds = 3,000 steps of 64. V17 trained at 540 lines a second on the PC: **6 minutes a reader**. If preparing the lines is the brake (about 35 ms a line and core here, ten workers), 11 minutes. So an arm (2 runs, 2 readers) takes 25 to 45 minutes, all tests 2 to 3.5 hours plus judging. Cutting, once: 2.2 seconds a page and core, about 4 minutes for 1,000 pages.

**What the numbers can carry.** One web FLUX page is 1.6 points, one FLUX.1 page 4. A gain of 5 on the average is near the smallest that can be seen. Four tests on worn practice pages: about one in five sets shows a false winner by luck. So nothing here is a result about V18, it only chooses settings.

**Then V18:** all families except the never-seen tools, limit, old tests, sealed test. Not before the open points of the training plan are closed: real homework photos, a fourth family, new people.
