# V18 human study 1 (CSAFE): results

December 30, 2026, 22:42 Toronto. Human pages only. V9, V17 and all locked tests were not touched. No detector was trained.

**Result: FAILED its own rule. 2 of 4 requirements passed.** The rules were committed before the one full run (docs/v18_csafe_plan.md). The measurements recognise a person well, but they do not give a safe "normal human" range.

| Requirement | Needed | Result | |
|---|---|---|---|
| 1. Line finder (with second try) reads the clean scans | 95% | 180 / 180 | PASS |
| 2. Pages of new people inside the human range | 90% | 33 / 45 (73%) | **FAIL** |
| 3. No simulated capture lowers that by more than 5 points | at most 5 | blur: 26 / 45, 16 points lower | **FAIL** |
| 4. Same writer closer than different writers (AUC) | 0.80 | 0.998 (95% interval 0.988 to 1.000) | PASS |

Data: 60 CSAFE writers, the same text once in each of three sessions at least three weeks apart, 180 pages. 30 writers to fit, 15 to calibrate, 15 to evaluate.

## What it means
1. **People write very consistently.** For 44 of 45 pages the most similar other page was by the same person, weeks apart. 76 to 94% of the variation in each measurement is between people. Slant is the most personal (94%).
2. **Unusual people are unusual every time.** 12 real pages fell outside the range, and 9 of them come from 3 of the 15 writers, in all three sessions. One of them simply leaves wide gaps between letters. A detector that treats unusual writing as AI would accuse the same people again and again. **Do not use "outside the human range" as evidence of AI.**
3. **False alarms must be counted per person, not only per page.** Three pages by one writer are close to one observation.
4. **Shape can be measured without depending on ink strength or shadow,** once the ink is levelled first. Slant, letter shape and spacing also held up under blur. Pen width and how filled the letters are did not (shifts of 2.0 and 3.5 times the normal session-to-session change). Leave those two out, or measure image sharpness first.

## A weakness in the live page reader (reported only)
Pages out of 45 on which at least 4 lines are found. Fewer means no verdict, not a false accusation.

| Simulated capture | V9 as it is online | With the second try |
|---|---|---|
| Clean scan | 45 | 45 |
| Half ink strength | **0** | 20 |
| Blur | 22 | 43 |
| Half resolution, JPEG | 29 | 45 |
| Shadow | 45 | 45 |
| Tilt of 4 degrees | 44 | 45 |

Cause of the faint-ink loss: the cleanup cuts ink at a fixed 60% of the paper brightness. The levelling step in this study measured all 45 faint pages. Putting it in front of the line finder has not been tested, and the live site was not changed. It would also change the pixels the detector scores, so it needs its own false-alarm test.

## Limits
- The captures are simulated. Half ink and shadow have no added noise, so their perfect stability is partly by construction. Real phone photos are needed.
- One text, one scanner, adults who took part in a study. No homework, no math.
- 15 evaluation writers are few. Exploratory check after the run: over 300 random re-splits of the same 60 writers, on average 94% of pages were inside, but 5% of the splits were at 82% or lower. This split was an unlucky one, and the size of the swing is itself the problem. The result of the committed run stands.
- No AI pages, so nothing here is about catching AI.
- The 60 writers may overlap with CSAFE pages used before (12 in blind test 2, 74 practice pages in V17). This must be checked on the project PC. None of them may be in a future final test.

## Next steps, recommended
1. **On the PC:** compare the writer numbers below with all CSAFE pages used so far, and report only how many overlap.
2. **AI source test on the PC:** can a tiny model tell who made each AI page? V17 caught 6 of 7 own Gemini pages and 1 of 39 from the web, so this targets the actual failure. Leave Google pages out because of their terms.
3. **Same 10 stable measurements on AI pages** whose licence allows it (FLUX.2 klein 4B, own drawn pages), compared with human pages of the same text. Useful question: is AI writing *too consistent* or *not consistent enough* within a page? Look for that, not for "unusual".
4. **Separate small update for the live site:** second try plus ink levelling, with its own false-alarm test.

## CSAFE writers used here
  fit: 0004 0005 0025 0038 0095 0131 0150 0227 0284 0289 0306 0314 0330 0337 0359 0378 0380 0382 0397 0431 0443 0481 0569 0586 0620 0627 0637 0642 0683 0702
  cal: 0012 0043 0062 0085 0136 0153 0157 0191 0403 0412 0463 0493 0560 0599 0604
  eval: 0024 0073 0075 0093 0123 0184 0216 0394 0441 0500 0559 0619 0644 0671 0719

Reproduce: scripts/v18_csafe_fetch.py, scripts/v18_csafe_study.py, scripts/v18_csafe_outside.py. Numbers: results/v18_csafe.json.

Source: Crawford, Ray, Carriquiry, Kruse and Peterson, CSAFE Handwriting Database v2, Iowa State University, https://doi.org/10.25380/iastate.10062203.v2, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Licence read at the source record and in its readme, which also mentions informed consent. Changes: pages selected, measured and digitally degraded. No endorsement implied. No page image is shared.
