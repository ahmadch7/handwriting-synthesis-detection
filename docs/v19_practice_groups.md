# Practice groups for V19: facts behind reports/V19_CLOUD_Choice.txt

**Correction, January 2, 08:20:** the list below says that no practice group holds V9's old lessons. That was wrong: the PC has 319 practice pages of older tools (V9 catches 264), pasted letters, drawn pages and about 1,600 real pages (`V18_Tasks_for_cloud_Claude.txt`, 06:54). The texts here could not show it.

```
PRACTICE GROUPS FOR V19: FACTS, NOT A RULE. Jan 2, 2027. Sources: R = V18_Result.txt, S = V18_status.txt, T = V18_Tasks.txt, P = V18_Training_Plan_Now.txt, F = V18_final_py.txt (v19_material), with line. "?" = not in the material.
"Used" = results on that group that decided something, counted by me from S. The referee counted about 15 decisions on the real pages by Dec 31 (reports/V18_CLOUD_Referee.txt, point e); at least 8 more came on Jan 1 and 2.

AI GROUPS (R20 to R27; pages WITH AN ANSWER; 461 together)
  group            pages   caught V18/V9  texts or persons                            used to decide (S line)                                       same tool in V18/V19 training?
  Qwen              161     112 / 0       48 pages = 27 texts, 20 = 15, 24 homework   about 8: 105, 119, 148 (homework, messy), 152 cutter,         YES (F3: 120 pages from untidy starts + 3). Mostly other
                                          = 12, 24 messy = 12 (T249), 24 redrawn,     213 prompts, 240 copies, pilot A/B (P9)                       prompt style: 30% not caught although the tool was learned
                                          30 other prompts (S213). Parts I find sum
                                          to 170 or more, not 161: PC, which are in?
  students' hands    31      29 / 0       ? each page starts from a real answer       1: pilot A/B, 100% and 100% (P9): AT THE CEILING              YES (FLUX.2, 131 pages, the SAME recipe). Cannot separate versions
  FLUX.2             52      35 / 2       54 prompts, 21 texts (S56)                  about 6: 50, 59, 92, 181, 189, 202                            YES (643 pages, most of all)
  Z-Image           104      90 / 1       54 as FLUX.2 + 54 styles (S59)              about 6: 50, 59, 92, 181, 189, 202                            YES (120 pages)
  Mage-Flow          44      37 / 2       48 pages, ? texts (the 27 of Qwen likely)   2: 194, 240                                                   YES (120 pages)
  FLUX.1             20       5 / 0       24 pages, 20 prompts or fewer               about 6: 68, 73, 92, 181, 189, 202                            YES (119 pages), and still only 25% caught
  web FLUX           49       8 / 0       62 pages; 41 of 47 by ONE collection (S85, S86)  about 8: 59, 73, 79, 92 (worst group), 152, 181, 202, 240     tool yes (FLUX.1), makers no
  NO GROUP IS A TOOL THAT V18 HAS NOT LEARNED. "Unseen tool" is only measured by the runs with one family left out (F1, F2, F3, F4; one reader each, running: R34, P15). If V19 wants that number it must train such runs again: one more reader a family.

REAL GROUPS (R28: 0 of 534 flagged, V18 and V9)
  phone photos      154 answered of 189   persons NOT KNOWN, never counted (S176)     all about 23 decisions                                        other pages of the same COLLECTIONS are trained on (T211)
  scans             126 of 146            ? ; the 20 missing hold one short sentence  the same                                                      "for some collections other people", not counted
  other real pages  106 of 106            ?                                           the same                                                      the same
  held-out notes    148                   8 PERSONS (held.json)                       1: pilot A/B                                                  persons no; same GitHub sets yes. No persons in V9 either
  real answers       61 (held.json, P12)  writers unknown; the file has no names      1: pilot A/B. NOT in the 534 as far as I can see              maybe the same student on both sides: cannot be excluded
  154 + 126 + 106 + 148 = 534. CEILING HERE TOO: 0 flagged for everybody, so false alarms at the final limit separate nothing. Only "AI caught at the version's OWN limit" can.

CALIBRATION (sets the limit, not practice): V18 3,850 pages (R8), persons not counted. V9 online: 2,192 answered: 233 GNHK, 1,674 IMGUR5K, 285 CVL (70 writers) (results/v9_pages.json).
  V10 to V12: 3,552: 243 GNHK, 1,917 IMGUR5K, 351 CVL, 688 web, 197 printed, 79 COMPUTER FONTS, 77 other scripts (results/v12_pages.json). The last 300 or so of V18: ?

WHAT IS MISSING: V9's OLD LESSONS. No group above holds One-DM, VATr++, DiffBrush, fonts, CONSTANT, pen strokes, pasted letters or Claude pages. They exist only as TEST pages: c (160: One-DM, unseen fonts, CONSTANT, VATr++,
40 each, README 150), d (44), h (80), i (6). Those may not be used, not even "to have a look". So a V19 picked on today's groups is picked for what V18 is already good at, and blind for the reason V18 failed.

WHAT THE PC COULD HOLD BACK TODAY
  1. LINES THAT LIE THERE ALREADY, in folders "val", which V18's script refuses for training (F188): data/m5_mix/val/fake 300 lines, half One-DM, half fonts (README 240, build_mix.py 9); data/m13_diffbrush/val/fake 160 (v9_run.ps1 18);
     data/m6_vatr/val/fake ? ; data/v2_new/val/fake ? (One-DM). Put 10 lines on a page as v8_eval.fake_pages does: about 15 One-DM, 15 fonts, 16 DiffBrush, some VATr++ pages = 50 TO 60 PAGES. Writers: IAM validation, other people than train
     and test. Weak: V1 to V9 took their line limits (V1 to V6 perhaps their best round) from these lines; the fonts are V9's OWN 7 training fonts, point c has 6 others.
  2. NEW PAGES WITH THE OLD TOOLS, the cleanest: 40 pages each. Fonts: minutes, 10 or more handwriting fonts that are in no list. One-DM: 1.8 s a word (README 234), 40 pages of 60 words = 72 minutes of the card. VATr++, DiffBrush: scripts are
     there, time ?. CONSTANT was never trained on and may stay so: 40 new pages with other style writers and texts would be the only "old tool nobody learned". Style pictures from IAM validation writers, never from the test writers.
  3. OUT OF TODAY'S F5 TRAINING LINES (26,707 usable a round, P/S223): by tool AND by the person or font behind the page, for example 40 pages each of pasted letters, drawn strokes, pen-stroke model = 120 pages, under 1,000 lines.
     NOT One-DM, VATr++, DiffBrush from there: V9 was trained on them and V19 starts from V9, so a held-back page would measure memory. The same doubt for every tool V9 knew. Counts a tool: "v18_final.py table" prints them.
  4. FOR POINT h: 30 student pages of pasted letters (val of data/ai_pages/glyph_student, NIST and UJI hands, S228) with 30 real partners (S232). Drawn, looked at, never used to decide, V18 did not train on that folder.
     UJI hands are also in the cloud's own trials; NIST hands may stand behind F5's pasted pages: check the persons.
  5. FOR d: the "val" list of outputs/v11/lists.json (image-model pages from the web, by source). Number ? (at most 1 in 12 of a source, v11_build.py 254). FOR i: nothing.

DOUBTS
  a. PART OF "V18 FORGOT 33 OF 160" MAY BE THE LIMIT, NOT THE MEMORY. V9's 140 / 134 stand at ITS online limit, 0.72 log-odds, from 2,192 handwriting pages. With the larger calibration of V10 to V12 V9's own limit was 2.24 and it caught 71 / 71
     (README 206, 207; results/v12_pages.json), because ONE COMPUTER-FONT PAGE scored highest (0.851; the highest handwriting page 0.625). V18 was held to 3,850 pages and caught 107 / 100. So on equal calibration (IF the font pages are in the 3,850) V18 is probably not worse
     than V9 on c. Free question for the PC, from saved CALIBRATION scores only: which page sets V18's 1.22, and is it handwriting? The rule stays as it is (V9 as it is online).
  b. Old lessons need the same yardstick: every version at its OWN limit (3,850 pages + 0.5), not at 1% of practice. At 1% the limit hangs on 4 to 5 pages and moves by about 0.5 (T209).
  c. Few texts: 27, 15, 12, 12, 21. Differences must be drawn over texts, and FLUX.1's 20 pages move 5 points a page.
  d. Averages over pages let Qwen and Z-Image (265 of 461) decide. Averages over groups let FLUX.1 (20 pages) weigh as much as Qwen.
  e. Two groups are at the ceiling (students' hands 94%, real 0%), so only Qwen, FLUX.2, Z-Image, Mage-Flow, FLUX.1, web FLUX and the NEW old-lesson pages can tell versions apart. All six have been looked at 2 to 8 times.
  f. Two readers of the same recipe differ: today's pairs by 2 to 3 of 48 pages (docs/v18_train_plan.md, test 0), and two readers each miss a true lead of 5 points 3 times in 4 (reports/V18_CLOUD_AB_Rule.txt).
```
