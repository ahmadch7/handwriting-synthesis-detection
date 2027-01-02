# V19: what does the strict limit cost, and how often does a good version fail by luck? Method, before the numbers

January 2, 2027, task 55 inside 57. Script: `scripts/v19_limit_price.py`. **The pass rule is not touched. This is a question for the owner.**

**The limit today.** Highest of all real calibration pages (V18: 3,850) plus 0.5 log-odds. V18: 1.22, V9 online: 0.72 (2,192 pages).

## 1. The price, in AI pages caught (command `table`)
Every AI page counts, also without an answer (missed). The mean is taken over tools, so a tool with many pages does not decide. One row for each limit:

| Row | Limit |
|---|---|
| today | highest page + 0.5 |
| smaller margin | highest page + 0.25, + 0 |
| single pages | the 1, 2, 3, 5, 10 highest pages left out, + 0.5 |
| single people | the 1, 2, 5, 10 people with the highest page left out with all their pages, + 0.5 |
| a share of people | the limit that 1 in 1,000, 1 in 200, 1 in 100 calibration people pass with their highest page, + 0 |
| kinds | one kind of calibration page (computer fonts, print ...) left out, + 0.5 |

Beside each row: how many calibration people pass it, and how many of 100 NEW people would (the limit from a random half of the people, counted on the other half, 400 times).

**Reading, fixed now.** Against today's row: 10 points or more = *expensive* (V18's plan, section 6: "a jump of more than 10 points means the limit hangs on single pages"), under 5 = *cheap*, between = *noticeable*. The question "single pages" is read on 3 pages, as that section says.

## 2. People (command `people`)
Smallest number of people so that k flagged shows "at most 1 in N, 95% sure" (binomial, one-sided), N = 100, 200, 1,000 and k = 0, 1, 2. People with an answer, each counted once.
The highest of n people: how far it moves by luck (5 to 95%), if the upper tail of the log-odds falls off evenly (exponential, step s; s = mean distance of the top people above the next one). Then 0.5 more divides the share of new people over the limit by exp(0.5 / s).

## 3. Does a GOOD version fail points a and g by luck? (command `chance`)
Good = its real pages behave on new pages as on the calibration pages. Point a: 0 of 3,715. Point g: at most 1 of 845.
**Real tails:** the highest page of every set of real pages for V7 to V12 (`results/v8_pages.json` for V7 and V8, then `v9_pages.json` to `v12_pages.json`: the file that first judged the version): calibration sets and test sets, 13 to 24 a version.
- **Direct:** highest test page minus highest calibration page, in log-odds. Above 0.5 = point a fails. Every version at its own rule.
- **Model:** the pages of set j above x number n_j * exp(-(x - m_j) / s). Step s from the spread of the highest pages of sets of the SAME collection (IMGUR5K four sets; GNHK, CVL, web, lab records, other scripts two each), collections spread around a mean by t. Then V18's case: 3,850 calibration pages in the same collections, 3,715 old test pages (collections partly in the calibration, partly not), 845 new ones in three collections nobody calibrated on (521, 287, 37). 20,000 times.
- Also the simplest case, all pages from one population, in closed form: with q = exp(-0.5 / s), A = q * 4,560 / 3,850, B = q * 845 / 3,850, a good version passes with 1 / (1 + A) + B / (1 + A)^2.

**Said openly:** I had seen these maxima, and had worked out the direct gaps of V7 to V12 in my head, before this was written. The model and its numbers were not computed.
**Reading:** under 10 of 100 failing by luck: luck is no topic. 10 to 30: to be told beside the result. Over 30: the owner should decide *before* the test what one flagged old page means. The rule stays in any case.
**Useless** if the model's chance and the real count of the versions contradict each other (real count outside the model's 90% range).

## 4. The trial of part 1 here is an ILLUSTRATION
V18's page scores are on the PC. Here: V9 as it is online (`hwsd.detector.infer`).
- Real: first page of 474 CSAFE people, as scan and as stand-in phone photo (scores of task 30c; 24 are scored again as a check). These pages have been judged with V9 before. V9 may know part of these people.
- "AI", made by our own programs, no image tool: 60 pages of pasted pen letters (UJI, test writers first), 60 of letters cut out of CSAFE scans, 60 in 20 handwriting fonts; each with scan noise and as stand-in photo, the same photo program as the real side. V9 has learned handwriting fonts, perhaps some of these, and no pasted letters.

It shows that the script works and what such a table looks like. Not V18, not today's image tools, not the 3,850 pages.
**Useless** if at today's limit every kind is caught under 2% or over 98%, or if no row differs by 5 points from today's: then it says nothing about the price, and the report says so.

**I expect:** + 0.5 costs 5 to 10 points on fonts and nearly nothing on pasted letters; the three highest pages cost less than the 0.5; a good version fails a or g by luck in 20 to 35 of 100 tests.

**What would prove the script wrong:** the numbers of part 2 differ from known ones (299 people for 0 flagged and 1 in 100), or a simulation with a known tail does not find its spread.
