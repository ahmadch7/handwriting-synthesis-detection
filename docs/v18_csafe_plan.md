# V18 human study 1: natural variation in real handwriting (CSAFE)

Written before any calibration or evaluation page was measured.

**Question.** How much does one person's writing change between sessions weeks apart, compared with the difference between people? Which measurements survive a poor capture? V18 can only use such measurements if they are stable on real people first.

**What it cannot show.** It has no AI pages, so it says nothing about catching AI. A page outside the human range is unusual, not AI.

**Data.** CSAFE Handwriting Database v2 (CC BY 4.0, 475 writers, 300 dpi scans). 60 writers drawn by a fixed seed, one copy of the same text (the "London Letter") from each of three sessions: 180 pages. Split by writer before any page was opened: 30 fit, 15 calibration, 15 evaluation. Age, gender and other survey data were not downloaded. The other 415 writers were not touched.

**Not yet checked.** Earlier versions used CSAFE pages too (12 in blind test 2, 74 practice pages in V17). Their writer numbers are on the project PC, so the 60 writers here may overlap with them. This is a development study, and from now on none of these 60 writers may be in a final test.

**Approach.** Twelve numbers per page on shape and spacing, relative to the page's own letter height, after evening out light and ink strength. No text recognition and no trained network. Alternatives considered: a handwriting reader with letter matching (needs an extra model whose rights are not cleared; this study is the baseline it must beat) and a neural writer embedding (harder to explain, and 60 writers are too few).

**What the fit writers were used for.** Choosing the measurements. The first version lost the writing on pages at half ink strength, because the page cleanup cuts ink at a fixed 60% of the paper brightness. An ink-strength step was added.

**Pass rules, for one full run**
1. The line finder (with the second try) finds 4 or more lines on at least 95% of the 180 scans. The text always fills more than 4 lines.
2. At least 90% of the 45 evaluation pages (new writers) fall inside the human range. The range comes from the fit writers, its limit from 95% of the calibration pages.
3. No simulated capture (half ink, shadow, blur, half resolution with JPEG, 4 degree tilt) lowers that share by more than 5 points.
4. Two pages by the same writer are closer than two by different writers in at least 80% of comparisons (AUC), evaluation writers only.

The captures are simulated, not real phone photos. 15 writers are few, so results are indications.

**Reported only:** lines found by V9's page path as it is online.

Source: Crawford, Ray, Carriquiry, Kruse and Peterson, *CSAFE Handwriting Database*, Iowa State University, https://doi.org/10.25380/iastate.10062203.v2, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: pages selected, measured and digitally degraded. No endorsement implied. No page image is in this repository.
