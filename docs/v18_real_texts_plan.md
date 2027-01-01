# Task AN (37): how many real pages with student words? Method before the first number

January 1, 2027. Script: `scripts/v18_real_texts.py`, with the words check of task 35 (`scripts/v18_words.py`).

**Thought first.** Three of five AI families write student texts: 60% of the AI side. If a share q of the real side carries student words too, and a reader can only see "student words or not", its value is 0.5 + (0.6 - q)/2. For 0.60: q = 40%. But a reader can also learn the single TEXTS. AI texts come back in several pages (300 texts, many pages), so they can be known by heart; real texts are each written once. Then equal shares are not enough, and the cure is the twin (the same text on both sides) or AI texts that come only once.

**The trial.** Words only, no picture. AI side 600 pages: 360 with student texts of one half of my English bank, 240 with neutral text. Real side 600 pages: a share q with student texts of the OTHER half (the best case: the same author; real students write less alike), the rest neutral. Neutral: pieces of free licence texts, the same source for both sides, so they tell nothing. Cases: (a) each AI student text on about 2 pages and more; (b) each text once (smaller list); (c) as (a), and a share of the AI student pages are twins of the real student pages. q = 0, 20, 40, 60%; three draws.

**I expect:** (b) follows the formula; (a) stays over 0.60 even at q = 60%; (c) brings it down.
**Proves it wrong:** (b) far from the formula (more than 0.07).
