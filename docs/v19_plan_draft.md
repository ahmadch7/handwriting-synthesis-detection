# V19: plan and pass rule, DRAFT for the owner

January 2, 2027. **A draft. Nothing here is in force** until the owner says so and a dated commit puts it in force, before V19 is trained. Which version is chosen, and how many there may be, stands in `reports/V19_CLOUD_Choice.txt` and is not repeated here.
The owner's decision: first new people, then a version that keeps V9's old lessons, then ONE independent test, then a release, only if every mandatory rule passes. V9 stays online until then.

## 1. The mandatory points

**All must hold. One that fails: no release.** "V9" is V9 as it is online, with its own limit (0.72 log-odds) and its blur check (0.24). "No answer" (fewer than 4 lines, too blurred): a real page is not flagged, an AI page is missed. *Tests 1* are old pages, judged once by the chosen version. *Test 2* is the independent test, once, only if all of test 1 holds.

| Point | What | Needed | First asked by | V18 reached | Judged on |
|---|---|---|---|---|---|
| **a** | old real pages flagged | 0 (of 3,715 with an answer) | V8 to V17 | 1, failed | test 1 |
| **b** | pages without handwriting flagged | at most 1 in 200 (3 of 602) | V11, V17 | 0 | test 1 |
| **c** | older AI pages, 160 clean / 160 as simulated photos | at least 130 / 124 **and** more than V9 (140 / 134): so **141 / 135** | V11, V17 | 107 / 100, failed | test 1 |
| **d** | old image-model pages | at least 20% (9 of 44), also without the owner's own pages, and more than V9 (0) | V11, V17 | 1, failed | test 1 |
| **g** | new real pages flagged | at most 1 in 500 of at least 750 with an answer (1 of 845), and at most 1 more than V9 | V17 | 0 | test 1 |
| **h** | pasted letters of new people | at least 40 of 80, and more than V9 | V17 | 1, failed | test 1 |
| **i** | pages one person made with Claude | at least 3 of 6, and more than V9 | V17 | 0, failed | test 1 |
| **n** | browser and Python give the same answer | on every test file further than 0.01 from the limit | V18 | not done | test 1 |
| **e** | third blind test, never used | no real page flagged; at most 1 page without handwriting; at least 5 more AI pages caught than V9 | V11, V17 | not opened | last of test 1 |
| **j** | new people flagged, scan or either photo | 0 people; at least 100 people with an answer, aim 150, at most 10 from one source | V18 | not opened | test 2 |
| **k** | the same pictures blurred by 0.4, 0.7, 1 and 2 pixels (of 1,024) | 0 people at any step; people with an answer printed at each step | V18 | not opened | test 2 |
| **l** | first tool nobody has seen, 80 sealed prompts | at least 32 of 80 (40%) | V18 | not opened | test 2 |
| **o** | second tool nobody has seen, same prompts | at least 32 of 80 (40%) | V18 (cloud's check) | not opened | test 2 |
| **p** | people who get an answer | at least 90 of 100 for the scan **and** at least 90 of 100 for the photos (one of two) | V18 (cloud's kit) | not opened | test 2 |

### Every old point, and where it is now

| Old point | In the draft | Softer? |
|---|---|---|
| V17 a, real pages 0 | a, same pages, 0 | no |
| V17 b, 1 in 200 | b, same | no |
| V17 c, 130 / 124 and more than V9 | c, same. New only: the number 141 / 135 is written out, because "more than V9" was once read with another limit (71 / 71) | no |
| V17 d, 20%, also without the owner's own | d, same | no |
| V17 e, blind test 3 | e, same, still unopened | no |
| V17 f, a friend's notebook pages | **not there.** V17 itself left it out because that person's pages went into training; V18 had no f either (`V18_Tasks.txt`, answer to Task V) | no: nothing to judge |
| V17 g, 1 in 500 of 750, at most 1 more than V9 | g, same. SMHD and HGAF stay tests, so they stay out of training | no |
| V17 h, 40 of 80 | h, same | no |
| V17 i, 3 of 6 | i, same | no |
| V18 j, 0 people | j, same | no |
| V18 k, "1 and 2 pixels", later 0.4, 0.7, 1 and 2 | k, all four steps | no |
| V18 l, one unseen tool, then two | l and o, two tools, each 40% | no |
| V18 m, pasted letters not under V9 on the same pages | dropped by V18's plan unless there are other pages than those of h: h already asks for more than V9 on them. **If task 58's pages can carry it, m comes back:** not lower than V9 on pasted pages that are not those of h | no |
| V18 n, browser = Python | n, same, and for both voters (section 4) | no |
| V18 o, in two meanings | the cloud's check called the second tool "o", V18's plan used "o" for V17's e. Here the judge's letters count: **e** = blind test 3, **o** = second tool | names only |
| V18 p, 90 of 100 answers | p, same | no |
| V18 floor: 100 people, 10 from one source, one scan and two photos each | j, same | no |
| V18 limit: highest real calibration page + 0.5 | same (section 7 is only a question) | no |
| V18 once only, frozen by checksum, counted again by a second agent | same (`scripts/v18_judge.py`, `v18_recount.py`, task 59) | no |
| V18 ranges: people and texts are drawn again, never pages | same | no |
| V18 stop: a tool family left out of training is caught under 40% | same, a stop **before** test 1 | no |
| V18 stop: over 2% of real homework photos flagged | the photos are used up (0 of 573 flagged, 13 people). The same line is read on the development set (section 2) | no |
| V18 stop: other people's prompts 15 points worse | answered for one tool (98.3 against 97.5%). Stays as a stop if new prompts are written | no |

**What is harder than in V18.** Nothing was added but two readings: m may come back, and if V19 has two voters, each point counts a page that *either* flags (section 4).

### What the age of the old pages means
V18 had a to i as mandatory. **They stay mandatory, and they are not proof.**
- The real pages behind **a** had judged ten models before V8 (`scripts/v8_eval.py`), then V8 to V12, V17 and V18. Every version was made with the faults of the one before in mind. Passing says "not worse than before", not "safe".
- **Failing still means something.** An old page that is flagged is a real person's page that is flagged.
- **c, d, h, i** have been looked at by fewer versions, but V19 is now built *because* V18 failed them. They are the goal of the training, so passing them is expected and weak evidence. d has 44 pages, i has 6 by one person: never quote them as rates.
- **The only fresh evidence is test 2, and e.** So what may be said in public comes from there alone.
- Luck: how often a *good* version fails a by chance is counted in section 7. It is no reason to soften a. It is a reason not to call a version bad because of one page.
