# Referee for the newest claims: rules, before counting

January 1, 2027. Script to come: `scripts/v18_referee.py`. Input: the saved page scores (140 AI pages, four readers), the PC's counts of the 441 real pages, the written results. I have seen the averages and the PC's ranges; I have not computed any range of my own.

**Range.** 95%, over **texts** (people on the real side), never over pages. Every text gives one number: the mean over its pages and the four readers. A rate r over T texts is treated as r*T successes in T trials (Clopper-Pearson). That assumes that pages of one text are fully alike: on the safe side. Gaps between paired kinds: all sign flips of the pairs for "could it be luck", and texts drawn again 10,000 times together with readers for the range. An AUC: Hanley and McNeil, with pages as units.

**Verdict.** STANDS: the unfavourable end of the range still says the same in plain words. WEAKENED: only the direction survives. FALLS: the opposite is inside the range. No fourth word. What the words mean, fixed now:

| | Claim | Same words if | Direction if | 
|---|---|---|---|
| 1 | Neat AI homework is caught, 98% ("nearly all") | lower end at least 90% | over 50% |
| 2 | Messy AI homework is caught, 81% ("most") | at least 66% | over 50% |
| 3 | Messy homework is harder (17 points) | gap at least 15 | over 0 |
| 4 | Qwen, 8 steps, 83%: "carries over" | at least 70% | over 40% |
| 5 | Full steps, 74%: "unrelated tools are caught" | at least 70% | over 40% |
| 6 | "Few steps" does not explain Qwen | gap under 20 points at the upper end | a gap under 40 |
| 7 | V9 online catches (almost) none of such pages | upper end at most 5% | under 50% |
| 8 | Today's readers are better than V9 on these pages | at least 50 points at the same limit | over 0 |
| 9 | "1% false alarms", said of phone photos | upper end at most 2% | at most 5% |
| 10 | After a chat app almost nothing of a real decoder's trace is left | AUC at most 0.60 at the upper end | under 0.70 |
| 11 | Redrawn pasted pages are caught, 95% | at least 90% | over 50% |

**Is the method fair?** Simulated with a known truth, 2,000 times each: 12, 27 and 48 texts, pages of one text alike at 0.3 and 0.6, four readers alike at 0.8. It must call a true claim "falls" at most 1 time in 10 and let a false one "stand" at most 1 time in 20. If it does not, the range gets wider or narrower until it does, and that is reported.

**Many looks.** I count in the status file every decision since December 30 that used the 441 real pages or the four readers, and simulate how large the best of so many gaps gets when nothing is true.
