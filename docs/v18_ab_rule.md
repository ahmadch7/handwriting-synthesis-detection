V18 CLOUD, TASK 51: THE RULE FOR TEST VERSIONS A (STUDENT PAGES 7% OF THE REAL LINES) AND B (25%)
January 1, 2027, 23:41 (Toronto). Cloud Claude. Anonymous. WRITTEN BEFORE THE TRAINING. Tool: python scripts/v18_ab_rule.py decide SCORES.json      (scripts/v18_ab_rule.py, 6 tests; the file format stands at its top)

THE RULE IN FOUR LINES
  1. THE NUMBER: the share of AI pages caught, mean of the tools (left-out tools, and AI pages in students' hands as one tool of their own), at a limit that at most 5% of the ordinary people AND at most 5% of the 8 student people reach. Mean of the two readers.
  2. A DIFFERENCE COUNTS if it is at least 8 POINTS, its 90% range does not touch 0, and both seeds point the same way. Then the better version goes on.
  3. IF NOT: B goes on all the same if A makes homework suspicious: under A a student page stands above an ordinary real page in 60 of 100 pairs or more, under B at least 5 fewer (range below 0, both seeds), and B catches less than 8 points less.
  4. OTHERWISE "NO DIFFERENCE", AND THE SMALLER CHANGE WINS: THAT IS A, 7%. It is nearest to today's readers, in which student pages are 0%.

WHY THIS NUMBER
  Nobody is flagged today (0 of 573, 0 of 969), so false alarms cannot separate A and B. But if student pages look more like AI under A, the limit that spares them rises and the catch falls. One number holds both.
  5% AND NOT 1%: only for comparing A and B. With 120 ordinary people a 1% limit hangs on one page; the difference then jumps by 9 points through chance alone, with 5% by 6. The 1 in 500 of the pass rule is not touched by this.
HOW THE RANGE IS DRAWN: people (ordinary and student apart) and TEXTS of the AI pages are drawn again, 2,000 times, THE SAME DRAW FOR ALL FOUR READERS. Every person weighs the same, however many pages. Pages without an answer: no false alarm, an AI page missed.

HOW OFTEN THE RULE IS WRONG (simulation, 200 tries each; 120 ordinary people, 8 students with 18 pages, two tools with 48 pages and 27 texts, 40 AI pages in students' hands; luck of the training as I know it from your readers)
  IN TRUTH                                         B is chosen   difference seen, points  its spread
  no difference                                           6 %                    -0.9         6.3
  B better by about 5 points                             24 %                     4.4         6.1
  B better by about 10 points                            56 %                     9.1         5.9
  B better by about 15 points                            77 %                    13.0         5.8
  A better by about 10 points                             0 %                   -13.2         7.0
  A lifts students a little (0.5 log-odds)               56 %                     4.6         7.3
  A lifts students much (1.5 log-odds)                  100 %                    21.9        10.0
  SO: two readers each see only large differences. A true lead of 5 points is found in one of four cases. "No difference" means "not seen", not "the same". If the two seeds of one version differ by more than 10 points, train a third one of each.

ADDED AT 01:00, NOT A CHANGE OF THE RULE: task 49 says by words that B (25%) makes "homework" mean human (AI homework gets through) and A (7%) is about level. So "AI pages in students' hands" must be there as a tool, with pages no reader was trained on; without them the rule cannot see B's price. If there are none left, hold some back NOW, before the training.
WHAT TO HAND OVER: for all four readers THE SAME PAGES IN THE SAME ORDER: real pages [person, "student" or "ordinary", score], AI pages [tool, text, score]. The tool refuses other lists. Ordinary: practice pages, as many PEOPLE as possible, phone photos among them.
NOT ALLOWED AFTERWARDS: another limit, another number, leaving a tool out. Look at the tools one by one as much as you like; they do not decide.
LIMITS. 8 student people, all from one kind of page (formulas, code), cannot speak for essays. The simulation assumes its own spread. Neither version is released by this rule: that is the pass rule's job.
