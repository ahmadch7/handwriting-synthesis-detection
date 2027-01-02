# The sealed test with two voters: the plan, before the code

January 2, 2027, 06:45. Draft of 06:20, now final, with three points from `docs/v19_plan_draft.md` (sections 1, 3 and 4). Nothing was judged; no rule is frozen anywhere.

## What an answer is with two voters
- The reader and the letter check each have their own limit. **A page is flagged if one of them flags it**, and counts once.
- **A page has an answer if the READER has one.** A flag by the letter check counts as a flag even if the reader is silent (too few lines, blurred): the site would accuse that person, so the test must count it. On AI pages it counts as caught for the same reason.
- **"The letter check found nothing" alone is no answer**: the reader looked at nothing, and most AI pages have no copied letters.
- **Point p and the floor of 100 people count the reader's answers only.** So no letter check can make them easier, neither by a flag nor by finding nothing.
- **At or above its limit** a page is flagged, by both voters alike. Whoever sets the letter limit to the highest real page must add a margin, or that page itself is flagged.
- The true rate is flagged people out of people with an answer or a flag. Without this a person flagged only by the letters would be above the line and not below it. With 0 flagged it is the same number as today.
- What the website must say when the letter check flags, whatever the reader says: "Likely AI-generated: several letters on this page are copies of each other." When the reader is silent and the letters found nothing, the reader's sentence stays ("Too little handwriting to judge") and the letters are not mentioned.

## What will be built
1. `--letters SETTINGS.json` for freeze, run and dry. Without it the same scores give the same result.json.
2. Beside the joint numbers, for information: flagged by the reader only, by the letters only, by both; for real people and for each tool.
3. The letter script, everything it imports from this project (found by program, also imports inside functions) and its settings go into the rule. Leaving `--letters` out of the run is a change too and stops it.
4. Raw scores keep both numbers; the recount counts both voters itself and also checks a checksum of the raw scores, because a changed value that does not cross the limit changes no count.
5. A value that is not a number (NaN) stops the run. It would otherwise count as "answered, not flagged".
6. A label in the rule (default V18).
7. The check before the start also runs the letter check on every picture and throws the value away: its code is frozen, so a crash in the middle of the test could not be repaired.

## Blind test 3, and one tool only
- The rule says in one word when blind test 3 (point e) is opened: `"blind test 3": "after the new people"` or `"before the new people"`. `freeze` has to be told (`--blind-test-3 after` or `before`); it has no default. The owner has not decided; **until then "after"**, the stricter reading.
- *After*: the judge does not ask for e before it opens the people, and a pass is printed as "PASSED, BUT BLIND TEST 3 IS STILL TO COME, NO RELEASE BEFORE IT". *Before*: e must be among the points that come first, as today, and the run checks that it is.
- **One unseen tool: never a pass.** The judge needs two tools with different names. Today the same folder under two names would be taken; the same picture twice is refused from now on, between the tools and between a tool and the people. Only an empty (white) picture may repeat: it stands for a prompt that a tool could not draw.

## What would prove this useless
The same scores give another result.json without `--letters` than today's judge. Or the two counts disagree on honest scores. Or a changed score, a changed file or a second try goes through in a test.

## Weak places seen while reading today's judge, to be tried out and closed
Read from the code, not yet tried out.
- Second try: if `RULE.started.json` AND the folder `judged` are both deleted, nothing looks into the git history for the earlier start.
- Power cut between the commit of the start and the writing of the lock: the test would be refused for good although nothing was scored.
- Power cut right after the result is written: the salt and the part file could stay, and with them a way back from a score to a person.
- The same picture on both sides (store and tool folder) or in both tool folders is not noticed.
- `v10_build.py`, which makes the "as sent by chat" pictures, has no checksum in the rule. These pictures are only reported.
- One person under two numbers with different pages cannot be found by the judge. Only the register could show it (the same contact twice), and that is in v18_collect.py.
