# V19: how I will attack the pasted-letter check (task 58)

January 2, 2027, 06:30 (Toronto). Second cloud helper. Anonymous. **Written before task 58 was pushed; I have not seen its plan, code or numbers.** What I do know is the older check of December 30, `scripts/v18_letters.py` (`closest_quarter` under 0.10), which I used as a tool; the new one may work in another way.

**The claim under attack:** letters on a page that are too much alike prove that a program pasted them, and a real person is not accused.

**Counting.** People, not pages. A person counts as flagged if any of their pages in that case is flagged. The check runs unchanged, with its own limit. "No answer" is never an accusation, but its share is reported, because a check that hardly ever answers is safe and useless.

## Hands
- **Main group:** the 474 adults of the open CSAFE collection (CC BY 4.0), one long text each, scan at 300 dpi. NOT fresh: nearly all were used while V18 was developed, perhaps also for task 58 itself. I will ask its author for the list and report the people it used apart from the others.
- **Most even hands:** the 30 people of these whose letters repeat most evenly by the OLD measure, chosen before the new check is run. Also the people who print letters singly and those who write in capitals, if the lists can be had.
- No test, practice, blind, locked or sealed page or prompt. Should some of the CSAFE people stand in the PC's practice list, I want to be told, and they go out.

## Cases, all of them will be reported
| | Case | Why it could break the check |
|---|---|---|
| 1 | scan as it is | the base |
| 2 | the 30 most even hands, scan as it is | real people nearest to a machine |
| 3 | tracing and drill, made from real pages: every letter drawn towards the writer's own average letter, by 25, 50 and 75% | people who trace, practise, or write very slowly vary less |
| 4 | blur of 0.7, 1 and 2 pixels (of a 1,024-pixel page) | blur wipes out the small differences |
| 5 | small pictures (longest side 1,000), JPEG 40, sent by chat twice | the same, and 8 x 8 blocks make things alike |
| 6 | black-and-white scan, no grey | only a few pixels decide |
| 7 | made phone photo, two kinds | slant changes over the page |
| 8 | PRINTED TEXT LEFT ON THE PAGE: header, worksheet with questions, label at the side; 5, 20 and 50% of the letters | printed letters ARE copies. I expect this to hurt most |
| 9 | ruled, squared, dotted paper and forms with one box a letter | lines and boxes repeat exactly and cut letters into like pieces |
| 10 | things people repeat: tick boxes, bullets, dashes, rows of digits, tally marks, "=" in sums | simple shapes are always alike |
| 11 | short pages: 3, 5 and 8 lines | few letters, more luck |
| 12 | page upside down, sideways, tilted by 5 degrees; white border added; the same page twice as large | the answer should not change |

**Other direction, is it of any use?** Pages pasted together from one person's own letters (people who are not in the group above): 1, 3, 5 and 10 copies to choose from for each letter; each copy bent at random by 0, 4 and 10% of the letter height; sent by chat; with 20% printed text. Joined writing apart.

## What number proves it UNSAFE
1. **Cases 1, 5, 7, 11, 12 (things that happen every day):** 2 or more people flagged among those who get an answer. One person: the sentence "nobody is accused" is wrong, and I look at that page before anything else.
2. **Case 2:** 1 person is a warning, 2 of 30 are unsafe.
3. **Cases 4, 6, 9, 10:** more than 1 in 100 people who get an answer.
4. **Case 8:** more than 1 in 100 people, at any of the three shares of print. If it fails only here, the check may be used only after printed text has been taken off, and that has to be shown, not assumed.
5. **Case 3:** more than 1 in 20 people at 50%. At 75% it is reported without a verdict: I do not know whether any real person is that even.
6. Independent of numbers: the same page gives different answers in two runs, or case 12 changes more than 2 in 100 answers between "flagged" and "not flagged".

**It is USELESS, though safe,** if fewer than half of the real pages get an answer, or if it catches fewer than half of the pasted pages with 3 copies a letter and 4% bending, sent by chat.

**What zero means.** 0 of 474 people allows up to 1 wrong accusation in about 160 people (95%), 0 of 300 up to 1 in 100, 0 of 30 up to 1 in 10. I will not write "safe", only "not broken by this".

## Rules for myself
- Each case is run once on all people. Trying out is done on 20 people who are then left out of the count.
- No case is dropped or added after the first result without saying so. New ideas go under "found afterwards".
- A flagged page is looked at, and I say whether the picture or the hand is the reason.
- Everything made by program (cases 3 to 10) is said to be made by program. Real phone photos, real tracing and real forms are missing here; if the check holds, these are the first things to collect.

**I expect:** case 8 breaks it, unless print is removed first. Cases 9 and 10 break it if it does not leave simple shapes out. Cases 1, 2 and 7 hold. Pages with 5 or more copies a letter get past it.

**Proves me wrong:** case 8 holds at 20% print without any step that removes print.

## Added January 2, 2027, 06:40 Toronto, still before the code of task 58 was seen
- 37 CSAFE people stand in the PC's practice list. They are out (list in `scripts/v19_pasted_attack.py`). 438 of 475 are left: 20 to try things on, 418 to judge. The 30 most even hands were chosen again among the 418.
- To be honest about it: before I knew the list, one of the 37 (w0063) was among ten pages on which I tried my own script, and all 37 went once through the OLD measure. No check of task 58 and no detector was involved.
- Another 196 people only set limits on the PC; they stay in. Who was used to build task 58 is not known yet: until then the people I cannot place are counted apart.
- 0 of 418 people allows up to 1 wrong accusation in about 140 (95%).

## Added January 2, 2027, 07:20 Toronto, after reading the plan and the code of task 58 (01a36bd), before running it on any person here
- **The 125 people of the author's full judging are left out.** Running the check on them now would spoil the only clean test that is left. So 306 people judge here: 172 from the group that built the check, 109 that set its limit, 25 of the 30 that are used up. They are reported apart. On pages like those the author used, they can hardly be flagged (the limit was set above them); the attack is in the cases the author did not use.
- Practice people also stand in the author's groups: 18 in build, 8 in limit, 5 in small judging, 6 in full judging.
- The author writes that printed text is not left out yet. Case 8 is run all the same, to say how bad it is.
- "10 copies" often means fewer here, because I have one page a person to cut letters from.
