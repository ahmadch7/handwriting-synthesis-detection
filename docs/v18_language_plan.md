# V18: does a line reader learn LANGUAGE as a shortcut? Rules before the first training

January 1, 2027 (Toronto). Second cloud helper. Script: `scripts/v18_language.py`. Asked for by the PC chat. Written before any reader was trained; only some drawn lines were looked at.

**Why.** The bank of student texts for the AI pages is 20% foreign (French 5, Spanish 5, German 4, Italian 3, Dutch 3 of 100). Our real pages are mostly English. Wording is measured elsewhere (task 41) and is not touched here. SMHD is not used.

**Pages.** Drawn in open handwriting fonts (packages `@fontsource/*`), every single letter bent anew, pen, slant, darkness, sharpness and grain different on every page. Eight lines a page, 64 pixels high, all cut to 768 pixels. Texts: the help pages of GIMP and LibreOffice, which exist paragraph by paragraph in all six languages, so the two sides have the same subjects. One place = one hand, one pen, one paper, one piece of text, drawn in six languages.
- To learn: about 180 hands, 6 places each. Every hand gives half of its places to each side.
- To judge: 60 NEW hands without a relative among the others, 4 places each, NEW help pages. Second judge: the same new hands with another kind of text, the Universal Declaration of Human Rights.

**Reader.** ResNet-18 from V9's weights (as V18 will start), its last layer set to zero, 400 steps of 64 windows of 64 x 256 (half from each side), pen width, resolution, contrast and grain changed at random on both sides. Last step, no choosing. A page's score is the mean over lines, as in the detector. Four seeds an arm, which also change who stands on which side. If the computer needs more than about five hours, three seeds for ALL arms; decided by time only.

**Number.** How often a foreign page of a new hand stands above an English page (area under the curve, mean of the five languages apart). 0.50 = language plays no part. 90% range over hands and seeds.

| Arm | AI side | Real side | What it tells |
|---|---|---|---|
| control | English | English | must be at chance |
| pure | five languages, 20% each | English | can it learn language at all? |
| 20 / 0 | 20% foreign as in the bank | English only | V18's homework pages as planned |
| 8 / 0 | 8% | English only | homework is 40% of the AI draws: 20% of 40% |
| 20 / 10 | 20% | 10%, same languages | half made up |
| 20 / 20 | 20% | 20%, same languages | fully made up |
| 20 / 20 French | 20% in five languages | 20%, all French | the real sets we could get are French: is "foreign" enough, or must each language match? |
| pasted 20 / 0 and 20 / 20 | as above, and the AI side repeats one copy of every letter | as above | does language still matter when there is a true sign of AI to learn? |

**Rules**
1. *Control:* the English pages split at random must give 0.45 to 0.55 in the mean, and the foreign pages must not stand above English ones in every seed by more than 0.60. If not, the trial is broken and says nothing.
2. *Pure arm.* **Language is used:** mean at least 0.70 and the whole range above 0.60. **Hardly:** the whole range at or below 0.60, and the readers of the pasted arms catch pasted letters with at least 0.70 (so that they can learn something in 400 steps). **Open:** anything else.
3. *Mixes.* **Allowed:** mean at most 0.60 (the line the words check uses) in both kinds of text, and no single language above 0.65. **Not allowed:** mean above 0.60 and the whole range above 0.55. **Open:** anything else.
4. *Harm*, for the pasted arms: put the limit where 5 of 100 real English pages are flagged. Language does harm if at least 10 of 100 real foreign pages are flagged there and the range of the area is above 0.50.
5. The table of advice uses only mixes that were measured, or that lie nearer to equal than an allowed one. Everything else is marked as a guess.

Reported without a rule: every language apart, and, if time allows, 20 / 0 and 20 / 10 with 1,200 steps (two seeds), because V18 trains about 3,000.

**I expect:** pure is used, above 0.85. 20 / 0 is not allowed. 20 / 20 is allowed. 20 / 20 French fails for German and Dutch. With pasted letters language matters less, but does not disappear.

**Limits, known before.** Fonts are not people: one font repeats its letter shapes, real hands vary more, so language may look easier here than it is. Real second-language writers also write other shapes; that is not measured. One network, short training.

## Added January 1, 2027, 23:00 Toronto, while the first readers were training and before any result was looked at

New fact from the PC chat: the real side now has 1,084 pages of student writing, nearly all English, and the new AI pages will be English. So the question becomes: how many of the older foreign AI pages may stay?
- One more arm, **3 / 0**: 3% of the AI side foreign, in the bank's proportions, real side English. Rule 3 as for the other mixes, rule 1 unchanged.
- The longer runs (1,200 steps, two seeds) are now made for 8 / 0 and 3 / 0, not for 20 / 0 and 20 / 10: a small share could be learned late.
- The *control* also answers what happens when ALL foreign AI pages go: then neither side has any foreign page. The five languages are read off there too.
- Deadline 04:00 Toronto. If not all four seeds are ready, the report uses the seeds that are complete for ALL arms.

## Added January 2, 2027, 03:10 Toronto, AFTER the 40 readers of 400 steps were judged

All five mixes stayed under 0.56 after 400 steps, and the pasted letters were not learned (0.51), so 400 steps say little about a training of 3,000. Besides the planned runs of 1,200 steps, one reader each for 8 / 0 and 3 / 0 with 3,000 steps, V18's own length. Read by rule 3, and if a longer run breaks the rule, the longer run counts.
