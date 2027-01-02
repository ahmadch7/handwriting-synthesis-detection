# Task AR (41): does the line reader use words at all? Rule before the first training

January 2, 2027. Script: `scripts/v18_words_or_strokes.py`. Everybody assumes that a reader of 64-pixel lines can learn wording; nobody has measured it. This does not change the 0.60 rule; only the owner can.

**Reader.** ResNet-18 on windows of 64 x 256 pixels, started from V9 (its public file, batch normalisation folded in), ALL layers trained, AdamW 2e-4, cosine, batches of 64, half and half, the running average is judged: the steps of our training. Shorter: 60,000 lines a reader (V18: 192,000), processor only. Three seeds each.

**Pictures.** Drawn from pen strokes of 60 people (UJI Pen Characters 2, CC BY 4.0). 42 hands to learn, 18 new ones to judge. Every hand writes both classes equally often. Pen, slant, tremor, ink, paper, blur and noise come from one distribution for both. Each line is broken anew at 26 to 44 characters, so line breaks, lists and page layout carry nothing. Each line of one class has a partner of the other with the same hand and the same number of characters (at most 1 apart).

**Texts.** A: my bank, English, without the worked sums (205 texts by an AI). B: as many texts by people, open licence, from before 2022, half study texts (essays, textbooks, lectures), half ordinary ones (mails, reviews, how-to). NOT SMHD. 150 texts a class to learn, the other 55 to judge. In two forms:
- *as written*: capitals, digits, signs (only signs the alphabets have);
- *words only*: small letters and spaces. This form alone answers the question about wording.

**Runs** (3 seeds each)
- a1, a2: A against B, as written / words only. Nothing else differs.
- b: the control. Texts of A and B mixed in both classes, the same code. Must come out at chance.
- c: beside the words a second difference in the strokes. "AI" strokes are smooth, even in width and ink, and each letter is an exact copy; "human" ones tremble, swell and vary. AI strokes write A, human strokes write B, words only. Two strengths: strong, weak.

**What is measured.** The area under the curve (0.5 = nothing, 1 = everything) for lines of NEW texts by NEW hands, mean of the three seeds; 90% range by drawing texts and hands again together, 1,000 times. Also for a page (mean of its lines).
In c every new text is drawn with both kinds of strokes, so four groups: the pull of the words = A against B *within the same strokes*; the drop = right pairs minus swapped pairs.

**The rule**
| | the 90% range of the line value |
|---|---|
| uses wording | lies above 0.55 |
| hardly uses it | lies below 0.55 |
| open | contains 0.55 |

The same rule for c, for the pull of the words within the same strokes. Control b: mean between 0.47 and 0.53 and the range contains 0.5, otherwise something other than wording leaks and a and c do not count.
ChatGPT proposed 10 points for yes and 5 with a narrow range for hardly. Points of what it did not say. On this scale they would be 0.60 and 0.55. I keep 0.55 as the line and let the range decide, because with 55 texts a class a mean alone can be luck; 0.60 is reported, it is the limit of the words check.

**So that "hardly" is not just "too little training":** (1) the same readers on texts they HAVE learned, by new hands: can they know a text by heart? (2) a simple reader of typed text (the words check) on exactly the same lines: how much is there to find? (3) the value after half the training: still rising?

**I expect:** as written over 0.60 (digits, signs and capitals are shapes); words only 0.52 to 0.60, so probably open or a weak yes; the control at 0.5; with strong strokes the words hardly count.
**Proves the trial wrong:** control b outside its band; or the typed-text reader itself finds nothing in these texts (under 0.60), then there is no wording to use.

**Texts of class B, fixed before the first training:** English Web Treebank (mails, reviews, answers, blogs; CC BY-SA 4.0), GUM (how-to, travel, letters, speeches, academic, essays; licences by genre), LEAF (essays by learners of English; CC BY-NC 4.0), ten OpenStax textbooks (2018 copies; CC BY 3.0), notes of students from eleven public repositories (CC BY, CC0, MIT). All before 2022 as far as can be read. Collected by a helper; essays by school pupils (ELLIPSE) were left out by me. The texts are not in the repository.
Surface differences between bank and human texts (they count in *as written*, hardly in *words only*): digits 2.8 against 0.3% of the characters, capitals 4.0 against 2.1%, colons 5.3 against 0.1 to 0.4 in 100 words.

## Changed after a code review, before any result was seen
A helper who had not written the code reviewed it while the first reader was 200 steps old. That reader was stopped and thrown away; nothing had been judged.
1. Scores are saved exactly. Rounded to five places, very sure readers would have given ties and looked like "hardly".
2. **Word lengths are not wording.** Word lengths alone, without any letter, give a typed-text reader 0.69 on these lines. So the readers of a1 and a2 are also asked about the same lines with LETTERS BY CHANCE (word lengths, capitals and signs kept). If that gives as much as the real lines (within 0.03), "uses wording" becomes "open: word lengths and signs give as much".
3. In *words only* formulas had left crumbs (single letters), mostly in the bank. Pairs with such a crumb are left out on both sides, in learning and judging.
4. **The control was blind:** its labels were a coin toss for each line, so it could not have shown a leak. Now the texts of both classes are shuffled into the two places, and the place is the label.
5. "Hardly" counts only if the reader knows learned texts again (range above 0.5) and has not risen by more than 0.02 in the second half.
Also said by the review: A is ONE AI's style of notes, B these sources; the result is about them. The networks are kept. The average runs over about 100 steps here (0.99), in V18's training 0.999.
6. All readers are trained in half precision (bfloat16), as the PC's are on its graphics card: three times faster here. Decided after the first reader had run 600 of 937 steps in full precision; it was thrown away, only its training loss had been seen (0.685; 0.693 = nothing learned).

## One more run, decided after a1, a2, b and c were judged, before its first training
a1 showed that signs, capitals and digits are seen clearly (0.81), and c had asked about strokes beside WORDS ONLY. So: run `signs`: as `weak` (strokes alone 0.96), but with the texts as written. Three seeds, the same rule for the pull of the texts within the same strokes, the same drop. I expect a pull (over 0.55) and a drop of 1 to 4 points.
