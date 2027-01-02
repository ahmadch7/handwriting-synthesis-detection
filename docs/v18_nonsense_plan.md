# Task 45: do nonsense words give AI pages away? Rule before the first training

January 2, 2027. Script: `scripts/v18_nonsense.py`, on the bench of task 41 (`scripts/v18_words_or_strokes.py`): the same 60 hands, style, line strips, reader (ResNet-18 from V9, 60,000 lines, three seeds), new hands and new texts for judging, the same ranges.

**Why it matters.** The new AI pages (an image tool sees a real page and writes another student's answer) hold many words that do not exist ("Austimala", "simllul"). If the reader learns "such a word = AI", it does not look at strokes, and it may point at real students who cannot spell.

**Both classes write THE SAME LINE.** Texts by adults, open licence, before 2022 (as in task 41; no bank). 400 texts to learn, 150 to judge, never the same document or the same note author in both. Real side: the line as it is. AI side: the same line with mistakes in a share of its words of 4 letters and more:
- *nonsense letters*: one to three times a letter doubled, two swapped, one replaced, left out or put in, or the end of the word replaced; the result is no word of the texts and no known human mistake.
- *melted*: the same, and in such a word two or three neighbouring letters run into each other (pulled together and bent, not blurred).
- *human mistakes* (real side only): what people really write ("beacause", "goverment"), from the word list of the program codespell (CC BY-SA 3.0, from public lists of common mistakes). Three quarters of the longer words have one.

**Runs, three seeds each**
1. `letters`: clean against nonsense letters in 30% of the words.
2. `melted`: clean against nonsense and melted in 30% of the words.
3. `learner`, the control: human mistakes in 30% against nonsense letters in 30%. Only the KIND of mistake differs.

**Judged on one set of lines in eight versions:** clean; human mistakes 10, 30%; nonsense letters 10, 20, 30, 60%; melted 30%.

**Rule,** as in task 41, for the 90% range of the line value: above 0.55 = the reader learns it; below = hardly; otherwise open.
- *Nonsense is a shortcut:* run 1 or 2 says "learns it".
- *Real students are in danger:* the reader of run 1 or 2 puts lines with human mistakes (30%) above clean ones, range above 0.55.
- *Mistakes on the real side are a remedy:* run 3 is not "learns it".
- *Leaving lines out is a remedy:* the highest share of nonsense words for which the value of run 1 and 2 stays under 0.55 is the limit for a line.

**I expect:** letters hardly or open (one wrong letter in 30 is little), melted clearly learned, human mistakes hardly raised.
**Proves it wrong:** the control of task 41 fails, or the two versions of a line differ in length or ink by more than 0.55 on their own.
