# Keeping old lessons: the rule, written before the first training (task 54)

January 2, 2027, before any bench reader was trained. Seen so far: V9's own scores on 40 people and 40 fonts of the page kinds below (to see whether the pages can be read), and the committed result files of V8 to V12. Nothing else.

**What the bench is.** V9's public weights as a trainable network (ResNet-18, checked against the file: differences under 0.00001). Open pages only: CSAFE scans (475 people), CREMMA-Wikipedia (adults, CC BY 4.0), 81 open fonts. No page of this project, no image tool. All artificial pages lie on the paper of a CSAFE scan and write the CSAFE letter, as the CSAFE people do. Every page in three forms: clean, as sent by chat, simulated phone photo.

**People (by lot, seed 54), nobody twice:** 90 for the old lessons, 120 for the new ones, 115 for the limit, 150 to judge. CREMMA is never trained on: half of its people for the limit, half to judge. Fonts: 45 to train, 36 to judge.

| Part of V18's story | In the bench |
|---|---|
| V9 | **Old reader**: V9's weights, then taught fonts and pasted letters |
| older tools, taught | other fonts; pasted letters of other people |
| CONSTANT, which no version was ever trained on | **fonts with one even pen ("mono")**, never taught to any reader |
| today's image tools | people's pages **redrawn** with one pen, and **smoothed** to flowing even ink; of other people |
| V18 | **base**: starts at the old reader, half real, half AI, older AI one fifth of the AI lines (five families, equal shares), rate 2e-4 in four falling steps, averaged weights, last round |

**Arms**, each with 3 seeds and one change against base:
`none` no older AI lines; `more` older AI half of the AI lines; `teacher` base plus the old reader's answers as soft targets on real and older lines (weight 1); `small` a quarter of the rate; `short` a quarter of the lines; and without training `two` = old reader and base side by side, `two-none` = old reader and `none`, each with its own limit, flagged if one of them flags.

**Limit** of every reader: highest page of the limit people, all forms, + 0.5. Page = mean log-odds of its lines, fewer than 4 lines = no answer = not caught.

**Numbers**, mean of 3 seeds: OLD = mean catch of fonts, pasted, mono, clean and photo. NEW = the same of redrawn, smoothed. PRICE = share of judged real pages flagged, CSAFE and CREMMA apart, all forms. Because a limit "highest + 0.5" hides most of the price, also: PRICE and catch at a limit that 1% of the limit pages reach.

**Decision**
1. The bench can answer only if base loses at least 10 points of OLD against the old reader. If not, base is trained once with twice the lines. If it still does not, the report says "not reproduced".
2. An arm **keeps the old lessons** if OLD is at most 5 points under the old reader, NEW at most 5 points under base, and PRICE at most 0.5 points over base in both real sets, at the own limit.
3. Among those: the highest mean of OLD and NEW. Within 3 points the simpler one wins, in this order: more, short, small, teacher, two.
4. If none passes: "none is enough", and the best by the smaller of OLD and NEW is named as such.
5. A lead counts only if all three seeds point the same way.

**Before the arms** only base with another seed (99) may be looked at, to fix the number of lines. **What it cannot show:** whether today's image tools behave like redrawn pages. It chooses what to try on the PC, nothing more.

## Amendments, January 2, 06:05 (Toronto), before any arm was trained; only the old reader had been taught and looked at

1. CREMMA pages are cut to the marked handwriting. They carry a printed form, and a reader that was taught fonts rightly calls print artificial.
2. Artificial ink was darker than real ink (real pages with felt pens stood highest). It now varies from pale to dark like real ink (0.30 to 0.85 instead of 0.60 to 0.92).
3. CREMMA people are divided in thirds: training (real side of the old and of the new lessons), limit, judge. Without it "ballpoint scan" was the only real writing the reader knew. The judged people are still in no training.
4. The old reader is taught with 96,000 lines instead of 32,000; the arms get 64,000.
