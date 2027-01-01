# Task AL (35): the four texts problem. Method and expectation before the first number

January 1, 2027. Script: `scripts/v18_words.py`. No picture is read; nothing of the PC's pages is known to me except: 200 pasted student pages with 73 texts, 200 real partner pages with 4 texts.

**Thought first.** A reader that knows the texts calls AI whatever it has seen on the AI side only. If a share s of the pasted pages writes the texts of the real people (in the same proportions), its value (area under the curve) is 1 - s/2. For 0.60 at most: s = 80%. For 0.5: all. This holds for pages, and for single lines if s is a share of lines.

**The same words, done by twins.** Each real page gets a pasted twin that writes the same lines, with the same line breaks and the same crossed-out words. Not "the same text": line breaks and mistakes would still tell.

**The check.** In: a file with pages (side, lines, optional twin number). Two simple readers (naive Bayes and logistic regression) on words, pairs of words and groups of 1 to 3 letters, five parts, a page and its twin always in the same part. THE SAME TEXT MAY STAND IN SEVERAL PARTS: in training a detector sees it again and again, so this is the honest worst case. Three sizes: whole page, one line, three words (what a window of the line model sees). Counts: the higher of the two readers, 90% range over pages. Passes if all three are at most 0.60.

**Tried on** 200 real pages made of four open texts (London letter, Oz, a proverb, the preamble of the US Constitution) and pasted pages with 73 texts of my bank; shares 0 to 100%, five draws each.
**I expect:** 0.95 to 1.0 without twins, at most 0.60 from 80% on, and that mixing own and shared lines on one page is worse than keeping them on separate pages.
**Proves it wrong:** with all twins a value outside 0.45 to 0.55, or a planted small difference (one word in ten lines) that is not found.
