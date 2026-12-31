# V18 Task Q, part c: what is left of the trace on our lines?

Written before measuring. Code: `scripts/v18_trace_left.py`. The site with the weights of real decoders is closed from here, so this uses the four small decoders of the Task P trial. 100 people to train a small reader, 80 others to judge, human pages and their copies only.

Four forms of the same pages: raw, `recapture()` (as sent by chat, today's training), JPEG 75, `degrade()`. The reader knows all four decoders: this is the best case, not a test on something unseen.

**Reading, fixed now**
- The trace is LEFT in a form if the mean AUC per page is at least 0.80.
- **Blur meter:** decoders make pages a little softer. If more than 20% of merely blurred HUMAN pages (0.7 pixels on a 1,024-pixel page) are called copies in the recapture form, at a limit where 5% of the sharp ones are, then the reader has learned softness, the mistake V9 makes. Then the PC's run must have blurred human pages in training on the real side, at least as soft as the copies.

The small decoders blur more than real ones, so both numbers may be higher here than on the PC.

---
# Result of the first look, and a second look (December 31, 2026; written before the second look was run)

**First look** (`results/v18_trace_left.json`): the trace is left after `recapture` (mean AUC 0.85), not after `degrade` (0.73). By the rule above the reader is "no blur meter" in the recapture form (6% at 0.7 px). **That rule was too narrow.** On raw pages the same kind of reader calls 100% of human pages with 0.7 px of blur copies, after JPEG 75 it is 64%, and in the recapture form 31% at 1 px, more than it catches of real copies from two of the four decoders. So it lives from softness to a large part.
**A flaw:** the row finder of the trial could not split touching rows. Only 16 to 27 of 80 test people gave windows. The same flaw is in the Task P trial.

**Second look.** Rows are split at the valleys of the ink, so more people are read. Two readers: trained on sharp human pages, and trained on human pages blurred by 0 to 1.2 px at random. Judged against human pages blurred by 0, 0.4, 0.7 and 1 px.

**Reading, fixed now:** there is more than softness in a copy if the reader trained with blurred human pages reaches a mean AUC of at least 0.70 against EVERY blur level in the recapture form. If not, decoder copies teach little but "soft", and the PC should not spend a night on them unless real decoders leave a clearly stronger trace than these four small ones; that must be measured first, with this same script, before any big training.
