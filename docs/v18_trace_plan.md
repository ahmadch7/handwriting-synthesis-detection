# V18 Task Q, part c: what is left of the trace on our lines?

Written before measuring. Code: `scripts/v18_trace_left.py`. The site with the weights of real decoders is closed from here, so this uses the four small decoders of the Task P trial. 100 people to train a small reader, 80 others to judge, human pages and their copies only.

Four forms of the same pages: raw, `recapture()` (as sent by chat, today's training), JPEG 75, `degrade()`. The reader knows all four decoders: this is the best case, not a test on something unseen.

**Reading, fixed now**
- The trace is LEFT in a form if the mean AUC per page is at least 0.80.
- **Blur meter:** decoders make pages a little softer. If more than 20% of merely blurred HUMAN pages (0.7 pixels on a 1,024-pixel page) are called copies in the recapture form, at a limit where 5% of the sharp ones are, then the reader has learned softness, the mistake V9 makes. Then the PC's run must have blurred human pages in training on the real side, at least as soft as the copies.

The small decoders blur more than real ones, so both numbers may be higher here than on the PC.
