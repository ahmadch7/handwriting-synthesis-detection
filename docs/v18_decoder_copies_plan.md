# V18 Task Q: does a reader learn "AI in general" from decoder copies?

Written before any copy was made with a real decoder and before any training on the PC. Code: `scripts/v18_decoder_copies.py`. Practice and training pages only.

**Idea.** A human page is sent through the encoder and decoder of an image tool. Text, pen, paper, phone and page style stay the same, only the decoder's trace is new. A reader that must tell the page from its own copy cannot use anything else.

**A doubt that is on the table before the test.** FLUX.1 and Z-Image share one decoder. Readers trained on FLUX.2 pages catch 19 of 20 Z-Image pages and 3 to 4 of 20 FLUX.1 pages with the same prompts. So today's readers do NOT live from the decoder's trace. Either they overlook it or it is weak on our lines. This test decides which.

## Data
- Human pages: the real training pages of the "today" arm (`now`) of the conditions test. Half phone photos if possible, pages of at least 1,024 pixels only.
- Copies: 300 pages through each decoder the run may know. The same 300 for every decoder. Tiles of 512 pixels.
- `lines` cuts pairs: the same line of the page and of its copy, with the same treatment (once as it is, twice as sent by chat).
- Before training: `seams` on three pages for each decoder. If a copy made in tiles differs from one made whole by more than 1 grey level on average, make the copies on the processor without tiles.

## Runs, two readers each
| Run | Knows copies through | Never sees, in any form |
|---|---|---|
| A | FLUX.2, Qwen | FLUX.1 and Z-Image: their decoder, their pages |
| B | FLUX.1 (= Z-Image), Qwen | FLUX.2 |
| C | FLUX.1 (= Z-Image), FLUX.2 | Qwen: its decoder and its pages. The only tool with another maker and another kind of decoder |

Each run has three arms. All get the same real lines, the same older line data, the same number of AI lines and steps, the last round, start from V9:
1. **today**: AI pages of the tools the run may know (run A: FLUX.2; run B: FLUX.1 and Z-Image; run C: FLUX.1, FLUX.2 and Z-Image).
2. **copies**: the same number of lines, but copies in the place of those AI pages.
3. **both**: half and half.
In arms 2 and 3 the human line of every pair is in the real side as often as its copy is in the AI side.
In run A no Z-Image page and in run B no FLUX.2 page may be anywhere, also not in older line data.

## Judged on
1. *Copies* of the practice pages through the left-out decoder, against the same pages (AUC). This only shows that the trace carries over.
2. *What counts:* real AI pages of left-out tools. Run A: web FLUX (62), FLUX.1 (24), Z-Image (108). Run B: FLUX.2 (54). Run C: Qwen (48). Qwen in runs A and B is only reported, because its decoder is known in the copy arms.
A page with fewer than 4 lines is missed. Limits: 1% of the real practice pages, set for each reader; also no false alarm, and the top 1 and top 3 left out.

## Reading, fixed now
- **Go on** if in arm 2 or 3 the average over web FLUX, FLUX.1, FLUX.2 and Qwen is at least 10 points above arm 1 at 1%, web FLUX alone and Qwen alone are each at least 5 points above, and the 90% range of the average gain (pages drawn again 2,000 times) stays above 0.
- **Stop** if in arm 2 fewer than 10% of web FLUX pages are caught, or if copies through the left-out decoder reach an AUC under 0.70. Then the trace does not survive or does not carry over, and no more copies are made.
- Anything between: write it down, keep "both" as a candidate, do not tune.
- **Safety, stronger than the gain:** blur every real practice page by 1 and by 2 pixels (of a 300 dpi page). If an arm flags more than 2 points more of them than arm 1 does, it has learned "soft" and is out, whatever it gains.

Reported next to it: each reader singly, each tool, phone photos and scans apart, Z-Image, the known tools.

## Limits
Only the last part of a tool is copied. Everything that happens before (how strokes are invented) is not in a copy. Tools without such a decoder, or with an unknown one, may not be covered. The files of FLUX.1-dev are non-commercial.

**Added December 31, 2026, before any copy or training on the PC, after reading the status of 12:08:** run C with its part in the reading. A study that repeated the first paper (arXiv 2512.21562, named in the PC's status) found that such detectors work for tools with the same decoder and struggle with others. Run C asks exactly that. If time allows only one run, take C.
