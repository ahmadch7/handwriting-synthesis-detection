# V18 Task R: does a stage that sees the whole page beat the plain average of its lines?

Written before any page stage was trained. Code: `scripts/v18_page_stage.py`, tests: `tests/test_page_stage.py`.

**Now** a page is the plain average of its line scores. **The rival** gets the 512 numbers of every line (in front of V9's last layer) in reading order, with height, length, left edge, distance to the next line and slant, each only compared with the page's own median. Neighbouring lines are mixed, then an attention and a mean over the lines give one answer. About 21,000 numbers, under 0.1 MB.

**Fair rival:** a line reader trained on the same 512 numbers and the same pages, then the plain average. V9's own scores are not the rival, because V9 was not trained on these kinds.

**Pages.** 100 people to train, 80 others to judge (as in the Task P trial), all brought to 1,024 pixels, as they are and as sent by chat. Kinds made here: decoder copies (three decoders in training, a fourth in the test), pages pasted from the person's own scanned letters, pages pasted from UJI pen strokes, pages in handwriting fonts (other fonts and other writers in the test).

**Reading, fixed now.** Each kind is left out once. Number: share caught at 5% false alarms on human test pages, mean of two readers. The page stage is worth a run on the PC only if
1. it catches on average at least 5 points more on the kinds left out,
2. the 90% range of that gain (people drawn again 1,000 times) stays above 0, and
3. it is not more than 3 points worse on any kind.
Otherwise: the plain average is as good, stop, nothing is built for the browser.

**Cheap signs it must not learn,** a test for each: page size, margins, number of lines.

**Limits.** No page here comes from an image model. A win here would only allow a run on the PC. V9's features know pasted and drawn letters already.
