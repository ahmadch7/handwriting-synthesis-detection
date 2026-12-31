# V18 AI source test: plan, rules and how to run it

Written before any AI page was measured. Script: `scripts/v18_source_test.py`.

**Why.** V17 caught 43 of 54 of the project's own FLUX practice pages, but only 7 of 24 practice pages from the web. Two questions decide what V18 needs:
1. **Do pages give away who made them?** If a tiny model can name the maker among pages from the *same* tool, the pages carry maker habits (paper, layout, prompt, ink) that a detector can learn instead of AI signs.
2. **Do those habits cost detection?** The same small model is trained with a maker's pages, and again without them, and tested on the same pages.

**This is a diagnosis, not a detector.** Linear models on 33 numbers per page: how the page looks (9), writing shape (10, the stable ones from the CSAFE study) and line texture (14). No V1-V17 weights or scores, nothing to ship, no final-test page.

## Rules, fixed now
- **Makers leave habits** if, for at least half of the tools with two or more makers, the maker is named at least halfway between chance and perfect (75% with two makers) and shuffled names do that well less than 5% of the time.
- **Habits cost detection** if the catch rate at 5% false alarms falls by at least 20 points on average when the maker is left out. The whole-tool-left-out number is reported next to it.

| Habits | Cost | What V18 should do |
|---|---|---|
| yes | yes | Do not train yet. Collect the same texts and papers from more makers, and choose every setting by leaving out makers. |
| yes | no | Habits exist but are not the main problem. Look at the left-out *tool* numbers. |
| no | yes | The drop has another cause: too few pages or tools. More tools before a bigger model. |
| no | no | The maker is not the problem. Go back to image quality and short pages. |

The 5% false-alarm level only makes small groups comparable. It is far too high for real use.

## The list to write (on the PC)
`outputs/v18/source_list.csv`, one row per **original** page, no scans, crops or chat copies:

| Column | Meaning |
|---|---|
| path | the picture |
| label | `ai` or `real` |
| tool | for AI: the tool, spelled the same for every maker, e.g. `flux` |
| maker | a code, never a name: `p1` (the project), `p2`, `web-siteA`; for real pages the collection, e.g. `gnhk` |
| original | a unique id of the original page |
| family | pages that belong together share it: same person's handwriting, same real page and its AI copy, same prompt batch. Otherwise repeat `original` |
| split | `train` or `practice` |

- Needed: at least 10 pages and 5 families per maker, two or more makers for at least one tool (FLUX: own and web), and 100 or more real pages from several collections.
- **Fill in `family` carefully.** In a dry run, pages in the same hand but without a shared family looked like a maker habit that was not there.
- Test and blind-test pages stop the run. Google / Gemini pages are always skipped (terms). ChatGPT and Claude pages are skipped unless `--with-unclear` is given.

## Run

```bash
python scripts/v18_source_test.py outputs/v18/source_list.csv --check
```

```bash
python scripts/v18_source_test.py outputs/v18/source_list.csv
```

About 2 seconds of one processor core per page, no graphics card. It can be stopped and continued. `results/v18_source_test.json` has only counts and the codes from the list.

## Checked before use
- Planted maker habits are found and shown to cost detection; without them the test stays quiet (`tests/test_v18_source.py`).
- Dry run on 180 real CSAFE pages with pretend makers: a pair that differed by blur was told apart (93%), an identical pair was not (47%, chance is 50%).

## Limits
- A maker also picks prompts and texts. If a maker is easy to name, this test does not say which habit it is; the three separate views (look, shape, texture) only give a hint.
- These are simple numbers. V17's network may use cues they do not hold, so a "no" is weaker than a "yes".
- Small groups give rough percentages: with 10 pages one page is 10 points.
