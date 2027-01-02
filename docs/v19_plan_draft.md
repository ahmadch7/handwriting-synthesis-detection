# V19: plan and pass rule, DRAFT for the owner

January 2, 2027. **A draft. Nothing here is in force** until the owner says so and a dated commit puts it in force, before V19 is trained. Which version is chosen, and how many there may be, stands in `reports/V19_CLOUD_Choice.txt` and is not repeated here.
The owner's decision: first new people, then a version that keeps V9's old lessons, then ONE independent test, then a release, only if every mandatory rule passes. V9 stays online until then.

## 1. The mandatory points

**All must hold. One that fails: no release.** "V9" is V9 as it is online, with its own limit (0.72 log-odds) and its blur check (0.24). "No answer" (fewer than 4 lines, too blurred): a real page is not flagged, an AI page is missed. *Tests 1* are old pages, judged once by the chosen version. *Test 2* is the independent test, once, only if all of test 1 holds.

| Point | What | Needed | First asked by | V18 reached | Judged on |
|---|---|---|---|---|---|
| **a** | old real pages flagged | 0 (of 3,715 with an answer) | V8 to V17 | 1, failed | test 1 |
| **b** | pages without handwriting flagged | at most 1 in 200 (3 of 602) | V11, V17 | 0 | test 1 |
| **c** | older AI pages, 160 clean / 160 as simulated photos | at least 130 / 124 **and** more than V9 (140 / 134): so **141 / 135** | V11, V17 | 107 / 100, failed | test 1 |
| **d** | old image-model pages | at least 20% (9 of 44), also without the owner's own pages, and more than V9 (0) | V11, V17 | 1, failed | test 1 |
| **g** | new real pages flagged | at most 1 in 500 of at least 750 with an answer (1 of 845), and at most 1 more than V9 | V17 | 0 | test 1 |
| **h** | pasted letters of new people | at least 40 of 80, and more than V9 | V17 | 1, failed | test 1 |
| **i** | pages one person made with Claude | at least 3 of 6, and more than V9 | V17 | 0, failed | test 1 |
| **n** | browser and Python give the same answer | on every test file further than 0.01 from the limit | V18 | not done | test 1 |
| **e** | third blind test, never used | no real page flagged; at most 1 page without handwriting; at least 5 more AI pages caught than V9 | V11, V17 | not opened | **after everything else, test 2 included** (see the order below) |
| **j** | new people flagged, scan or either photo | 0 people; at least 100 people with an answer, aim 150, at most 10 from one source | V18 | not opened | test 2 |
| **k** | the same pictures blurred by 0.4, 0.7, 1 and 2 pixels (of 1,024) | 0 people at any step; people with an answer printed at each step | V18 | not opened | test 2 |
| **l** | first tool nobody has seen, 80 sealed prompts | at least 32 of 80 (40%) | V18 | not opened | test 2 |
| **o** | second tool nobody has seen, same prompts | at least 32 of 80 (40%) | V18 (cloud's check) | not opened | test 2 |
| **p** | people who get an answer | at least 90 of 100 for the scan **and** at least 90 of 100 for the photos (one of two) | V18 (cloud's kit) | not opened | test 2 |

### Every old point, and where it is now

| Old point | In the draft | Softer? |
|---|---|---|
| V17 a, real pages 0 | a, same pages, 0 | no |
| V17 b, 1 in 200 | b, same | no |
| V17 c, 130 / 124 and more than V9 | c, same. New only: the number 141 / 135 is written out, because "more than V9" was once read with another limit (71 / 71) | no |
| V17 d, 20%, also without the owner's own | d, same | no |
| V17 e, blind test 3 | e, same, still unopened. **V18's plan contradicts itself about its place:** see the order below | no |
| V17 f, a friend's notebook pages | **not there.** V17 itself left it out because that person's pages went into training; V18 had no f either (`V18_Tasks.txt`, answer to Task V) | no: nothing to judge |
| V17 g, 1 in 500 of 750, at most 1 more than V9 | g, same. SMHD and HGAF stay tests, so they stay out of training | no |
| V17 h, 40 of 80 | h, same | no |
| V17 i, 3 of 6 | i, same | no |
| V18 j, 0 people | j, same | no |
| V18 k, "1 and 2 pixels", later 0.4, 0.7, 1 and 2 | k, all four steps | no |
| V18 l, one unseen tool, then two | l and o, two tools, each 40% | no |
| V18 m, pasted letters not under V9 on the same pages | dropped by V18's plan unless there are other pages than those of h: h already asks for more than V9 on them. **If task 58's pages can carry it, m comes back:** not lower than V9 on pasted pages that are not those of h | no |
| V18 n, browser = Python | n, same, and for both voters (section 4) | no |
| V18 o, in two meanings | the cloud's check called the second tool "o", V18's plan used "o" for V17's e. Here the judge's letters count: **e** = blind test 3, **o** = second tool | names only |
| V18 p, 90 of 100 answers | p, same | no |
| V18 floor: 100 people, 10 from one source, one scan and two photos each | j, same | no |
| V18 limit: highest real calibration page + 0.5 | same (section 7 is only a question) | no |
| V18 once only, frozen by checksum, counted again by a second agent | same (`scripts/v18_judge.py`, `v18_recount.py`, task 59) | no |
| V18 ranges: people and texts are drawn again, never pages | same | no |
| V18 stop: a tool family left out of training is caught under 40% | same, a stop **before** test 1 | no |
| V18 stop: over 2% of real homework photos flagged | the photos are used up (0 of 573 flagged, 13 people). The same line is read on the development set (section 2) | no |
| V18 stop: other people's prompts 15 points worse | answered for one tool (98.3 against 97.5%). Stays as a stop if new prompts are written | no |

**What is harder than in V18.** Nothing was added but two readings: m may come back, and if V19 has two voters, each point counts a page that *either* flags (section 4).

### One contradiction in V18's rule: when is blind test 3 opened?
V18's plan, section 6, says both "o (V17's e): blind test 3, **only if all others hold**" and "old tests first, **sealed test last** and once". Both cannot be last.

| Order | For it | Against it |
|---|---|---|
| A. everything else, test 2, **then e** | the stricter reading: e sees only a version that has passed all the rest | if e fails at the very end, the new people are used up for nothing |
| B. test 1, **e, then test 2** | the new people are the dearest thing here: 100 to 150 persons, asked once, pages deleted afterwards. They should meet only a version that has passed all that costs nobody's time. V11's rule had e right after a to d, and the judge (`scripts/v18_judge.py`, `FIRST`) asks for e before the people | e is opened although test 2 is still open |

Both orders ask the same of V19: all points must hold, each is run once. Only what is used up by a failure differs. **I propose B. The owner decides. Until then A counts, the stricter one.** With A the judge must not ask for e before the people (`FIRST` without e), and the release waits for e; task 59 has to know this.

### What the age of the old pages means
V18 had a to i as mandatory. **They stay mandatory, and they are not proof.**
- The real pages behind **a** had judged ten models before V8 (`scripts/v8_eval.py`), then V8 to V12, V17 and V18. Every version was made with the faults of the one before in mind. Passing says "not worse than before", not "safe".
- **Failing still means something.** An old page that is flagged is a real person's page that is flagged.
- **c, d, h, i** have been looked at by fewer versions, but V19 is now built *because* V18 failed them. They are the goal of the training, so passing them is expected and weak evidence. d has 44 pages, i has 6 by one person: never quote them as rates.
- **The only fresh evidence is test 2, and e.** So what may be said in public comes from there alone.
- Luck: how often a *good* version fails a by chance is counted in section 7. It is no reason to soften a. It is a reason not to call a version bad because of one page.

## 2. How V19 is developed without the old test pages

*Comes with part 4.*

## 3. The one independent test

**Once, on frozen files, only for the version that passed test 1.** Nothing about it changes after the freeze. If it fails, V9 stays and people and tools are used up.

### What goes in

| | Number | Notes |
|---|---|---|
| New people | aim **150**, at least **100 with an answer** | 18 and older (the owner, Jan 1), never gave pages to V9 to V18, with signed consent, at most **10 from one source** (class, family, workplace). Ten alike count for less: 0 of 150 in groups of ten shows 1 in 21, not 1 in 50 (`V18_CLOUD_What_We_May_Say.txt`) |
| Pictures of each person | **1 scan + 2 photos** with their own phone | first pictures, taken as they come: small, blurred and hard ones stay in |
| Forms of each picture | sharp, blurred by 0.4, 0.7, 1, 2 pixels | "as sent by chat" is only reported |
| AI pages | **80 sealed prompts x 2 tools = 160** | drawn on the PC by a script, nobody looks. A prompt that a tool refuses is drawn again *before* the test |
| Judged by | V19 as frozen; V9 as it is online beside it | a second agent counts again from the raw scores |

**What a pass shows, no more:** 0 of 100 people: up to 1 in 33 could still be flagged; 0 of 150: 1 in 50. 32 of 80: at least 31% on *that* tool with *such* prompts. It says almost nothing about the next tool, so the site names the tools.

### The two tools nobody has seen

| | **HiDream-O1-Image** | **GLM-Image** (second) |
|---|---|---|
| Maker | HiDream.ai | Z.ai (Zhipu), `zai-org` |
| Source page | <https://github.com/HiDream-ai/HiDream-O1-Image> | <https://github.com/zai-org/GLM-Image> |
| How it draws | pixels directly, **no decoder** | a 9B language model writes picture tokens, a 7B drawing model paints them, then **its own decoder** |
| Why it is no child of a known tool | no decoder to share; its base is a model that *reads* pictures (Qwen3-VL) | starts from the maker's own GLM-4-9B. Its decoder file is 812 MB, about 0.4 billion numbers; the FLUX decoders have about 84 million. The maker's earlier CogView4 has a decoder built as 128-512-1024-1024 (read in diffusers' converter), another shape than FLUX's. **Not read by me: GLM-Image's own `vae/config.json`** |
| A thin thread | the text reader of Qwen-Image is a cousin | its picture *tokens* use a tokenizer from X-Omni. X-Omni itself paints with FLUX.1's decoder, GLM-Image does not |
| Licence | MIT (LICENSE file read) | code Apache-2.0 (LICENSE file read); weights tagged MIT on the Hugging Face card (seen through search and in a VentureBeat article, which notes a small disagreement in the release papers); picture tokenizer from X-Omni Apache-2.0. The PC reads the card before the commit |
| Steps | 50, full model, not Dev | 30 to 50, guidance 1.5 (maker's examples) |
| Size | 8B; file chosen by the PC 5.53 GB (Q4) | about 34 GB in full; community files INT8 18.1, INT6 15.1, **INT4 11.1 GB** for both parts together (<https://github.com/SUSSYEATING/ComfyUI-GLM-Image>), plus 1.7 GB small parts |
| 16 GB card | yes | **in full no.** The maker asks for "a single GPU with more than 80GB of memory, or a multi-GPU setup" and measured 37.8 GB at 1,024 pixels. INT4 on 16 GB, one part after the other, is an **untested hope**: nobody's measurement found |
| This PC (6 GB card, 16 GB memory) | planned, works by the earlier check | **doubtful.** INT4 parts of about 6 and 5 GB, one after the other, moved through the memory. See "If it does not run" below |
| Can it write readable text? | its page shows "long-text rendering", several blocks of text in several languages; LongText-Bench English 0.979, its own number | its page shows recipe cards and information posters full of small text; LongText-Bench English 0.952, CVTG-2K words 91%, its own numbers. That test is signs, posters, slides, dialog boxes. **No handwriting example found for either** |

**Why GLM-Image.** HiDream has no decoder and is an unusual tool; most tools people use have one. So the second should have one that is not from FLUX, Qwen, Z-Image, Mage-Flow or SDXL. Among the tools I checked, only GLM-Image has that *and* writes long text *and* has an open licence.
**If it does not run.** Named day: **seven days before the planned freeze** GLM-Image must have drawn its red apple on the PC. If not, in this order:
1. **A rented card with 48 GB or more, one evening.** The maker measured 37.8 GB and 64 seconds a picture at 1,024 pixels on an H100: 80 pictures are about an hour and a half. By a script, pictures unseen. The sealed prompts then leave the PC once; the rented disk is wiped afterwards.
2. **Reserve: CogView4-6B** (<https://github.com/zai-org/CogView4>). Same maker, own decoder, and the only one whose maker *measured* a fit: 13 GB of card with offloading and a 4-bit text reader, 32 GB of memory advised. Weak point: no long English text shown, so pages may be hard to read. They count all the same. Licence: the README names Apache-2.0 for the code and the CogView3 models; for the CogView4 weights the card says Apache-2.0 (seen through search).
3. Not a reserve any more: SenseNova-U1.5-8B (<https://github.com/OpenSenseNova/SenseNova-U1>). Better text, but it wants 24 GB and 64 GB of memory, and like HiDream it has no decoder.

The reserve is used only if GLM-Image **does not run**, decided on a picture without any writing, never because its pages look bad.
**If only ONE unseen tool can be drawn, point o stays open and there is no release:** one tool lets a weak detector (25% on a new tool) pass 32 times in 100, two let it pass 10 times (`V18_CLOUD_Pass_Rule_Check.txt`).
**Looked at and refused:** MOSS-Image, ERNIE, Lens, LLaDA-Image, Ideogram 4 (FLUX.2's decoder); Ovis, LongCat, Chroma (FLUX.1's); Anima, Krea 2, Nucleus (Qwen's or Wan's); FLUX.3 (FLUX's maker); MiniMax-H3-Image (own decoder, but 33 billion numbers, 68.7 GB, shortened to 6 steps, a licence that leaves out several countries); Stable Diffusion 3.5 Medium (login, weak on long text).

**What the readers have already seen of their relatives.** By the lists I can read: nothing in V9 and V18. But `scripts/v11_build.py` (line 40) has both names, "hidream" and "glm-image", in its list of tools for pages **from the web**. So such pages may lie in `data/ai_pages/web3` and among the 44 pages of point d. **The PC searches the tool column of all manifests for `hidream`, `glm`, `cogview`, `zhipu` before the commit** (names only, no pictures). A hit in a training or practice list: that tool is out. A hit only among the pages of d: write it down, "no training, a few pages judged once".

**Nobody draws or looks at a page by either tool before the test.** To see that the files work: one picture of a red apple, no writing, for each. File names, sizes and checksums go into the commit.

### Order, and what happens when something is missing
1. The rule, the tools and their files are committed **before V19 is trained**.
2. People are collected from now on. Nobody looks at the pages, and no detector sees them.
3. Test 1 (a, b, c, d, g, h, i, n). One point fails: stop, the people stay unused for the next version.
4. Draw the 160 AI pages, count the files, freeze everything by checksum, commit.
5. Test 2 (j, k, l, o, p), once. The start is committed by the script before the first score, so there is no second try.
6. Blind test 3 (e): last of all, until the owner decides otherwise (section 1).

| What goes wrong | What happens |
|---|---|
| A photo is missing, HEIC, PDF or broken | that person is asked once for that file. Still missing: the person is not in the test and is counted as "not complete". Never one photo instead of two |
| Two photos are the same file | counts as missing |
| A picture is blurred, small or crooked | it stays. Point p decides whether too many get no answer |
| Someone withdraws after sealing | pages deleted, the test runs without that person, the result says how many. Under 100 with an answer: a first look, no release |
| Fewer than 100 people by the chosen day | **wait.** No release on 80 people, whatever the number says |
| A tool cannot draw a prompt | drawn again with another random number before the freeze. Still nothing: the page counts as missed |
| The power fails during the run | the same command goes on where it stopped. Nothing is shown before the end |
| A mistake in the judge is found after the start | the run is "not finished". The owner decides; the mistake and the repair are published with the result |
