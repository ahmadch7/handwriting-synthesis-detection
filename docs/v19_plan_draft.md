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

**The honest answer: for scans there is enough, for phone photos in Latin letters there is not.** Nobody offers open phone photos of whole pages by many adults in Latin letters that this project has not used. Only people we ask ourselves can fill that.

**How sure a line is.** [A] = I read the source page or its files today. [B] = seen only through a search engine, because Zenodo, Mendeley, Hugging Face, Kaggle and arXiv are closed to me. **The PC opens every [B] page and reads licence, age and number of people before a download.** "Used here" = searched by name in scripts, results, reports and the PC's files that I have; the PC's own folders I cannot see.

| Set, source page | Licence, as written | People | Pages | Size | Scan or photo | Used here? | For what |
|---|---|---|---|---|---|---|---|
| **1. Copiste d'un jour** (Quebec, 2024) <https://github.com/banq-dcn/Copiste-d-un-jour> | "Creative Commons Attribution 4.0 International License" [A] | **267** volunteers by its README [A]; 18 or older and signed consent by an article [B] | **333**, French, 125 to 175 words each [A] | about **330 MB**, loose files of about 1 MB, so it comes in portions [A, 12 files measured] | **scans**, 300 dpi, letter size (14 of 14 files looked at by their headers) [A] | no. It had been proposed for V18's sealed test | **yes, main set for new people** |
| **2. CERUG-EN** <https://zenodo.org/records/13858391> | "cc-by-4.0" [B] | **105** Chinese students in China and the Netherlands, ages not stated [B] | English, two copied paragraphs each; whole paragraphs or cut words: **open** [B] | **84.6 MB** [B] | scans [B] | no | **yes, if whole paragraphs:** English as a second language |
| **3. HWR200** <https://huggingface.co/datasets/AntiplagiatCompany/HWR200> | "apache-2.0" tag [B] | **200**, ages not found [B] | 30,030 pictures: every text as **scan, photo in good light, photo in poor light** [B] | **44 GB**, ten packed files of 3 to 6 GB [B] | **both**, just like our test 2 | no | **only for photo against scan**, one packed file, owner's yes needed (size). Russian, about 5% Kazakh: another script, so it decides nothing alone |
| 4. FERMAT <https://huggingface.co/datasets/ai4bharat/FERMAT> | "CC BY 4.0" in an earlier search, not found again today [B] | more than 40 annotators with numbers [B] | 2,244 worked maths pages, English [B] | not found | pictures, with notes on blur and shadow [B] | no | second choice: maths, few hands |
| 5. MHNBC <https://data.mendeley.com/datasets/tgdjmwf2kc/1> | "CC BY 4.0" [B] | not found; mostly postgraduates in India [B] | not found | not found | pictures | no | open the page. Only the real half; the other half is made from fonts |
| 6. Ink and Identity <https://data.mendeley.com/datasets/2nm9cp89df/4> | "CC BY 4.0" [B] | not found; "diverse age groups" [B] | 450 pictures of 374 characters each, a page or a table is not clear [B] | not found | **iPhone photos** [B] | no | **out unless the page says 18+** and shows running text. Worth opening: the only Latin phone photos found |
| 7. CREMMA-Wikipedia <https://github.com/HTR-United/cremma-wikipedia> | "Creative Commons Attribution 4.0 International License" [A] | 141 adults (`V18_CLOUD_Real_Texts.txt`) | 323 by adults, French | about 2,200 MB, in portions | scans of a form with the text printed on it | **62 pages, by the cloud** (pencil, worksheets) | reserve for set 1 |

**Found and out.** Typotheque, 566 writers (<https://www.typotheque.com/research/handwriting-database>): licence and download not clear. Catania, 124 people with 3 pages each (<https://arxiv.org/abs/2401.04448>): no licence for the pictures found; worth one e-mail by the owner. "Don't Correct Me": adults, but single sentences, no page with 4 lines. Polish forensic set (zenodo 23070551): letters in boxes, checked by the PC before. OBE exams: by request only. CSAFE: 475 adults under CC BY 4.0 (<https://iastate.figshare.com/articles/dataset/CSAFE_Handwriting_Database/10062203>), all used up here. GNHK, lab records, English Handwritten Pages, EWCCE, HCCD: used.
**Stay closed for a later test:** BN-HTRd, PromitoLipi, BanglaHand. **Not for development:** SMHD, HGAF (point g).

### What the development set is, and what it may do
- **D1, new people on scans:** set 1 and, if it holds whole paragraphs, set 2: **372 people**. One page a person counts. 0 flagged of 372 would show "at most 1 in 125"; half B alone, 186 people, 1 in 62. French and school English, so never training: "French" would come to mean "human".
- **D2, phone photos:** 30 people of the owner's own, *other* people than the sealed ones, same sheet, one scan and two photos, with a yes to "may be used for development". 0 of 30 shows only 1 in 11, but 60 real phone photos show gross faults and help to set the blur check (section 6; its value on half A, 15 people, so the real photos are few there). Next to it one packed file of HWR200, if the owner allows the size.
- **D3, AI pages:** the PC's 319 pages of older tools and today's tools (`V19_CLOUD_Choice.txt`), plus **one tool that V19 does not train on and that is not reserved: MOSS-Image** (<https://github.com/OpenMOSS/MOSS-Image>, Apache-2.0 [A for the code, B for the weights], 5B, made for long text, FLUX.2's decoder). 40 pages, 40 new texts, prompts by people who do not know ours. It answers "new maker, known decoder". **HiDream, GLM-Image, CogView4 and X-Omni are never used here.** "New decoder" is answered only by the runs with one tool family left out.
- **Halves.** Each of D1 to D3 is split by person or text **once**, by a fixed random number. Half A may be looked at as often as wanted. **Half B is used once, by the chosen version, just before test 1.**
- **Stop signs on half B:** more than 2% of the people flagged (V18's own line), or a left-out tool family under 40%: V19 does not go to test 1, and nobody has used up an old page for it.
- After that the set counts as used. It is never called a test.

**If V19 is trained today:** D1 to D3 are not there yet. The choice between versions then stands on the practice pages alone (`V19_CLOUD_Choice.txt`), and half B comes between the choice and test 1. That costs some days and no training.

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
| Why it is no child of a known tool | no decoder to share; its base is a model that *reads* pictures (Qwen3-VL) | starts from the maker's own GLM-4-9B. Its decoder file is 812 MB, so 0.2 to 0.4 billion numbers; the FLUX decoders have about 84 million. The maker's earlier CogView4 has a decoder built as 128-512-1024-1024 (read in diffusers' converter), another shape than FLUX's. **Not read by me: GLM-Image's own `vae/config.json`** |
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
2. **Reserve: CogView4-6B** (<https://github.com/zai-org/CogView4>). Same maker, own decoder, and the only one whose maker *measured* a fit: 13 GB of card with offloading and a 4-bit text reader, 32 GB of memory advised. Weak point: no long English text shown, so pages may be hard to read. They count all the same. The PC itself has 16 GB, so this too may need another computer. Licence: the README names Apache-2.0 for the code and the CogView3 models; for the CogView4 weights the card says Apache-2.0 (seen through search).
   It can stand in for GLM-Image only. If HiDream-O1 does not run, GLM-Image and CogView4 are **not** two tools: same maker.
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
| A tool cannot draw a prompt | drawn again with another random number before the freeze. Still nothing: a white picture takes its place, because the judge wants exactly 80, and it counts as missed |
| The power fails during the run | the same command goes on where it stopped. Nothing is shown before the end |
| A mistake in the judge is found after the start | the run is "not finished". The owner decides; the mistake and the repair are published with the result |

## 4. Two voters: the reader and the letter check
V19 may be the reader **plus** the letter check of task 58 (`scripts/v19_letters.py`). Each has its own limit. **A page flagged by either is flagged, and counts once.** How the judge counts answers stands in task 59's plan; in short, only the reader's answers count for p and for the 100 people, so the letter check can make no point easier.

| Point | What two voters change |
|---|---|
| a, e, g, j, k (real people) | **false alarms of both add up.** If each flags 1 person in 1,000, both flag 2 in 1,000, and "0 of 150 people" is passed 74 instead of 86 times in 100. So the letter check needs its own proof on people: none flagged among the 372 of D1 |
| **b, pages without handwriting** | **the danger.** In printed text every "e" is the same. 602 such pages with an answer, 290 computer fonts and 293 real print, at most 3 flagged. Printed text must be left out first, or the check fails b by itself |
| k, blur | blur makes letters more alike. The check must say "no answer" on soft pages, or stay silent |
| c | it may help on the 40 font pages. No rule is changed by that |
| d, l, o | no help expected: image tools draw every letter anew |
| **h, pasted letters** | the reason for the check. V18 caught 1 of 80, 40 are needed |
| i | unknown; 6 pages |
| n | the browser must give the same answer for both voters |
| p | unchanged, the reader alone |

**The letter check's limit** is made like the reader's: beyond the most extreme real page of its own calibration people, with a margin written down before, on people of no test. It is frozen with the reader.
**If task 58 fails its rule,** V19 is the reader alone. Then h must come from the reader. V18 and V9 caught 1 and 0 of 80, so without new training pages of that kind **V19 cannot pass h, and there is no release.** A practice number decides that before test 1 is opened: at least 60% of the 30 pasted practice pages (`docs/v19_practice_groups.md`), 10 points more than h asks, because 30 pages are few.

## 5. The training
The PC writes and runs the training script. Base: V18's recipe (start from V9, 192,000 lines, half real, half AI, equal shares for the tool families, last round). New options, one reason each:

| Option | What it does | Against what |
|---|---|---|
| `--old-share` | a fixed part of the AI lines for the older tools V9 knew, spread over them | V9's old lessons fading |
| `--teacher` | V9's own score as a second target on real and older AI lines | the same |
| `--steps`, `--rate` | a shorter or gentler training | the same |
| a side count after every round | what the reader still knows of V9's lessons, on held-back lines; **information only**, it chooses no round | seeing it too late |

> **GAP, TO BE FILLED BEFORE THE TRAINING: helper 1's answer (task 54).** Which of the ways keeps the old lessons, at which setting, what it costs on real people. Until it is there, nothing in this section is advice. The PC writes here: way, setting, date, file.

**What decides between the versions** is fixed already and stays: `reports/V19_CLOUD_Choice.txt`, at most 3 versions, 4 if there is time; the OLD number, TODAY'S number, no real page flagged; `scripts/v19_choice.py decide`.
**First of all, minutes:** which calibration pages are V18's ten highest (section 7)? If they are computer fonts or print, part of "V18 forgot" is the limit.

## 6. A blur check for V19
**Does it need its own? Yes.** Without one V9 flagged 1 person in 9 at 0.7 pixel and 1 in 3 at 1 pixel (`V18_CLOUD_Wrongly_Accused.txt`), the readers before V18 about 1 in 6 at 1 pixel (`V18_status.txt`, Jan 1), and training on blurred pages never passed its rule. Point k allows nobody.
**V9's 0.24 is not copied.** It was found on V9's lines and for V9's mistakes. V19 cuts lines with the second try, so the same page gives other lines and another sharpness.

**How its value is found,** on half A of D1 and D2, never on a test page:
1. Every picture sharp and blurred by 0.4, 0.7, 1 and 2 pixels, scans and phone photos apart. V19's score and `page_sharpness` of its own lines.
2. The value is the **smallest** one (steps of 0.01) at which no person is flagged at any step.
3. It works as on the site: **it can only take back a flag.** Every other answer stays.
4. Checked once on half B: 0 people flagged at all four steps. One flagged: the value is not raised by looking; a better measure or no release.
5. The price is printed: AI pages caught on D3, sharp and at 0.7 and 1 pixel, with and without. More than 5 points on sharp pages: tell the owner before the freeze.

**What it costs in answers (point p): hardly anything.** It touches only pages that would have been flagged, and p counts people. The known price is on the other side: for V9 0.24 keeps 95 of 100 AI pages it catches, and somebody who blurs an AI page on purpose gets "too blurred" instead of a flag.
The weak spot is known: camera shake (5 of 11 flags taken back). D2's real photos are the first chance to see it on real phones.

## 7. The price of the strict limit: a question, not a change
**The rule stays: highest of all real calibration pages + 0.5.** Method and reading were committed before the numbers (`docs/v19_limit_price_plan.md`); script `scripts/v19_limit_price.py`, numbers `results/v19_limit_price.json`.

### What it has really cost (from the project's own files, `record`)
| Version | Calibration pages | Highest page, log-odds | It is from | Limit | Older AI pages caught of 160, clean / photo |
|---|---|---|---|---|---|
| V9 | 2,192, online | 0.22 | a web photo (IMGUR5K) | 0.72 | **140 / 134** |
| V9 | 3,234 | 0.51 | a web page | 1.01 | 128 / 123 |
| V9 | 3,552 | 1.74 | **a computer font** | 2.24 | **71 / 71** |
| V10 | 3,234 | 0.22 | a web photo (IMGUR5K) | 0.73 | 134 / 127 |
| V10 | 3,552 | 1.96 | **a computer font** | 2.46 | **56 / 56** |

- **One page can cost half of the catch.** For V9 and V10 it was a page in a computer font. Each time the calibration grew, the limit could only rise.
- Between 0.72 and 1.01 V9 lost 12 of 160 pages (part of it is the newer line finder). So the + 0.5 costs V9 in the order of 10 points on such pages. An estimate, not a measurement.
- **V18 (limit 1.22, 3,850 pages) is compared with V9 at 0.72.** "More than V9" in point c is a comparison at two different strictnesses. It is harder than it looks, it is the rule, and it stays. But "V18 forgot" may be partly this.

### V18's real numbers: what the PC runs
Write one JSON from saved scores (format at the top of the script): all 3,850 calibration pages with person if known and with a *kind* ("handwriting", "computer font", "print", "other script"), and the 461 practice pages with their tool, later the new pages with old tools. **No page of a test.** Then, seconds:

`python scripts/v19_limit_price.py table outputs/v19/limit_scores.json --out results/v19_limit_price_pc.json`

It prints the limit, the catch for every tool and the ten highest pages by kind, for today's rule, + 0.25, + 0, without the 1, 2, 3, 5, 10 highest pages or people, and without each kind.

### The same table here, an ILLUSTRATION (V9, CSAFE pages, no image tool)
806 pages of 473 people as scan and stand-in photo; V9 has judged these pages before and may know some of the people. "AI" made by our own programs: 120 pages each of pasted pen letters, letters cut from scans, handwriting fonts.

| Limit | Log-odds | Of 100 new people over it | Fonts caught | Both kinds of pasted letters |
|---|---|---|---|---|
| **today: highest + 0.5** | 0.99 | 0.03 | **35.0%** | 0% |
| highest + 0 | 0.49 | 0.41 | 41.7% | 0% |
| without the 1 highest page, + 0.5 | 0.80 | 0.12 | 36.7% | 0% |
| without the 3 highest, + 0.5 | 0.51 | 0.36 | 40.0% | 0% |
| without the 10 highest, + 0.5 | 0.19 | 1.57 | 45.8% | 0% |
| 1 in 100 people over it, + 0 | -0.04 | 1.24 | 50.0% | 0% |

The + 0.5 costs 6.7 points on fonts, the three highest pages 5.0. By the reading fixed before all rows are *cheap* or just *noticeable* in the mean of the three kinds, but that mean is pulled down by the pasted letters, which V9 misses at every limit: **no limit repairs what a reader has not learned.** The table says nothing about V18 or image tools. 24 pages were scored again: the same scores.

### Does a good version fail on real pages by luck? (`chance`)
Points a and g ask for 0 of 3,715 and at most 1 of 845 real pages, with a limit from 3,850 others. I took the real tails: the highest page of every set of real pages for V7 to V12.

| | V7 | V8 | V9 | V10 | V11 | V12 | |
|---|---|---|---|---|---|---|---|
| highest test page above highest calibration page, log-odds (over 0.5 = a fails) | 0.03 | **1.08** | 0.31 | 0.13 | **2.54** | **0.51** | 3 of 6 failed, by one page each. **With V18: 4 of 7** (V17's number is not in my files) |
| a good version with this tail fails a or g at V18's sizes | 38% | 30% | 22% | 14% | 33% | 22% | **mean 27%** |

- **About 1 good version in 4 fails by luck** (14 to 38 of 100, by version). The model expects 1.9 of the 6 to fail, 3 did; that fits. So one flagged page does not prove a version bad. Two or more would be another matter.
- If all pages were of one kind, 17 of 100 would still fail; the other 10 come from *new kinds* of pages: collections differ by about half a log-odds or more, and a limit does not know a kind it has never seen. Both help: more people, and above all **other kinds and other people** in the calibration.
- By the reading fixed before (10 to 30 of 100): **to be told beside the result.** The rule stays. What one flagged page means should be agreed *before* test 1.
- Weak: six versions are not six independent tries (V12 is a mix of V10 and V11, the pages are the same), and people behind the pages are not known.

### How many people would an honest less strict limit need? (`people`)
| To say, 95% sure: "wrongly flagged are at most ..." | 0 flagged | 1 flagged | 2 flagged |
|---|---|---|---|
| 1 in 100 people | **299 people** | 473 | 628 |
| 1 in 200 | **598** | 947 | 1,258 |
| 1 in 1,000 | **2,995** | 4,742 | 6,294 |

- **People, not pages.** 3,850 pages by 1,000 people are 1,000. Ten pages by one careful writer are one. The PC has not counted the people behind the calibration pages; that is the first step.
- **A percentile instead of the maximum:** "the limit that 1 in 100 calibration people pass with their highest page". It does not hang on one page. But it says openly that 1 person in 100 *is* flagged, and the same table says how many people it takes to know that. It would also need other points a, g, j, k, because "0 flagged" and "1 in 100 flagged" cannot both hold: with 150 new people a true 1 in 100 passes j 22 times in 100.
- **Luck of the highest:** with n people the limit without margin lets on average 1 in n + 1 new people through, but it can be three times as many (300 people: 1 in 301, possibly 1 in 101). The highest page moves by about 4 steps of the tail between a lucky and an unlucky draw. **The + 0.5 insures against that, and against new kinds of pages:** with the tails seen here (steps of 0.2 to 0.7) it cuts the new people over the limit to a half or to a tenth; in the trial above to a third, as if three times as many people had been asked.
- **If the owner ever wants a less strict limit:** first count people, then at least 600 people of many kinds, and new pass points written before. Not for V19.

## 8. Order and time
Days and weeks for people are guesses; nobody here has collected 150 people before.

| Step | Who | When | Stops V19 if |
|---|---|---|---|
| 1. Which calibration pages are V18's ten highest; section 5's gap filled; V18 counted on the 319 old-tool practice pages | PC, helper 1 | today, before the first training | these practice pages do not show V18 behind V9 (8 points): nothing may be chosen with them |
| 2. This draft decided, names of the two tools checked in the manifests, committed with a date | owner, PC | today, before the first training | a tool is found in a training list: take the reserve |
| 3. Train at most 3 versions, choose by `v19_choice.py` | PC | today | no version passes the gates: **nothing is tested**, V9 stays |
| 4. Runs with one tool family left out, for the chosen recipe | PC, at night | tomorrow | a family under 40% |
| 5. **People, from today on:** 30 for development, 150 for the test | **owner** | the longest part, probably weeks | under 100 with an answer: wait, no release |
| 6. Development set D1 to D3; blur check set on half A | PC opens the licence pages, cloud | while people are collected | half B: over 2% of the people flagged, or one person flagged on a blurred page |
| 7. Letter check in or out (task 58's rule); judge with two voters (task 59) | cloud | before the freeze | 58 fails and under 60% of the pasted practice pages are caught: h cannot hold, do not open test 1 |
| 8. Both tools draw a red apple | PC | seven days before the freeze | only one tool runs, and no reserve: point o open, no release |
| 9. Freeze, commit, test 1 | PC, second agent counts | when 3 to 8 stand | one point fails |
| 10. Draw 160 AI pages, freeze, test 2 once | PC, second agent counts | the next day | one point fails: V9 stays, people are used up |
| 11. Blind test 3, or before step 10 if the owner says so | PC | last | one point fails |
| 12. Release, with what was tested in plain words | owner | only if all 14 points hold | |

**What cannot be had today:** new people, the development set, test 2. V19 can be *trained and chosen* today, not released.

## 9. What was not checked, and what I am least sure of
- Zenodo, Mendeley, Hugging Face and arXiv were closed to me. Everything marked [B] comes from search results. Ages and consent are the weakest part: for Copiste "18 or older, signed" comes from one article seen on January 1 and not found again today.
- GLM-Image on a 16 GB card, and on the PC: an untested hope. That its decoder is no child of FLUX's is concluded from its size (812 MB) and its maker's earlier model, not read in its settings file.
- Whether the PC's web pages hold HiDream or GLM-Image pages.
- The chance "1 in 4 by luck" rests on six old versions and on a smooth tail.
- V18's own price of the limit: only the PC can count it.
