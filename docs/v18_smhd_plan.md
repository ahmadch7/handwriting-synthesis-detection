# SMHD: 315 pages by university students. What is done with them, before a picture is opened

> **On hold, January 2, 2027.** SMHD is part of V18's pass rule (point g). Not for training, not for AI texts, until the owner decides again. The split below was taken back.

January 1, 2027. The owner allowed the download (219 MB) and the use for training. Source: Nisa, Thom, Ciesielski, Tennakoon, *Student Messy Handwritten Dataset*, RMIT University 2023, doi:10.25439/rmt.24312715.v1, CC BY-NC 4.0 (non-commercial only). Script: `scripts/v18_smhd.py`.

- **Left shut:** the folder of essays by high school students. Nothing is said about their parents' consent. The script never unpacks it.
- **Taken:** biology 71, English 84, environment 24, mathematics 33, physics 17, lecture notes 31, summaries 55. One page is taken as one person; the collection does not say so.
- **Not in the repository:** pictures and texts. Only numbers per page.
- **Nine pages were in our blind test 1.** Which ones is not known here. The PC must take them out before training (`same`).

**First use: does V9 flag real students?** V9 has never learned from these pages. Asked once, before they become training pages: V9 as it is online (limit 0.6734, 4 lines, blur check 0.24), the pages as they are, and as sent by chat.
- *Good:* at most 1 in 100 answered pages flagged, in each of the two forms.
- Also reported: how many get an answer; flags without the blur check; each folder; pages in pencil (ink level, task 32).
- The nine blind pages are among them; they were judged by V9 then (none of the real pages was flagged) and cannot be told apart here.

**Then the split:** by lot within each folder, 4 of 5 for training, 1 of 5 for practice. After this the collection can never be a sealed test.

**The words check again** with real student words instead of my bank: real side 40% SMHD texts, AI side 60% bank texts, each once (case b of task 37). My trial had my own texts on both sides and called that the best case. **I expect** it to be over 0.60 now, because my bank and real students write differently.
**I expect** V9 to flag 0 to 3 of 315 pages.
