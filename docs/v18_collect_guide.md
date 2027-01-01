# Collecting pages from 150 new people: what to do, step by step

## First, three decisions that only you can make

1. **Who may take part?** Only adults: simpler, one signature. Or also pupils: closer to real homework, but a parent must sign, and in class the school must agree first. (`--who adults` or `--who pupils-too`)
2. **Only for the test, or also for training later?** The sheet promises "test only". With `--training-box` the form gets an extra box, not ticked beforehand, for people who allow training after the test. What a program has learned cannot be taken out again; the form says so.
3. **How long do you keep the pages?** You promise a last day on every sheet (`--until`). Choose one you will keep.

This guide and the consent form are written with care, but they are **not legal advice**. For a school or a company, let somebody there read them first.

## Step by step

Everything happens on your computer. Three folders, in different places, **not in OneDrive and not in the project folder** (many PCs copy Desktop and Documents to OneDrive without asking; the scripts refuse OneDrive, Dropbox and the like):
`D:\hwsd_key\` for the register (who has which number) `D:\hwsd_in\` for what people send, and `D:\hwsd_pages\sealed_people\` for the pictures that are kept.

1. **Print the sheets.** One page a person with a task of their own, and a consent form with the same number.
   `python scripts/v18_sheets.py D:\hwsd_key\sheets.html --name "..." --contact "..." --until "31 December 2027" --who adults`, open the file in a browser, print. An example is in `collect/example.pdf`.
2. **Make the register.** `python scripts/v18_collect.py register D:\hwsd_key\register.csv`. Excel opens it. One line a person: contact, group (class, workplace, family ...), three times `yes` (and a fourth one only if the extra box is ticked).
   At most **10 people from one group**. People who gave pages before (also for V9 to V17) cannot take part again.
3. **Hand out sheet and form.** Signed form first, then the page. Under 18: a parent signs too. In a school, ask the school first.
4. **One folder a person**, named by the number: `D:\hwsd_in\017\`, in it one scan (with `scan` in the file name) and two photos.
5. **Add them.** `python scripts/v18_collect.py add D:\hwsd_in D:\hwsd_pages\sealed_people D:\hwsd_key\register.csv`. As often as you like.
   `+ 017: taken`, or `- 017:` and the reason (a file is missing, broken, HEIC or PDF). Small, blurred or hard pictures are taken on purpose: **do not ask for better ones**, or the test looks safer than real life. Delete the incoming folder of everybody with a `+`.
6. **How far are we?** `python scripts/v18_collect.py status D:\hwsd_pages\sealed_people`. 150 are wanted, 100 are the least.
7. **Somebody wants out?** `python scripts/v18_collect.py delete D:\hwsd_pages\sealed_people D:\hwsd_key\register.csv 17`, then do what it says: register, paper, e-mail, backup. This also works after sealing and after the rule was committed: the test then runs without that person and says so. Only while the test is running, finish it first.
8. **Seal**, when nobody is missing: `python scripts/v18_collect.py seal D:\hwsd_pages\sealed_people`.
9. **The test** is run by Claude Code on the PC, once, when V18 has passed all earlier points: `scripts/v18_judge.py` (freeze, commit, run; the script commits its own start, so there is no second try), then `scripts/v18_recount.py` by a second agent.
10. **On the last day you promised**, delete the pictures, the paper and the register.

**Please do not** look through the pages, show them to Claude or ChatGPT, or try V9 or V18 on them before the test. One look and they are no longer a sealed test.
