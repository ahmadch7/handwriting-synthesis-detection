# Collecting pages from 150 new people: what to do, step by step

Everything happens on your computer. Two folders, in two different places, **not in OneDrive and not in the project folder**:
`D:\hwsd_key\` for the register (who has which number) and `D:\hwsd_pages\sealed_people\` for the pictures.

1. **Print the sheets.** One page a person with a task of their own, and a consent form with the same number.
   `python scripts/v18_sheets.py D:\hwsd_key\sheets.html --name "..." --contact "..." --until "31 December 2027"`, open the file in a browser, print. An example is in `collect/example.pdf`.
2. **Make the register.** `python scripts/v18_collect.py register D:\hwsd_key\register.csv`. Excel opens it. One line a person: contact, group (class, workplace, family ...), three times `yes`.
   At most **10 people from one group**. People who gave pages before (also for V9 to V17) cannot take part again.
3. **Hand out sheet and form.** Signed form first, then the page. Under 18: a parent signs too. In a school, ask the school first.
4. **One folder a person**, named by the number: `D:\hwsd_in\017\`, in it one scan (with `scan` in the file name) and two photos.
5. **Add them.** `python scripts/v18_collect.py add D:\hwsd_in D:\hwsd_pages\sealed_people D:\hwsd_key\register.csv`. As often as you like.
   `+ 017: taken`, or `- 017:` and the reason. Then ask for that picture again. Delete the incoming folder of everybody with a `+`.
6. **How far are we?** `python scripts/v18_collect.py status D:\hwsd_pages\sealed_people`. 150 are wanted, 100 are the least.
7. **Somebody wants out?** `python scripts/v18_collect.py delete D:\hwsd_pages\sealed_people D:\hwsd_key\register.csv 17`, then do what it says: register, paper, e-mail, backup.
8. **Seal**, when nobody is missing: `python scripts/v18_collect.py seal D:\hwsd_pages\sealed_people`.
9. **The test** is run by Claude Code on the PC, once, when V18 has passed all earlier points: `scripts/v18_judge.py` (freeze, commit, run), then `scripts/v18_recount.py` by a second agent.
10. **On the last day you promised**, delete the pictures, the paper and the register.

**Please do not** look through the pages, show them to Claude or ChatGPT, or try V9 or V18 on them before the test. One look and they are no longer a sealed test.

The consent form is written with care, but it is not legal advice. For a school or a company, let somebody there read it first.
