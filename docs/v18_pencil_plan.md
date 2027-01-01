# Task AI (32): pencil. Rules before the first judging page

January 1, 2027. Option `pale=True` in `page_lines`, off by default. Script: `scripts/v18_pencil.py`.

**Repair.** Only when fewer than 4 lines are found AND everything written on the page is pale (darkest tenth of the ink above 0.55 of the paper's brightness; 0 of 120 ball-pen scans of build people are): the ink is made as dark as an ordinary pen (0.30), then the same line finder looks again. Strips of ruling (marks on average more than 6 times as wide as high) are dropped; the rest must look like pen marks.

**Real pencil.** CREMMA-Wikipedia (Paris; GitHub, CC BY 4.0) notes the writing tool of every page: 26 pages "pencil / mechanical pencil" by 21 adults, and 36 pen pages by the same people. By lot: 7 people build, 14 judge (19 pencil and 33 pen pages). People marked "teenager" were not fetched. Short pages: a page counts for rule 1 only if a person marked at least 4 written lines.
**Pencil made by program,** named so: ball-pen scans of CSAFE, strength set to the real pages ("as real" 0.75) and weaker ("paler" 0.5). Build: 96 people of the blur trial's training. Judge: its 200 test people, second copy of the WOZ text. Not first use; the page was opened once, for softness (task 29).

**Rules**
1. Pale pages with 4 lines or more: at least 90%, each on its own: real pencil; "as real"; "paler"; on lined paper. Of pages whose pen original gives 4 lines today. Stand-in phone photos of pencil are held to the same 90% and reported apart.
2. No pen page changes: scans and stand-in photos of 200 people and the 33 pen pages give the same lines, byte for byte.
3. V9 flags at most 1 in 100 people on repaired sharp pages (as real, paler, lined). Blurred by 0.7 and 1 pixel apart, without and with the live blur check (0.24).
4. AI pages in pencil: V9 catches none of my decoder copies and pasted pages in pen either (0 of 52), so they cannot answer. One real AI page is in the repository (the site's sample): reported, decides nothing. The PC has the pages.
5. Empty paper (plain, lined, squared, dotted): at most 2 in 100 more pages with 4 "lines" than today, 100 scans and 200 stand-in photos, each on its own.

**Proves it wrong:** rule 5, or a third of the repaired pages with a wrong number of lines (more than 20% off the pen original).

**Seen so far (build people only):** scans "as real" 96 to 100%, lined 75 to 100%, photos 80%, empty photos 9 of 80 against 4 today. **I expect** rules 2 and 3 to hold, rule 1 to hold for plain scans and to fail for photos, perhaps for lined paper, and rule 5 to fail for photos by a little.
