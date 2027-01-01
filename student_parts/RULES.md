# How to write the student texts

You write texts for a research project that tests a program which tells real handwriting from AI pictures. Later a picture tool will draw each text as a handwritten page. So the texts must look like what students really put on paper. Write everything yourself, in your own words; copy nothing, quote nobody.

File: one JSON list, UTF-8, format exactly as in `student_parts/EXAMPLE.json`; fields are explained at the top of `scripts/v18_student_check.py`. Check with `python3 scripts/v18_student_check.py --part YOUR_FILE` until it says ALL CHECKS PASSED. Do not change the script, the example or any other file.

**Text.** 25 to 60 words (whatever stands between spaces counts as a word), 5 to 11 lines, lines of at most 75 characters. Aim at 30 to 50 words.
- Real student habits, mixed and never all at once: abbreviations (w/, bc, eq., ->), headings, question numbers, bullet dashes, a wrong step crossed out and put right, an unfinished sentence, a note to oneself ("ask in class", "check units"), underlining written as a heading, arrows. About one text in three has a spelling or grammar mistake, marked in `mistakes`. Some texts are simply clean.
- Different students: a tidy one, a bored one, one who thinks on paper, one who copied from the board, one who ran out of time. Vary openings. Do not start many texts the same way.
- Levels: `school` is age 11 to 14, `high school` 15 to 18, `college`. About a third each. The difficulty must fit.
- Worked problems (`"worked": true`): lines of sums as on homework, with units. EVERY calculation that the text states goes into `sums`, so that the program can check it. Compute it, do not guess. A few (about one in ten worked texts) contain a sum that is wrong and stays wrong, as happens to students: then `"ok": false` and an entry in `mistakes` with kind `sum`.
- Crossed-out writing: `~~wrong~~ right`, and an entry in `mistakes` with kind `crossed out`.
- No names of real people, living or dead, no schools, brands or real places tied to a person. Names of laws and units are fine (Ohm's law, newtons). In history write about events, countries, groups. Invented first names only where a word problem needs one.
- Only signs that a pen can write: letters, digits, + - x / = ( ) ^ % < > -> and similar. Plain text, no LaTeX, no emoji.

**Looks.** Three for every text, in this order: `neat`, `everyday`, `hurried`. Each with `pen`, `paper`, `hand` (what the writing looks like), `photo` (how the page was photographed or scanned). 4 to 12 words for each field, always in English. Make them as different as real life: gel pen, fountain pen, pencil, felt tip, tablet and stylus; lined, squared, plain, graph, lab book, loose sheet, worksheet, exam booklet, sticky note; daylight, lamp, scanner, on a bed, on a bus, cropped close, page curling. Every look only once in your whole file.
- Say what IS there. Never use not, no, never, without, avoid: picture tools draw the word after them.

Work in portions of about 20 texts, checking as you go. Write by hand; do not generate texts or looks from templates or word lists with a program: the point is that they have no pattern.
