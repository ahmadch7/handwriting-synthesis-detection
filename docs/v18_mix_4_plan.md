# Task 49: the mix with the facts of 23:30. Method before the first number

January 1, 2027, late evening. Script: `scripts/v18_mix_4.py`, the calculation of task 47.

**New facts.** 734 pages of university notes by 41 people and 350 ASAP pages on the real side: 1,084 real student pages. 132 new F2 pages, not 170. F4 (120 pages) carries ordinary texts, as F1 and F2 do. Only 140 Qwen pages carry homework with our own texts.
**Kinds of text.** H (the 140), P and V (ASAP, as in task 47), U = university notes: real side only. Stand-in for U: notes of students in statistics, computer science, physics, mathematics and the textbooks of these subjects; half of them as "the notes", the other half kept apart as REAL HOMEWORK that the list does not know. So U and the judged homework come from the same world, other texts.
**Mixes.** Homework draws 20, 10, 5, 2.5, 0% of the AI side; real student pages 0, 7, 10, 15, 20, 25, 30, 35% of the real draws, divided among ASAP and notes by pages (32 and 68%). New F2 pages 10% of the AI side (half of F2, as the script does it).
**Two questions.** (1) With how many draws of the 140 pages does the words check hold (mean at most 0.60 at all three sizes, at most 2 of 10 tries above)? (2) Where does real homework stand against ordinary real pages (0.5 harmless; over 0.5 = "homework means AI"; UNDER 0.5 = "homework means human", which would let AI homework pass)? Homework of two kinds: like the notes (subjects of U) and other subjects (essays, history, economics).
**I expect:** U helps real homework much; at 25% and more the words check fails from the other side, because the notes stand on the real side only; homework then counts as human.
