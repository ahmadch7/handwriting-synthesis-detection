# Task AG (30c): which real students would be accused wrongly? Plan, before a score is seen

January 1, 2027. Script: `scripts/v18_wrongly_accused.py`. V9 exactly as it is online (main's weights, limit 0.6734, no second try, no blur check).

**Pages I may use.** CSAFE: 475 adults in the USA, one page each (the London letter, first copy), ball pen on plain paper, copied from a printed text, scanned. Their survey tells age group, writing hand, and whether they went to third grade in the USA; only these three columns are read, only counts of groups are printed. 468 of the 475 were used in this project before (training, practice and limits of V17, not of V9 as far as the PC's list shows; 12 were in blind test 2, which judged V9's successors). So this is no fresh test of anything; it looks for kinds of writers who stand out. Bongabdo: 49 people, Bengali, used up.

**Kinds, sorted before any score is joined.**
- By the survey: aged 18 to 24; left-handed; third grade outside the USA (a rough stand-in for "learned to write elsewhere", NOT for "second language": nobody was asked about language).
- By eye, by two raters who see one strip of each page, know no score and do not see each other's answers: prints in capitals; very neat; hard to read or very irregular (a stand-in for writing difficulties, NOT a diagnosis); joined or separate letters. A person belongs to a kind only if both raters say so; their agreement is reported.
- By program, for the same 475 people: the same page made to look like pencil; the same page as a stand-in phone photo; the same page blurred by 0.7 and 1 pixel. These compare a person with himself.

**Counted for each kind:** people; people flagged, with the 95% range (Clopper-Pearson, two-sided); and, because few flags are expected, a finer look: how many of the kind are among the 5% of all people with the highest V9 score (1 in 20 is expected), with its range and the chance of so many by luck (Fisher, two-sided).

**Reading, fixed now.** "Stands out" = the chance by luck is under 0.005 (ten or so kinds are tried). "A hint" = under 0.05. Everything else: "no sign here", never "safe". Under 30 people: "too few to say". A kind without data: "nobody knows".

**People needed for a fair check** (formula): to show with 0 flagged that a kind is flagged at most 1 in 33 or 1 in 50 times; and to notice in 8 of 10 tries that a kind is flagged 5% of the time when the others are at 1%.

**I expect:** as scans 0 to 2 of 475 flagged. Blurred by 1 pixel 5 to 10%. Neat writers are NOT the ones who stand out; pale or thin writing is. Photos: 1 to 3%.
