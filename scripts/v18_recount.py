"""Task X: the second count of the sealed test, from the raw scores, written apart from v18_judge.py and without using it.
With a second voter in the rule (the letter check) it counts both voters again, each with its limit from the rule.

python scripts/v18_recount.py RULE.json STORE"""
import hashlib
import json
import sys
from pathlib import Path


def split(pages, by_reader, by_letters):
    """Who was flagged by one voter only, and who by both. A "who" is a person, or one AI page."""
    reader = {row["who"] for row in pages if by_reader(row)}
    letters = {row["who"] for row in pages if by_letters(row)}
    return {"reader only": len(reader - letters), "letters only": len(letters - reader), "both": len(reader & letters)}


def main(argv=None):
    rule_file, store = argv or sys.argv[1:3]
    rule_bytes = Path(rule_file).read_bytes().replace(b"\r\n", b"\n")
    rule = json.loads(rule_bytes)
    raw_text = (Path(store) / "judged" / "raw.json").read_bytes().replace(b"\r\n", b"\n")
    raw = json.loads(raw_text)
    first = json.loads((Path(store) / "judged" / "result.json").read_text())
    if raw["rule"] != hashlib.sha256(rule_bytes).hexdigest():
        raise SystemExit("stopped: these scores belong to another rule")
    label = rule.get("label", "V18")
    new = label.lower()
    two_voters = "letters" in rule
    letter_limit = rule["letters"]["settings"]["limit"] if two_voters else None
    tools = list(rule["tools"])
    rows = raw["rows"]
    real = [row for row in rows if row["side"] == "real"]

    def by_reader(row, name=new):
        return row[name] is not None and row[name] >= rule[name]["settings"]["page_threshold"]

    def by_letters(row):
        return two_voters and row.get("letters") is not None and row["letters"] >= letter_limit

    mine = {}
    answered = {"v9": set(), new: set()}          # an answer is an answer of the reader, never of the letter check
    slots = {"scan": set(), "photo": set()}
    for row in real:
        if row["blur"] == 0 and row[new] is not None:
            slots[row["slot"]].add(row["who"])
    for name in ("v9", new):
        sharp, blurred, caught = set(), set(), dict.fromkeys(tools, 0)
        for row in rows:
            if row["side"] == "real" and row["blur"] == 0 and row[name] is not None:
                answered[name].add(row["who"])
            if not (by_reader(row, name) or (name == new and by_letters(row))):
                continue
            if row["side"] == "ai":
                caught[row["kind"]] += row["blur"] == 0
            elif row["blur"] == 0:
                sharp.add(row["who"])
            elif row["blur"] in (0.4, 0.7, 1, 2):
                blurred.add(row["who"])
        mine[name] = (len(sharp), len(blurred), [caught[t] for t in tools])
    people = {row["who"] for row in real}
    complete = all(sum(r["who"] == p for r in real) == 18 for p in people) and all(sum(r["kind"] == t for r in rows) == 160 for t in tools) and len(people) <= rule["people sealed"] and len(tools) == 2
    complete = complete and all(("letters" in row) == two_voters for row in rows)
    theirs = {n: (first[n]["people flagged"], first[n]["people flagged, blurred"], [first[n]["caught"][t] for t in tools]) for n in mine}
    enough = all(10 * len(s) >= 9 * len(people) for s in slots.values())
    held = enough and mine[new][0] == 0 and mine[new][1] == 0 and min(mine[new][2]) >= 32
    passed = held and len(answered[new]) >= 100 and rule["largest group"] <= 10 and len(tools) == 2
    waits = rule.get("blind test 3") == "after the new people"
    verdict = ("PASSED" + (", blind test 3 still to come, no release before it" if waits else "")) if passed else "not passed"
    same = enough == first["points"]["p"] and mine == theirs and all(len(answered[n]) == first[n]["people with an answer"] for n in mine) and passed == first["verdict"].startswith("PASSED") and (not passed or waits == ("BLIND TEST 3" in first["verdict"]))
    voters = ""
    if two_voters:
        parts = {"people": [r for r in real if r["blur"] == 0], "people, blurred": [r for r in real if r["blur"] in (0.4, 0.7, 1, 2)]} | {t: [r for r in rows if r["kind"] == t and r["blur"] == 0] for t in tools}
        ours = {k: split(pages, by_reader, by_letters) for k, pages in parts.items()}
        told = first["by voter"]
        same = same and all(all((told[k] if k.startswith("people") else told["tools"][k])[w] == n for w, n in v.items()) for k, v in ours.items())
        same = same and first["checksum of the raw scores"] == hashlib.sha256(raw_text).hexdigest()          # also finds a change that crosses no limit
        voters = " Reader only / letters only / both: " + "; ".join(f"{k} {' / '.join(str(n) for n in v.values())}" for k, v in ours.items()) + "."
    print(f"second count: {len(people)} people ({len(answered[new])} with an answer from {label}), every picture there: {complete}. V9 {mine['v9']}, {label} {mine[new]} (people flagged, people flagged when blurred, pages caught of two tools).{voters} {verdict}")
    print("BOTH COUNTS AGREE" if same and complete else "THE COUNTS DO NOT AGREE. Publish nothing until the reason is found")
    return same and complete


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
