"""Task X: the second count of the sealed test, from the raw scores, written apart from v18_judge.py and without using it.

python scripts/v18_recount.py RULE.json STORE"""
import hashlib
import json
import sys
from pathlib import Path


def main(argv=None):
    rule_file, store = argv or sys.argv[1:3]
    rule_bytes = Path(rule_file).read_bytes().replace(b"\r\n", b"\n")
    rule = json.loads(rule_bytes)
    raw = json.loads((Path(store) / "judged" / "raw.json").read_text())
    first = json.loads((Path(store) / "judged" / "result.json").read_text())
    if raw["rule"] != hashlib.sha256(rule_bytes).hexdigest():
        raise SystemExit("stopped: these scores belong to another rule")
    tools = list(rule["tools"])
    mine = {}
    answered = {"v9": set(), "v18": set()}
    slots = {"scan": set(), "photo": set()}
    for row in raw["rows"]:
        if row["side"] == "real" and row["blur"] == 0 and row["v18"] is not None:
            slots[row["slot"]].add(row["who"])
    for name in ("v9", "v18"):
        limit = rule[name]["settings"]["page_threshold"]
        sharp, blurred, caught = set(), set(), dict.fromkeys(tools, 0)
        for row in raw["rows"]:
            score = row[name]
            if row["side"] == "real" and row["blur"] == 0 and score is not None:
                answered[name].add(row["who"])
            if score is None or score < limit:
                continue
            if row["side"] == "ai":
                caught[row["kind"]] += row["blur"] == 0
            elif row["blur"] == 0:
                sharp.add(row["who"])
            elif row["blur"] in (0.4, 0.7, 1, 2):
                blurred.add(row["who"])
        mine[name] = (len(sharp), len(blurred), [caught[t] for t in tools])
    people = {row["who"] for row in raw["rows"] if row["side"] == "real"}
    complete = all(sum(r["who"] == p for r in raw["rows"] if r["side"] == "real") == 18 for p in people) and all(sum(r["kind"] == t for r in raw["rows"]) == 160 for t in tools) and len(people) <= rule["people sealed"]
    theirs = {n: (first[n]["people flagged"], first[n]["people flagged, blurred"], [first[n]["caught"][t] for t in tools]) for n in mine}
    enough = all(10 * len(s) >= 9 * len(people) for s in slots.values())
    held = enough and mine["v18"][0] == 0 and mine["v18"][1] == 0 and min(mine["v18"][2]) >= 32
    verdict = "PASSED" if held and len(answered["v18"]) >= 100 and rule["largest group"] <= 10 else "not passed"
    same = enough == first["points"]["p"] and mine == theirs and all(len(answered[n]) == first[n]["people with an answer"] for n in mine) and (verdict == "PASSED") == (first["verdict"] == "PASSED")
    print(f"second count: {len(people)} people ({len(answered['v18'])} with an answer from V18), every picture there: {complete}. V9 {mine['v9']}, V18 {mine['v18']} (people flagged, people flagged when blurred, pages caught of two tools). {verdict}")
    print("BOTH COUNTS AGREE" if same and complete else "THE COUNTS DO NOT AGREE. Publish nothing until the reason is found")
    return same and complete


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
