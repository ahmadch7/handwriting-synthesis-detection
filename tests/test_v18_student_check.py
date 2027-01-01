"""The checker of the student texts finds what it must find, and the bank in the repository passes it."""
import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, "scripts")
import v18_student_check as S  # noqa: E402

GOOD = json.loads(Path("student_parts/EXAMPLE.json").read_text(encoding="utf-8"))[0]


def but(**k): x = copy.deepcopy(GOOD); x.update(k); return x


def test_a_good_text_passes_and_arithmetic_is_safe():
    assert S.one(GOOD) == [] and S.value("2*sqrt(9)+10/4") == 8.5
    for bad in ("__import__('os')", "open('x')", "'a'*3", "(1).real"):
        with pytest.raises(Exception): S.value(bad)


@pytest.mark.parametrize("bad, why", [(but(sums=[{"left": "0.5*1200*15**2", "right": "90000", "ok": True}]), "marked right"), (but(sums=[{"left": "1+1", "right": "2", "ok": False}]), "marked wrong"), (but(mistakes=[]), "crossed out, but not in mistakes"), (but(mistakes=[{"written": "absent", "right": "x", "kind": "spelling"}]), "does not stand"), (but(text="too short"), "words"), (but(text=" ".join(["word"] * 40)), "lines"),
                                      (but(looks=GOOD["looks"][::-1]), "neat, everyday, hurried"), (but(looks=[{**GOOD["looks"][0], "hand": "not joined"}, *GOOD["looks"][1:]]), "NOT wanted"), (but(title="Letter to Mr Smith"), "name"), (but(language="xx"), "not allowed"), (but(sums=[]), "without sums")])
def test_what_it_finds(bad, why): assert any(why in b for b in S.one(bad)), S.one(bad)


def test_six_words_in_a_row():
    a, b = {"id": "a", "text": "one two three four five six seven"}, {"id": "b", "text": "zero Two, three four FIVE six seven"}; assert S.overlaps([a, b]) and not S.overlaps([a, {"id": "b", "text": "two three four five six eight"}]) and S.overlaps([a], [("old", "say one two three four five six")])


def test_the_bank_passes():
    pytest.importorskip("cv2"); assert S.main(["data/v18_student_texts.json"]) == 0
    X = json.loads(Path("data/v18_student_texts.json").read_text(encoding="utf-8")); assert {x["split"] for x in X} == {"train", "practice"} and all(len({x["language"] for x in X if x["split"] == s}) == 6 for s in ("train", "practice"))
