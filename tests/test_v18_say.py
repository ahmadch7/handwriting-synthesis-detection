"""Sentences about test results: the bounds are the known ones, and nothing can be left out or cut into a lie."""
import sys

import pytest

sys.path.insert(0, "scripts")
import v18_say as S  # noqa: E402

OK = dict(people=100, flagged=0, no_answer=4, kind="phone photos", date="3 May 2027", largest_group=1)


def test_bounds_are_the_known_ones():
    assert [S.one_in(0, n) for n in S.SIZES] == [7, 17, 33, 50] and abs(1 / S.one_in(1, 100) - .047) < .001 and abs(1 / S.one_in(1, 50) - .1) < .01 and S.one_in(0, 100, 10) < 20 and abs(S.few(0, 100, .03) - .97 ** 100) < 1e-9 and abs(S.group(.1, 10, .3).sum() - 1) < 1e-9


def test_a_sentence_holds_all_it_must():
    s = S.people(**OK); assert s == "Up to 1 in 32 people could be wrongly flagged. Test: 0 of 96 people flagged (3 May 2027, phone photos, 4 without an answer). Too few for a release."          # 96, not 100: no answer is no evidence
    assert "1 in" not in S.people(**OK | {"people": 20}) and "only 20 people" in S.people(**OK | {"people": 20}) and "Too few" not in S.people(**OK | {"people": 104}) and "only" in S.people(**OK | {"people": 60, "no_answer": 20})
    for n in (20, 50, 100, 150):
        for k in range(4):
            for g in (1, 10): assert len(S.people(**OK | dict(people=n, flagged=k, largest_group=g)).split()) <= 30


@pytest.mark.parametrize("change, why", [({"no_answer": None}, "no answer is missing"), ({"kind": None}, "kind is missing"), ({"people": None}, "people is missing"), ({"largest_group": None}, "largest group"), ({"date": ""}, "date"), ({"kind": "pages"}, "not pages"), ({"pages": 50}, "Count people"), ({"flagged": 97}, "do not fit"), ({"people": 103, "release": True}, "below 100")])
def test_what_is_refused(change, why):
    with pytest.raises(SystemExit, match=why): S.people(**OK | change)


def test_forbidden_words_and_misquotes():
    for bad in ("It is 0% wrong.", "An accurate detector.", "It detects AI.", "None, and 3 people flagged, were from a group of 9 of 10.", "word " * 31):
        with pytest.raises(SystemExit): S.check(bad)
    S.check("It is 10% of something.")


def test_the_ai_side_names_tool_prompts_and_other_tools():
    k = dict(tool="Some-Tool", pages=72, caught=0, no_answer=7, prompts="our own prompts", detector="this site's detector", date="31 December 2026")
    for s in (S.tool(**k), S.tool(**k, short=True)): assert all(w in s for w in ("0 of 72", "Some-Tool", "our own prompts", "7 without", "Other tools may be missed"))
    with pytest.raises(SystemExit, match="prompts is missing"): S.tool(**k | {"prompts": None})
