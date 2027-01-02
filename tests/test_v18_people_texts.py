"""The 120 texts by people keep their rules, and the check sees every broken one."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "scripts"))
import v18_people_texts as P  # noqa: E402

GOOD = {"id": "a", "text": "The bread was still warm when we cut it, and nobody wanted to wait for the soup to be ready.", "kind": "ordinary", "source": "x", "licence": "CC0", "year": 2019}


def test_the_real_file():
    X = json.loads((ROOT / "data/v18_people_texts.json").read_text()); assert P.check(X) == [] and 55 <= sum(x["kind"] == "study" for x in X) <= 65


def test_a_good_text_passes(): assert P.check([GOOD], many=1) == []


@pytest.mark.parametrize("change,word", [({"text": "Too short."}, "words"), ({"text": GOOD["text"][:-1]}, "whole sentences"), ({"text": GOOD["text"].replace("nobody", "Margaret")}, "a name"), ({"text": GOOD["text"].replace("soup", "priest in church")}, "not allowed"),
    ({"text": GOOD["text"].replace("soup", "call on 5551234")}, "not allowed"), ({"year": 2022}, "year"), ({"licence": "CC BY-NC 4.0"}, "licence"), ({"kind": "mail"}, "kind"), ({"source": ""}, "source"), ({"extra": 1}, "fields"), ({"text": GOOD["text"].replace("warm", "warm\u2019")}, "characters")])
def test_every_rule_is_seen(change, word): assert any(word in b for b in P.check([GOOD | change], many=1))


def test_six_words_in_a_row_are_found_also_in_other_sets(tmp_path):
    other = GOOD | {"id": "b", "text": "I still remember that the bread was still warm when we cut it, which made everybody in the kitchen rather happy."}; assert any("shares six words with a" in b for b in P.check([GOOD, other], many=2))
    f = tmp_path / "o.json"; f.write_text(json.dumps([{"id": 1, "side": "real", "lines": ["the bread was still", "warm when we cut"]}])); assert any("another set" in b for b in P.check([GOOD], P.other_texts(f), many=1))
    assert P.check([GOOD, other | {"text": "The five of us had bread and soup, and when it was ready we waited for the others to come home."}], many=2) == []


def test_the_number_and_the_ids(): assert len(P.check([GOOD, GOOD], many=3)) >= 2
