"""Task 45: mistakes land where they should, and a line and its changed twin are otherwise the same."""
import sys

import numpy as np
import pytest

pytest.importorskip("cv2"); sys.path[:0] = ["scripts", "src"]
import v18_nonsense as N  # noqa: E402

D = {"human": {"because": ["beacause"], "similar": ["similiar"]}, "bad": {"because", "similar", "pandas", "beacause", "similiar"}}; L = "They are similar to pandas because of it."


def test_clean_stays(): assert N.spoil(L, "clean", 0, np.random.default_rng(0), D)[0] == L


def test_nonsense_is_no_known_word():
    r = np.random.default_rng(1); W = [N.nonsense("because", r, D["bad"]) for _ in range(200)]; assert not set(W) & D["bad"] and len(set(W)) > 50 and N.nonsense("Because", r, D["bad"])[0].isupper()


def test_share_and_marks():
    r = np.random.default_rng(2); n = []
    for _ in range(300): t, m = N.spoil(L, "nonsense", .5, r, D); assert len(t) == len(m) and t.startswith(("They ", "T")) and t.endswith("of it."); n.append(sum(a != b for a, b in zip(t.split(), L.split())))
    assert abs(np.mean(n) - 2) < .15          # half of They, similar, pandas, because


def test_human_mistakes_come_from_the_list(): assert N.spoil("because", "human", 1., np.random.default_rng(0), D)[0] == "beacause"


def test_short_words_are_left_alone(): assert N.spoil("it is an ox", "nonsense", 1., np.random.default_rng(0), D)[0] == "it is an ox"
