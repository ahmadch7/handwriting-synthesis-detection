"""Task 41: the two classes differ in their words only, and the sums of the judging are right."""
import sys

import numpy as np
import pytest

pytest.importorskip("cv2"); sys.path[:0] = ["scripts", "src"]
import v18_words_or_strokes as Q  # noqa: E402


def test_words_only_has_letters_and_spaces(): assert Q.form("It's 3 o'clock -- Don't go!\nE = mc2", "words") == "its oclock dont go e mc" and "=" not in Q.form("a = b", "written") and Q.form("See p. 34!", "written") == "See p. 34!"


def test_lines_are_broken_anew(): L = Q.broken("word " * 200, np.random.default_rng(0)); assert all(20 <= len(l) <= 46 for l in L) and len({len(l) for l in L}) > 2


def test_partners_have_the_same_length():
    T = {k: [{"text": " ".join(f"{k.lower()}{'x' * (i % 7)}" for i in range(120)), "part": "learn"}] for k in "AB"}; L, near = Q.rows("learn", "written", T, np.random.default_rng(0)); assert all(abs(len(a) - len(L["B"][j][1])) <= 1 for _, a in L["A"] for j in near[len(a)])


def test_area_with_weights():
    s, y = np.array([.1, .4, .4, .9]), np.array([0, 0, 1, 1]); assert Q.area(s, y, np.ones(4)) == pytest.approx(.875) and Q.area(s, y, np.array([1, 0, 1, 1])) == 1


def test_range_of_noise_contains_half():
    r = np.random.default_rng(0); M = [{"text": "AB"[i % 2], "number": i % 20, "hand": f"h{i % 9}", "label": 1 - i % 2} for i in range(900)]; v = Q.ranged(r.random((2, 900)), M, draws=100); assert v["range_90"][0] < .5 < v["range_90"][1] and abs(v["value"] - .5) < .05


def test_reading(): assert [Q.reading({"range_90": v}) for v in ([.56, .7], [.4, .54], [.5, .6])] == ["uses wording", "hardly uses it", "open"]


def test_safeguards():
    hi, lo, k = {"value": .7, "range_90": [.65, .75]}, {"value": .5, "range_90": [.45, .54]}, {"value": .52, "range_90": [.49, .55]}; assert Q.reading(lo, known=k).startswith("open") and Q.reading(lo, half={"value": .45}).startswith("open") and Q.reading(hi, letters={"value": .69}).startswith("open") and Q.reading(hi, letters={"value": .55}) == "uses wording"


def test_letters_by_chance_keep_the_shape(): a = "The cell, p. 34!"; b = Q.scrambled(a, np.random.default_rng(0)); assert len(a) == len(b) and a != b and [c.isalpha() for c in a] == [c.isalpha() for c in b] and b[0].isupper() and b[8] == ","


def test_pairs_with_crumbs_go_together(): M = [{"line": l, "strokes": None} for l in ("a cell is", "we see it", "x is two b", "he was here")]; assert Q.whole(M).tolist() == [True, True, False, False]; N = [{"line": l, "strokes": s} for l in ("so q", "fine") for s in ("ai", "human")]; assert not Q.whole(N).any()
