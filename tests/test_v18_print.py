"""Printed text on a form must not make a person's page look copied, and must not hide a pasted page."""
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, "scripts")
import v18_print as P  # noqa: E402
from test_v18_letters import page  # noqa: E402


def header(w, rows=4):
    im = np.full((70 * rows + 40, w), 255, np.uint8)
    for i in range(rows): cv2.putText(im, "Please copy the sentence below and hand in your page"[i:], (60, 60 + 70 * i), cv2.FONT_HERSHEY_COMPLEX, 1.5, 40, 3, cv2.LINE_AA)
    return im


@pytest.fixture(scope="module")
def hand():
    return page(bent=.12)


def test_the_printed_header_does_not_change_the_answer(hand):
    a, b = P.page_numbers(hand), P.page_numbers(np.vstack([header(hand.shape[1]), hand]))
    assert a["printed_share"] == 0 and b["printed_share"] > .1 and P.kind(a) == P.kind(b) == "varies" and abs(a["closest_quarter"] - b["closest_quarter"]) < .04


def test_a_pasted_page_stays_flagged_under_a_printed_header():
    g = page(jitter=.05); assert P.kind(P.page_numbers(g)) == P.kind(P.page_numbers(np.vstack([header(g.shape[1]), g]))) == "copied"


def test_a_form_with_a_short_answer_is_not_judged(hand):
    assert P.kind(P.page_numbers(np.vstack([header(hand.shape[1]), hand[:260]]))) is None


def test_blank_page():
    assert P.page_numbers(np.full((800, 800), 255, np.uint8)) is None and P.kind(None) is None


def test_copies_between_other_letters_are_not_taken_for_print():
    """What version 2 got wrong on real pasted pages: letters without a twin stood between the copies."""
    n = [P.page_numbers(page(jitter=.05, unique=.4)), P.page_numbers(page(jitter=.05, unique=.5, gap=.8, uneven=.4))]; assert all(q["printed_share"] == 0 and P.kind(q) == "copied" for q in n)


@pytest.mark.parametrize("paper", ["lined", "grey grid", "dark grid", "broken grid", "dotted"])
def test_paper_lines_do_not_change_the_answer(hand, paper):
    import v18_letters_make as M
    pasted = page(jitter=.05); assert P.kind(P.page_numbers(M.on_paper(pasted, paper, 3, 30))) == "copied" and P.kind(P.page_numbers(M.on_paper(hand, paper, 3, 30))) == "varies"


def test_a_page_without_ruling_is_not_touched(hand):
    g = P.L.even_ink(hand); assert P.without_grid(g) is g
