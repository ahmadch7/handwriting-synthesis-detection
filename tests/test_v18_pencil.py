"""The option for pencil: off by default, pale pages only, ruling is no writing."""
import sys

import cv2
import numpy as np
import pytest

sys.path[:0] = ["scripts", "src", "tests"]
from hwsd.preprocess.pipeline import _ruling, darken_pale, page_lines  # noqa: E402
from test_v18_letters import page  # noqa: E402
from v18_pencil import pencil  # noqa: E402

alike = lambda a, b: len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


@pytest.fixture(scope="module")
def g(): return page(bent=.1)


def test_a_dark_page_is_not_touched(g): assert len(page_lines(g)) >= 4 and darken_pale(g) is None and alike(page_lines(g), page_lines(g, pale=True))


def test_pencil_is_found_only_with_the_option(g): q = pencil(g, .4, np.random.default_rng(0)); assert len(page_lines(q)) < 4 <= len(page_lines(q, pale=True)) and abs(len(page_lines(q, pale=True)) - len(page_lines(g))) <= 1


def test_ruling_is_no_writing():
    r = np.full((64, 900), 255, np.uint8); r[30:33, 20:420] = r[31:34, 440:880] = 90; assert _ruling(r)
    w = np.full((64, 900), 255, np.uint8); cv2.putText(w, "a few words here", (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 90, 4); assert not _ruling(w)
    e = np.full((1500, 1100), 245, np.uint8); e[100::60] = e[101::60] = 190; assert page_lines(e, pale=True) == [] == page_lines(np.full((1500, 1100), 245, np.uint8), pale=True)


def test_twin_is_refused(g):
    with pytest.raises(ValueError): page_lines(g, twin=g, twins={}, pale=True)
