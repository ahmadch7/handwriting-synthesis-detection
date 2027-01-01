"""Print is left out, handwriting stays, and a page without print is exactly what page_lines() gives."""
import sys

import cv2
import numpy as np
import pytest

sys.path[:0] = ["scripts", "src", "tests"]
from hwsd.preprocess.pipeline import page_lines  # noqa: E402
from test_v18_letters import page  # noqa: E402
import v18_worksheet as W  # noqa: E402

try: W.font(W.BUILD_FONTS[0])
except StopIteration: pytest.skip("the fonts are not on this machine", allow_module_level=True)


@pytest.fixture(scope="module")
def g(): return page(bent=.3)


def test_a_page_without_print_is_not_touched(g): a, (b, f) = page_lines(g), W.handwritten(g); assert f["printed"] == 0 and len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


def test_a_printed_passage_goes_and_the_writing_stays(g):
    y, rows = W.sheet(g, "passage", W.BUILD_FONTS[2], np.random.default_rng(3)); n = len(page_lines(g)); a = page_lines(y); b, f = W.handwritten(y); assert len(a) >= n + 6 and f["printed"] >= 6 and abs(len(b) - n) <= 1 and not any(u <= m + h / 2 <= v for u, v in rows for _, m, _, h in f["at"])


def test_one_printed_looking_line_is_not_enough():
    l = np.full((60, 900), 255, np.uint8); cv2.putText(l, "aaaaaaaaaaaaaaaaaaaaaaaaaaa", (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 20, 3); fit = {"weights": [0.] * 22 + [5.], "mean": [0.] * 22, "sd": [1.] * 22, "sure": 1., "maybe": 0.}; assert not W.printed([l], fit).any() and W.printed([l, l], fit).all()


def test_pasted_letters_look_like_print(): _, f = W.handwritten(page(bent=0.)); assert f["printed"] >= 4 and f["only print"]          # known, and said aloud: a page of pasted letters must never end as "no handwriting"
