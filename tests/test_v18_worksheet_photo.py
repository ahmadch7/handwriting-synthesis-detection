"""Bent print is laid straight, print goes from a photo, and a page without print is exactly what page_lines() gives."""
import json, sys

import cv2
import numpy as np
import pytest

sys.path[:0] = ["scripts", "src", "tests"]
from hwsd.preprocess.pipeline import page_lines  # noqa: E402
from test_v18_letters import page  # noqa: E402
import v18_worksheet as W  # noqa: E402
import v18_worksheet_photo as P  # noqa: E402

try: W.font(W.BUILD_FONTS[0])
except StopIteration: pytest.skip("the fonts are not on this machine", allow_module_level=True)


@pytest.fixture(scope="module")
def g(): return page(bent=.3)


def bent_line():
    l = W.block(W.BUILD_FONTS[0], ["Explain in your own words what the author means"], 40, 1500, 20, 255); h, w = l.shape; my, mx = np.mgrid[0:h + 40, 0:w].astype(np.float32); return cv2.remap(l, mx, my - 20 + 12 * np.sin(mx / w * 3.1), cv2.INTER_LINEAR, borderValue=255)


def test_a_bent_printed_line_is_laid_straight(): l = bent_line(); q, _ = P.straight(l); assert W.features(q)[3] > W.features(l)[3] + .2          # share of letters standing on one line


def test_a_page_without_print_is_not_touched(g): a, (b, f) = page_lines(g), P.handwritten(g); assert f["printed"] == 0 and len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


def test_print_goes_and_the_writing_stays(g):
    y, m = P.made(g, "passage", W.BUILD_FONTS[2], "scan", lambda *a: np.random.default_rng(3)); r = P.compare(y, m); assert r["found"][1] >= 6 and r["new"]["left"][1] == 0 and r["new"]["hand out"] == 0 and r["new"]["left"][0] >= r["found"][0] - 1


def test_one_printed_line_is_not_enough(): assert not P.decide(np.array([5., -3., np.nan]), np.array([5., 5., np.nan])).any() and P.decide(np.array([5., 5., np.nan]), np.array([5., -3., np.nan])).tolist() == [True, False, False]


def test_nobody_builds_and_judges_and_the_fonts_are_new():
    assert not set(P.JUDGE_FONTS) & {*W.BUILD_FONTS, *W.NEW_FONTS}
    try: import v18_blur_trial as T; main, neat = P.who_judges()
    except (OSError, StopIteration): pytest.skip("the people's pages are not on this machine")
    if main: p = T.people(); assert not ({*main, *neat} & set(p["train"])) and not set(main) & set(p["test"])
