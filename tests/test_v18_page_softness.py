"""The softness of a whole page: rises with blur, does not look at the desk, and says None when there is nothing to measure."""
import json
import sys

import cv2
import numpy as np
import pytest

sys.path[:0] = ["scripts", "src", "tests"]
import v18_page_softness as P  # noqa: E402
from test_v18_letters import page  # noqa: E402


@pytest.fixture(scope="module")
def g(): return page(bent=.1)


@pytest.mark.parametrize("way", P.WAYS)
def test_rises_with_blur(g, way): v = [P.page_softness(P.blurred(g, way if px else "gauss", px, 45)) for px in (0., .7, 1., 2.)]; assert None not in v and v == sorted(v) and v[-1] > 2 * v[0]


def test_equally_strong():
    """The same spread: a white line blurred across its direction has the same standard deviation."""
    z = np.zeros((1024, 1024), np.float32); z[:, 512] = 1; x = np.arange(1024)
    for way in P.WAYS: p = P.blurred(z, way, 3., 0)[512]; p = p / p.sum(); assert abs(np.sqrt((p * (x - 512.) ** 2).sum()) - 3) < .25, way


def test_a_table_is_not_writing():
    """Stone and cloth. Wood grain is left out only in part (about half): known, in the report."""
    from v18_photo import desk
    for kind in ("speckled", "cloth"): d = desk({"desk_level": 120, "desk": kind}, 1400, 1100, np.random.default_rng(1)); c = cv2.morphologyEx(d, cv2.MORPH_CLOSE, np.ones((27, 27), np.uint8)).astype(np.float32) - d; assert P.sparse(c)[200:-200, 200:-200].mean() < .1, kind


def test_nothing_to_measure(): assert P.page_softness(np.full((900, 700), 240, np.uint8)) is None and P.page_softness(np.zeros((30, 30), np.uint8)) is None and P.too_blurred(np.full((900, 700), 240, np.uint8)) is None


def test_line_is_from_the_fit_and_off_in_the_live_model(): assert json.loads(P.FIT.read_text())["line"] == .89 and "page_softness" not in json.load(open("src/hwsd/weights/detector_pages.json"))
