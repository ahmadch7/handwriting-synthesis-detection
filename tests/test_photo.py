"""Phone photos for V18: repeatable, blind to the class, and the desk around a page is not read as writing."""
import inspect
import sys

import cv2
import numpy as np
import pytest

from hwsd.preprocess import pipeline as q

sys.path.insert(0, "scripts")
import v18_photo as F  # noqa: E402
from test_v18_letters import page  # noqa: E402

V18 = {"level": True, "rescue": True, "real_holes": True, "paper": True}


@pytest.fixture(scope="module")
def sheet():
    g = np.full((3000, 2300), 246, np.uint8); s = cv2.resize(page(bent=.1), None, fx=1.7, fy=1.7)[:2000, :2100]; g[300:300 + s.shape[0], 150:150 + s.shape[1]] = np.minimum(246, s); return g


def test_repeatable_and_blind_to_the_picture(sheet):
    a, b = (F.photo(sheet, np.random.default_rng(4)) for _ in range(2)); assert np.array_equal(a, b)
    other = np.full((1024, 800), 180, np.uint8)
    for s in range(15): p, q_ = (F.photo(g, np.random.default_rng(s), tell=True)[1] for g in (sheet, other)); assert {k: v for k, v in p.items() if k != "corners"} == {k: v for k, v in q_.items() if k != "corners"}
    assert list(inspect.signature(F.photo).parameters) == ["page", "rng", "tell"]


def test_grey_and_colour(sheet):
    for s in range(6):
        o = F.photo(sheet, np.random.default_rng(s)); c = F.photo(cv2.cvtColor(sheet, cv2.COLOR_GRAY2BGR), np.random.default_rng(s)); assert o.ndim == 2 and c.ndim == 3 and o.shape == c.shape[:2] and o.dtype == c.dtype == np.uint8
    with pytest.raises(ValueError): F.photo(sheet.astype(float), np.random.default_rng(0))


def test_lines_are_found_in_most_photos(sheet):
    assert np.mean([len(q.page_lines(F.photo(sheet, np.random.default_rng(s)), **V18)) >= 4 for s in range(12)]) >= .9


def test_a_page_that_fills_the_picture_is_not_cut(sheet):
    assert q.find_paper(sheet) is None and q.only_paper(sheet) is sheet
    a, b = q.page_lines(sheet), q.page_lines(sheet, paper=True); assert len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


def test_the_sheet_is_found_on_a_desk(sheet):
    n = 0
    for s in range(40):
        o, p = F.photo(sheet, np.random.default_rng(s), tell=True); m = q.find_paper(o)
        if not p["border"]: assert m is None; continue
        if m is None: continue
        k = max(m.shape) / max(o.shape); t = cv2.fillConvexPoly(np.zeros(m.shape, np.uint8), np.int32(np.array(p["corners"]) * k), 1); n += 1; assert (m & t).sum() > .85 * t.sum() and (m & (1 - t)).sum() < .1 * m.sum()
    assert n >= 15
