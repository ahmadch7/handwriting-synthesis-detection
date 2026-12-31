"""The V18 page cleanup: real holes go, letters at the page edge stay, and V9 sees exactly what it saw before."""
import sys

import cv2
import numpy as np
import pytest

from hwsd.preprocess import pipeline as q

sys.path.insert(0, "scripts")
from test_v18_letters import page  # noqa: E402
from v18_holes_make import with_holes  # noqa: E402


@pytest.fixture(scope="module")
def full():
    """a full page: 16 rows from edge to edge, so that first and last letters stand in the margins"""
    row = page(bent=.1)[:330, 110:1100]; g = np.vstack([row] * 8); return cv2.copyMakeBorder(g, 20, 20, 30, 30, cv2.BORDER_CONSTANT, value=255)


def ink(g): return (q.binarize(g) < 128).sum(), (q.binarize(g, real_holes=True) < 128).sum()


def test_letters_at_the_edge_stay(full):
    old, new = ink(full); clean = q.drop_junk_components(q.remove_rules((q.flatten_illumination(cv2.medianBlur(full, 3)) < .6).astype(np.uint8))).sum(); assert old < .97 * clean and new == clean


@pytest.mark.parametrize("kind", ["round spiral", "square spiral", "slots"])
def test_a_binding_is_removed(kind):
    g = np.full((2600, 1900), 245, np.uint8); g[300:1000, 500:1700] = np.minimum(g[300:1000, 500:1700], cv2.resize(page(bent=.1), (1200, 700))); h, m = with_holes(g, kind, seed=3); a = q.binarize(h, real_holes=True) < 128
    assert a[m > 0].mean() < .02 and a[m == 0].sum() > .98 * (q.binarize(g, real_holes=True) < 128).sum()


def test_default_is_the_old_rule(full):
    a, b = q.page_lines(full), q.page_lines(full, real_holes=False); assert len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b)); assert q.find_holes(np.zeros((500, 400), np.uint8)) == []
