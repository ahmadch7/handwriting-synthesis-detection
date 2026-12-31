"""V18 training pictures: repeatable, blind to the class, never unreadable, and the size of the original leaves no direct trace."""
import inspect
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, "scripts")
import v18_degrade as D  # noqa: E402
from test_v18_letters import page  # noqa: E402


@pytest.fixture(scope="module")
def big():
    g = page(bent=.1); return cv2.resize(g, None, fx=3300 / max(g.shape), fy=3300 / max(g.shape))


def test_same_seed_same_picture_other_seed_other_picture(big):
    a, b, c = (D.degrade(big, np.random.default_rng(s)) for s in (5, 5, 6)); assert np.array_equal(a, b) and (a.shape != c.shape or not np.array_equal(a, c))


def test_what_is_drawn_does_not_depend_on_the_picture(big):
    other = np.full((1024, 700), 200, np.uint8)
    for s in range(40): assert D.degrade(big, np.random.default_rng(s), tell=True)[1] == D.degrade(other, np.random.default_rng(s), tell=True)[1]
    assert list(inspect.signature(D.degrade).parameters) == ["gray", "rng", "tell", "colour"]          # no way to tell it the class


def test_ranges():
    P = [D.draw(np.random.default_rng(s)) for s in range(3000)]; v = lambda k: np.array([p[k] for p in P])
    assert .12 < v("plain").mean() < .18 and v("blur").max() <= 3 and v("shake").max() <= 9 and v("jpeg").min() >= 40 and v("jpeg").max() <= 95 and .2 < (v("shake") > 0).mean() < .3 and v("noise").max() <= 7
    assert not any(p["blur"] and p["shake"] for p in P) and all(D.STRONGEST[k] <= v(k).max() + .1 for k in ("blur", "light", "noise"))


def test_output(big):
    for s in range(12):
        o, p = D.degrade(big, np.random.default_rng(s), tell=True); assert o.dtype == np.uint8 and o.ndim == 2 and abs(max(o.shape) - p["size"]) <= 1 and abs(o.shape[0] / o.shape[1] - big.shape[0] / big.shape[1]) < .01
    c = D.degrade(big, np.random.default_rng(3), colour=True); assert c.ndim == 3 and c.shape[2] == 3
    with pytest.raises(ValueError): D.degrade(np.zeros((10, 10, 3), np.uint8), np.random.default_rng(0))


def test_strongest_setting_keeps_the_strokes(big):
    """The ink still stands out from the paper around it."""
    for p in (D.STRONGEST, dict(D.STRONGEST, blur=0., shake=9.)):
        o = D.apply(big, p, np.random.default_rng(0)).astype(float); ref = cv2.resize(big, o.shape[::-1], interpolation=cv2.INTER_AREA); flat = o / cv2.GaussianBlur(cv2.dilate(o.astype(np.uint8), np.ones((15, 15))), (0, 0), 9)
        assert np.corrcoef(cv2.GaussianBlur(flat, (0, 0), 1).ravel(), cv2.GaussianBlur(ref, (0, 0), 1.5).ravel())[0, 1] > .75
