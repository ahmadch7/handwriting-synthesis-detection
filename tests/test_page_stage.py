"""The page stage must not learn page size, margins or the number of lines. One test for each cheap sign."""
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, "scripts")
import v18_page_stage as P  # noqa: E402
from test_v18_letters import page  # noqa: E402

BOX = [(100 + 7 * i, 200 + 90 * i + 5 * (i % 3), 900 - 20 * i, 40 + 3 * (i % 4)) for i in range(9)]; SL = [.1 * (i % 3) for i in range(9)]


def test_where_does_not_change_the_lines():
    from hwsd.preprocess.pipeline import page_lines
    g = page(bent=.1); at = {}; a, b = page_lines(g, rescue=True), page_lines(g, rescue=True, where=at); assert len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b)) and all(id(x) in at for x in b)
    assert [at[id(x)][1] for x in b] == sorted(at[id(x)][1] for x in b)


def test_page_size_leaves_no_trace():
    big = [tuple(2.5 * v for v in b) for b in BOX]; assert np.allclose(P.geometry(BOX, SL), P.geometry(big, SL), atol=1e-6)


def test_margins_leave_no_trace():
    far = [(x + 700, y + 1300, w, h) for x, y, w, h in BOX]; assert np.allclose(P.geometry(BOX, SL), P.geometry(far, SL), atol=1e-6)


def test_the_same_lines_twice_give_the_same_answer():
    pytest.importorskip("jax"); r = np.random.default_rng(0); p = P.init(0); F, G = r.standard_normal((1, 1, 512)).astype(np.float32), np.zeros((1, 1, P.NG), np.float32)
    a = [float(P.stage(p, np.repeat(F, n, 1), np.repeat(G, n, 1), np.ones((1, n), np.float32))[0]) for n in (4, 9, 25)]; assert np.ptp(a) < 1e-4
    F, G = r.standard_normal((1, 6, 512)).astype(np.float32), r.standard_normal((1, 6, P.NG)).astype(np.float32); pad = lambda x: np.concatenate([x, np.full((1, 5, x.shape[2]), 7, np.float32)], 1)
    assert abs(float(P.stage(p, F, G, np.ones((1, 6), np.float32))[0]) - float(P.stage(p, pad(F), pad(G), np.r_[np.ones(6), np.zeros(5)][None].astype(np.float32))[0])) < 1e-4          # empty places say nothing


def test_number_of_lines_cannot_be_learned():
    """Two classes that differ ONLY in the number of lines: 6 against 14. After training the stage must not tell new pages apart."""
    pytest.importorskip("jax"); from sklearn.metrics import roc_auc_score
    r = np.random.default_rng(1); mk = lambda n, k: [{"F": r.standard_normal((n, 512)).astype(np.float32), "G": r.standard_normal((n, P.NG)).astype(np.float32) * .3} for _ in range(k)]
    f = P.train_stage(mk(6, 60), {"x": mk(14, 60)}, 0, steps=250); a, b = f(mk(6, 80)), f(mk(14, 80)); assert .35 < roc_auc_score([0] * 80 + [1] * 80, np.r_[a, b]) < .65


def test_slant():
    g = page(bent=.05)[60:200, 100:1300]; f = lambda s: P.slant(cv2.resize(cv2.warpAffine(g, np.float32([[1, -s, 0], [0, 1, 0]]), g.shape[::-1], borderValue=255), (549, 64), interpolation=cv2.INTER_AREA)); assert f(.4) - f(0.) > .2
