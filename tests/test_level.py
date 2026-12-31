"""Ink levelling in front of the line finder: an option that must not touch pages which already work."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from hwsd.preprocess.pipeline import page_lines

sys.path.insert(0, "scripts")
from test_v18_letters import page  # noqa: E402


@pytest.fixture(scope="module")
def dark():
    return page(bent=.1)


def fade(g, k): return (255 - (255. - g) * k).astype(np.uint8)


def test_off_by_default_and_not_switched_on_for_the_live_model(dark):
    assert page_lines(fade(dark, .4)) == [] and not json.loads(Path("src/hwsd/weights/detector_pages.json").read_text()).get("level")


def test_a_readable_page_is_byte_identical(dark):
    a, b = page_lines(dark), page_lines(dark, level=True); assert len(a) >= 4 and len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


def test_a_faint_page_gives_the_lines_of_the_dark_one(dark):
    a, b = page_lines(dark), page_lines(fade(dark, .4), level=True); assert len(a) == len(b)
    for x, y in zip(a, b):      # a line may be cut a pixel or two taller, so compare the ink and not the exact width
        assert abs(x.shape[1] / y.shape[1] - 1) < .03 and np.corrcoef(x.ravel(), cv2.resize(y, (x.shape[1], 64)).ravel())[0, 1] > .95


def test_empty_paper_gives_no_lines():
    r = np.random.default_rng(0); grain = np.clip(235 + r.normal(0, 5, (1400, 1000)), 0, 255).astype(np.uint8); ruled = np.full((1400, 1000), 250, np.uint8); ruled[100::60] = 205
    shade = np.clip(np.linspace(240, 130, 1000)[None] + r.normal(0, 3, (1400, 1000)), 0, 255).astype(np.uint8)
    for g in (grain, ruled, shade): assert page_lines(g, level=True) == []
