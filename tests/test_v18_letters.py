"""Letter variation (study 2): copies are found, a varying hand is not, and the numbers ignore darkness, size and paper."""
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, "scripts")
import v18_letters as L  # noqa: E402
import v18_letters_make as M  # noqa: E402

A = np.linspace(0, 2 * np.pi, 30)
ARC = lambda x, y, rx, ry, a, b: np.stack([x + rx * np.cos(np.linspace(a, b, 24)), y + ry * np.sin(np.linspace(a, b, 24))], 1)  # noqa: E731
SHAPES = {"o": [ARC(1, 8, 1, 1.4, 0, 6.28)], "c": [ARC(1, 8, 1, 1.4, .8, 5.5)], "n": [np.array([[0, 6.6], [0, 9.4]]), ARC(.9, 7.8, .9, 1.2, 3.14, 6.28), np.array([[1.8, 7.8], [1.8, 9.4]])], "u": [ARC(.9, 8, .9, 1.4, 3.14, 0), np.array([[1.8, 6.6], [1.8, 9.4]])],
          "e": [np.array([[0.1, 8], [1.9, 8]]), ARC(1, 8, 1, 1.4, 0, -5.4)], "s": [ARC(1, 7.3, .9, .7, 5.5, 1.57), ARC(1, 8.7, .9, .7, -1.57, 2.6)], "a": [ARC(.9, 8, .9, 1.4, 0, 6.28), np.array([[1.8, 6.6], [1.9, 9.4]])]}
TEXT = "one sauce ocean canoe nose usa seance cone sun assess once noun cause ounce season aeon nun can use " * 2


def page(bent=0., **k):
    return M.pasted_page({c: [s] for c, s in SHAPES.items()}, TEXT, variants=1, bent=bent, seed=4, **k)


def test_copied_letters_are_seen_even_when_resized_and_slanted():
    assert L.looks_copied(L.page_numbers(page())) and L.looks_copied(L.page_numbers(page(jitter=.08)))


def test_a_hand_that_varies_is_not_called_copied():
    r = L.page_numbers(page(bent=.12)); assert r["pieces"] > 80 and L.looks_copied(r) is False


@pytest.mark.parametrize("change", ["darkness", "paper", "size", "margin"])
def test_numbers_ignore_the_scan(change):
    g = page(bent=.12); a = L.page_numbers(g); f = 255. - g
    h = {"darkness": 255 - .5 * f, "paper": (255 - f) * np.linspace(1, .6, g.shape[1]), "size": cv2.resize(g, None, fx=.6, fy=.6, interpolation=cv2.INTER_AREA), "margin": cv2.copyMakeBorder(g, 300, 500, 200, 100, cv2.BORDER_CONSTANT, value=255)}[change]
    b = L.page_numbers(np.asarray(h).astype(np.uint8))
    for k in ("closest_quarter", "shape_var", "height_var", "slant_var", "base_wobble"): assert abs(a[k] - b[k]) < .04, k


def test_blank_and_short_pages_give_none():
    assert L.page_numbers(np.full((900, 900), 255, np.uint8)) is None and L.looks_copied(None) is None
    assert L.page_numbers(M.pasted_page({c: [s] for c, s in SHAPES.items()}, "one sun can use", variants=1)) is None
