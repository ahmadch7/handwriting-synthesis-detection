"""V19 task 58: copied letters are found, a hand that varies is not, and the browser version is the same voter."""
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, "scripts")
import v18_letters_make as M  # noqa: E402
import v19_letters as X  # noqa: E402
import v19_letters_study as S  # noqa: E402
from test_v18_letters import SHAPES, TEXT  # noqa: E402


def page(bent=0., **k):
    k = {"variants": 1, "seed": 4, **k}; return M.pasted_page({c: [s] for c, s in SHAPES.items()}, k.pop("text", TEXT), bent=bent, **k)


COPIES, HAND = page(jitter=.05), page(bent=.2)


def test_copies_are_flagged_and_a_hand_is_not():
    a, b = X.page_check(COPIES), X.page_check(HAND); assert a["pieces"] > 80 and b["pieces"] > 80 and a["value"] >= X.LIMIT > b["value"] + 1


@pytest.mark.parametrize("change", ["faded", "shadow", "small", "blur", "noise"])
def test_the_capture_does_not_change_the_answer(change):
    f = {"faded": lambda g: 255 - .5 * (255. - g), "shadow": lambda g: g * np.linspace(1, .6, g.shape[1]), "small": lambda g: cv2.resize(g, None, fx=.6, fy=.6, interpolation=cv2.INTER_AREA), "blur": lambda g: cv2.GaussianBlur(g, (0, 0), 2), "noise": lambda g: np.clip(g + np.random.default_rng(0).normal(0, 5, g.shape), 0, 255)}[change]
    assert X.page_check(f(COPIES).astype(np.uint8))["value"] >= X.LIMIT > X.page_check(f(HAND).astype(np.uint8))["value"]


def test_the_interface():
    g = COPIES.copy(); a, b = X.page_check(g), X.page_check(g); assert a == b and set(a) == {"value", "pieces"} and type(a["value"]) is float and math.isfinite(a["value"]) and type(a["pieces"]) is int and np.array_equal(g, COPIES) and math.isfinite(X.LIMIT)


@pytest.mark.parametrize("g", [np.full((900, 700), 255, np.uint8), np.zeros((900, 700), np.uint8), np.full((5, 5), 9, np.uint8), np.random.default_rng(0).integers(0, 256, (800, 600), np.uint8), page(text="one sun can use")], ids=["white", "black", "tiny", "noise", "four words"])
def test_no_answer_is_none_never_nan(g):
    r = X.page_check(g); assert r["value"] is None or math.isfinite(r["value"])
    if g.shape != (800, 600): assert r["value"] is None


def test_nobody_stands_in_two_groups():
    p = json.loads(S.WRITERS.read_text())["split"]; assert p == S.split() and sum(map(len, p.values())) == len(set(sum(p.values(), []))) == 475
    old = json.loads(Path("results/v18_letters_writers.json").read_text())["split"]; assert not set(sum(old.values(), [])) & set(p["limit"] + p["small judging"] + p["full judging"])


def test_the_browser_version_has_the_same_numbers_inside():
    t = Path("scripts/v19_letters.js").read_text(); c = json.loads(re.sub(r"(\w+):", r'"\1":', re.search(r"const C = (\{.*?\});", t)[1])); assert all(c[k] == getattr(X, k) for k in c) and "LIMIT" in c and "WEIGHT" in c


def test_the_browser_gives_the_same_value(tmp_path):
    if not shutil.which("node") or subprocess.run(["node", "-e", "require('playwright')"], capture_output=True).returncode: pytest.skip("needs node and Playwright")
    G = [COPIES, HAND]; [g.tofile(tmp_path / f"{i}.raw") for i, g in enumerate(G)]; (tmp_path / "pages.json").write_text(json.dumps([{"file": f"{i}.raw", "w": g.shape[1], "h": g.shape[0]} for i, g in enumerate(G)]))
    subprocess.run(["node", "scripts/v19_letters.js", str(tmp_path)], check=True, timeout=180); got = json.loads((tmp_path / "browser.json").read_text())
    for g, r in zip(G, got): w = X.page_check(g); assert abs(w["pieces"] - r["pieces"]) <= 2 and abs(w["value"] - r["value"]) < .35
