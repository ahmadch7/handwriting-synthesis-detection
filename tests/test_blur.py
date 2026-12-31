"""No verdict on a blurred page. Only a flag is withheld; every other answer stays as it is."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from hwsd.cli import main
from hwsd.detector.infer import Detector
from hwsd.detector.lines import page_sharpness, stroke_sharpness

sys.path.insert(0, "scripts")
from test_v18_letters import page  # noqa: E402


@pytest.fixture(scope="module")
def det_page():
    d = Detector("src/hwsd/weights/detector_mix.onnx", "src/hwsd/weights/detector_mix.json"); d._page_model = "not loaded"; return d      # the bundled page model, as without a checkpoint


def blur(g, s): return cv2.GaussianBlur(g, (0, 0), s) if s else g


def test_sharp_page_keeps_its_verdict_and_blurred_page_has_none(det_page):
    g = page(bent=.1); a, b = det_page.analyze(g), det_page.analyze(blur(g, 3))
    assert a.path == "page" and a.score is not None
    assert b.path == "page-blurred" and b.score is None and b.label == "Too blurred to judge" and "sharper photo" in b.note


@pytest.mark.parametrize("s", [0, 1, 1.5, 2, 2.5, 3])
def test_it_only_takes_verdicts_away(det_page, s):
    g = blur(page(bent=.1), s); model, meta = det_page.page_model(); new = det_page.analyze(g)
    det_page._page_model = (model, {k: v for k, v in meta.items() if k != "min_sharpness"}); old = det_page.analyze(g); det_page._page_model = (model, meta)
    assert (new.score, new.label, new.path) == (old.score, old.label, old.path) or (new.path == "page-blurred" and new.score is None and old.label == "Likely AI-generated")


def test_a_blurred_page_under_the_threshold_keeps_its_answer(det_page):
    v = det_page.analyze(blur(page(bent=.1), 1.5)); assert v.path == "page" and v.label == "No evidence either way" and page_sharpness([x.image for x in v.lines]) < det_page.page_model()[1]["min_sharpness"]


def test_sharpness_falls_with_blur_and_ignores_ink_strength():
    g = page(bent=.1)[:200, :1200]; f = lambda x: stroke_sharpness(cv2.resize(x, (384, 64), interpolation=cv2.INTER_AREA)); v = [f(blur(g, s)) for s in (0, 1, 2, 3)]
    assert v == sorted(v, reverse=True) and abs(f(255 - (255 - g) // 2) - v[0]) < .02
    assert stroke_sharpness(np.full((64, 300), 255, np.uint8)) is None and page_sharpness([]) is None


def test_command_line_shows_no_line_scores_for_a_blurred_page(tmp_path, capsys):
    p = tmp_path / "b.png"; cv2.imwrite(str(p), blur(page(bent=.1), 3)); main([str(p), "--json", "--heatmap-dir", str(tmp_path / "h")]); r = json.loads(capsys.readouterr().out)["results"][0]
    assert r["verdict"] == "Too blurred to judge" and r["score"] is None and r["line_scores"] == [] and r["heatmaps"] == [] and r["n_lines"] >= 4


def test_python_and_browser_share_the_limit():
    assert 0 < json.loads(Path("src/hwsd/weights/detector_pages.json").read_text())["min_sharpness"] < .4 and "meta.min_sharpness" in Path("demo/app.js").read_text(encoding="utf-8")
