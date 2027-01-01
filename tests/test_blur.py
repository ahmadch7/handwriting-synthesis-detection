"""The blur check: on a page with soft strokes a flag is withheld, and nothing else changes."""
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from hwsd.cli import main
from hwsd.detector.infer import Detector
from hwsd.detector.lines import page_sharpness, stroke_sharpness


def page(blur=0.0):
    """Eight written-looking lines, drawn by OpenCV."""
    g = np.full((1500, 1200), 250, np.uint8)
    for i in range(8):
        cv2.putText(g, "the quick brown fox runs", (90, 170 + 160 * i), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 2.4, 40, 4, cv2.LINE_AA)
    return cv2.GaussianBlur(g, (0, 0), blur) if blur else g


@pytest.fixture(scope="module")
def det():
    d = Detector("src/hwsd/weights/detector_mix.onnx", "src/hwsd/weights/detector_mix.json")
    d._page_model = "not loaded"                  # the bundled page model, as without a checkpoint
    return d


def with_score(monkeypatch, det, score):
    """Every line gets this score, so the test does not hang on what the model thinks of a drawn page."""
    model, _ = det.page_model(); real = model.score_line
    monkeypatch.setattr(model, "score_line", lambda ln, real=real: replace(real(ln), score=score))


def test_a_flag_needs_sharp_strokes(monkeypatch, det):
    with_score(monkeypatch, det, 0.9)
    sharp, soft = det.analyze(page(), kind="page"), det.analyze(page(5), kind="page")
    assert sharp.path == "page" and sharp.score == pytest.approx(0.9) and sharp.label == "Likely AI-generated"
    assert soft.path == "page-blurred" and soft.score is None and soft.label == "Too blurred to judge" and "sharper photo" in soft.note


def test_an_answer_that_is_no_flag_stays(monkeypatch, det):
    with_score(monkeypatch, det, 0.1)
    for b in (0, 5):
        v = det.analyze(page(b), kind="page")
        assert v.path == "page" and v.score == pytest.approx(0.1)


def test_sharpness_falls_with_blur_and_ignores_pale_ink():
    line = lambda b: cv2.resize(page(b)[60:200], (600, 64), interpolation=cv2.INTER_AREA)
    v = [stroke_sharpness(line(b)) for b in (0, 2, 4, 6)]
    assert v == sorted(v, reverse=True) and abs(stroke_sharpness(255 - (255 - line(0)) // 2) - v[0]) < 0.03
    assert stroke_sharpness(np.full((64, 300), 255, np.uint8)) is None and page_sharpness([]) is None


def test_command_line_hides_line_scores_of_a_blurred_page(tmp_path, capsys, monkeypatch):
    from hwsd.detector import infer
    monkeypatch.setattr(infer.Detector, "analyze", lambda self, img, **k: infer.Verdict(None, 0.67, [], "page-blurred"))
    p = tmp_path / "b.png"; cv2.imwrite(str(p), page(5)); main([str(p), "--json"])
    r = json.loads(capsys.readouterr().out)["results"][0]
    assert r["verdict"] == "Too blurred to judge" and r["score"] is None and r["line_scores"] == []


def test_python_and_website_share_the_limit():
    assert json.loads(Path("src/hwsd/weights/detector_pages.json").read_text())["min_sharpness"] == 0.24
    assert "meta.min_sharpness" in Path("demo/app.js").read_text(encoding="utf-8")
