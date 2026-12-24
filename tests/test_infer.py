"""Behaviour that protects real writers: honest labels, no silent threshold, no crashes on odd files."""
import json

import cv2
import numpy as np
import pytest

from hwsd.cli import main
from hwsd.detector.infer import Detector, as_uint8

WEIGHTS = ("src/hwsd/weights/detector_mix.onnx", "src/hwsd/weights/detector_mix.json")


@pytest.fixture(scope="module")
def det():
    return Detector(*WEIGHTS)


@pytest.fixture(scope="module")
def line():
    return cv2.imread("demo/samples/ai-line.png", 0)


def on_page(line, n=3):
    page = np.full((300 + 200 * n, line.shape[1] * 2 + 300), 255, np.uint8)
    big = cv2.resize(line, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    for i in range(n):
        page[150 + 200 * i:150 + 200 * i + big.shape[0], 150:150 + big.shape[1]] = big
    return page


def test_ai_line_is_flagged(det, line):
    v = det.analyze(line)
    assert v.label == "Likely AI-generated" and v.path == "line"


def test_a_low_page_score_is_never_called_human(det, line):
    v = det.analyze(on_page(line))                       # a custom checkpoint keeps the old black-and-white path
    assert v.path == "page-binary" and v.label == "No evidence either way" and "human" not in v.label


def test_pages_use_the_page_model(line):
    d = Detector(); v = d.analyze(on_page(line, 6))
    assert v.path == "page" and v.label == "Likely AI-generated" and v.threshold == d.page_model()[1]["page_threshold"]
    v = d.analyze(on_page(line, 2))
    assert v.path == "page-short" and v.score is None and v.label.startswith("Too little")
    r = np.random.default_rng(0); real = np.full((1400, 1000), 240, np.uint8)      # drawn squiggles: no crash, never "human"
    for y in range(120, 1300, 110):
        pts = np.stack([np.arange(80, 900, 6), y + np.cumsum(r.normal(0, 4, 137)).clip(-25, 25)], 1).astype(np.int32)
        cv2.polylines(real, [pts], False, 40, 3, cv2.LINE_AA)
    assert "human" not in d.analyze(real).label


def test_a_photo_of_one_line_gets_no_verdict(det, line):
    grey_paper = (line.astype(np.float32) * 0.85).astype(np.uint8)
    v = det.analyze(cv2.GaussianBlur(grey_paper, (0, 0), 1.0))
    assert v.path == "line-photo" and v.score is None and v.label.startswith("Can't judge")


def test_missing_threshold_file_is_an_error():
    with pytest.raises(FileNotFoundError):
        Detector(WEIGHTS[0], "nope.json")
    with pytest.raises(FileNotFoundError):
        Detector(WEIGHTS[0])
    assert Detector(WEIGHTS[0], threshold=0.9).threshold == 0.9


@pytest.mark.parametrize("img", [np.full((800, 600, 3), 255, np.uint8), np.full((64, 700), 250, np.uint8), np.zeros((1, 1), np.uint8)])
def test_blank_images_give_no_verdict(det, img):
    v = det.analyze(img)
    assert v.score is None and v.label == "No handwriting found"


def test_odd_formats_score_like_the_plain_image(det, line):
    want = det.analyze(line).score
    alpha = np.dstack([np.zeros_like(line)] * 3 + [255 - line])         # black ink on transparent
    for img in (line[:, :, None], line.astype(np.uint16) * 257, cv2.cvtColor(line, cv2.COLOR_GRAY2BGR), alpha):
        assert abs(det.analyze(img).score - want) < 0.01
    pale = np.clip(line.astype(int) // 4 + 190, 0, 255).astype(np.uint8)
    det.analyze(cv2.resize(pale, None, fx=1.5, fy=1.5))                  # used to crash
    with pytest.raises(ValueError):
        as_uint8(np.zeros((0, 0), np.uint8))


def test_cli_keeps_going_after_a_bad_file(tmp_path, capsys):
    bad = tmp_path / "bad.png"; bad.write_bytes(b"nope")
    code = main([str(bad), "demo/samples/ai-line.png", "--json", "--ckpt", WEIGHTS[0], "--metrics", WEIGHTS[1]])
    r = json.loads(capsys.readouterr().out)["results"]
    assert code == 1 and "error" in r[0] and r[1]["verdict"] == "Likely AI-generated"


def test_demo_files_carry_the_package_version():
    """Browsers cache app.js: without the version in its address, visitors ran the old code on the new page."""
    from pathlib import Path
    import hwsd
    html = (Path(__file__).parent.parent / "demo/index.html").read_text(encoding="utf-8")
    assert f'app.js?v={hwsd.__version__}"' in html and f'app.css?v={hwsd.__version__}"' in html
