import cv2
import numpy as np
import torch

from hwsd.detector.dataset import HandwritingDataset, collect_samples, split_by_writer
from hwsd.detector.model import build_detector
from hwsd.preprocess import preprocess_photo


def fake_page(n_lines: int = 3) -> np.ndarray:
    """Synthetic 'photo': text drawn with OpenCV on a grey gradient background."""
    h, w = 400, 900
    bg = np.tile(np.linspace(170, 240, w, dtype=np.uint8), (h, 1))
    img = cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)
    for i in range(n_lines):
        cv2.putText(img, "hello handwriting", (40, 90 + i * 110),
                    cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 2.0, (20, 20, 20), 3)
    return img


def test_preprocess_finds_lines():
    lines = preprocess_photo(fake_page(3))
    assert len(lines) == 3
    assert all(line.shape[0] == 64 for line in lines)


def test_grid_paper_does_not_merge_lines():
    """Regression: iPad grid template used to count as ink and merge a page into 1 line."""
    img = fake_page(3)
    for x in range(0, img.shape[1], 40):
        cv2.line(img, (x, 0), (x, img.shape[0]), (200, 200, 200), 1)
    for y in range(0, img.shape[0], 40):
        cv2.line(img, (0, y), (img.shape[1], y), (200, 200, 200), 1)
    assert len(preprocess_photo(img)) == 3


def test_detector_forward():
    m = build_detector(pretrained=False)
    out = m(torch.rand(2, 1, 64, 256))
    assert out.shape == (2, 1)


def test_split_by_writer_has_no_overlap(tmp_path):
    for sub in ("real", "fake"):
        for w in ("w1", "w2", "w3", "w4", "w5"):
            d = tmp_path / sub / w
            d.mkdir(parents=True)
            cv2.imwrite(str(d / "a.png"), np.full((64, 300), 255, np.uint8))
    samples = collect_samples(tmp_path)
    train, test = split_by_writer(samples, test_frac=0.4)
    assert {s[2] for s in train}.isdisjoint({s[2] for s in test})
    x, y = HandwritingDataset(train)[0]
    assert x.shape == (1, 64, 256)
    assert y.item() in (0.0, 1.0)


def _written_page(rows=9, step=95, faint=1.0, seed=0):
    """A page of pen-like scribble: words of short joined strokes."""
    r = np.random.default_rng(seed)
    page = np.full((rows * step + 260, 1300), 245, np.uint8)
    for k in range(rows):
        x, y = 140, 150 + k * step
        while x < 1080:
            n = int(r.integers(3, 8))
            pts = np.array([[x + 14 * i, y + int(r.integers(-20, 20))] for i in range(n)], np.int32)
            cv2.polylines(page, [pts], False, int(245 - 215 * faint), 3, cv2.LINE_AA)
            x += 14 * n + int(r.integers(20, 40))
    return page


def test_rescue_reads_faint_and_tilted_pages_and_leaves_others_alone():
    from hwsd.preprocess import page_lines
    page = _written_page()
    a, b = page_lines(page), page_lines(page, rescue=True)
    assert len(a) >= 8 and len(a) == len(b) and all((x == y).all() for x, y in zip(a, b))
    faint = _written_page(faint=0.3)
    assert len(page_lines(faint)) < 4 and 8 <= len(page_lines(faint, rescue=True)) <= 10
    h, w = page.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), 24, 1.0)
    m[:, 2] += 300
    tilted = cv2.warpAffine(page, m, (w + 600, h + 600), borderValue=245)
    level, old = page_lines(tilted, rescue=True), page_lines(tilted)          # the old path cuts across the rows here
    assert 8 <= len(level) <= 10 and np.median([x.shape[1] for x in level]) > 2 * np.median([x.shape[1] for x in old])


def test_rescue_finds_nothing_on_grain_and_blank_paper():
    from hwsd.preprocess import page_lines
    r = np.random.default_rng(1)
    grain = np.clip(200 + r.normal(0, 14, (900, 1200)), 0, 255).astype(np.uint8)
    assert len(page_lines(grain, rescue=True)) < 4
    assert page_lines(np.full((900, 1200), 240, np.uint8), rescue=True) == []


def test_rescue_survives_two_strips_of_very_different_height(monkeypatch):
    """Crashed on a real page while building V10's data."""
    from hwsd.preprocess import pipeline
    page = np.full((800, 1400), 245, np.uint8)
    for y, h in ((100, 14), (300, 245)):
        for x in range(120, 1260, 40):
            cv2.line(page, (x, y), (x + 14, y + h), 20, 4)
    monkeypatch.setattr(pipeline, "_texty", lambda ink, tall: True)
    monkeypatch.setattr(pipeline, "_valley_spans", lambda rows: ([(60, 200), (220, 740)], 0.9))
    assert isinstance(pipeline.rescue_lines(page), list)
