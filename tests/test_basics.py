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
