"""Decoder copies: page and copy are alike in everything but the decoder."""
import json
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, "scripts")
import v18_decoder_copies as C  # noqa: E402
from test_v18_letters import page  # noqa: E402


@pytest.fixture()
def folder(tmp_path):
    d = tmp_path / "pages"; d.mkdir(); g = page(bent=.1); c = cv2.merge([g, np.minimum(g, 250), np.minimum(g, 240)]); cv2.imwrite(str(d / "a.png"), c); cv2.imwrite(str(d / "b.jpg"), cv2.resize(c, None, fx=.37, fy=.37)); cv2.imwrite(str(d / "tiny.png"), c[:100, :100]); return d


def test_a_do_nothing_decoder_gives_the_same_file(folder, tmp_path):
    out = tmp_path / "out"; assert C.main(["copies", str(folder), str(out), "none"]) == {"done before": 0, "made": 2, "not usable": 1}
    a, b = ({f.name: f.read_bytes() for f in (out / k).glob("*")} for k in ("human", "none")); assert len(a) == 2 and a == b


def test_every_grey_level_survives_the_way_in_and_out():
    m = np.arange(256, dtype=np.uint8).reshape(16, 16); m = cv2.merge([m, m[::-1], m.T.copy()]); assert np.array_equal(C.from_net(C.to_net(m)), m)


def test_stop_and_start_again(folder, tmp_path):
    out = tmp_path / "out"; C.main(["copies", str(folder), str(out), "none"]); f = sorted((out / "human").glob("*"))[0]; f.unlink(); (out / "none" / "x.part").write_bytes(b"half")
    assert C.main(["copies", str(folder), str(out), "none"]) == {"done before": 1, "made": 1, "not usable": 1} and f.exists()


def test_other_settings_and_forbidden_pages_are_refused(folder, tmp_path):
    out = tmp_path / "out"; C.main(["copies", str(folder), str(out), "none"])
    with pytest.raises(SystemExit): C.main(["copies", str(folder), str(out), "none", "--tile", "256"])
    (tmp_path / "blind_test").mkdir(); cv2.imwrite(str(tmp_path / "blind_test/x.png"), np.zeros((300, 300), np.uint8))
    with pytest.raises(SystemExit): C.main(["copies", str(tmp_path / "blind_test"), str(tmp_path / "o2"), "none"])


def test_pairs_have_the_same_lines_and_the_same_treatment():
    pytest.importorskip("pandas"); g = page(bent=.1); same = C.line_pairs(g, g, "s"); assert len(same) >= 12 and all(np.array_equal(a, b) for _, a, b in same) and {v for v, *_ in same} == {0, 1, 2}
    soft = C.line_pairs(g, cv2.GaussianBlur(g, (0, 0), .8), "s"); assert soft and all(a.shape == b.shape for _, a, b in soft) and any(not np.array_equal(a, b) for _, a, b in soft)


@pytest.mark.parametrize("which", ["flux1", "flux2", "qwen"])
def test_the_real_classes_run_with_and_without_tiles(which):
    """Tiny networks of the real diffusers classes with random numbers: shapes, one frame for Qwen, tiles, repeatable."""
    diffusers = pytest.importorskip("diffusers"); torch = pytest.importorskip("torch"); torch.manual_seed(0)
    four = {"block_out_channels": (8, 8, 8, 8), "down_block_types": ("DownEncoderBlock2D",) * 4, "up_block_types": ("UpDecoderBlock2D",) * 4, "norm_num_groups": 4, "layers_per_block": 1}
    net = {"flux1": lambda: diffusers.AutoencoderKL(latent_channels=16, sample_size=1024, **four), "flux2": lambda: diffusers.AutoencoderKLFlux2(**four), "qwen": lambda: diffusers.AutoencoderKLQwenImage(base_dim=8, num_res_blocks=1)}[which]()
    m = np.random.default_rng(0).integers(0, 255, (336, 272, 3)).astype(np.uint8)
    for tile in (0, 128): d = C.Decoder(which, tile=tile, device="cpu", net=net); a = d(m); assert a.shape == m.shape and a.dtype == np.uint8 and np.array_equal(a, d(m)) and not np.array_equal(a, m)


def test_settings_name_the_weights(tmp_path):
    (tmp_path / "config.json").write_text("{}"); (tmp_path / "w.safetensors").write_bytes(b"12"); o = type("O", (), {"decoder": "flux1", "tile": 512, "weights": str(tmp_path)}); a = json.dumps(C.settings(o)); (tmp_path / "w.safetensors").write_bytes(b"13"); assert json.dumps(C.settings(o)) != a
