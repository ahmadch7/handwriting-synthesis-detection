"""The check that reads words only, and the plan of twins."""
import json
import subprocess
import sys

import pytest

pytest.importorskip("scipy"); pytest.importorskip("cv2"); sys.path[:0] = ["scripts", "src"]
import v18_words as W  # noqa: E402


@pytest.fixture(scope="module")
def made(): real, own = W.example(0); return real[:80], own


def test_twins_write_the_same_lines_and_are_spread(made):
    real, own = made; ai, r = W.plan(real, own, .8, 1); t = [p for p in ai if "twin" in p]; assert len(ai) == len(r) == 80 and len(t) == 64 and all(p["lines"] == real[p["twin"]]["lines"] for p in t)
    n = [sum(p["twin"] % 4 == k for p in t) for k in range(4)]; assert max(n) - min(n) <= 2


def test_words_give_it_away_without_twins_and_not_with_them(made):
    real, own = made; a, r = W.plan(real, own, 0., 1); b, _ = W.plan(real, own, 1., 1); x, y = W.check(r + a, draws=20), W.check(r + b, draws=20)
    assert not x["passes"] and x["line"]["value"] > .95 and y["passes"] and all(.45 <= y[s]["value"] <= .55 for s in W.SIZES)


def test_one_word_is_found(made):
    real, own = made; b, r = W.plan(real, own, 1., 1)
    for p in b: p["lines"] = [p["lines"][0] + " homework", *p["lines"][1:]]
    assert W.check(r + b, draws=5)["page"]["value"] > .9


def test_command_line(made, tmp_path):
    real, own = made; (tmp_path / "r.json").write_text(json.dumps(real)); (tmp_path / "o.json").write_text(json.dumps(own)); go = lambda *a: subprocess.run([sys.executable, "scripts/v18_words.py", *map(str, a)], capture_output=True, text=True)
    assert "64 twins, 16 own texts" in go("plan", tmp_path / "r.json", tmp_path / "o.json", .8, tmp_path / "p.json").stdout and go("check", tmp_path / "p.json").returncode == 0
    go("plan", tmp_path / "r.json", tmp_path / "o.json", 0, tmp_path / "q.json"); assert go("check", tmp_path / "q.json").returncode == 1
