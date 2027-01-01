"""The frozen-network test without any network: planted features, guards, and the fixed reading."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import v18_frozen_test as t


def rows(side, family, source, n, tag):
    return [{"path": f"{tag}/{source}/{i}.png", "side": side, "family": family, "source": source, "person": f"{source}{i // 2}", "what": "page", "kind": "scan"} for i in range(n)]


def world(carry):
    """carry: does the sign of the known tool also stand in the unknown one? If not, its pages look like human ones."""
    r = np.random.default_rng(0); F = {}
    train = rows("real", "h", "scans", 120, "t") + rows("ai", "A", "a", 60, "t") + rows("ai", "B", "b", 60, "t"); prac = rows("real", "h", "scans", 200, "p") + rows("ai", "A", "a", 40, "p") + rows("ai", "B", "b", 40, "p")
    for q in train + prac:
        x = r.standard_normal(20); x[0] += 6 * (q["family"] == "A" or (carry and q["family"] == "B"))
        for m in ("as is", "chat", "blur"): F[q["path"], m] = x
    return train, prac, F


def test_a_shared_sign_carries_over_and_without_one_nothing_is_caught():
    for carry, low, high in ((True, 80, 100), (False, 0, 10)):
        train, prac, F = world(carry); out = t.judge(train, prac, F, "B"); b = out["sources"]["b"]
        assert b["stranger"] and not out["sources"]["a"]["stranger"] and low <= b["percent"] <= high and out["sources"]["a"]["percent"] > 80 and out["real flagged"]["as is"] <= 1


def test_the_left_out_family_never_reaches_the_head(monkeypatch):
    train, prac, F = world(True); seen = []; real = t.head; monkeypatch.setattr(t, "head", lambda X, y, w: seen.append((len(X), int(y.sum()))) or real(X, y, w)); t.judge(train, prac, F, "B"); assert seen == [(360, 120)]


def test_an_unread_ai_page_is_a_miss():
    train, prac, F = world(True); [F.update({(q["path"], "as is"): None}) for q in prac if q["source"] == "b"]; assert t.judge(train, prac, F, "B")["sources"]["b"] | {"range 90%": 0, "percent, as sent by chat": 0} == {"stranger": True, "pages": 40, "read": 0, "caught": 0, "percent": 0.0, "range 90%": 0, "percent, as sent by chat": 0}


def test_every_source_weighs_the_same():
    q = rows("real", "h", "big", 90, "x") + rows("real", "h", "small", 10, "x") + rows("ai", "A", "a", 5, "x"); w = t.weights(q); assert np.isclose(w[:90].sum(), w[90:100].sum()) and np.isclose(w[:100].sum(), w[100:].sum())


def test_pictures_keep_the_pixels():          # ink in every row, so the line has its right height already
    ln = np.full((64, 500), 255, np.uint8); ln[:, 20:480:12] = 0; p = t.pictures([ln] * 4, "k"); assert all(q.shape == (224, 224) for q in p) and (p[0][64:80] == 255).all() and set(np.unique(p[0])) <= {0, 255}


def run(main, control, blur=1.0):
    one = lambda v: [{"real flagged": {"as is": 1.0, "blur": blur}, "sources": {"web": {"stranger": True, "pages": 62, "percent": v}, "few": {"stranger": True, "pages": 5, "percent": 0}, "known": {"stranger": False, "pages": 99, "percent": 1}}}]; return {"pe": one(main), "resnet18": one(control)}


@pytest.mark.parametrize("main,control,blur,word", [(45, 30, 1, "go on"), (45, 43, 1, "simple head"), (35, 10, 1, "wrong here"), (90, 10, 6, "blurred people")])
def test_the_reading_is_the_written_one(main, control, blur, word):
    out = t.reading(run(main, control, blur), {"web": 30.0}); assert word in out["verdict"] and out["worst stranger"] == "web"


def test_guards(tmp_path):
    def write(path, source="flux2", what="page"): f = tmp_path / "l.csv"; f.write_text(f"path,side,family,source,person,what,kind\n{path},ai,F,{source},,{what},scan\n"); return f
    assert len(t.read_list(write("a/b.png"), True)) == 1
    for path, source, training in (("blind/b.png", "flux2", False), ("a/b.png", "gemini", True), ("a/gpt-image/b.png", "x", True)):
        with pytest.raises(SystemExit): t.read_list(write(path, source), training)
    assert len(t.read_list(write("a/b.png", "gemini"), False)) == 1          # a Gemini page may judge, never train
