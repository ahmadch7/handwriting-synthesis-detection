"""The source test must see planted maker habits, stay quiet without them, and never open a locked or blocked page."""
import csv
import sys

import numpy as np
import pytest

pytest.importorskip("sklearn")
sys.path.insert(0, "scripts")
import v18_source_test as t  # noqa: E402


def pages(habit, sign, seed=0):
    """150 real pages and four AI makers. habit: how much each maker's own look moves the page. sign: what all AI pages share."""
    r = np.random.default_rng(seed); X, rows = [], []
    for g in range(4):
        own = r.normal(size=33) * habit
        for i in range(40): X.append(r.normal(size=33) + own + sign * (np.arange(33) < 6)); rows.append({"label": "ai", "tool": f"tool{g // 2}", "group": f"tool{g // 2} / m{g}", "family": f"a{g}-{i}"})
    for i in range(150): X.append(r.normal(size=33)); rows.append({"label": "real", "tool": "", "group": "real", "family": f"r{i}"})
    return np.array(X), rows


def test_planted_habits_are_found_and_cost_detection():
    v = t.analyse(*pages(habit=2, sign=0), shuffles=30)
    assert v["verdict"]["makers leave habits (at least half of the tools)"] and v["verdict"]["habits cost detection (drop of at least 0.20)"]


def test_a_shared_sign_without_habits_is_not_called_a_habit():
    v = t.analyse(*pages(habit=0, sign=2), shuffles=30)
    assert not v["verdict"]["makers leave habits (at least half of the tools)"] and not v["verdict"]["habits cost detection (drop of at least 0.20)"]
    assert min(g["maker"] for g in v["caught_at_5pct_false_alarms"].values()) > .8


def write(tmp_path, *rows):
    p = tmp_path / "list.csv"; img = tmp_path / "a.png"; img.write_bytes(b"x")
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(t.COLS); [w.writerow([r[0] or img, *r[1:5], "fam", r[5]]) for r in rows]
    return p


@pytest.mark.parametrize("row, why", [
    (("", "ai", "flux", "p1", "o1", "test"), "never a test page"), (("data/blind3/items/x.png", "ai", "flux", "p1", "o1", "train"), "looks like a test"),
    (("data\\real\\test\\x.png", "real", "", "s1", "o1", "practice"), "looks like a test"), (("", "fake", "flux", "p1", "o1", "train"), "label must be"),
    (("nowhere.png", "ai", "flux", "p1", "o1", "train"), "not found"), (("", "ai", "", "p1", "o1", "train"), "empty field")])
def test_locked_or_broken_rows_stop_the_run(tmp_path, monkeypatch, row, why):
    monkeypatch.chdir(tmp_path); (tmp_path / "p.png").write_bytes(b"x")
    with pytest.raises(SystemExit, match=why): t.read_list(write(tmp_path, (row[0] or "p.png", *row[1:])))


def test_blocked_unclear_and_repeated_pages_are_held_back(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path); (tmp_path / "p.png").write_bytes(b"x")
    p = write(tmp_path, ("p.png", "ai", "Nano Banana 2", "p1", "o1", "train"), ("p.png", "ai", "ChatGPT", "p1", "o2", "train"), ("p.png", "ai", "flux", "p1", "o3", "train"), ("p.png", "ai", "flux", "p1", "o3", "train"))
    assert [r["original"] for r in t.read_list(p)[0]] == ["o3"]
    assert [r["original"] for r in t.read_list(p, with_ask=True)[0]] == ["o2", "o3"]


def test_the_same_hand_is_not_taken_for_a_maker():
    """Two makers without habits, but each used only five people's handwriting, eight pages per person."""
    r = np.random.default_rng(1); hands = r.normal(size=(10, 33)) * 3; X = np.repeat(hands, 8, 0) + r.normal(size=(80, 33)) * .3
    maker, fam = np.repeat(["a", "b"], 40), np.repeat([f"h{i}" for i in range(10)], 8)
    assert t.who_made_it(X, maker, fam, shuffles=60)["p"] >= .05
    assert t.who_made_it(X, maker, np.arange(80).astype(str), shuffles=20)["accuracy"] > .9      # what happens when the family is not filled in


def test_makers_with_too_few_families_are_left_out():
    rows = [{"label": "ai", "tool": "flux", "maker": m, "original": f"{m}{i}", "family": f"{m}{i % n}"} for m, n in (("a", 4), ("b", 12)) for i in range(12)]
    out, small = t.choose(rows); assert {q["maker"] for q in out} == {"b"} and list(small) == ["flux / a"]
