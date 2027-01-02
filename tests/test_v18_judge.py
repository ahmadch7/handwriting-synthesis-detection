"""The sealed test on invented pages: once only, only as frozen, two counts, no way back to a person."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PIL"); pytest.importorskip("onnxruntime")
sys.path.insert(0, "scripts")
import v18_judge as J  # noqa: E402
import v18_recount  # noqa: E402

RULE = {"v9": {"settings": {"page_threshold": .67}}, "v18": {"settings": {"page_threshold": .5}}, "tools": {"a": "", "b": ""}, "largest group": 8, "people sealed": 150}


def rows(n=150, flagged=(), soft=(), a=40, b=32, none=(), mild=(), noscan=(), one=()):
    out = [{"side": "real", "who": f"r{i:03d}", "slot": "photo" if j else "scan", "kind": k, "blur": s, "v9": .1, "v18": None if i in none or (i in noscan and j == 0) or (i in one and j == 2) else .9 if (i in flagged and s == 0 and j == 1) or (i in soft and s == 2) or (i in mild and s in (.4, .7, "chat")) else .2} for i in range(n) for j, k in enumerate(("scan", "phone", "phone")) for s in J.BLURS]
    return out + [{"side": "ai", "who": f"s{i:02d}", "kind": t, "blur": 0, "v9": .9 if i < 3 else None, "v18": .9 if i < c else None if i % 2 else .1} for t, c in (("a", a), ("b", b)) for i in range(80)]


def test_the_rule_point_by_point():
    c = lambda R=RULE, **k: J.count(rows(**k), R); r = c(); assert r["verdict"] == "PASSED" and r["v9"]["caught"] == {"a": 3, "b": 3} and r["caught by one only"]["a"] == {"V18": 37, "V9": 0} and abs(r["v18"]["true rate up to"] - .0198) < 2e-4
    for k, p in ((dict(flagged=[3]), "j"), (dict(soft=[3]), "k"), (dict(a=31), "l"), (dict(b=31), "o"), (dict(mild=[5]), "k"), (dict(noscan=range(16)), "p")): r = c(**k); assert r["verdict"] == "FAILED" and [x for x, ok in r["points"].items() if not ok] == [p]
    assert c(flagged=[1, 1, 2])["v18"]["people flagged"] == 2 and c(none=[4])["v18"]["people without any answer"] == 1          # people, not pictures
    r = c(none=range(51)); assert "NO RELEASE" in r["verdict"] and r["v18"]["people with an answer"] == 99 and r["v18"]["true rate up to"] > r["v9"]["true rate up to"]          # no answer is no evidence
    r = c(noscan=range(15), one=range(40)); assert r["verdict"] == "PASSED" and r["v18"]["people with an answer, scan"] == 135 and r["v18"]["people with an answer, photos"] == 150 and r["v18"]["people with an answer on both photos"] == 110
    r = c(mild=[5]); assert r["v18"]["people flagged by blur"] == {"0.4": 1, "0.7": 1, "1": 0, "2": 0, "chat": 1}
    assert "NO RELEASE" in c(n=99)["verdict"] and "NO RELEASE" in c(RULE | {"largest group": 11})["verdict"]


def test_upper_ends_are_the_known_ones():
    for k, n, want in ((0, 20, .139), (0, 50, .058), (0, 100, .030), (0, 150, .020), (1, 20, .216), (1, 50, .091), (1, 100, .047)): assert abs(J.upper(k, n) - want) < .0011


def test_v9_is_the_one_online():
    import subprocess
    m = subprocess.run(["git", "show", "origin/main:src/hwsd/weights/detector_pages.json"], capture_output=True, text=True)
    if m.returncode: pytest.skip("origin/main is not here")
    M = json.loads(m.stdout); assert {k: v for k, v in M.items() if k not in ("model", "line_mark", "threshold_source")} == J.V9_SETTINGS          # these three only describe; every other setting changes answers


def test_v9_in_the_judge_gives_no_flag_on_a_blurred_page(tmp_path, monkeypatch):
    import cv2
    from test_blur import blur, page
    f = tmp_path / "v18.json"; cv2.imwrite(str(tmp_path / "soft.png"), blur(page(bent=.1), 3)); got = []
    for s in ({}, {"min_sharpness": 0}):          # as it is online, and without the blur check
        monkeypatch.setattr(J, "V9_SETTINGS", J.V9_SETTINGS | s); f.write_text(json.dumps(J.V9_SETTINGS)); D = J.models([str(f), str(J.V9_FILE)]); monkeypatch.setattr(J, "D", D, raising=False); got.append(J.one((str(tmp_path / "soft.png"), (0,)))[0][1])
    assert got[0] is None and got[1] >= J.V9_SETTINGS["page_threshold"]


def test_first_points_come_first(tmp_path):
    f = tmp_path / "b.json"; (tmp_path / "x.json").write_text("{}"); f.write_text(json.dumps({p: {"passed": True, "file": "x.json"} for p in J.FIRST} | {"m": True, "n": {"passed": True, "file": "gone.json"}})); o = type("O", (), dict(rule=str(tmp_path / "r.json"), before=str(f), store=str(tmp_path)))
    with pytest.raises(SystemExit, match="points m, n did not pass"): J.freeze(o)


def test_the_whole_way_once_with_a_power_cut(tmp_path, monkeypatch, capsys):
    import v18_collect
    import subprocess
    a, reg = J.rehearse(tmp_path, people=3, team=True); git = ["git", "-C", str(tmp_path / "repo")]; subprocess.run([*git, "branch", "-m", "main"], check=True)
    with pytest.raises(SystemExit, match="open branch is main"): J.main(a)          # main publishes the live site
    subprocess.run([*git, "branch", "-m", "work"], check=True); rule, store = Path(a[1]), Path(a[2]); keep = rule.read_bytes(); set18 = tmp_path / "v18.json"; old = set18.read_text()
    set18.write_text(old.replace("0.9", "0.8"))
    with pytest.raises(SystemExit, match="not what was frozen: v18"): J.main(a)
    set18.write_text(old); rule.write_bytes(keep + b" ")
    with pytest.raises(SystemExit, match="not committed, or was changed"): J.main(a)
    rule.write_bytes(keep); assert not (store / "judged").exists()          # nothing was judged so far
    v18_collect.main(["delete", a[2], str(reg), "3"])          # somebody wants out after the rule was committed: the test goes on without them
    monkeypatch.setattr(J, "count", lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt): J.main(a)
    monkeypatch.undo(); started = rule.with_suffix(".started.json"); assert J.committed(started); (store / "judged").rename(tmp_path / "hidden")
    with pytest.raises(SystemExit, match="started once already"): J.main(a)          # throwing the scores away gives no second try
    (tmp_path / "hidden").rename(store / "judged"); raw = store / "judged/raw.part"; L = raw.read_text().split("\n"); raw.write_text("\n".join(L[:150]) + "\n" + L[150][:40]); capsys.readouterr()          # the power goes while a line is being written
    r = J.main(a); out = capsys.readouterr().out; assert "50 of" not in out and r["people"] == 2 and r["deleted after sealing"] == 1 and r["pictures"] == {"scan": 2, "phone": 0, "way unknown": 4} and "NO RELEASE" in r["verdict"]          # only the missing ones were scored again
    assert v18_recount.main(a[1:3]); R = json.loads((store / "judged/raw.json").read_text())["rows"]; assert len(R) == 2 * 18 + 320 and {q["who"] for q in R if q["side"] == "real"} == {"r001", "r002"} and sorted(f.name for f in (store / "judged").iterdir()) == ["raw.json", "result.json", "started.json"]
    with pytest.raises(SystemExit, match="no second try"): J.main(a)
    next(q for q in R if q["side"] == "real" and q["blur"] == 2)["v18"] = .95; f = store / "judged/raw.json"; f.write_text(json.dumps(json.loads(f.read_text()) | {"rows": R})); assert not v18_recount.main(a[1:3])          # a changed score is found by the second count
