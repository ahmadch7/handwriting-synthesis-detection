"""The sealed test on invented pages: once only, only as frozen, two counts, no way back to a person. With one voter and with two (the letter check is a stand-in of this file)."""
import hashlib
import json
import random
import shutil
import subprocess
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
    monkeypatch.undo(); f.write_text(json.dumps({"page_threshold": .5, "min_lines": 4})); monkeypatch.setattr(J, "D", J.models([str(f), str(J.V9_FILE)]), raising=False); a = J.one((str(tmp_path / "soft.png"), (0,)))[0]; assert a[1] is None and a[2] >= .5          # the new reader has the blur check of its own settings, here none


def test_first_points_come_first(tmp_path):
    """Blind test 3 (e) too, but only if the rule opens it before the people."""
    f = tmp_path / "b.json"; (tmp_path / "x.json").write_text("{}"); f.write_text(json.dumps({p: {"passed": True, "file": "x.json"} for p in J.FIRST} | {"m": True, "n": {"passed": True, "file": "gone.json"}})); o = type("O", (), dict(rule=str(tmp_path / "r.json"), before=str(f), store=str(tmp_path), label="V18", blind_test_3="after"))
    with pytest.raises(SystemExit, match="points m, n did not pass"): J.freeze(o)
    f.write_text(json.dumps({p: {"passed": True, "file": "x.json"} for p in J.FIRST if p != "e"})); o.blind_test_3 = "before"
    with pytest.raises(SystemExit, match="points e did not pass"): J.freeze(o)
    o.blind_test_3 = "after"; (tmp_path / "judged").mkdir()
    with pytest.raises(SystemExit, match="judged already"): J.freeze(o)          # e was not asked for
    for o.label in ("V9", "points", "V19 "):
        with pytest.raises(SystemExit, match="label"): J.freeze(o)
    with pytest.raises(SystemExit): J.main(["freeze", "r", "s", "--reader", "x", "--before", "b"])          # no hidden order: it has to be said


def test_the_whole_way_once_with_a_power_cut(tmp_path, monkeypatch, capsys):
    import v18_collect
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


# ---- two voters
TWO = RULE | {"label": "V19", "v19": RULE["v18"], "blind test 3": J.ORDER["after"], "letters": {"settings": {"limit": .6}}}
STAND_IN = {"stand_in.py": "LIMIT = .5\n\n\ndef page_check(gray):\n    from stand_help import number\n    return {'value': number(gray), 'pieces': 3}\n",
            "stand_help.py": "import zlib\n\n\ndef number(g): x = zlib.crc32(g[::9, ::9].tobytes()) % 100; return None if x < 20 else x / 100\n", "letters.json": '{"limit": 0.6, "script": "stand_in.py"}'}

GOLD = ["9632ac51608c", "e2af73dce71a", "fc4f01bdbce6", "f8f05477e5e0", "0393266bfd4a", "06f4ad5652c1", "d56ba7585fa5", "32213eafb123"]


def two(change=lambda q: None, **k):
    """The rows of one voter, and the letter check's numbers: it found nothing, except where `change` says so."""
    out = [{n: q[n] for n in ("side", "who", "kind", "blur", "v9")} | {"slot": q.get("slot", ""), "v19": q["v18"], "letters": .1} for q in rows(**k)]; [change(q) for q in out]; return out


def letters(v, **where): return lambda q: q.update(letters=v) if all(q[k] == w for k, w in where.items()) else None


def test_without_letters_the_same_numbers_as_before():
    """The checksums come from the judge as it was before the second voter (commit 9c09b0e), on the same scores."""
    got = []
    for k in (dict(), dict(flagged=[3], soft=[4], mild=[5, 6], none=[7, 8], noscan=range(9, 14), one=range(20), a=31), dict(n=99, a=80, b=0), dict(none=range(20))): x = J.count(rows(**k), RULE); got += [hashlib.sha256(s.encode()).hexdigest()[:12] for s in (json.dumps(x, indent=1), J.report(x))]
    assert got == GOLD


def test_a_page_that_both_flag_counts_once():
    c = lambda *a, **k: J.count(two(*a, **k), TWO); r = c(); assert r["verdict"] == "PASSED" + J.AFTER and "BLIND TEST 3 IS STILL TO COME" in J.report(r) and "V18" not in json.dumps(r) + J.report(r) and r["v19"]["caught"] == {"a": 40, "b": 32}
    assert J.count(two(), TWO | {"blind test 3": J.ORDER["before"]})["verdict"] == "PASSED"
    for x in (.6, .95): r = c(letters(x, who="r003", kind="scan", blur=0)); assert r["verdict"] == "FAILED" and r["v19"]["people flagged"] == r["v19"]["by scan"] == 1 and r["v19"]["by phone photo"] == 0 and [p for p, ok in r["points"].items() if not ok] == ["j"]          # at the limit is flagged
    assert c(letters(.59, who="r003"))["points"]["j"] and not c(letters(.6, who="r003", blur=.7))["points"]["k"] and c(letters(.6, who="r003", blur="chat"))["verdict"].startswith("PASSED")
    r = c(letters(.9, who="r003", blur=0), flagged=[3, 4]); assert r["v19"]["people flagged"] == 2 and {k: r["by voter"]["people"][k] for k in ("reader only", "letters only", "both")} == {"reader only": 1, "letters only": 0, "both": 1}
    r = c(lambda q: q.update(letters=.9) if q["side"] == "ai" and q["kind"] == "a" and "s30" <= q["who"] <= "s49" else None); x = r["by voter"]["tools"]["a"]; assert r["v19"]["caught"]["a"] == 50 and (x["reader only"], x["letters only"], x["both"]) == (30, 10, 10) and x["flagged by the letters on a page where the reader was silent"] == 5 and r["caught by one only"]["a"] == {"V19": 47, "V9": 0} and r["v9"]["caught"]["a"] == 3


def test_the_letter_check_makes_no_point_easier():
    """Point p and the 100 people rest on the reader, whether the letters flag, find nothing, or have no answer."""
    for v in (.1, .9, None):
        r = J.count(two(letters(v), noscan=range(16)), TWO); assert not r["points"]["p"] and r["v19"]["people with an answer, scan"] == 134
        r = J.count(two(letters(v), none=range(51)), TWO); assert r["v19"]["people with an answer"] == 99 and "NO RELEASE" in r["verdict"]
    r = J.count(two(letters(.9, who="r007", kind="scan", blur=0), none=[7]), TWO); assert r["v19"]["people flagged"] == 1 and r["v19"]["people without any answer"] == 1 and r["people flagged by the letters alone who had no answer"] == 1 and r["v19"]["true rate up to"] == round(J.upper(1, 150), 4) and "V19 flagged 1 of 150 people who got an answer or a flag" in J.report(r)          # accused without an answer: above the line and below it


def told(d, R, Q):
    """A test that was run, without running it: the rule, the raw scores and the judge's result in their places."""
    (d / "judged").mkdir(parents=True, exist_ok=True); (d / "rule.json").write_text(json.dumps(R)); t = json.dumps({"rule": J.text_sha(d / "rule.json"), "rows": Q}); (d / "judged/raw.json").write_text(t); (d / "judged/result.json").write_text(json.dumps(J.count(Q, R) | {"checksum of the raw scores": J.sha(t.encode())})); return lambda: v18_recount.main([str(d / "rule.json"), str(d)])


def whole(Q): return Q + [q | {"blur": "chat"} for q in Q if q["side"] == "ai"]          # a run has the AI pages also as sent by chat


def test_the_second_count_agrees_and_finds_every_change(tmp_path, capsys):
    count = told(tmp_path, TWO, whole(two())); assert count() and "PASSED, blind test 3 still to come" in capsys.readouterr().out; f = tmp_path / "judged/raw.json"; good = f.read_text()
    for s in range(12):
        r = random.Random(s); x = lambda p: None if r.random() < .1 else .9 if r.random() < p else .3; p = r.choice((0, .002, .05)); Q = whole(two(n=r.choice((20, 100, 150)))); [q.update(v9=x(p), v19=x(p if q["side"] == "real" else .5), letters=x(p if q["side"] == "real" else .2)) for q in Q]; assert told(tmp_path / str(s), TWO, Q)(), s
    for i, change in enumerate((lambda q: q.update(letters=.2), lambda q: q.update(letters=None), lambda q: q.update(letters=.7), lambda q: q.update(v19=.21), lambda q: q.pop("letters"))): R = json.loads(good); change(R["rows"][5]); f.write_text(json.dumps(R)); assert not count(), i          # also a change that crosses no limit
    one_voter = told(tmp_path / "old", RULE, whole(rows())); assert one_voter() and capsys.readouterr().out.rstrip().endswith("PASSED\nBOTH COUNTS AGREE")


def test_what_the_letter_script_uses_is_found_by_program(tmp_path):
    for n, s in {"a.py": "import os, b\ndef f():\n    from c import d\n    import hwsd.detector.lines as x\n", "b.py": "if 0: import e.g\n", "c/__init__.py": "from .h import *", "c/d.py": "from . import i", "c/h.py": "", "c/i.py": "", "e/g.py": "", "unused.py": ""}.items(): (tmp_path / n).parent.mkdir(exist_ok=True); (tmp_path / n).write_text(s)
    got = {f.relative_to(tmp_path).as_posix() if f.is_relative_to(tmp_path) else f.relative_to(J.ROOT).as_posix() for f in J.parts(tmp_path / "a.py")}; assert {"a.py", "b.py", "c/__init__.py", "c/d.py", "c/h.py", "c/i.py", "e/g.py", "src/hwsd/detector/lines.py", "src/hwsd/__init__.py"} <= got and "unused.py" not in got


# ---- the same with files: a small test of 2 people and 2 pictures a tool, sharp only. It is made once and copied
@pytest.fixture(scope="module")
def made(tmp_path_factory):
    d = tmp_path_factory.mktemp("made") / "x"; d.mkdir(); [(d / n).write_text(s) for n, s in STAND_IN.items()]
    with pytest.MonkeyPatch.context() as m: m.setattr(J, "PROMPTS", 2); a, _ = J.rehearse(d, people=2, letters=d / "letters.json", label="V19", workers=1)
    return d, a


@pytest.fixture
def small(made, tmp_path, monkeypatch):
    monkeypatch.setattr(J, "PROMPTS", 2); monkeypatch.setattr(J, "BLURS", (0,)); d = tmp_path / "x"; shutil.copytree(made[0], d); return d, [x.replace(str(made[0]), str(d)) for x in made[1]]


def refused(a, why, judged=False):
    with pytest.raises(SystemExit, match=why): J.main(a)
    assert (Path(a[2]) / "judged").exists() == judged


def again(a, d, name): i = a.index("--workers"); return ["freeze", str(d / "repo" / name), *a[2:i], *a[i:], "--before", str(d / "before.json"), "--label", "V19", "--blind-test-3", "after"]


def test_every_changed_or_missing_file_stops_the_run(small):
    d, a = small; R = json.loads((d / "repo/rule.json").read_text()); assert {"beside the settings: stand_in.py", "beside the settings: stand_help.py", "scripts/v10_build.py"} <= set(R["code"]) and R["letters"] == {"script": "beside the settings: stand_in.py", "settings": json.loads(STAND_IN["letters.json"])} and R["label"] == "V19" and "V18" not in json.dumps(R["rule"]) and "two voters" in R["rule"] and str(d) not in json.dumps(R)
    def changed(f, b, why): f = d / f; old = f.read_bytes(); f.write_bytes(b) if b is not None else f.unlink(); refused(a, why); f.write_bytes(old)
    for f, b, why in (("stand_in.py", STAND_IN["stand_in.py"].encode() + b"#", "frozen: code"), ("stand_help.py", b"def number(g): return 0.", "frozen: code"), ("letters.json", b'{"limit": 0.61, "script": "stand_in.py"}', "frozen: letters"), ("letters.json", b'{"script": "stand_in.py"}', "need a limit"), ("v18.onnx", b"x", "frozen: v19"), ("v18.json", b'{"page_threshold": 0.9, "min_lines": 4}', "frozen: v19"),
                      ("pages/sealed_people/pictures/001_photo1.jpg", None, "not the ones that were sealed"), ("pages/sealed_people/pictures/001_photo1.jpg", b"x", "not the ones that were sealed"), ("sealed tool one/s02.png", None, "exactly 2 pictures"), ("sealed tool one/s02.png", b"x", "frozen: tools")): changed(f, b, why)
    i = a.index("--letters"); refused(a[:i] + a[i + 2:], "frozen: rule, letters, code"[:12]); i = a.index("--tool"); refused(a[:i] + a[i + 2:], "two never-seen tools")          # without the second voter, with one tool only
    m = d / "pages/sealed_people/manifest.json"; p = m.parent / "pictures/002_photo2.jpg"; old, b = m.read_text(), p.read_bytes(); p.unlink(); M = json.loads(old); del M["files"][p.name]; m.write_text(json.dumps(M)); refused(again(a, d, "n.json"), "without one scan and two photos"); m.write_text(old); p.write_bytes(b)          # a photo that was missing before sealing
    rule = d / "repo/rule.json"; rule.write_text(rule.read_text().replace("after the new people", "before the new people")); refused(a, "not committed, or was changed"); subprocess.run(["git", "-C", str(d / "repo"), "commit", "-qam", "x"], check=True); refused(a, "a point that comes first has no result")          # the one word can be changed, but then e has to be there


def test_a_file_changed_while_the_test_runs(small, monkeypatch):
    """The scores made with it are thrown away unseen, and the same command begins to score again."""
    d, a = small; real, n = J.frozen, []
    def frozen(*x): n.append(1); (d / "stand_help.py").write_text("def number(g): return 0.") if len(n) == 2 else None; return real(*x)
    monkeypatch.setattr(J, "frozen", frozen); refused(a, "NOT FINISHED, not failed: something frozen was changed while the test ran .code.", True); J_ = Path(a[2]) / "judged"; assert sorted(f.name for f in J_.iterdir()) == ["salt", "started.json"]
    monkeypatch.setattr(J, "frozen", real); refused(a, "frozen: code", True); (d / "stand_help.py").write_text(STAND_IN["stand_help.py"]); assert J.main(a)["people"] == 2


def test_one_picture_never_counts_on_two_sides(small):
    d, a = small; one, two_, p = d / "sealed tool one", d / "sealed tool two", d / "pages/sealed_people/pictures"; keep = (one / "s01.png").read_bytes()
    i = [k for k, x in enumerate(a) if x == "--tool"]; same = a.copy(); same[i[1] + 1] = f"another name={one}"; refused(again(same, d, "n1.json"), "picture is there twice")          # one tool under two names
    (one / "s01.png").write_bytes((p / "001_scan.png").read_bytes()); refused(again(a, d, "n2.json"), "picture is there twice")          # a person's page as an AI page
    import cv2
    (one / "s01.png").write_bytes(cv2.imencode(".png", cv2.imread(str(p / "001_scan.png")), [16, 1])[1].tobytes()); J.main(again(a, d, "n3.json")); g = ["git", "-C", str(d / "repo")]; subprocess.run([*g, "add", "n3.json"], check=True); subprocess.run([*g, "commit", "-qm", "x"], check=True); refused([a[0], str(d / "repo/n3.json"), *a[2:]], "picture is there twice")          # saved anew: other bytes, the same picture
    white = cv2.imencode(".png", np.full((640, 480), 255, np.uint8))[1].tobytes(); (one / "s01.png").write_bytes(white); (two_ / "s01.png").write_bytes(white); J.main(again(a, d, "n4.json")); (one / "s01.png").write_bytes(keep)
    with J.pool(1, J.ready, (None, J.known(None))) as ex: assert ex.submit(J.opens, (str(two_ / "s01.png"), (0, "chat"))).result()[0] == ""          # an empty picture stands for a prompt that was refused


@pytest.mark.parametrize("code, why", [("return {'value': float('nan'), 'pieces': 0}", "ValueError: not a number"), ("return .5", "does not work"), ("import random; return {'value': random.random(), 'pieces': 0}", "two answers"), ("return {'value': len(open(__file__.replace('stand_in.py', 'data.txt')).read()), 'pieces': 0}", "under \"files\": data.txt"),
                                       ("import importlib; importlib.import_module('hid' + 'den'); return {'value': .5, 'pieces': 0}", "hidden.py")])
def test_a_letter_check_that_does_not_keep_to_its_interface_is_not_frozen(small, code, why):
    d, a = small; (d / "stand_in.py").write_text(f"def page_check(gray):\n    {code}\n"); (d / "data.txt").write_text("x"); (d / "hidden.py").write_text(""); refused(again(a, d, "n.json"), why); assert not (d / "repo/n.json").exists()
    if "data.txt" in why: (d / "letters.json").write_text('{"limit": 2, "script": "stand_in.py", "files": ["data.txt"]}'); J.main(again(a, d, "n.json")); assert "beside the settings: data.txt" in json.loads((d / "repo/n.json").read_text())["code"]


def test_a_crash_of_the_letter_check_is_found_before_the_start(small):
    """Its code is frozen: a crash in the middle could not be repaired, and the test would be lost."""
    d, a = small; (d / "stand_in.py").write_text("def page_check(gray):\n    if gray.shape[1] == 480: raise IndexError\n    return {'value': None, 'pieces': 0}\n"); J.main(again(a, d, "n.json")); g = ["git", "-C", str(d / "repo")]; subprocess.run([*g, "add", "n.json"], check=True); subprocess.run([*g, "commit", "-qm", "x"], check=True); refused([a[0], str(d / "repo/n.json"), *a[2:]], "4 pictures do not get through .IndexError.. Nothing was scored")


def test_no_second_try_and_no_loss_in_a_power_cut(small, monkeypatch, capsys):
    d, a = small; rule, J_ = Path(a[1]), Path(a[2]) / "judged"; start = rule.with_suffix(".started.json"); git = lambda *x: subprocess.run(["git", "-C", str(d / "repo"), *x], check=True, capture_output=True, text=True).stdout
    def cut(*_): raise KeyboardInterrupt
    monkeypatch.setattr(J, "commit", lambda f: J.stop("no e-mail")); refused(a, "no e-mail"); start.unlink()          # git is not set up: nothing has begun
    monkeypatch.setattr(J, "commit", cut)
    with pytest.raises(KeyboardInterrupt): J.main(a)          # the power goes between the lock and the commit
    monkeypatch.undo(); monkeypatch.setattr(J, "PROMPTS", 2); monkeypatch.setattr(J, "BLURS", (0,)); assert not J.committed(start) and (J_ / "started.json").exists(); real = J.put
    def put(f, x): real(f, x); cut() if f.name == "raw.json" else None
    monkeypatch.setattr(J, "put", put)
    with pytest.raises(KeyboardInterrupt): J.main(a)          # and again right after the result was written
    monkeypatch.setattr(J, "put", real); assert J.committed(start) and git("log", "--oneline").count("The sealed test begins") == 1 and (J_ / "salt").exists(); before = (J_ / "result.json").read_bytes(); refused(a, "no second try", True); assert sorted(f.name for f in J_.iterdir()) == ["raw.json", "result.json", "started.json"] and before == (J_ / "result.json").read_bytes()          # no salt is left: nobody can go back from a score to a person
    r = json.loads(before); raw = json.loads((J_ / "raw.json").read_text())["rows"]; assert r["label"] == "V19" and len(raw) == 2 * 3 + 2 * 2 * 2 and all({"v9", "v19", "letters"} <= set(q) for q in raw) and r["verdict"].startswith("FIRST LOOK")
    shutil.rmtree(J_); start.unlink(); refused(a, "started once already")          # scores and start thrown away
    git("rm", "-q", "--cached", start.name); git("commit", "-qm", "gone"); refused(a, "started once already"); refused(again(a, d, "new name.json"), "judged already")          # also with a new rule for the same people
    git("reset", "-q", "--hard", "HEAD~2"); assert not start.exists() and J.committed(rule); refused(a, "started once already")          # the commits themselves thrown away


def test_the_whole_way_with_two_voters(tmp_path, monkeypatch, capsys):
    """All 80 pictures a tool, all blurs, a power cut in the middle, and the second count. Only the numbers of the letter check are a stand-in."""
    import cv2
    [(tmp_path / n).write_text(s) for n, s in STAND_IN.items()]; a, _ = J.rehearse(tmp_path, people=2, v18_limit=.2, letters=tmp_path / "letters.json", label="V19"); assert "LIMIT = 0.5, its settings say 0.6" in capsys.readouterr().out
    store = Path(a[2]); monkeypatch.setattr(J, "count", lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt): J.main(a)
    monkeypatch.undo(); raw = store / "judged/raw.part"; L = raw.read_text().split("\n"); raw.write_text("\n".join(L[:130]) + "\n" + L[130][:60]); r = J.main(a); out = capsys.readouterr().out; assert v18_recount.main(a[1:3])
    f = store / "judged/raw.json"; R = json.loads(f.read_text()); Q = R["rows"]; ai = [q for q in Q if q["side"] == "ai" and q["blur"] == 0]; assert len(Q) == 2 * 18 + 320 and r["label"] == "V19" and "V18" not in out and "two voters, for information" in out
    monkeypatch.syspath_prepend(str(tmp_path)); from stand_help import number
    assert all(q["letters"] == number(cv2.imread(str(tmp_path / f"sealed {q['kind']}" / f"{q['who']}.png"), 0)) for q in ai)          # every page got its own number
    for t in ("tool one", "tool two"): x, y = {q["who"] for q in ai if q["kind"] == t and q["v19"] is not None and q["v19"] >= .2}, {q["who"] for q in ai if q["kind"] == t and (q["letters"] or 0) >= .6}; v = r["by voter"]["tools"][t]; assert r["v19"]["caught"][t] == len(x | y) and y and (v["reader only"], v["letters only"], v["both"]) == (len(x - y), len(y - x), len(x & y))
    old = f.read_text(); next(q for q in Q if q["letters"] is not None and q["letters"] < .5)["letters"] += .01; f.write_text(json.dumps(R, indent=0)); assert not v18_recount.main(a[1:3]); f.write_text(old); assert v18_recount.main(a[1:3])          # a changed letter value is found, also below the limit
    with pytest.raises(SystemExit, match="no second try"): J.main(a)
