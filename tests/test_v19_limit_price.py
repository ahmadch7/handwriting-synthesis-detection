"""Would fail if the table of the limit's price, the people or the luck were counted wrongly."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import v19_limit_price as P  # noqa: E402


def file(tmp_path, real, ai, scale="log-odds"): f = tmp_path / "s.json"; f.write_text(json.dumps({"scale": scale, "real": real, "ai": ai})); return f


REAL = [["a", "handwriting", 1.], ["a", "handwriting", .9], ["b", "handwriting", .2], ["c", "computer font", 2.], ["d", "handwriting", None], ["e", "handwriting", -1.]]
AI = [["t1", 2.6], ["t1", 2.1], ["t1", None], ["t1", .8], ["t2", 1.45], ["t2", 1.55]]


def test_every_limit_by_hand(tmp_path):
    r = P.table(file(tmp_path, REAL, AI)); L = r["limits"]; lim = {k: v["limit"] for k, v in L.items()}
    assert (r["real pages with an answer"], r["people"]) == (5, 4) and r["the ten highest pages"][0] == [2., "computer font"]
    assert [lim[k] for k in ("today: highest page + 0.5", "highest page + 0.25", "highest page + 0", "1 highest page out, + 0.5", "2 highest pages out, + 0.5", "1 highest person out, + 0.5", "2 highest people out, + 0.5", "without computer font, + 0.5", "1 in 100 people over it, + 0")] == [2.5, 2.25, 2., 1.5, 1.4, 1.5, .7, 1.5, 2.]
    t = L["today: highest page + 0.5"]; assert t["caught"] == {"t1": .25, "t2": 0., "mean of the tools": .125} and t["points more than today"] == 0          # a page without an answer is missed, not left out
    q = L["1 highest page out, + 0.5"]; assert q["caught"] == {"t1": .5, "t2": .5, "mean of the tools": .5} and q["points more than today"] == 37.5 and q["reading"] == "expensive"


def test_a_share_of_people_not_of_pages(tmp_path):
    real = [[f"p{i}", "handwriting", i / 1000] for i in range(300)] + [["busy", "handwriting", 5 + i / 100] for i in range(100)]; r = P.table(file(tmp_path, real, AI))["limits"]; q = r["1 in 100 people over it, + 0"]
    assert q["limit"] == .297 and q["calibration people over it"] == 3          # one busy writer with 100 pages is one person of 301
    assert r["10 highest pages out, + 0.5"]["limit"] > 5 and r["1 highest person out, + 0.5"]["limit"] == .799


def test_probabilities_and_log_odds_agree(tmp_path):
    pr = lambda x: None if x is None else float(1 / (1 + np.exp(-x))); a = P.table(file(tmp_path, REAL, AI)); b = P.table(file(tmp_path, [[w, k, pr(x)] for w, k, x in REAL], [[t, pr(x)] for t, x in AI], "probability")); assert json.dumps(a) == json.dumps(b)
    with pytest.raises(SystemExit): P.load(file(tmp_path, REAL, AI, "percent"))
    with pytest.raises(SystemExit): P.load(file(tmp_path, [["a", "handwriting", 1.2]], AI, "probability"))


def test_unknown_people_are_told(tmp_path): assert P.table(file(tmp_path, [[None, "handwriting", .1], [None, "handwriting", .2], *REAL], AI))["pages whose person is not known"] == 2


def test_people_needed(): assert [P.needed(.01, k) for k in (0, 1, 2)] == [299, 473, 628] and P.needed(.005, 0) == 598 and P.needed(.001, 0) == 2995 and P.needed(.02, 0) == 149


def test_luck_and_tail_against_a_simulation():
    r = np.random.default_rng(1); s, n = .4, 500; X = r.exponential(s, (4000, n)); got = np.quantile(X.max(1), (.05, .5, .95)) - s * np.log(n); assert np.allclose(got, P.luck(n, s), atol=.06)
    assert abs(np.mean([P.tail(x) for x in X[:300]]) - s) < .03
    rate = lambda t: np.exp(-t / s).mean(); assert abs(rate(X.max(1)) - 1 / (n + 1)) < .0002 and abs(rate(X.max(1)) / rate(X.max(1) + .5) - np.exp(.5 / s)) < 1e-6


def test_new_people_are_people_the_limit_has_not_seen(tmp_path):
    r = np.random.default_rng(2); real = [[f"p{i}", "handwriting", float(v)] for i, v in enumerate(r.exponential(.4, 400)) for _ in range(3)]; L = P.table(file(tmp_path, real, AI))["limits"]; new = lambda k: L[k]["of 100 new people over it"]
    assert .3 < new("highest page + 0") < .7          # 1 in 201 is 0.5
    assert new("today: highest page + 0.5") < new("highest page + 0") and new("1 in 100 people over it, + 0") > .8


def test_the_record_of_the_versions():
    S = {v: P.sets(v) for v in P.FILES}; gap = {v: max(x for k, _, x in q if not k.startswith("cal_")) - max(x for k, _, x in q if k.startswith("cal_")) for v, q in S.items()}
    assert {v for v, g in gap.items() if g > .5} == {"v8", "v11", "v12"}          # these three flagged one real test page each; README and results/*_pages.json say the same


def test_the_step_is_found_again():
    r = np.random.default_rng(3); s, t, got = .3, .5, []
    for _ in range(300): at = defaultdict_normal(r, t); got.append(P.fitted([(k, n, at[P.SAME.get(k, k)] + s * (np.log(n) + r.gumbel())) for k, n, _ in P.sets("v12")]))
    q = np.array(got); assert abs(q[:, 0].mean() - s) < .05 and abs(q[:, 1].mean()) < .15 and abs(np.sqrt((q[:, 2] ** 2).mean()) - t) < .12


def defaultdict_normal(r, t):
    from collections import defaultdict
    return defaultdict(lambda: t * r.normal())


def test_luck_model_against_the_closed_form():
    a, g, either = P.by_luck(.35, 0., 0., {"c": 3850}, {"o": 3715}, {"n": 845}, tries=200000); assert abs(either - P.one_population(.35)) < .005 and g < a < either
    worse = P.by_luck(.35, 0., .8, {"c": 3850}, {"o": 3715}, {"n": 845})[2]; assert worse > either + .05          # collections the limit has not seen make it worse


def test_the_price_on_record():
    R = P.record(); assert [(r["version"], r["limit"], r["caught of 160, clean"], r["photo"]) for r in R] == [("v9", .72, 140, 134), ("v9", 1.01, 128, 123), ("v9", 2.24, 71, 71), ("v10", .73, 134, 127), ("v10", 2.46, 56, 56)]          # README: 140 / 134, 71 / 71, 134 / 127, 56 / 56
    assert R[2]["from"] == R[4]["from"] == "cal_fonts"
