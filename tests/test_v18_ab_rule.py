"""Task 51: the rule for test versions A and B."""
import sys

import numpy as np
import pytest

sys.path.insert(0, "scripts")
import v18_ab_rule as R  # noqa: E402

go = lambda b=0., h=0., s=1: R.decide(R.made(np.random.default_rng(s), b, h), draws=150)


def test_same_readers_mean_the_smaller_change(): d = R.made(np.random.default_rng(0)); d["B"] = d["A"]; x = R.decide(d, draws=50); assert x["decision"] == "A" and x["B minus A"] == [0., [0., 0.]] and "smaller change" in x["why"]


def test_a_large_lead_is_seen_both_ways(): assert go(3.)["decision"] == "B" and go(-3.)["decision"] == "A" and "clearly more" in go(-3.)["why"]


def test_students_lifted_by_a_cost_a_the_decision(): x = go(0., 3.); assert x["decision"] == "B" and np.mean(x["student above ordinary page (0.5 = harmless): A, B, each reader"][0]) > .8


def test_other_pages_are_refused():
    d = R.made(np.random.default_rng(0)); d["B"][1]["real"] = d["B"][1]["real"][1:]
    with pytest.raises(SystemExit): R.decide(d, draws=5)


def test_no_answer_is_a_missed_ai_page_and_no_false_alarm():
    d = R.made(np.random.default_rng(0)); a = R.decide(d, draws=5)["catch, mean of the tools: A, B, each reader"][0][0]
    for v in "AB":
        for q in d[v]: q["ai"] = [[t, x, None] for t, x, _ in q["ai"]]
    assert a > 0 and R.decide(d, draws=5)["catch, mean of the tools: A, B, each reader"] == [[0., 0.], [0., 0.]]


def test_limit_spares_all_but_the_share(): s = np.arange(100.); assert (s >= R.quantile(s, np.ones(100), .05)).sum() == 5 and (s >= R.quantile(s, np.ones(100), .0)).sum() == 0
