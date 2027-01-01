"""The referee's tools on cases with a known answer."""
import sys

import pytest

pytest.importorskip("scipy")
sys.path.insert(0, "scripts")
import v18_referee as V  # noqa: E402


def test_ranges_and_verdicts():
    assert [round(x, 2) for x in V.exact(1, 12)] == [.74, 1.] and [round(x, 2) for x in V.exact(10 / 12, 12)] == [.52, .98] and V.exact(0, 48)[0] == 0
    assert [V.verdict(x, .9, .5) for x in (.95, .7, .5)] == ["STANDS", "WEAKENED", "FALLS"] and [V.verdict(x, .02, .05, False) for x in (.01, .04, .06)] == ["STANDS", "WEAKENED", "FALLS"]


def test_pages_of_one_text_are_one_observation():
    page = lambda t, s, n: {"kind": "k", "page": n, "text": t, "over the limit": s}; d = V.by_text([page("a", [1, 1, 1, None], "1"), page("a", [-1, 2, 2, 2], "2"), page("b", [-1] * 4, "3")], "k"); assert len(d) == 2 and d["a"].mean() == .75 and d["b"].mean() == 0


def test_no_gap_is_not_called_harder():
    import numpy as np
    a = {i: np.ones((1, 4)) * (i % 2) for i in range(12)}; g = V.paired(a, a); assert g["gap"] == 0 and g["a gap at least this large by luck"] == 1; b = {i: v * 0 for i, v in a.items()}; assert V.paired({i: v * 0 + 1 for i, v in a.items()}, b)["a gap at least this large by luck"] < .001
