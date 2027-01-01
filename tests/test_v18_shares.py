"""The shares of Task 31 add up, keep the cap and never ask a page for more than allowed."""
import sys

import pytest

sys.path.insert(0, "scripts")
import v18_shares as S  # noqa: E402


@pytest.mark.parametrize("way", [S.equal, S.capped, lambda F: S.levelled(F, 80), lambda F: S.levelled(F, 120)])
def test_shares_add_up_and_keep_the_cap(way): s = way(S.NOW); assert abs(sum(s.values()) - 1) < 1e-6 and max(s.values()) <= S.CAP + 1e-9 and set(s) == set(S.NOW)


def test_small_ones_give_all(): s = S.capped(S.NOW); assert abs(s["F1"] / s["F4"] - 1733 / 896) < 1e-6 and s["F2"] == s["F5"] == S.CAP


def test_levelled_says_no_when_pages_are_missing(): assert S.levelled(S.NOW, 20) is None and max(S.per_page(S.NOW, S.levelled(S.NOW, 80)).values()) <= 80.1
