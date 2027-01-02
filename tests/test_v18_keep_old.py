"""The table of the keep-old bench: limits, two readers, pages without an answer."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

D = Path(__file__).resolve().parent.parent / "scripts/v18_keep_old"


@pytest.fixture
def table(tmp_path, monkeypatch):
    monkeypatch.setenv("KEEP_OLD", str(tmp_path)); monkeypatch.setattr(sys, "path", [str(D), *sys.path]); (tmp_path / "scores").mkdir()
    sp = importlib.util.spec_from_file_location("keep_old_table", D / "table.py"); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    rows = [("limit", "human", "raw"), ("limit", "cremma", "raw")] + [("test", k, f) for k in ("human", "cremma", "font", "pasted", "mono", "redraw", "smooth") for f in ("raw", "chat", "photo")]

    def put(name, **s):
        v = [{"limit": 1.}.get(p, s.get(k, -5.)) for p, k, f in rows]; np.savez(tmp_path / "scores" / f"{name}.npz", s=np.array(v, float), part=[r[0] for r in rows], kind=[r[1] for r in rows], who=["x"] * len(rows), form=[r[2] for r in rows])
    return m, put


def test_limit_is_highest_real_limit_page_plus_half(table):
    m, put = table; put("a"); assert m.limits(m.load("a"))[0] == 1.5


def test_two_readers_catch_what_one_catches_and_pay_for_both(table):
    m, put = table; put("old", font=9., pasted=9., mono=9., human=3.); put("new", redraw=9., smooth=9., cremma=3.); r = m.measure(["old", "new"])
    assert (r["OLD"], r["NEW"]) == (100, 100) and r["n_human"] == (3, 3) and r["n_cremma"] == (3, 3); assert m.measure(["old"])["NEW"] == 0


def test_no_answer_is_a_missed_ai_page_and_no_false_alarm(table):
    m, put = table; put("a", font=np.nan, human=np.nan); r = m.measure(["a"]); assert r["font"] == 0 and r["n_human"] == (0, 0)
