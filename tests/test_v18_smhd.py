"""The list of SMHD pages: no school essays, no text, a fixed split."""
import json
import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("cv2"); sys.path[:0] = ["scripts", "src"]
import v18_smhd as M  # noqa: E402


def test_no_school_essays_and_no_text():
    X = json.loads(M.PAGES.read_text()); assert len(X) == 315 and not any(285 <= int(x["page"]) <= 490 for x in X) and not any("ssay" in f for f in M.FOLDERS) and set(X[0]) == {"page", "folder", "lines", "words", "crossed out", "sha256"}
    assert not any("split" in x for x in X)          # a part of the pass rule has no training part


def test_another_archive_is_refused(tmp_path):
    (tmp_path / "a.rar").write_bytes(b"x")
    with pytest.raises(SystemExit): M.unpack(tmp_path / "a.rar", tmp_path / "o")


@pytest.mark.parametrize("what", ["list", "words", "jobs"])
def test_it_is_on_hold(what):
    import subprocess
    r = subprocess.run([sys.executable, "scripts/v18_smhd.py", what, "x", "y"], capture_output=True, text=True); assert r.returncode and "pass rule" in r.stderr
