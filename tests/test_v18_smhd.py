"""The list of SMHD pages: no school essays, no text, a fixed split."""
import json
import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("cv2"); sys.path[:0] = ["scripts", "src"]
import v18_smhd as M  # noqa: E402


def test_no_school_essays_and_no_text():
    X = json.loads(M.PAGES.read_text()); assert len(X) == 315 and not any(285 <= int(x["page"]) <= 490 for x in X) and not any("ssay" in f for f in M.FOLDERS) and set(X[0]) == {"page", "folder", "split", "lines", "words", "crossed out", "sha256"}
    assert sum(x["split"] == "practice" for x in X) == 63 and {x["folder"] for x in X if x["split"] == "practice"} == {x["folder"] for x in X}


def test_another_archive_is_refused(tmp_path):
    (tmp_path / "a.rar").write_bytes(b"x")
    with pytest.raises(SystemExit): M.unpack(tmp_path / "a.rar", tmp_path / "o")
