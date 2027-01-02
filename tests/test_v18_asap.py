"""scripts/v18_asap.py on made-up archives. Nobody here has seen the real one."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2"); sys.path[:0] = [str(Path(__file__).resolve().parent.parent / "scripts")]
import v18_asap as A  # noqa: E402

LONG = "The red fox is a generalist because it eats nearly anything it finds, but the heron is diffrent. It needs shallow water and small fish, so it can not live everywhere. That is why the author compares them in the article."
PIC = cv2.imencode(".png", np.full((1575, 1960), 255, np.uint8))[1].tobytes()


def archive(tmp, files):
    f = tmp / "a.zip"
    with zipfile.ZipFile(f, "w") as z:
        for n, b in files.items(): z.writestr(n, b)
    return f, hashlib.md5(f.read_bytes()).hexdigest()


def table(rows, head="Filename;ASAP ID;Original Text;Pen Color;Status", sep=";"):
    return "\n".join([head] + [sep.join(r) for r in rows]).encode()


def world(tmp, head="Filename;ASAP ID;Original Text;Pen Color;Status", extra=lambda i: (), four=True, n=20):
    """Two prompts with the SAME file names in both folders; the table of prompt 4 can be missing, as the project page says."""
    fs = {f"v1/prompt{p}/{i:03d}.png": PIC for p in (3, 4) for i in range(n)}
    for p in (3, 4):
        if p == 3 or four: fs[f"v1/prompt{p}/info.csv"] = table([(f"{i:03d}.png", str(1000 * p + i), f"{LONG} Answer {p} {i}", "blue", "ok", *extra(i)) for i in range(n)], head)
    f, md5 = archive(tmp, fs); A.unpack(f, tmp / "d", md5); return tmp / "d"


def test_another_archive_is_refused(tmp_path):
    f, _ = archive(tmp_path, {"a.png": PIC})
    with pytest.raises(SystemExit, match="checksum"): A.unpack(f, tmp_path / "d")
    assert not (tmp_path / "d").exists()


@pytest.mark.parametrize("name", ["../evil.png", "/evil.png", "a/../../evil.png", "..\\evil.png", "C:/evil.png"])
def test_nothing_is_written_outside(tmp_path, name):
    f, md5 = archive(tmp_path, {name: PIC})
    with pytest.raises(SystemExit, match="outside"): A.unpack(f, tmp_path / "in" / "d", md5)
    assert not list(tmp_path.rglob("evil.png"))


def test_programs_stay_in_the_archive(tmp_path):
    f, md5 = archive(tmp_path, {"a.png": PIC, "run.exe": b"x", "b.py": b"x", "__MACOSX/a.png": b"x"}); assert A.unpack(f, tmp_path / "d", md5) == 1


def test_same_names_in_two_folders_get_their_own_text(tmp_path):
    pages, note = A.listing(world(tmp_path)); assert len(pages) == 40 and note["rows without their picture"] == 0
    for p in pages: k = Path(p["path"]); assert p["text"].endswith(f"Answer {k.parent.name[-1]} {int(k.stem)}") and p["pen"] == "blue" and p["status"] == "ok"


def test_a_missing_table_is_counted_not_hidden(tmp_path):
    pages, note = A.listing(world(tmp_path, four=False)); assert len(pages) == 20 and list(note["pictures without a text"].values()) == [20]


def test_without_writers_everything_is_on_one_side(tmp_path):
    pages, note = A.listing(world(tmp_path)); assert {p["split"] for p in pages} == {"train"} and "not known" in note["split"]


def test_a_writer_is_never_on_both_sides(tmp_path):
    pages, _ = A.listing(world(tmp_path, head="Filename;ASAP ID;Original Text;Pen Color;Status;Writer ID", extra=lambda i: (f"w{i // 2}",))); side = {}
    for p in pages: side.setdefault(p["writer"], set()).add(p["split"])
    assert len(side) == 10 and all(len(s) == 1 for s in side.values()) and sum(p["split"] == "practice" for p in pages) == 8


def test_the_same_answer_by_two_writers_stays_together():
    P = [{"id": f"p{i}", "writer": f"w{i}", "text": "Same answer." if i in (0, 9) else f"answer {i}"} for i in range(10)]; g = A.groups(P); assert g["p0"] == g["p9"] != g["p1"]
    P[3]["writer"] = ""; assert "not known" in A.split(P)          # one unknown hand is enough


def test_a_doubt_stops_the_script(tmp_path):
    with pytest.raises(SystemExit, match="could be 'text'"): A.columns(["file", "text", "answer"])
    assert A.columns(["file", "text", "answer"], {"text": "answer"})["text"] == 2 and A.columns(["x", "y"], {"file": "1", "text": "2"}) == {"file": 0, "text": 1}
    with pytest.raises(SystemExit, match="no column"): A.columns(["a"], {"text": "7"})
    with pytest.raises(SystemExit, match="no table could be read"): A.listing(world(tmp_path, head="one;two;three;four;five"))


@pytest.mark.parametrize("sep,code", [("\t", "utf-8"), (",", "utf-8-sig"), ("|", "cp1252")])
def test_tables_of_other_kinds(tmp_path, sep, code):
    q = (lambda t: f'"{t}"') if sep == "," else (lambda t: t); f = tmp_path / "t.txt"; f.write_bytes("\n".join([sep.join(("image", "essay text")), sep.join(("1.png", q("It\u2019s warm, dry ^p and quiet"))), sep.join(("2.png", q("b, c")))]).encode(code))
    rows = A.read_table(f); assert rows[0] == ["image", "essay text"] and A.clean(rows[1][1]) == "It\u2019s warm, dry\nand quiet"
    (tmp_path / "readme.txt").write_text("Dear reader, this is a note.\nIt has lines.\n\nAnd no table."); assert A.read_table(tmp_path / "readme.txt") == []


def test_look_shows_no_answer(tmp_path, capsys):
    A.look(world(tmp_path)); out = capsys.readouterr().out; assert "1960" in out and "Original Text" in out and "fox" not in out


def test_words_and_jobs(tmp_path):
    pages, _ = A.listing(world(tmp_path)); W = A.words(pages); assert set(W[0]) == {"id", "side", "lines", "twin"} and " ".join(W[0]["lines"]) == pages[0]["text"] and max(len(l) for w in W for l in w["lines"]) <= 56 and A.words(pages) == W
    pages += [dict(pages[0], id="asap-0000000001"), dict(pages[0], id="asap-0000000002", text="Too short."), dict(pages[0], id="asap-0000000003", text=LONG + " me@x.org")]; J, left = A.jobs(pages)
    assert len(J) == 40 and left == {"the same answer again": 1, "too short": 1, "address or long number": 1} and all(25 <= len(j["text"].split()) <= 60 for j in J) and "diffrent" in J[0]["text"] and set(J[0]) == {"id", "page", "split", "level", "subject", "language", "text", "crossed", "source"}


def test_a_job_knows_the_twin_of_its_page(tmp_path):
    pages, _ = A.listing(world(tmp_path)); W = {w["twin"]: w for w in A.words(pages)}; J, _ = A.jobs(pages); assert J and all(W[j["page"]]["lines"] == j["text"].split("\n") for j in J)


def test_a_long_answer_ends_with_a_sentence():
    assert A.piece(" ".join(["word"] * 29 + ["end."] + ["more"] * 50)).endswith("end.") and len(A.piece("w " * 90).split()) == 60 and A.piece("w " * 24) is None


def test_texts_never_land_where_git_sees_them(tmp_path):
    with pytest.raises(SystemExit, match="git"): A.save(Path(A.__file__).parent / "asap_pages.json", [])
    A.save(tmp_path / "x" / "p.json", [1]); assert json.loads((tmp_path / "x" / "p.json").read_text()) == [1]
