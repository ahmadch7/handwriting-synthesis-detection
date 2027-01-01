"""Collecting pages for the sealed test: what is refused, what is taken out of a picture, what is never printed. Invented pages only."""
import csv
import io
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

Image = pytest.importorskip("PIL.Image")
sys.path.insert(0, "scripts")
import v18_collect as C  # noqa: E402
import v18_sheets as S  # noqa: E402
from v18_judge import invented  # noqa: E402

NAME = "Jo Invented"


def loaded_jpeg(g, quality=90, turn=6):
    """A phone picture with everything a phone writes into it, and a second picture behind its end."""
    e = Image.Exif(); e[0x010F], e[0x0110], e[0x0112], e[0x013B], e[0x9C9D] = "Phone", "Model 5", turn, NAME, NAME.encode("utf-16le"); e.get_ifd(0x8825).update({1: "N", 2: (43.0, 39.0, 1.0), 3: "W", 4: (79.0, 22.0, 1.0)}); b = io.BytesIO(); Image.fromarray(np.ascontiguousarray(np.rot90(g))).save(b, "JPEG", quality=quality, exif=e, comment=NAME.encode(), icc_profile=b"profile of " + NAME.encode(), dpi=(72, 72)); return b.getvalue() + b"\xff\xd8 second picture of " + NAME.encode()


def loaded_png(g): from PIL.PngImagePlugin import PngInfo; i = PngInfo(); i.add_text("Author", NAME); i.add_itxt("XML:com.adobe.xmp", NAME); b = io.BytesIO(); Image.fromarray(g).save(b, "PNG", pnginfo=i, dpi=(300, 300)); return b.getvalue()


@pytest.fixture(scope="module")
def pages(): return [invented(i, (1700, 1300), 7) for i in range(3)]


@pytest.fixture
def desk(tmp_path, pages):
    """A register for 12 people, two of them with pictures."""
    reg, store, inc = tmp_path / "key/register.csv", tmp_path / "pages/sealed_people", tmp_path / "in"; C.main(["register", str(reg), "--people", "12"])
    def fill(**other): write(reg, {n: other.get(f"p{n}", [f"{NAME} {n}", "class a", "yes", "yes", "yes", ""]) for n in range(1, 13)})
    def person(n, g, scan=None, photos=None):
        d = inc / f"{n:03d}"; d.mkdir(parents=True, exist_ok=True); (d / f"scan {NAME}.png").write_bytes(loaded_png(g) if scan is None else scan)
        for i, b in enumerate(photos or [loaded_jpeg(g, 90), loaded_jpeg(g, 80)]): (d / f"{NAME} {i}.JPG").write_bytes(b)
    fill(); person(1, pages[0]); person(2, pages[1]); return reg, store, inc, fill, person


def write(reg, rows):
    with open(reg, "w", encoding="utf-8-sig", newline="") as h: w = csv.writer(h); w.writerow(C.COLUMNS); w.writerows([[f"{n:03d}", *r] for n, r in rows.items()])


def add(desk): return C.main(["add", str(desk[2]), str(desk[1]), str(desk[0])])


def test_hidden_data_go_and_no_pixel_changes(pages):
    for b in (loaded_jpeg(pages[0]), loaded_png(pages[0])):
        assert NAME.encode() in b or NAME.encode("utf-16le") in b; c, _, phone = C.clean(b); assert NAME.encode() not in c and NAME.encode("utf-16le") not in c and b"Model 5" not in c and C.hidden(c) == [] and np.array_equal(C.look(b), C.look(c))
    assert C.clean(loaded_jpeg(pages[0]))[2] == "Phone|Model 5" and C.look(C.clean(loaded_jpeg(pages[0]))[0]).shape == (1700, 1300)          # how the phone was held is kept
    b = io.BytesIO(); Image.fromarray(pages[0]).save(b, "JPEG", progressive=True, restart_marker_blocks=4); assert np.array_equal(C.look(b.getvalue()), C.look(C.clean(b.getvalue())[0]))


def test_taken_numbered_and_silent_about_people_and_files(desk, capsys):
    assert add(desk) == 2 and add(desk) == 0; out = capsys.readouterr().out; reg, store, _, _, _ = desk; fs = sorted(f.name for f in (store / "pictures").iterdir()); assert fs == [f"00{n}_{k}" for n in (1, 2) for k in ("photo1.jpg", "photo2.jpg", "scan.png")]
    stored = (store / "people.json").read_text(); assert not any(w in out + stored for w in ("Invented", "JPG", "class a", "Model 5")) and len({p["group"] for p in json.loads(stored)["people"].values()}) == 1 and not any(NAME.encode() in (store / "pictures" / f).read_bytes() for f in fs)


@pytest.mark.parametrize("what, why", [("small", "photo 1: too small"), ("soft", "photo 1: "), ("few", "lines of writing can be found"), ("heic", "HEIC"), ("pdf", "scan: a PDF"), ("broken", "scan: "), ("twice", "in the store already")])
def test_pictures_that_are_sent_back(desk, pages, capsys, what, why):
    _, store, _, _, person = desk; g = pages[2]; ok = loaded_jpeg(g, 70); j = lambda x: [loaded_jpeg(x), ok]
    person(3, g, **{"small": dict(photos=j(cv2.resize(g, None, fx=.6, fy=.6))), "soft": dict(photos=j(cv2.GaussianBlur(g, (0, 0), 7))), "few": dict(photos=j(np.where(np.arange(1700)[:, None] < 500, g, 235).astype(np.uint8))), "heic": dict(photos=[b"\0\0\0\x18ftypheic" + b"\0" * 50, ok]), "pdf": dict(scan=b"%PDF-1.4 ..."), "broken": dict(scan=loaded_png(g)[:3000]), "twice": dict(photos=[ok, ok])}[what])
    assert add(desk) == 2; out = capsys.readouterr().out; assert "- 003: " in out and why in out and "Invented" not in out and not list((store / "pictures").glob("003*")) and "sent back" in out


def test_no_consent_no_page(desk, capsys):
    desk[3](p1=["x", "class a", "no", "yes", "yes", ""], p2=["x", "class a", "yes", "", "", ""]); assert add(desk) == 0; out = capsys.readouterr().out; assert "yes to: consent" in out and "adult, or parent signed" in out and "never gave pages before" in out and not list((desk[1] / "pictures").iterdir())


def test_wrong_folders_are_named_without_names(desk, pages, capsys):
    reg, _, inc, _, person = desk; (inc / NAME).mkdir(); person(40, pages[2]); (inc / "002" / "extra.jpg").write_bytes(b"x"); assert add(desk) == 1; out = capsys.readouterr().out; assert "a folder without a number" in out and "040: not in the register" in out and "002: 4 files" in out and "Invented" not in out


def test_key_and_pages_stay_apart_and_off_the_internet(desk, tmp_path):
    reg, store, inc, _, _ = desk; go = lambda s, r: C.main(["add", str(inc), str(s), str(r)]); near = store / "register.csv"; store.mkdir(parents=True); near.write_bytes(reg.read_bytes())
    for s, r, why in ((store, near, "apart"), (tmp_path / "pages/people", reg, "must contain"), (tmp_path / "OneDrive/sealed", reg, "internet"), (Path("sealed_people").resolve(), reg, "repository"), (store, Path("register.csv").resolve(), "repository")):
        with pytest.raises(SystemExit, match=why): go(s, r)
    with pytest.raises(SystemExit, match="never overwritten"): C.main(["register", str(reg)])


def test_delete_before_and_after_sealing(desk, capsys):
    reg, store, _, _, _ = desk; add(desk); C.main(["seal", str(store), "--few"]); before = len(json.loads((store / "manifest.json").read_text())["files"]); C.main(["delete", str(store), str(reg), "1"]); M = json.loads((store / "manifest.json").read_text())
    assert before == 6 and len(M["files"]) == 3 == len(list((store / "pictures").iterdir())) and not list((store / "pictures").glob("001*")) and "001" not in json.loads((store / "people.json").read_text())["people"] and "backup" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no pages with this number"): C.main(["delete", str(store), str(reg), "1"])
    with pytest.raises(SystemExit, match="is sealed"): add(desk)
    (store / "judged").mkdir()
    with pytest.raises(SystemExit, match="running"): C.main(["delete", str(store), str(reg), "2"])


def test_sealing_needs_people_and_small_groups(desk, monkeypatch):
    _, store, _, _, _ = desk; add(desk)
    with pytest.raises(SystemExit, match="Below 100"): C.main(["seal", str(store)])
    monkeypatch.setattr(C, "FLOOR", 2); monkeypatch.setattr(C, "MAX_GROUP", 1)
    with pytest.raises(SystemExit, match="more than 1 people"): C.main(["seal", str(store)])
    monkeypatch.setattr(C, "MAX_GROUP", 10); (store / "pictures" / "001_scan.png").unlink()
    with pytest.raises(SystemExit, match="do not fit"): C.main(["seal", str(store)])


def test_sheets_differ_and_keep_names_out_of_the_repository(tmp_path):
    assert len({S.task(i)[:1] + S.task(i)[2:3] for i in range(1, 161)}) == 160; f = tmp_path / "s.html"; S.main([str(f), "--name", NAME, "--contact", "<x@example.org>", "--until", "May 2027", "--people", "3"]); t = f.read_text(encoding="utf-8"); assert t.count("<section>") == 6 and "&lt;x@example.org&gt;" in t and len(set(re.findall(r'task"><b>(.*?)</b>', t))) == 3
    with pytest.raises(SystemExit, match="code repository"): S.main(["x.html", "--name", NAME, "--contact", "x", "--until", "x"])
