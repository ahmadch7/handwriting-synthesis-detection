"""scripts/v18_github_notes.py on a made-up repository. Nothing is downloaded."""
import csv
import re
import subprocess
import sys
import urllib.parse
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2"); sys.path[:0] = [str(Path(__file__).resolve().parent.parent / "scripts")]
import v18_github_notes as N  # noqa: E402


def sheet(seed=0, white=False, size=(1500, 1100)):
    """A page with rows of pen marks on paper with grain, or on paper of one colour."""
    r = np.random.default_rng(seed); g = np.full((*size, 3), 255, np.uint8) if white else np.clip(r.normal(225, 6, (*size, 1)), 0, 255).astype(np.uint8).repeat(3, 2)
    for y in range(150, size[0] - 100, 60):
        for x in range(120, size[1] - 120, 28): cv2.line(g, (x, y), (x + int(r.integers(4, 20)), y - int(r.integers(8, 30))), (40, 30, 30), 3)
    return g


def jpg(m): return cv2.imencode(".jpg", m, [1, 95])[1].tobytes()


@pytest.fixture()
def world(tmp_path):
    """A repository "a/notes" on disk, with a surname in a file name, and its list."""
    d = tmp_path / "hub" / "a" / "notes"; d.mkdir(parents=True); run = lambda *a: subprocess.run(["git", "-C", str(d), "-c", "user.name=x", "-c", "user.email=x@x", *a], check=True, capture_output=True, text=True).stdout.strip()
    run("init", "-q"); run("config", "uploadpack.allowFilter", "true"); run("config", "uploadpack.allowAnySHA1InWant", "true"); (d / "l").mkdir(); data = {"l/lec01 müller.jpg": jpg(sheet(1)), "l/lec02.jpg": jpg(sheet(2)), "readme.md": b"hi"}
    for k, v in data.items(): (d / k).write_bytes(v)
    run("add", "-A"); run("commit", "-qm", "x"); c = run("rev-parse", "HEAD"); f = [{"blob": N.fingerprint(v), "bytes": len(v), "writer": f"W{i}", "type": "jpg"} for i, v in enumerate(list(data.values())[:2])]
    return (tmp_path / "hub").as_uri() + "/", [{"repo": "a/notes", "commit": c, "licence": "MIT", "kind": "phone", "files": f}], lambda url, most: data[urllib.parse.unquote(url.split(c + "/")[1])]


def test_exactly_the_listed_files(world, tmp_path):
    src, L, get = world; out = tmp_path / "o"; assert N.fetch(L, out, src, get) == (2, {}) and {p.stem for p in out.glob("*.jpg")} == {f["blob"] for f in L[0]["files"]}
    assert N.fetch(L, out, src, lambda *a: 1 / 0) == (0, {})          # the second run asks for nothing


def test_changed_content_is_refused(world, tmp_path):
    src, L, get = world; n, bad = N.fetch(L, tmp_path / "o", src, lambda u, m: get(u, m)[:-1] + b"?"); assert n == 0 and bad == {"other content": 2} and not list((tmp_path / "o").glob("*.jpg"))
    L[0]["files"][0]["bytes"] += 1; assert N.fetch(L, tmp_path / "p", src, get)[1] == {"other size": 1}
    L[0]["files"][1]["blob"] = "0" * 40; assert "not in the repository at that commit" in N.fetch(L, tmp_path / "q", src, get)[1]


def test_pages_list_and_credits(world, tmp_path):
    src, L, get = world; N.fetch(L, tmp_path / "o", src, get); rows, left = N.pages(L, tmp_path / "o", tmp_path / "p"); assert len(rows) == 2 and {r["person"] for r in rows} == {"W0", "W1"} and not any(r["look"] for r in rows)
    R = list(csv.DictReader(open(tmp_path / "p/list.csv", encoding="utf-8"))); assert R[0]["side"] == "real" and R[0]["what"] == "page" and Path(R[0]["path"]).exists() and "MIT" in (tmp_path / "p/CREDITS.txt").read_text()
    assert not any("ller" in p.name for p in (tmp_path / "p").rglob("*")); N.sheets(tmp_path / "p"); assert len(list((tmp_path / "p/sheets").glob("*.jpg"))) == 1


def test_what_is_left_out():
    assert N.verdict(sheet()) is None and N.verdict(255 - sheet()) == "dark page" and N.verdict(np.full((1500, 1100, 3), 230, np.uint8)) == "nearly empty" and N.verdict(sheet(size=(900, 700))) == "too small"
    assert N.verdict(sheet(), strokes=5000, share=0.) == "tablet" and N.verdict(sheet(), strokes=5000, share=1.) is None and N.verdict(sheet(), letters=2000, share=0.) == "typed" and N.verdict(sheet(), letters=2000, share=1.) is None
    assert N.like_tablet(sheet(white=True)) and not N.like_tablet(sheet())


def test_pdf_scan_keeps_its_pixels_and_tablet_is_seen(tmp_path):
    fitz = pytest.importorskip("fitz"); d = fitz.open(); q = d.new_page(width=550, height=750); q.insert_image(q.rect, stream=jpg(sheet(3))); q = d.new_page(width=550, height=750); s = q.new_shape()
    for i in range(900): s.draw_line((50 + i % 40 * 11, 60 + i // 40 * 28), (56 + i % 40 * 11, 48 + i // 40 * 28))
    s.finish(); s.commit(); d.save(tmp_path / "x.pdf"); a, b = N.pdf_pages(tmp_path / "x.pdf"); assert abs(max(a[1].shape) - 1500) <= 2 and N.verdict(a[1], *a[2:]) is None and N.verdict(b[1], *b[2:]) == "tablet"


def test_the_question_paper_or_tablet_is_asked_only_where_nobody_looked(world, tmp_path):
    src, L, get = world; white = jpg(sheet(4, white=True)); f = {"blob": N.fingerprint(white), "bytes": len(white), "writer": "W9", "type": "jpg"}; (tmp_path / "o").mkdir(); (tmp_path / "o" / f"{f['blob']}.jpg").write_bytes(white); L[0]["files"] = [f]
    for kind, n in (("scan", 0), ("", 1)): L[0]["kind"] = kind; assert sum(bool(r["look"]) for r in N.pages(L, tmp_path / "o", tmp_path / f"p{n}")[0]) == n


def test_one_hand_gives_at_most_so_many_pages(world, tmp_path):
    src, L, get = world; N.fetch(L, tmp_path / "o", src, get); [f.update(writer="W") for f in L[0]["files"]]; rows, left = N.pages(L, tmp_path / "o", tmp_path / "p", most=1); assert len(rows) == 1 == left["more than enough of one hand"] and len(list((tmp_path / "p").glob("*.jpg"))) == 1


def test_the_real_list():
    L = N.read_list(); F = [f for R in L for f in R["files"]]; assert len(F) == len({f["blob"] for f in F}) and all(re.fullmatch(r"[0-9a-f]{40}", x) for x in [f["blob"] for f in F] + [R["commit"] for R in L])
    assert all(set(f) == {"blob", "bytes", "writer", "type"} and re.fullmatch(r"[A-Z]{2}\d{0,2}", f["writer"]) and 20000 < f["bytes"] < N.LARGEST for f in F) and {R["licence"] for R in L} <= {"MIT", "CC-BY-4.0", "CC-BY-SA-4.0", "CC0-1.0", "Apache-2.0"}


def test_nothing_lands_in_our_repository():
    with pytest.raises(SystemExit, match="git"): N.fetch([], Path(N.__file__).parent / "notes")
