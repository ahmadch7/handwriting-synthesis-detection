"""The V18 training script on small invented pages: shares, left-out families, closed folders, the blur switch, the worst family, stop and start again."""
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("pandas")
sys.path.insert(0, "scripts")
import v18_train as V  # noqa: E402
from test_v18_letters import page  # noqa: E402

KINDS = [("real", "scan", "one", 4), ("real", "phone", "two", 2), ("real", "old lines", "iam", 6), ("ai", "F1", "flux1", 2), ("ai", "F1", "zimage", 3), ("ai", "F3", "qwen", 2), ("ai", "F3", "messy homework", 1), ("ai", "F5", "pasted", 3)]


def folder_link(there, here):
    """A link to a folder; on Windows a junction, which needs no special right."""
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(there), str(here))
    else: os.symlink(there, here)


def write(f, rows):
    with open(f, "w", newline="", encoding="utf-8") as h: w = csv.writer(h); w.writerow(V.COLUMNS); w.writerows(rows)
    return str(f)


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """17 pages and 6 single lines, cut once for all tests."""
    d = tmp_path_factory.mktemp("train"); (d / "pages").mkdir(); rows = []; g0 = cv2.resize(page(bent=.1), None, fx=.6, fy=.6)
    for side, fam, src, n in KINDS:
        for i in range(n):
            f = d / "pages" / f"{fam}-{src}-{i}.png".replace(" ", "_"); g = np.clip(g0.astype(int) + len(rows), 0, 255).astype(np.uint8); line = fam == "old lines"; cv2.imwrite(str(f), g[40:110, 60:900] if line else g); rows.append([f, side, fam, src, f"p{i // 2}" if fam == "scan" else "", "line" if line else "page", "phone" if src == "two" else "scan"])
    small = d / "pages" / "small.png"; cv2.imwrite(str(small), g0[:300, :700]); rows.append([small, "ai", "F5", "pasted", "", "page", ""])
    lst = write(d / "list.csv", rows); pr = d / "pages" / "practice.png"; cv2.imwrite(str(pr), g0[50:]); write(d / "practice.csv", [[pr, "real", "scan", "one", "other", "page", "phone"]])
    assert V.main(["cut", lst, str(d / "lines"), "--workers", "2", "--not-in", str(d / "practice.csv")]) == {"cut": 23, "too small": 1}; return d, lst, rows


def draw(made, **k): return V.Draw(V.load(made[0] / "lines")[0], k.pop("seed", 0), k.pop("steps", 200), batch=k.pop("batch", 64), balance=k.pop("balance", "family"), **k)


def test_cut_goes_on_and_refuses_changes(made, monkeypatch):
    d, lst, rows = made; some = sorted((d / "lines/pages").glob("*.json"))[0]; keep = some.read_bytes(); some.unlink(); assert V.main(["cut", lst, str(d / "lines"), "--workers", "2", "--not-in", str(d / "practice.csv")])["done before"] == 23 and some.read_bytes() == keep          # cut again: the same lines
    other = [r[:] for r in rows]; other[0][2] = "phone"
    with pytest.raises(SystemExit, match="another side, family"): V.main(["cut", write(d / "l2.csv", other), str(d / "lines")])
    with pytest.raises(SystemExit, match="not in this list"): V.main(["cut", write(d / "l3.csv", rows[1:]), str(d / "lines")])
    monkeypatch.setattr(V, "SOFT", .5)
    with pytest.raises(SystemExit, match="other settings"): V.main(["cut", lst, str(d / "lines")])


def test_sharp_and_soft_lines_are_the_same_places(made):
    P = [p for p in V.load(made[0] / "lines")[0] if p["what"] == "page"]; L = made[0] / "lines/lines"; edge = lambda x: np.abs(np.diff(x.astype(int), axis=1)).mean(); a, b = [], []
    for p in P:
        for v, j, _ in p["lines"]: x, y = (cv2.imread(str(L / f"{p['key']}_{v}_{j:02d}{s}.png"), 0) for s in ("", "s")); assert x.shape == y.shape; a.append(edge(x)); b.append(edge(y))
    assert np.mean(b) < .97 * np.mean(a) and {v for p in P for v, _, _ in p["lines"]} == {0, 1, 2}


@pytest.mark.parametrize("name", ["blind_test_2", "Locked", "SEALED"])
def test_closed_folders_are_refused_also_behind_a_link(made, tmp_path, name):
    f = tmp_path / name / "x.png"; f.parent.mkdir(); cv2.imwrite(str(f), np.zeros((9, 9), np.uint8)); link = tmp_path / "harmless"; folder_link(f.parent, link)
    for p in (f, link / "x.png"):
        with pytest.raises(SystemExit, match="blind, locked or sealed") as e: V.read_list(write(tmp_path / "l.csv", [[p, "real", "a", "b", "", "page"]]))
        assert "x.png" not in str(e.value) and "harmless" not in str(e.value)          # no file names in messages


def test_other_lists_that_are_refused(made, tmp_path):
    f = made[2][0][0]; ok = [f, "real", "a", "b", "", "page"]; g = made[2][5][0]
    for rows, why in (([[f, "ai", "gemini", "b", "", "page"]], "Google or OpenAI"), ([[f, "ai", "a", "ChatGPT web", "", "page"]], "Google or OpenAI"), ([ok, ok], "same file twice"), ([ok, [g, "ai", "a", "c", "", "page"]], "both sides"), ([[f, "fake", "a", "b", "", "page"]], "real or ai"), ([[tmp_path / "no.png", "real", "a", "b", "", "page"]], "not there"), ([], "empty")):
        with pytest.raises(SystemExit, match=why): V.read_list(write(tmp_path / "l.csv", rows))
    copy = tmp_path / "copy.png"; copy.write_bytes(Path(f).read_bytes()); pr = write(tmp_path / "practice.csv", [[copy, "real", "a", "one", "", "page"]])
    with pytest.raises(SystemExit, match="1 training files and 0 people"): V.main(["cut", made[1], str(tmp_path / "new"), "--not-in", pr])


def test_shares_are_right_in_every_batch_and_over_all(made):
    d = draw(made); B = [d.batch(s) for s in range(200)]; assert all(sum(q[0] == "ai" for q in b) == 32 == sum(q[0] == "real" for q in b) for b in B)
    for side, fams in (("real", 3), ("ai", 3)):
        for f in d.family_share[side]: n = [sum(q[0] == side and q[1] == f for q in b) for b in B]; assert max(abs(v - 32 / fams) for v in n) <= 2 and abs(sum(n) - 6400 / fams) <= 1.01
    src = Counter(q[2] for b in B for q in b); assert abs(src["qwen"] - src["messy homework"]) <= 2 and abs(src["flux1"] - 6400 / 6) <= 2          # one messy page counts as much as two of the other kind
    ppl = Counter(q[3]["person"] for b in B for q in b if q[1] == "scan"); assert len(ppl) == 2 and max(ppl.values()) / min(ppl.values()) < 1.2


def test_share_file_and_balance_by_lines(made):
    d = draw(made, shares={"families": {"F5": 2}, "sources": {"messy homework": 3}}); n = Counter((q[1], q[2]) for s in range(200) for q in d.batch(s) if q[0] == "ai"); assert abs(n["F5", "pasted"] - 3200) <= 2 and abs(n["F3", "messy homework"] - 1200) <= 2
    with pytest.raises(SystemExit, match="not in the lines"): draw(made, shares={"families": {"F9": 2}})
    d = draw(made, balance="lines"); P = [p for p in V.load(made[0] / "lines")[0] if p["side"] == "ai"]; lines = Counter(); [lines.update({p["source"]: len(p["lines"])}) for p in P]; n = Counter(q[2] for s in range(200) for q in d.batch(s) if q[0] == "ai"); assert all(abs(n[k] - 6400 * v / sum(lines.values())) <= 4 for k, v in lines.items())


def test_a_left_out_family_never_appears(made):
    for bal in ("family", "lines", "turns"):
        d = draw(made, leave_out=["F1"], balance=bal); assert "F1" not in str([list(d.tree.get("ai", {})), list(d.share)]) and not {p["key"] for p in V.load(made[0] / "lines")[0] if p["family"] == "F1"} & set(d.pages["ai"]); S = [q for s in range(200) for q in d.batch(s)]; assert not any(q[1] == "F1" or q[2] in ("flux1", "zimage") for q in S) and {q[1] for q in S if q[0] == "ai"} == {"F3", "F5"}
    with pytest.raises(SystemExit, match="no such family"): draw(made, leave_out=["F 1"])          # a spelling mistake must not train on it silently
    with pytest.raises(SystemExit, match="no ai pages"): draw(made, leave_out=["F1", "F3", "F5"])


def test_a_batch_depends_on_seed_and_step_only(made):
    a, b, c = draw(made), draw(made), draw(made, seed=1); [b.batch(s) for s in (3, 9, 1)]; key = lambda d, s: [(q[3]["key"], *q[4:]) for q in d.batch(s)]; assert key(a, 7) == key(b, 7) != key(c, 7) and key(a, 7) != key(a, 8)


def test_the_blur_switch_softens_the_chosen_side_and_changes_nothing_else(made):
    d = draw(made, steps=12, batch=16); fam = sorted(d.family_share["ai"]); X = {b: np.concatenate([V.Batches(d, made[0] / "lines", b, .5, fam)[s][0] for s in range(12)]) for b in ("off", "real", "both")}; ai = np.array([q[0] == "ai" for s in range(12) for q in d.batch(s)])
    assert np.array_equal(X["off"][ai], X["real"][ai]) and np.array_equal(X["real"][~ai], X["both"][~ai]) and not np.array_equal(X["real"][ai], X["both"][ai]); e = lambda x: np.abs(np.diff(x, axis=3)).mean(); assert e(X["real"][~ai]) < .98 * e(X["off"][~ai]) and e(X["both"][ai]) < .98 * e(X["off"][ai])
    assert X["off"].shape == (192, 1, 64, 256) and X["off"].min() >= 0 and X["off"].max() <= 1


def test_matching_leaves_no_difference_in_sharpness(made):
    """AI lines made much softer on purpose; afterwards sharpness says nothing, also inside each kind of picture."""
    from hwsd.detector.lines import stroke_sharpness
    d = draw(made, steps=3); soft = lambda x, q: cv2.GaussianBlur(x, (0, 0), 1.5) if q[0] == "ai" else x; before, after = ([], []), ([], [])
    for s in range(3):
        b = [(q[0], q[1], q[2], q[3] | {"kind": "scan" if i % 2 else "phone"}, *q[4:]) for i, q in enumerate(d.batch(s))]; X = [soft(V.window(q, made[0] / "lines", "off", 0, 0)[0], q) for q in b]; Y = V.match(list(X), b, s)
        for Z, out in ((X, before), (Y, after)): [out[q[0] == "ai"].append(stroke_sharpness(x)) for x, q in zip(Z, b)]
        assert all(stroke_sharpness(y) <= stroke_sharpness(x) + .01 for x, y in zip(X, Y))          # only ever softer
    gap = lambda p: abs(np.median(p[0]) - np.median(p[1])); assert gap(before) > .05 and gap(after) < .01 and abs(np.percentile(after[0], 10) - np.percentile(after[1], 10)) < .015


def test_matching_needs_the_kind_of_every_page(made):
    d = draw(made, steps=2); B = V.Batches(d, made[0] / "lines", "match", 0, sorted(d.family_share["ai"]))
    for t in (d.tree["real"], d.tree["ai"]): [p.update(kind="scan") for g in t.values() for ps in g for p in ps]
    r = V.match_report(B, 2); assert r["pairs of the same kind"] == 1 and .35 < r["AI line softer than its partner, by the measure used"] < .65
    for g in d.tree["ai"].values(): [p.update(kind="") for ps in g for p in ps]
    with pytest.raises(SystemExit, match="9 in 10"): V.match_report(B, 2)


def test_the_worst_family_gets_more_weight_inside_its_limits():
    w = V.Worst({"a": .25, "b": .25, "c": .5}, True, wait=5); assert (w.weights() == 1).all()
    for _ in range(300): w.see(np.array([.9, .1, .1, .05]), np.array([0, 1, 2, -1]))
    q = w.weights(); assert q[0] > 1.5 and q[0] == max(q) and q.min() >= .5 - 1e-9 and q.max() <= 3 + 1e-9 and abs((q * w.share).sum() - 1) < 1e-6
    off = V.Worst({"a": .5, "b": .5}, False, wait=0); off.see(np.array([5., .1]), np.array([0, 1])); assert (off.weights() == 1).all()


def test_people_on_both_sides_of_the_fence_are_found(made, tmp_path, capsys):
    other = tmp_path / "other.png"; cv2.imwrite(str(other), np.full((1100, 800), 200, np.uint8)); pr = write(tmp_path / "p.csv", [[other, "real", "scan", "ONE", "P0", "page"]])          # another page of a person in training
    with pytest.raises(SystemExit, match="0 training files and 1 people"): V.main(["cut", made[1], str(tmp_path / "new"), "--not-in", pr])
    V.main(["cut", made[1], str(made[0] / "lines"), "--workers", "2", "--not-in", str(made[0] / "practice.csv")]); assert "person unknown: 20 of 24" in capsys.readouterr().out


def test_one_tool_in_two_families_stops():
    row = lambda fam, src, path="a.png": {"side": "ai", "family": fam, "source": src, "path": path}; one = V.one_family_a_tool
    for a, b in ((row("F1", "flux1"), row("web", "web flux")), (row("F1", "FLUX.1"), row("F4", "z-image")), (row("F3", "qwen"), row("F5", "pasted, redrawn", "out/Qwen/3.png"))):
        with pytest.raises(SystemExit, match="several families"): one([a, b])
    assert one([row("F1", "flux1"), row("F2", "flux2"), row("F4", "mage-flow", "images/1.png"), row("F3", "qwen", "images/2.png")]) == {} and one([row("F3", "qwen"), row("F5", "qwen")], ["Qwen"])


def test_todays_way_takes_the_sources_in_turn(made, monkeypatch):
    monkeypatch.setattr(V, "CAP", 12); make = lambda seed: draw(made, balance="turns", steps=40, batch=40, seed=seed); d = make(0); ai = [q for s in range(40) for q in d.batch(s) if q[0] == "ai"]; lines = Counter((q[2], q[3]["key"], q[4], q[5]) for q in ai); got = Counter(k[0] for k in lines)
    assert len(ai) == 800 and len(got) == 5 and max(got.values()) == 12 and max(lines.values()) - min(lines.values()) <= 4          # no source gives more than CAP lines; every line about equally often
    key = lambda d: [(q[3]["key"], *q[4:6]) for s in range(40) for q in d.batch(s)]; a, b = make(0), make(1); assert key(a) == key(d) != key(b) and set(key(a)) == set(key(b))          # two readers: the same lines in another order


def test_the_control_feeds_like_todays_readers(made):
    """26,000 / 14,000 / 8,000 of 48,000, drawn once, the same lines in each round, freely mixed; here 480 a round."""
    P = [dict(key=f"{s}{i}", side=side, family=f, source=s, person=str(i), what="page", kind="scan", known=True, tool={"flux2": "FLUX.2", "zimage": "FLUX.1 or Z-Image (one decoder)"}.get(s, ""), lines=[(0, j, 1.) for j in range(20)]) for side, f, s, n in (("real", "a", "a", 30), ("real", "b", "b", 3), ("ai", "F5", "old 1", 10), ("ai", "F5", "old 2", 2), ("ai", "F2", "flux2", 2), ("ai", "F1", "zimage", 1)) for i in range(n)]
    d = V.Draw(P, 0, 120, 16, "today", own=["flux2", "zimage"]); S = [q for s in range(120) for q in d.batch(s)]; R = [Counter((q[3]["key"], q[5]) for q in S[k * 480:(k + 1) * 480]) for k in range(4)]; group = lambda q: "real" if q[0] == "real" else "own" if q[2] in ("flux2", "zimage") else "old"
    assert Counter(map(group, S[:480])) == {"real": 260, "old": 140, "own": 80} and R[0] == R[1] == R[2] == R[3] and S[:480] != S[480:960] and abs(d.extra - 26 / 22) < 1e-9 and Counter(q[2] for q in S[:480])["old 2"] == 40 and {sum(q[0] == "ai" for q in d.batch(s)) for s in range(9)} != {8}
    assert sum(v for (k, _), v in R[0].items() if k[:4] in ("flux", "zima")) == 80 and max(v for (k, _), v in R[0].items() if k[:4] in ("flux", "zima")) == 2          # 60 lines for 80 places: the list is repeated
    e = V.Draw(P, 1, 120, 16, "today", own=["flux2", "zimage"]); assert {(q[3]["key"], q[5]) for q in S} != {(q[3]["key"], q[5]) for s in range(120) for q in e.batch(s)}          # another reader, other lines
    assert abs(V.Draw(P, 0, 120, 16, "today", leave_out=["F1"], own=["flux2"]).family_share["ai"]["F2"] - 80 / 220) < 1e-9
    for k, why in ((dict(own=["qwen"]), "not in the lines"), (dict(own=[]), "needs --own")):
        with pytest.raises(SystemExit, match=why): V.Draw(P, 0, 120, 16, "today", **k)
    with pytest.raises(SystemExit, match="are needed"): V.Draw(P, 0, 1200, 16, "today", own=["flux2", "zimage"])
    with pytest.raises(SystemExit, match="neither --own nor left out.*zimage"): V.Draw(P, 0, 120, 16, "today", own=["flux2"])          # it would hide among the older AI lines


def test_test_0_has_z_image_in_and_flux1_out():
    page = lambda side, f, s, i, tool="": dict(key=f"{s}{i}", side=side, family=f, source=s, person=str(i), what="page", kind="scan", known=True, tool=tool, lines=[(0, j, 1.) for j in range(20)]); one = "FLUX.1 or Z-Image (one decoder)"
    P = [page("real", "a", "a", i) for i in range(20)] + [page("ai", "F5", "old", i) for i in range(10)] + [page("ai", "F2", "flux2", i, "FLUX.2") for i in range(3)] + [page("ai", "F1", s, i, one) for s in ("zimage", "flux1", "web flux") for i in range(3)]
    with pytest.raises(SystemExit, match="flux1.*web flux"): V.Draw(P, 0, 120, 16, "today", own=["flux2", "zimage"])
    d = V.Draw(P, 0, 120, 16, "today", own=["flux2", "zimage"], leave_out_source=["flux1", "web flux"]); n = Counter(q[2] for s in range(120) for q in d.batch(s)); assert n["flux1"] == n["web flux"] == 0 and n["zimage"] > 0 and n["flux2"] > 0 and sum(n.values()) == 1920
    with pytest.raises(SystemExit, match="no such source"): V.Draw(P, 0, 120, 16, "today", own=["flux2", "zimage"], leave_out_source=["flux 1"])


def test_practice_lists_with_other_source_names_stop(made, tmp_path):
    other = tmp_path / "o.png"; cv2.imwrite(str(other), np.full((1100, 800), 199, np.uint8)); pr = write(tmp_path / "p.csv", [[other, "real", "scan", "real one", "p0", "page"]])
    with pytest.raises(SystemExit, match="same name in both"): V.main(["cut", made[1], str(tmp_path / "new"), "--not-in", pr])


def test_table_counts_without_names_and_the_trainer_refuses(made, capsys, tmp_path):
    L = str(made[0] / "lines"); R, info = V.main(["table", L, "--steps", "50", "--balance", "family"]); out = capsys.readouterr().out; assert ".png" not in out and len(R) == len(KINDS) and abs(sum(r["share of the side"] for r in R) - 2) < 1e-3 and next(r for r in R if r["source"] == "pasted")["not used"] == {"too small": 1}
    assert abs(info["real"]["phone photos"] - 1 / 3) < .01 and abs(info["real"]["single old lines (blurred after cutting, pages before)"] - 1 / 3) < .01 and abs(info["ai"]["one page at most"] - 1 / 6) < .01 and info["real"]["one person at most"] >= 1 / 6 - .01
    go = ["train", L, str(tmp_path / "out"), "--init", "none", "--balance", "family", "--device", "cpu"]
    with pytest.raises(SystemExit, match="more than 20 times"): V.main([*go, "--steps", "3000"])
    with pytest.raises(SystemExit, match="phone photos"): V.main([*go, "--steps", "5", "--least-phone", "0.5"])
    f = made[0] / "lines/settings.json"; keep = f.read_text(); f.write_text(json.dumps(json.loads(keep) | {"compared": []}))
    with pytest.raises(SystemExit, match="never compared"): V.main([*go, "--steps", "5"])
    f.write_text(keep)


# ---- with torch: is a reader a function of seed and settings, also after a stop?
@pytest.fixture(scope="module")
def tiny(made):
    torch = pytest.importorskip("torch"); build = lambda: torch.nn.Sequential(torch.nn.Conv2d(1, 8, 5, 4), torch.nn.BatchNorm2d(8), torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(8, 1)); torch.manual_seed(5); f = made[0] / "init.pt"; torch.save(build().state_dict(), f); pages = V.load(made[0] / "lines")[0]
    def go(out, k=0, stop=None, workers=0, **o): a = type("O", (), dict(lines=str(made[0] / "lines"), out=str(made[0] / out), init=str(f), steps=18, per_round=0, rounds=3, res_aug=.3, res_low=.4, ema=.9, lr_down="round", device="cpu", batch=16, lr=3e-3, weight_decay=1e-4, balance="turns", leave_out=[], blur="real", worst=True, grey_aug=.1, shares=None, own=[], leave_out_source=[], older_ok=[], workers=workers, save=5) | o); return V.reader(a, k, pages, build, stop)
    return torch, go


def same(torch, a, b): a, b = (torch.load(x, weights_only=True) for x in (a, b)); return all(torch.equal(a[k], b[k]) for k in a)


def test_same_seed_same_reader_also_with_workers_and_after_a_stop(made, tiny):
    torch, go = tiny; a = go("r1"); assert same(torch, a, go("r2", workers=2)) and not same(torch, a, go("r1", k=1)) and not any(same(torch, a, go(f"r3{i}", **{k: v})) for i, (k, v) in enumerate((("blur", "off"), ("ema", 0), ("lr_down", "step"), ("balance", "family")))) and not same(torch, a, made[0] / "init.pt")
    assert go("r4", stop=13) is None and (made[0] / "r4/reader_0.half").exists() and not (made[0] / "r4/reader_0.pt").exists(); assert same(torch, a, go("r4")) and not (made[0] / "r4/reader_0.half").exists()          # power out at 13, saved at 10
    info = json.loads((made[0] / "r1/reader_0.json").read_text()); assert info["settings"]["seed"] == 0 and set(info["last weight by AI family"]) == {"F1", "F3", "F5"}


def test_other_settings_do_not_go_on_in_the_same_folder(made, tiny):
    _, go = tiny; go("r5"); go("r6", stop=6)
    for out in ("r5", "r6"):
        with pytest.raises(SystemExit, match="other settings"): go(out, lr=1e-3)


def test_ctrl_c_saves_a_whole_step(made, tiny, monkeypatch):
    import signal
    torch, go = tiny; see = V.Worst.see
    def press(self, loss, fam):
        see(self, loss, fam)
        if self.step == 7: signal.raise_signal(signal.SIGINT)
    monkeypatch.setattr(V.Worst, "see", press)
    with pytest.raises(SystemExit): go("r7")
    monkeypatch.setattr(V.Worst, "see", see); assert same(torch, go("r7"), go("r8"))


def test_the_real_network_learns_an_easy_difference(made, tiny):
    """ResNet-18 as V9 has it, a few steps from random numbers: it runs, and the file loads into the project's network."""
    torch, _ = tiny; pytest.importorskip("torchvision"); from hwsd.detector.model import build_detector
    torch.manual_seed(0); f = made[0] / "resnet.pt"; torch.save(build_detector(False).state_dict(), f); out = V.main(["train", str(made[0] / "lines"), str(made[0] / "big"), "--init", str(f), "--balance", "turns", "--steps", "3", "--rounds", "1", "--batch", "8", "--readers", "1", "--workers", "0", "--device", "cpu"])[0]; net = build_detector(False); net.load_state_dict(torch.load(out, weights_only=True)); assert net(torch.zeros(1, 1, 64, 256)).shape == (1, 1)
