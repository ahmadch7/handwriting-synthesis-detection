"""Task 46: real strokes inside an AI page are found line by line; an imitation of the same hand and the ruling are not."""
import json
import sys

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2"); sys.path[:0] = ["scripts", "src"]
import v18_kept_lines as Q  # noqa: E402

LETTERS = "abcdefghijklmnopqrstuvwxyz"


def alphabet(seed=0):
    """A made-up hand: every letter is a smooth random loop, two samples of each that differ a little (x-height 3, in millimetres)."""
    import v18_letters_make as M
    r = np.random.default_rng(seed); t = np.linspace(0, 1, 30); out = {}
    for c in LETTERS:
        a = r.normal(0, 1, (2, 5)) / np.arange(1, 6); v = np.stack([sum(a[d, k] * np.sin((k + 1) * 3.1 * t + k * d + r.uniform(0, 6)) for k in range(5)) for d in (0, 1)], 1); v = (v - v.min(0)) / np.ptp(v, 0) * [2.2, 3. if c in "aeonusmrcvwxz" else 4.5]; v[:, 1] += 5 - v[:, 1].max(); out[c] = [[v], M.bend([v], r, .08)]
    return out


def two_pages(r, plan, same=False, **c):
    """Real page and AI page of one hand; plan = {row: share of the row that is carried over}."""
    hand = alphabet(); st = {**Q.style(r), "s": 6., "pen": .45, "slant": .05, "drift": 0.}; say = lambda: [" ".join("".join(r.choice(list(LETTERS), r.integers(3, 8))) for _ in range(5)) for _ in range(6)]; rows = say(); real, size = Q.sheet(hand, rows, st, r); new, other = Q.sheet(hand, rows if same else say(), st, r); size = (size[0], max(size[1], other[1]))
    N, K = Q.compose(real, new, size, plan, r, {"pitch": st["pitch"] * 6, **c}); P = np.zeros(size, np.float32)
    for v, top, _ in real: np.maximum(P, Q.patch(v, 0, -top, size[1], size[0]), out=P)
    return P, N, K


def boxes_of(N, K):
    on = np.maximum(N, K).max(1) > .4; out = []
    for a, b in Q.runs(np.convolve(on, np.ones(5), "same") > 0):
        x = np.flatnonzero(np.maximum(N, K)[a:b].max(0) > .4)
        if b - a > 15: out.append((int(x[0]) - 2, int(a), int(np.ptp(x)) + 5, int(b - a)))
    return out


def truth(N, K, boxes): return [float((K[y:y + h, x:x + w] > .4).sum() / max((np.maximum(N, K)[y:y + h, x:x + w] > .4).sum(), 1)) for x, y, w, h in boxes]


def test_carried_words_are_found_moved_and_resized():
    r = np.random.default_rng(1); P, N, K = two_pages(r, {1: 1., 3: .4}, size=1.07, shift=(24, -18)); b = boxes_of(N, K); t = truth(N, K, b); s = Q.kept_share(Q.paper(P, 200, r), cv2.GaussianBlur(Q.paper(np.maximum(N, K), 130, r), (0, 0), .7), b)
    assert max(t) > .9 and sum(v > .25 for v in t) >= 2 and all(abs(u - v) < .1 for u, v in zip(s, t))


def test_same_words_by_the_same_hand_are_not_copied():
    r = np.random.default_rng(2); P, N, K = two_pages(r, {}, same=True); b = boxes_of(N, K); assert len(b) >= 4 and max(Q.kept_share(Q.paper(P, 180, r), Q.paper(N, 180, r), b)) < Q.LIMIT


def test_ruling_is_not_ink():
    import v18_letters_make as M
    r = np.random.default_rng(3); P, N, K = two_pages(r, {2: 1.}); b = boxes_of(N, K); t = truth(N, K, b); real, ai = (M.on_paper(Q.paper(v, 190, r), "dark grid", 5, 30) for v in (P, np.maximum(N, K))); s = Q.kept_share(real, ai, b)
    assert all(abs(u - v) < .12 for u, v in zip(s, t)) and np.sort(s)[-2] < Q.LIMIT


def test_page_against_itself_and_empty_cases():
    r = np.random.default_rng(4); P, N, K = two_pages(r, {}); real = Q.paper(P, 200, r); b = boxes_of(P, P * 0); assert min(Q.kept_share(real, real, b)) > .9
    white = np.full_like(real, 250); assert Q.kept_share(real, real, []) == [] and max(Q.kept_share(white, real, b)) == 0 and max(Q.kept_share(real, white, b)) == 0


def test_bigger_scan_of_the_same_page(): r = np.random.default_rng(5); P, N, K = two_pages(r, {0: 1.}); b = boxes_of(N, K); big = cv2.resize(Q.paper(P, 200, r), None, fx=1.8, fy=1.8); s = Q.kept_share(big, Q.paper(np.maximum(N, K), 200, r), b); assert all(abs(u - v) < .1 for u, v in zip(s, truth(N, K, b)))


def test_command_line(tmp_path, capsys):
    r = np.random.default_rng(6); P, N, K = two_pages(r, {1: 1.}); b = boxes_of(N, K); cv2.imwrite(str(tmp_path / "r.png"), Q.paper(P, 200, r)); cv2.imwrite(str(tmp_path / "a.png"), Q.paper(np.maximum(N, K), 200, r)); (tmp_path / "l.json").write_text(json.dumps(b))
    Q.pair(tmp_path / "r.png", tmp_path / "a.png", tmp_path / "l.json", tmp_path / "o.json"); out = capsys.readouterr().out.strip().splitlines(); res = json.loads(out[-1]); assert len(out) == len(b) + 1 and sum(q["copied"] for q in res["lines"]) == 1 and json.loads((tmp_path / "o.json").read_text()) == res


def test_judging_only_once(tmp_path, monkeypatch):
    (tmp_path / "x.json").write_text("{}"); monkeypatch.setattr(Q, "OUT", tmp_path / "x.json")
    with pytest.raises(AssertionError): Q.judge("none", "none")


def test_counting():
    c = Q.count([{"lines": [[1., .9], [.4, .1], [0., .2], [0., 0.], [.1, .05]], "seconds": 1}], .15); assert c["copied lines missed"] == [1, 2] and c["of these with 30 to 50%"] == [1, 1] and c["clean lines lost"] == [1, 2] and c["share within 10 points"] == [3, 5]


def test_builders_and_judges_share_no_text(): a, b = Q.texts("build"), Q.texts("judge"); assert len(b) > 50 and not set(a) & set(b)
