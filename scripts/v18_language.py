"""Does a small line reader learn LANGUAGE as a shortcut?   Rules: docs/v18_language_plan.md

python scripts/v18_language.py texts DEB_DIR UDHR_DIR WORK     parallel texts in six languages from the help packages of GIMP and LibreOffice (unpacked .deb) and from the npm package udhr
python scripts/v18_language.py draw FONT_DIR WORK              pages in handwriting fonts, every letter bent anew; the "pasted" pages repeat one copy of every letter
python scripts/v18_language.py train WORK ARM SEED [STEPS]     one reader, from V9's weights -> WORK/runs/ARM_SEED.npz with the score of every test page
python scripts/v18_language.py judge WORK                      -> results/v18_language.json
Fonts, texts and drawn lines stay outside the repository. Processor only."""
import html, json, re, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent.parent / "src")]
LANG = ["en", "de", "fr", "es", "it", "nl"]; FIVE = LANG[1:]
BANK = {"fr": 5, "es": 5, "de": 4, "it": 3, "nl": 3}          # of 20 foreign pages, as in the bank of student texts
STEPS = 400
LINES, WIDE, SLOTS, TEST_SLOTS, TEST_HANDS = 8, 768, 6, 4, 60
NOT_HANDS = set("redacted-script rubik-doodle-shadow bonbon codystar londrina-solid lunasima chonburi salsa skranji snippet cherry-bomb-one akronim gideon-roman hubballi hanalei butterfly-kids amarante purple-purse life-savers gotu ruge-boogie fasthand romanesco molle ponnala lakki-reddy zen-loop vibes twinkle-star".split())
#       arm: (AI side, real side) in shares of pages; pasted = the AI side is drawn with pasted letters
ARMS = {"control": ({"en": 1}, {"en": 1}), "pure": ({l: .2 for l in FIVE}, {"en": 1}),
        "20|0": (.20, 0), "8|0": (.08, 0), "3|0": (.03, 0), "20|10": (.20, .10), "20|20": (.20, .20), "20|20 French": (.20, {"en": .8, "fr": .2}),
        "pasted 20|0": (.20, 0), "pasted 20|20": (.20, .20)}


def mix(s): return s if isinstance(s, dict) else {"en": 1 - s} | {l: s * v / 20 for l, v in BANK.items() if s}


# ---- texts
def plain(t):
    t = re.sub(r"[«»„“”‟″]\s?", '"', t).replace("’", "'").replace("‘", "'").replace("–", "-").replace("—", "-").replace("…", "...").replace("\u00a0", " ").replace("œ", "oe").replace("Œ", "Oe").replace('""', '"')
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s.,;:!?'\"()¿¡%/+=-]", " ", t)).strip()


def texts(deb, udhr, work):
    X, work = Path(deb), Path(work); work.mkdir(parents=True, exist_ok=True); P = re.compile(r"<p\b[^>]*>(.*?)</p>", re.S | re.I); paras = lambda f: [plain(html.unescape(re.sub(r"<[^>]+>", "", p))) for p in P.findall(f.read_bytes().decode("utf-8", "replace"))]
    F = {}
    for l in LANG:
        g, o = X / f"gimp-help-{l}/usr/share/gimp/2.0/help/{l}", X / f"libreoffice-help-{'en-us' if l == 'en' else l}"
        F[l] = {("gimp", f.name): f for f in g.glob("*.html")} | {("office", str(f).split("/text/")[1]): f for f in o.rglob("*.html") if "/text/" in str(f)}
    keys = sorted(set.intersection(*map(set, F.values()))); r = np.random.default_rng(1); r.shuffle(keys); out, seen = {"train": [], "test": []}, set()
    for i, k in enumerate(keys):          # one help page is only in one part, and so is every sentence
        Q = [paras(F[l][tuple(k)]) for l in LANG]
        if len({len(q) for q in Q}) > 1: continue
        for ps in zip(*Q):
            if min(map(len, ps)) < 40 or len(set(ps)) < 6 or any(p in seen for p in ps) or max(map(len, ps)) > 2.2 * min(map(len, ps)) or any(sum(c.isalpha() or c == " " for c in p) < .88 * len(p) for p in ps): continue
            seen.update(ps); out["train" if i % 5 else "test"].append(dict(zip(LANG, ps)))
    out["other"] = [dict(zip(LANG, ps)) for ps in zip(*[rights(Path(udhr), l) for l in LANG])]
    (work / "texts.json").write_text(json.dumps(out, ensure_ascii=False)); print({k: (len(v), {l: sum(len(p[l]) for p in v) for l in LANG}) for k, v in out.items()})


def rights(d, l):
    """The 30 articles of the Universal Declaration of Human Rights, in each language."""
    code = {"en": "eng", "de": "deu_1996", "fr": "fra", "es": "spa", "it": "ita", "nl": "nld"}[l]; f = next(p for p in d.rglob(f"{code}.*") if p.suffix in (".json", ".html", ".txt")); t = f.read_text("utf-8")
    parts = re.findall(r"<article\b.*?</article>", t, re.S); assert len(parts) >= 30, (l, len(parts)); parts = parts[-30:]
    return [plain(html.unescape(" ".join(re.sub(r"<[^>]+>", "", p) for p in re.findall(r"<p\b[^>]*>(.*?)</p>", a, re.S)))) for a in parts]


# ---- hands and pages
NEED = "".join(map(chr, range(97, 123))) + "".join(map(chr, range(65, 91))) + "0123456789.,;:!?'\"()-äöüßÄÖÜàâçéèêëîïôùûáíóúñìò¿¡"


def hands(d):
    from PIL import ImageFont
    ok = []
    for f in sorted(Path(d).glob("*.woff2")):
        if f.stem in NOT_HANDS: continue
        t = ImageFont.truetype(str(f), 80); none = bytes(t.getmask("\U000F1234")); pic = {c: bytes(t.getmask(c)) for c in NEED}
        if all(any(v) and v != none for v in pic.values()) and pic["é"] != pic["e"] and pic["ä"] != pic["a"]: ok.append(f)
    first = lambda f: f.stem if f.stem.split("-")[0] in ("mr", "the", "just", "over", "la", "dr", "my", "love") else f.stem.split("-")[0]; n = [first(f) for f in ok]
    same = [f for f in ok if n.count(first(f)) > 1]; free = [f for f in ok if f not in same]; np.random.default_rng(2).shuffle(free)          # hands with a relative (caveat, caveat-brush; the school hands of one maker) look alike: all in training
    return sorted(free[TEST_HANDS:] + same), sorted(free[:TEST_HANDS])


def page(font, text, seed, pasted):
    """LINES lines of one hand, 64 pixels high and at least WIDE wide; pen, paper and size come from the seed alone, so the same seed gives the same page in every language."""
    from PIL import ImageFont
    from hwsd.detector.lines import normalize_text_height
    r, rs = np.random.default_rng([seed, 1]), np.random.default_rng([seed, 2, len(text)]); size = 72; f = ImageFont.truetype(str(font), size); H, base = int(size * 2.6), int(size * 1.6)
    shear, width, tall, wander, bend, pen, dark, soft, grain, gap = r.normal(0, .12), r.uniform(.85, 1.15), r.uniform(.92, 1.08), r.uniform(.01, .04), r.uniform(.02, .05), r.integers(-1, 3), r.uniform(20, 110), r.uniform(.5, 1.6), r.uniform(0, 5), r.uniform(.22, .42)
    glyph, fixed = {}, {}

    def letter(c):
        if c not in glyph: m = f.getmask(c, mode="L", anchor="ls"); x0, y0, x1, y1 = f.getbbox(c, anchor="ls"); a = np.array(m, np.float32).reshape(m.size[1], m.size[0]) / 255; glyph[c] = np.pad(a, 12), x0 - 12, y0 - 12, f.getlength(c)
        if pasted and c in fixed: return fixed[c]
        a, x0, y0, adv = glyph[c]; h, w = a.shape; yy, xx = np.mgrid[:h, :w].astype(np.float32); p = rs.uniform(0, 6.28, 4); k = 6.28 / (size * rs.uniform(.6, 1.4, 4)); q = bend * size; s, t = np.exp(rs.normal(0, .05, 2)); sh = rs.normal(0, .05)
        mx = (xx - w / 2) * s + sh * (yy - h / 2) + w / 2 + q * (np.sin(k[0] * yy + p[0]) + .5 * np.sin(k[1] * xx + p[1])); my = (yy - h / 2) * t + h / 2 + q * (np.sin(k[2] * xx + p[2]) + .5 * np.sin(k[3] * yy + p[3]))
        out = cv2.remap(a, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR), x0, y0, adv; fixed[c] = out; return out
    words, out, i = text.split(), [], 0
    for _ in range(LINES):
        canvas, x = np.zeros((H, 3600), np.float32), 40.; y = 0.
        while x < 2300 and i < len(words):          # longer than needed: cut to one length below
            for c in words[i]:
                if c not in NEED: c = {"É": "E", "È": "E", "À": "A", "Á": "A", "Ê": "E", "Ç": "C", "Ó": "O", "Ú": "U", "Í": "I", "Ñ": "N", "Ï": "I", "Ë": "E"}.get(c, "")
                if not c: continue
                a, x0, y0, adv = letter(c); y = .8 * y + rs.normal(0, wander * size); X, Y = int(x + x0), int(base + y0 + y); h, w = a.shape; yt = max(0, -Y); s = canvas[Y + yt:Y + h, max(X, 0):max(X, 0) + w]; np.maximum(s, a[yt:yt + s.shape[0], :s.shape[1]], out=s); x += adv
            x += size * (gap + rs.normal(0, .05)); i += 1
        canvas = canvas[:, :int(x) + 40]; M = np.float32([[width, shear, -shear * base], [0, tall, base * (1 - tall)]]); a = cv2.warpAffine(canvas, M, (int(canvas.shape[1] * width) + 40, H))
        if pen: a = (cv2.dilate if pen > 0 else cv2.erode)(a, np.ones((abs(int(pen)) + 1,) * 2, np.uint8))
        a = cv2.GaussianBlur(a, (0, 0), soft); g = np.clip(255 - (255 - dark) * a + rs.normal(0, grain, a.shape) * (a > .02), 0, 255).astype(np.uint8); g = normalize_text_height(g); x0 = np.flatnonzero((g < 160).any(0)); x0 = x0[0] if len(x0) else 0; g = g[:, x0:x0 + WIDE]
        if g.shape[1] < WIDE or i >= len(words) and g[:, -64:].min() > 200: return None
        out.append(g)
    return np.stack(out)


def job(a):
    cv2.setNumThreads(1); font, paras, seed, pasted, langs = a; r = np.random.default_rng([seed, 3]); order = r.permutation(len(paras)); cut = r.random(); res = []
    for l in langs:          # the same paragraphs, started at the same place, in every language
        t = [paras[j][l] for j in order[:60]]; first = t[0].split(); g = page(font, " ".join([*first[int(cut * len(first)):], *t[1:]]), seed, pasted); res.append(g)
    return None if any(x is None for x in res) else np.stack(res)


def draw(fonts, work):
    work = Path(work); T = json.loads((work / "texts.json").read_text()); train, test = hands(fonts); print(len(train), "hands to learn,", len(test), "new hands"); t0 = time.time()
    J = {"train": [(f, T["train"], 100000 + 100 * i + s, p, LANG) for p in (False, True) for i, f in enumerate(train) for s in range(SLOTS)], "test": [(f, T["test"], 500000 + 100 * i + s, p, LANG) for p in (False, True) for i, f in enumerate(test) for s in range(TEST_SLOTS)],
         "other": [(f, T["other"], 900000 + 100 * i + s, False, LANG) for i, f in enumerate(test) for s in range(2)]}
    for k, j in J.items():
        with ProcessPoolExecutor(4) as ex: R = list(ex.map(job, j, chunksize=8))
        good = [i for i, x in enumerate(R) if x is not None]; n = len(good); M = np.lib.format.open_memmap(work / f"{k}.npy", "w+", np.uint8, (n, len(LANG), LINES, 64, WIDE))
        for a, i in enumerate(good): M[a] = R[i]
        M.flush(); hand = {"train": train, "test": test, "other": test}[k]; ix = {f: i for i, f in enumerate(hand)}
        np.savez(work / f"{k}_who.npz", hand=np.array([ix[j[i][0]] for i in good]), slot=np.array([j[i][2] % 100 for i in good]), pasted=np.array([j[i][3] for i in good])); print(k, n, "of", len(j), "places, each in six languages", round(time.time() - t0), "s", flush=True)


# ---- the reader: V9's network, its folded batch norms put back so that it can go on learning
def reader(warm):
    import onnx, torch
    from onnx import numpy_helper
    from torchvision.models import resnet18
    g = onnx.load(str(Path(__file__).resolve().parent.parent / "src/hwsd/weights/detector_pages.onnx")).graph; I = {i.name: torch.from_numpy(numpy_helper.to_array(i).copy()) for i in g.initializer}; K = [(I[n.input[1]], I[n.input[2]]) for n in g.node if n.op_type == "Conv"]
    net = resnet18(weights=None); net.conv1 = torch.nn.Conv2d(1, 64, 7, 2, 3, bias=False); net.fc = torch.nn.Linear(512, 1); pairs = [(net.conv1, net.bn1)]
    for layer in (net.layer1, net.layer2, net.layer3, net.layer4):
        for b in layer: pairs += [(b.conv1, b.bn1), (b.conv2, b.bn2)] + ([(b.downsample[0], b.downsample[1])] if b.downsample is not None else [])
    assert len(pairs) == len(K) == 20; left = list(K)
    with torch.no_grad():
        for c, n in pairs:          # in the file the shortcut of a block may stand before or after its second layer: the shapes tell
            k = next(i for i, (w, _) in enumerate(left) if w.shape == c.weight.shape); w, b = left.pop(k); c.weight.copy_(w); n.running_mean.zero_(); n.running_var.fill_(1 - n.eps); n.weight.fill_(1); n.bias.copy_(b)
        net.fc.weight.copy_(I["net.fc.weight"]); net.fc.bias.copy_(I["net.fc.bias"]); net.eval(); check = net(warm)
        # true statistics of every layer, the function unchanged
        seen = {}; hooks = [n.register_forward_pre_hook(lambda m, x: seen.__setitem__(m, (x[0].mean((0, 2, 3)), x[0].var((0, 2, 3))))) for _, n in pairs]; net(warm); [h.remove() for h in hooks]
        for _, n in pairs: m, v = seen[n]; b = n.bias.clone(); n.running_mean.copy_(m); n.running_var.copy_(v); n.weight.copy_(torch.sqrt(v + n.eps)); n.bias.copy_(b + m)
        assert torch.allclose(net(warm), check, atol=1e-2, rtol=1e-2)
        net.fc.weight.zero_(); net.fc.bias.zero_()          # the last layer starts from nothing: V9's own idea of AI must not count
    return net, check


def plan(arm, who, seed):
    """(place, language, side) of every training page. Every hand gives half of its places to each side; the shares hold on each side."""
    ai, real = map(mix, ARMS[arm]); paste = arm.startswith("pasted"); r = np.random.default_rng([7, seed]); rows = []; side = np.zeros(len(who["hand"]), int) - 1; P = ~who["pasted"]
    for h in np.unique(who["hand"]): s = np.unique(who["slot"][(who["hand"] == h) & P]); s = r.permutation(s); [side.__setitem__((who["hand"] == h) & (who["slot"] == v), i % 2) for i, v in enumerate(s)]
    for a, share in ((1, ai), (0, real)):
        ix = np.flatnonzero((side == a) & (who["pasted"] == (paste and a == 1))); ix = r.permutation(ix); ls = sorted(share, key=lambda l: LANG.index(l)); n = np.floor(np.cumsum([share[l] for l in ls]) * len(ix) + 1e-6).astype(int); lang = np.searchsorted(n, np.arange(len(ix)), side="right").clip(0, len(ls) - 1)
        rows += [(int(i), LANG.index(ls[j]), a) for i, j in zip(ix, lang)]
    return rows


def treat(x, r):
    """What V18's training does to a line on both sides: pen width, lost resolution, contrast, grain."""
    import random
    from hwsd.detector.dataset import random_resolution, random_stroke_width
    q = random.Random(int(r.integers(1 << 60))); x = random_resolution(random_stroke_width(x, q), q, .3).astype(np.float32) / 255
    if r.random() < .5: x = (x - .5) * r.uniform(.8, 1.2) + .5 + r.uniform(-.1, .1)
    if r.random() < .3: x = x + r.standard_normal(x.shape, np.float32) * .02
    return np.clip(x, 0, 1).astype(np.float32)


def train(work, arm, seed, steps=STEPS, batch=64, lr=2e-4):
    import torch
    torch.manual_seed(seed); work = Path(work); X = np.load(work / "train.npy", mmap_mode="r"); who = dict(np.load(work / "train_who.npz")); rows = plan(arm, who, seed); side = [[x for x in rows if x[2] == s] for s in (0, 1)]; r = np.random.default_rng([8, seed]); t0 = time.time()

    def draw_batch():
        x, y = [], []
        for s in (0, 1):
            for k in r.integers(len(side[s]), size=batch // 2): i, l, a = side[s][k]; c = int(r.integers(WIDE - 255)); x.append(treat(np.ascontiguousarray(X[i, l, r.integers(LINES), :, c:c + 256]), r)); y.append(a)
        return torch.from_numpy(np.stack(x)[:, None]), torch.tensor(y, dtype=torch.float32)
    net, _ = reader(draw_batch()[0]); net = net.to(memory_format=torch.channels_last); o = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(o, lr, total_steps=steps, pct_start=.1); net.train(); loss = []; out = {}

    def judge(tag):
        net.eval()
        with torch.inference_mode():
            for k in ("test", "other"):
                Z = np.load(work / f"{k}.npy", mmap_mode="r"); n, L = Z.shape[:2]; p = np.full((n, L), np.nan, np.float32); paste = np.load(work / f"{k}_who.npz")["pasted"]          # three windows a line, mean of probabilities, as the detector does it; pasted pages are judged in English only
                for i in range(n): m = 1 if paste[i] else L; w = np.stack([Z[i, :m][:, :, :, c:c + 256] for c in (0, 256, 512)], 2).reshape(-1, 1, 64, 256).astype(np.float32) / 255; p[i, :m] = torch.sigmoid(net(torch.from_numpy(w).to(memory_format=torch.channels_last))).numpy().reshape(m, -1).mean(1)
                out[f"{k}{tag}"] = p
        net.train()
    for s in range(steps):
        x, y = draw_batch(); l = torch.nn.functional.binary_cross_entropy_with_logits(net(x.to(memory_format=torch.channels_last)).squeeze(1), y); o.zero_grad(set_to_none=True); l.backward(); o.step(); sch.step(); loss.append(l.item())
    judge(""); d = work / "runs"; d.mkdir(exist_ok=True); np.savez(d / f"{arm.replace('|', '-').replace(' ', '_')}_{seed}{'' if steps == STEPS else f'_long{steps}'}.npz", loss=np.array(loss), arm=arm, seed=seed, steps=steps, **out); print(arm, seed, "loss", round(float(np.mean(loss[-50:])), 3), round(time.time() - t0), "s", flush=True)


# ---- judging
def auc(a, b):
    """How often a page of a stands above a page of b; ties count half."""
    b = np.sort(b); return float((np.searchsorted(b, a, "left") + np.searchsorted(b, a, "right")).mean() / 2 / len(b))


def numbers(p, who, take):
    """p: pages x languages for the places in take (may repeat). Foreign above English, every language apart, harm at a 5% limit, catch of pasted letters."""
    bent = take[~who["pasted"][take]]; en = p[bent, 0]; out = {l: auc(p[bent, i], en) for i, l in enumerate(LANG) if i}; out["foreign"] = float(np.mean([out[l] for l in FIVE])); lim = np.quantile(en, .95); out["foreign flagged at 5% English"] = float((p[bent, 1:] > lim).mean())
    past = take[who["pasted"][take]]
    if len(past): out["pasted caught, area"] = auc(p[past, 0], en)
    return out


def judge_all(work, draws=1000):
    work = Path(work); W = {k: dict(np.load(work / f"{k}_who.npz")) for k in ("test", "other")}; R = {}
    for f in sorted((work / "runs").glob("*.npz")): z = np.load(f); R.setdefault(str(z["arm"]) + ("" if int(z["steps"]) == STEPS else f", {int(z['steps'])} steps"), []).append({k: z[k] for k in ("test", "other", "loss")} | {"seed": int(z["seed"])})
    out = {"plan": "docs/v18_language_plan.md", "steps": STEPS, "pages": {k: len(w["hand"]) for k, w in W.items()}, "new_hands": int(len(np.unique(W["test"]["hand"]))), "arms": {}}
    for arm, runs in R.items():
        out["arms"][arm] = {"seeds": len(runs), "loss_at_the_end": [round(float(x["loss"][-50:].mean()), 3) for x in runs]}
        for k, who in W.items():
            H = np.unique(who["hand"]); at = {h: np.flatnonzero(who["hand"] == h) for h in H}; every = np.arange(len(who["hand"])); each = [numbers(x[k], who, every) for x in runs]; r = np.random.default_rng(5); B = []
            for _ in range(draws): take = np.concatenate([at[h] for h in r.choice(H, len(H))]); B.append([numbers(runs[i][k], who, take) for i in r.integers(len(runs), size=len(runs))])          # new hands and new seeds
            out["arms"][arm][k] = {n: {"mean": round(float(np.mean([e[n] for e in each])), 3), "range90": [round(float(q), 3) for q in np.quantile([np.mean([e[n] for e in b]) for b in B], [.05, .95])], "each_seed": [round(e[n], 3) for e in each]} for n in each[0]}
            if arm == "control" and k == "test": r = np.random.default_rng(6); half = [r.permutation(every[~who["pasted"]]) for _ in range(200)]; out["arms"][arm]["one half of the English pages against the other"] = [round(float(np.mean([auc(x[k][h[::2], 0], x[k][h[1::2], 0]) for h in half])), 3) for x in runs]
    Path("results/v18_language.json").write_text(json.dumps(out, indent=1) + "\n"); print(json.dumps({a: {k: (v[k]["foreign"]["mean"], v[k]["foreign"]["range90"], v[k]["foreign flagged at 5% English"]["mean"]) for k in W} for a, v in out["arms"].items()}, indent=1))


if __name__ == "__main__":
    f, a = sys.argv[1], sys.argv[2:]
    if f == "train": train(a[0], a[1], int(a[2]), *map(int, a[3:4]))
    else: {"texts": texts, "draw": draw, "judge": judge_all}[f](*a)
