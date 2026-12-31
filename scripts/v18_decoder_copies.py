"""Task Q: copies of human pages through the decoder of an image tool. Nothing new is drawn: same text, same pen, same paper.

python scripts/v18_decoder_copies.py copies PAGES OUT DECODER [--weights DIR] [--tile 512] [--device cuda]      PAGES: a folder, or a text file with one path a line
python scripts/v18_decoder_copies.py lines  OUT DECODER LINES [--copies 3] [--per 8] [--soft 1.2]               pairs of lines: the same line of the page and of its copy
python scripts/v18_decoder_copies.py seams  PAGES DECODER --weights DIR                                         does cutting into tiles leave seams? (three pages, slow, on the processor)

DECODER: none | flux1 | flux2 | qwen | sd      --weights: the "vae" folder of the tool, on disk. FLUX.1 and Z-Image share one decoder.
OUT/human/ID.png and OUT/DECODER/ID.png have the same names. Both went through the same steps (prepare, finish, PNG); only through() differs, and with the decoder
"none" the two files are the same byte for byte (tests/test_decoder_copies.py). Stop and start again at any time: finished pages are skipped, a half-written one never counts."""
import argparse, hashlib, json, os, random, re, sys, time
from pathlib import Path

import cv2
import numpy as np

SIDE, GRID = 1024, 16                          # long side at most; sides are cut to multiples of 16, which every decoder accepts
CLASS = {"flux1": "AutoencoderKL", "sd": "AutoencoderKL", "flux2": "AutoencoderKLFlux2", "qwen": "AutoencoderKLQwenImage"}
STOP = re.compile(r"blind|locked|sealed", re.I)


def pages(where):
    w = Path(where); ps = sorted(p for p in w.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff")) if w.is_dir() else [Path(x.strip()) for x in w.read_text(encoding="utf-8").splitlines() if x.strip()]
    if any(STOP.search(p.as_posix()) for p in ps): raise SystemExit("blind, locked or sealed pages in the list")
    return ps


def name(p):
    return f"{re.sub(r'[^A-Za-z0-9-]+', '-', p.stem)[:40]}-{hashlib.sha256(p.as_posix().encode()).hexdigest()[:8]}"


def prepare(p):
    """The page in colour, small enough, sides a multiple of 16. For BOTH sides."""
    m = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    if m is None: return None
    s = SIDE / max(m.shape)
    if s < 1: m = cv2.resize(m, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    h, w = (v // GRID * GRID for v in m.shape[:2]); return m[:h, :w].copy() if min(h, w) >= 256 else None


def finish(m):
    """Grey, as every page before the line cutter. For BOTH sides."""
    return cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)


def save(f, g):
    """All or nothing: a stop in the middle leaves no half picture under the real name."""
    f.parent.mkdir(parents=True, exist_ok=True); t = f.with_suffix(".part"); t.write_bytes(cv2.imencode(".png", g)[1].tobytes()); os.replace(t, f)


def to_net(m):
    return (cv2.cvtColor(m, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None]


def from_net(x):
    return cv2.cvtColor(np.clip(np.round((x[0].transpose(1, 2, 0) + 1) * 127.5), 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


class Decoder:
    """Encode and decode, nothing else. The middle of the hidden distribution is taken (mode), so that a copy can be repeated exactly."""

    def __init__(self, which, weights=None, tile=512, device="cuda", net=None):
        self.which, self.net, self.device = which, None, device
        if which == "none": return
        import torch
        if net is None:
            import diffusers
            net = getattr(diffusers, CLASS[which]).from_pretrained(str(weights), torch_dtype=torch.float32, local_files_only=True)
        self.torch, self.net = torch, net.eval().requires_grad_(False).to(device)
        if tile:
            if which == "qwen": net.enable_tiling(tile, tile, tile * 3 // 4, tile * 3 // 4)
            else: net.enable_tiling(); net.tile_sample_min_size = tile; net.tile_latent_min_size = tile // 2 ** (len(net.config.block_out_channels) - 1)      # the default is 1,024: too much for 6 GB

    def __call__(self, m):
        x = to_net(m)
        if self.net is None: return from_net(x)
        with self.torch.no_grad():
            x = self.torch.from_numpy(x).to(self.device); x = x[:, :, None] if self.which == "qwen" else x                  # Qwen's decoder is made for film: one frame
            y = self.net.decode(self.net.encode(x).latent_dist.mode()).sample; y = y[:, :, 0] if self.which == "qwen" else y
        if y.shape[-2:] != (m.shape[0], m.shape[1]): raise RuntimeError(f"the decoder changed the size: {tuple(y.shape)}")
        if not self.torch.isfinite(y).all(): raise RuntimeError("the decoder gave numbers that are not finite")
        return from_net(y.float().cpu().numpy())


def settings(o):
    """What a copy depends on. Copies made with other settings must not be mixed in one folder."""
    d = {"decoder": o.decoder, "side": SIDE, "grid": GRID, "tile": o.tile, "class": CLASS.get(o.decoder)}
    if o.weights: d["weights"] = {f.name: [f.stat().st_size, hashlib.sha256(f.open("rb").read(1 << 22)).hexdigest()[:16]] for f in sorted(Path(o.weights).glob("*")) if f.suffix in (".safetensors", ".json", ".bin")}
    return d


def copies(o, dec=None):
    out, ps, s = Path(o.out), pages(o.pages), settings(o); f = out / f"{o.decoder}.json"; out.mkdir(parents=True, exist_ok=True)
    if f.exists() and json.loads(f.read_text()) != json.loads(json.dumps(s)): raise SystemExit(f"{f} says that this folder was made with other settings; use a new folder")
    f.write_text(json.dumps(s, indent=1)); n = {"done before": 0, "made": 0, "not usable": 0}; t = time.time()
    for i, p in enumerate(ps):
        a, b = out / "human" / f"{name(p)}.png", out / o.decoder / f"{name(p)}.png"
        if a.exists() and b.exists(): n["done before"] += 1; continue
        m = prepare(p)
        if m is None: n["not usable"] += 1; continue
        dec = dec or Decoder(o.decoder, o.weights, o.tile, o.device); c = finish(dec(m)); save(b, c); save(a, finish(m)); n["made"] += 1                  # the human side last: a pair is there or not
        if n["made"] % 20 == 1: print(f"{i + 1} of {len(ps)}, {(time.time() - t) / n['made']:.1f} s a page", flush=True)
    print(n); return n


def views(g, seed, k):
    """The page as it is, then k - 1 times as sent by chat: today's way (V11 to V17). The same seed gives page and copy the same treatment."""
    from v10_build import recapture
    return [g] + [recapture(g, random.Random(f"{seed}-{v}")) for v in range(1, k)]


def line_pairs(a, b, seed, k=3, per=8, soft=0., count=None):
    """[(view, line of the page, line of its copy)], cut at exactly the same places, so that number, place and size of the lines say nothing and nothing is resized
    on one side only. The places are looked for on the page or on the copy, by the toss of a coin: neither side always gets the better fitting cut.
    soft: the HUMAN page is first blurred by 0 to soft pixels, at random. Without it a reader of copies becomes a blur meter (docs/v18_trace_plan.md)."""
    from hwsd.preprocess.pipeline import page_lines
    out, n = [], count if count is not None else {}; s = random.Random(f"{seed}-soft").uniform(0, soft); a = cv2.GaussianBlur(a, (0, 0), s) if s > .05 else a; add = lambda what, m=1: n.__setitem__(what, n.get(what, 0) + m)
    for v, (x, y) in enumerate(zip(views(a, seed, k), views(b, seed, k))):
        r = random.Random(f"{seed}-{v}-lines"); on_copy = r.random() < .5; at = {}; L = page_lines(y if on_copy else x, rescue=True, twin=x if on_copy else y, twins=at); P = [(at[id(l)], l) if on_copy else (l, at[id(l)]) for l in L]
        add("views"); add("views without a line", not P); add("pairs", len(P)); add("pairs of different size", sum(p.shape != q.shape for p, q in P)); out += [(v, *z) for z in r.sample(P, min(per, len(P)))]
    return out


def lines(o):
    sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]; out, src, n = Path(o.lines), Path(o.out), {"pages": 0, "pairs written": 0}
    for f in sorted((src / o.decoder).glob("*.png")):
        if not (src / "human" / f.name).exists(): continue
        L = line_pairs(cv2.imread(str(src / "human" / f.name), 0), cv2.imread(str(f), 0), f.stem, o.copies, o.per, o.soft, n); n["pages"] += 1; n["pairs written"] += len(L)
        for j, (v, a, b) in enumerate(L): save(out / f"human for {o.decoder}" / f"{f.stem}_{v}_{j:02d}.png", a); save(out / o.decoder / f"{f.stem}_{v}_{j:02d}.png", b)          # which pairs are left depends on the decoder
    (out / f"{o.decoder}.json").write_text(json.dumps(n | {"soft": o.soft}, indent=1)) if n["pages"] else None; print(json.dumps(n)); return n


def seams(o):
    """Largest and mean difference between a copy made in tiles and one made whole. Seams would be a sign that no real AI picture has."""
    whole, cut, r = Decoder(o.decoder, o.weights, 0, "cpu"), Decoder(o.decoder, o.weights, o.tile, "cpu"), []
    for p in pages(o.pages)[:3]: m = prepare(p); d = np.abs(finish(whole(m)).astype(int) - finish(cut(m))); r.append((round(float(d.mean()), 3), int(d.max()))); print("mean and largest difference in grey levels", r[-1], flush=True)
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="what", required=True)
    for w in ("copies", "seams", "lines"):
        q = sub.add_parser(w)
        if w != "lines": q.add_argument("pages")
        if w != "seams": q.add_argument("out")
        q.add_argument("decoder", choices=["none", *CLASS] if w != "lines" else None)
        if w == "lines": q.add_argument("lines"); q.add_argument("--copies", type=int, default=3); q.add_argument("--per", type=int, default=8); q.add_argument("--soft", type=float, default=1.2, help="blur of the human side, 0 to this many pixels; 0 = off")
        else: q.add_argument("--weights"); q.add_argument("--tile", type=int, default=512); q.add_argument("--device", default="cuda")
    o = ap.parse_args(argv)
    if o.what != "lines" and o.decoder != "none" and not o.weights: ap.error("--weights: the vae folder of the tool")
    return {"copies": copies, "lines": lines, "seams": seams}[o.what](o)


if __name__ == "__main__":
    main()
