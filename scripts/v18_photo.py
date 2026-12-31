"""Task I: photograph a page with a phone. For real AND AI pages, with the same odds; the function is not told the class.

    from v18_photo import photo
    out = photo(page, np.random.default_rng(seed))          # grey in, grey out; BGR in, BGR out (uint8)
    out, how = photo(page, rng, tell=True)

Page: detail cut to an 800 to 1,024 pixel picture first, exactly as in v18_degrade.py. Then: lying on a desk or held by a thumb, border visible
(60%) or not, perspective, turned by up to 5 degrees, curled or folded paper with its shading, uneven light and a shadow, focus blur or
shake, sensor noise, the phone's own smoothing and sharpening, tint, 1,000 to 2,000 pixels, JPEG 40 to 95.
All desks and hands are drawn here by formula. No picture from anywhere else is used, so there are no sources or licences to list."""
import cv2
import numpy as np

DESKS = ["plain", "wood", "cloth", "speckled", "tiles"]


def draw(rng):
    """All random choices; always the same number of them in the same order."""
    u = rng.random(40); c = lambda i, a, b: float(a + (b - a) * u[i])
    return {"detail": int(c(0, 800, 1024)), "size": int(c(1, 1000, 2000)), "jpeg": int(c(2, 40, 95)), "border": bool(u[3] < .6), "fill": c(4, .74, .96), "over": c(5, 1.02, 1.12), "turn": c(6, -5, 5), "persp": [c(7 + k, -.035, .035) for k in range(8)], "shift": [c(15, -.5, .5), c(16, -.5, .5)],
            "curl": c(17, 0, .012) if u[18] < .5 else 0., "curl_waves": c(19, .5, 1.6), "curl_phase": c(20, 0, 6.28), "curl_up": bool(u[21] < .5), "fold": 0 if u[22] > .25 else 1 + int(u[23] * 2), "desk": DESKS[int(u[24] * 5)], "desk_level": c(25, 40, 215), "thumb": bool(u[26] < .2), "thumb_side": int(u[27] * 3), "thumb_at": c(28, .25, .8), "skin": c(29, 60, 205),
            "light": c(30, 0, .5), "light_angle": c(31, 0, 6.28), "shadow": bool(u[32] < .25), "shadow_at": c(33, .2, .8), "blur": 0. if u[34] < .3 else 3 * float(u[35]) ** 1.5, "shake": 9 * float(u[35]) if u[34] < .15 else 0., "noise": 6 * float(u[36]) ** 1.5, "smooth": c(37, 0, 1), "sharp": 1.6 * float(u[38]) ** 1.5, "tint": c(39, -1, 1)}


def desk(p, h, w, r):
    """A table top, grey, drawn at a quarter of the size. r: its own random numbers, so that p stays the same for every picture."""
    a, b = h // 4 + 1, w // 4 + 1; z = r.standard_normal((a, b), np.float32); lv = p["desk_level"]; k = p["desk"]
    if k == "wood": t = cv2.GaussianBlur(z, (0, 0), sigmaX=max(8, b / 12), sigmaY=1.1); t = t / t.std() * 9 + 10 * np.sin(np.arange(a)[:, None] / a * 6.28 * 3 + cv2.GaussianBlur(z, (0, 0), 25) * 60).astype(np.float32)
    elif k == "cloth": t = 5 * (np.sin(np.arange(a) * 1.9)[:, None] + np.sin(np.arange(b) * 1.9)[None]).astype(np.float32) + z * 4
    elif k == "speckled": t = cv2.GaussianBlur(z, (0, 0), 1.2); t = t / t.std() * 14
    elif k == "tiles": n = max(20, b // 5); t = -28. * ((np.arange(a)[:, None] % n < 2) | (np.arange(b)[None] % n < 2)) + z * 3
    else: t = cv2.GaussianBlur(z, (0, 0), 20); t = t / t.std() * 4
    return cv2.resize(np.clip(lv + t, 0, 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)


def photo(page, rng, tell=False):
    if page.dtype != np.uint8 or page.ndim not in (2, 3): raise ValueError("expected a uint8 page, grey or BGR")
    p = draw(rng); r = np.random.default_rng(rng.integers(2 ** 63)); colour = page.ndim == 3
    s = p["detail"] / max(page.shape[:2]); g = cv2.resize(page, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else page; ph, pw = g.shape[:2]
    # the picture and where the page lies in it
    k = p["size"] / max(ph, pw); H, W = int(round(ph * k)), int(round(pw * k)); f = p["fill"] if p["border"] else p["over"]; free = (1 - f) / 2 if p["border"] else 0; a = np.radians(p["turn"] if p["border"] else p["turn"] * .3); q = np.float32([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
    q = (q + np.float32(p["persp"]).reshape(4, 2) * (1 if p["border"] else .4)) * f * [W, H]; q = q @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + [W * (.5 + free * p["shift"][0]), H * (.5 + free * p["shift"][1])]
    back = cv2.getPerspectiveTransform(q.astype(np.float32), np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]))
    y, x = np.mgrid[0:H - 1:49j, 0:W - 1:49j]; d = back[2, 0] * x + back[2, 1] * y + back[2, 2]; u, v = (back[0, 0] * x + back[0, 1] * y + back[0, 2]) / d, (back[1, 0] * x + back[1, 1] * y + back[1, 2]) / d
    # paper that does not lie flat: a wave across or down the page, a fold in the middle or in thirds
    t = u if p["curl_up"] else v; wave = p["curl"] * np.sin(6.283 * p["curl_waves"] * t + p["curl_phase"]); tone = 1 + 9 * p["curl"] * np.cos(6.283 * p["curl_waves"] * t + p["curl_phase"]); u2, v2 = (u, v + wave) if p["curl_up"] else (u + wave, v)
    big = lambda m: cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR); mx, my = big(u2 * pw - .5), big(v2 * ph - .5)
    blank = tuple(float(z) for z in np.atleast_1d(np.percentile(g[::8, ::8].reshape(-1, 3 if colour else 1), 80, axis=0)))          # beyond the page: empty paper, no smeared edge
    paper = cv2.remap(g, mx, my, cv2.INTER_CUBIC if k > 1 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=blank)
    fv = big(v)
    for i in range(p["fold"]): z = (fv - (i + 1) / (p["fold"] + 1)) * 60; tone_f = 1 - .16 * np.exp(-z * z) + .05 * np.tanh(z) * np.exp(-abs(z) / 6); paper = cv2.multiply(paper, cv2.merge([tone_f] * 3) if colour else tone_f, scale=1, dtype=cv2.CV_8U)
    # the lamp
    c, s_ = np.cos(p["light_angle"]), np.sin(p["light_angle"]); yy, xx = np.mgrid[0:1:49j, 0:1:49j]; l = c * (xx - .5) + s_ * (yy - .5); lamp = 1 - p["light"] * (l - l.min()) / np.ptp(l)
    if p["shadow"]: lamp = lamp * (1 - .3 / (1 + np.exp(-(-s_ * (xx - .5) + c * (yy - .5) + .5 - p["shadow_at"]) * 22)))
    tone8 = cv2.resize(np.clip(lamp * tone * 200, 0, 255).astype(np.uint8), (W, H)); lamp8 = cv2.resize(np.clip(lamp * 200, 0, 255).astype(np.uint8), (W, H)); c3 = (lambda m: cv2.merge([m] * 3)) if colour else (lambda m: m)
    paper = cv2.multiply(paper, c3(tone8), scale=1 / 200)
    if p["border"]:
        on = cv2.remap(np.full((ph, pw), 255, np.uint8), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0); e = max(3, W // 160); under = cv2.resize(cv2.GaussianBlur(cv2.resize(on, (W // 4, H // 4)), (0, 0), max(1, e / 2)), (W, H)); table = desk(p, H, W, r)
        table = cv2.multiply(table, cv2.LUT(under, (255 - .45 * np.arange(256)).astype(np.uint8)), scale=1 / 255); table = cv2.multiply(table, lamp8, scale=1 / 200)
        if colour: b = p["desk_level"] / 255; table = cv2.merge([cv2.convertScaleAbs(table, alpha=.72 + .25 * b), cv2.convertScaleAbs(table, alpha=.9), table])
        m = c3(on); paper = cv2.add(cv2.multiply(paper, m, scale=1 / 255), cv2.multiply(c3(table) if table.ndim == 2 else table, 255 - m, scale=1 / 255))
    if p["thumb"]:                                             # a thumb over the lower or side edge of the page
        i = p["thumb_side"]; A, B = q[[3, 0, 1][i]], q[[2, 3, 2][i]]; o = A + (B - A) * p["thumb_at"]; inw = q.mean(0) - o; inw = inw / np.linalg.norm(inw); L = .07 * W; m = np.zeros((H, W), np.uint8); cv2.ellipse(m, tuple(int(z) for z in o - inw * L * .7), (int(L * 1.7), int(L * .62)), float(np.degrees(np.arctan2(inw[1], inw[0]))), 0, 360, 255, -1); m = cv2.GaussianBlur(m, (0, 0), max(1, W / 500))
        skin = cv2.multiply(np.full((H, W), int(p["skin"]), np.uint8), lamp8, scale=1 / 200); skin = cv2.merge([cv2.convertScaleAbs(skin, alpha=.62), cv2.convertScaleAbs(skin, alpha=.78), skin]) if colour else skin; paper = cv2.add(cv2.multiply(paper, c3(255 - m), scale=1 / 255), cv2.multiply(skin, c3(m), scale=1 / 255))
    # the camera. Blur in pixels of a 300 dpi page (3,300 long)
    px = max(H, W) / 3300
    if p["blur"] * px > .2: paper = cv2.GaussianBlur(paper, (0, 0), p["blur"] * px)
    if p["shake"] * px > .8:
        n = int(np.ceil(p["shake"] * px)) + 3 | 1; kk, th = np.zeros((n, n), np.float32), p["curl_phase"]
        for t_ in np.linspace(-.5, .5, 31) * p["shake"] * px: X, Y = n // 2 + t_ * np.cos(th), n // 2 + t_ * np.sin(th); kk[int(round(Y)), int(round(X))] += 1
        paper = cv2.filter2D(paper, -1, kk / kk.sum(), borderType=cv2.BORDER_REPLICATE)
    if p["noise"] > .4:
        from v18_degrade import Z
        z = np.clip((np.arange(256) - 128.) / 32 * p["noise"] + 128, 0, 255).astype(np.uint8); paper = cv2.addWeighted(paper, 1, cv2.LUT(np.frombuffer(r.bytes(paper.size), np.uint8).reshape(paper.shape), z[Z]), 1, -128)
    if p["smooth"] > .5: paper = cv2.addWeighted(paper, 2 - 2 * p["smooth"], cv2.medianBlur(paper, 3), 2 * p["smooth"] - 1, 0)
    if p["sharp"] > .1: paper = cv2.addWeighted(paper, 1 + p["sharp"], cv2.GaussianBlur(paper, (0, 0), 1.3), -p["sharp"], 0)
    if colour: b = 1 + .1 * p["tint"]; paper = cv2.merge([cv2.convertScaleAbs(ch, alpha=v_) for ch, v_ in zip(cv2.split(paper), (min(1, 1 / b), .98, min(1, b)))])
    out = cv2.imdecode(cv2.imencode(".jpg", paper, [cv2.IMWRITE_JPEG_QUALITY, p["jpeg"]])[1], cv2.IMREAD_COLOR if colour else cv2.IMREAD_GRAYSCALE); return (out, {**p, "corners": q.tolist()}) if tell else out          # corners: where the page lies in the photo, before curl
