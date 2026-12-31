"""Task G: the same picture conditions for real and AI pages in V18 training.

    from v18_degrade import degrade
    out = degrade(gray, np.random.default_rng(seed))            # uint8 grey page in, uint8 grey page out
    out, how = degrade(gray, rng, tell=True)                    # also what was drawn

The function is not told the class, and what it draws never depends on the picture. Every page takes the same path:
  1. detail is cut to that of a picture 800 to 1,024 pixels long. A 300 dpi scan holds far more than an AI picture, and
     that alone tells them apart (V18_source_test2.txt). Give it pages of at least 1,024 pixels: smaller ones keep a trace.
  2. blur, out of focus (0 to 3 pixels) or camera shake (up to 9 pixels), in pixels of a 300 dpi page as in the blur studies
  3. output size 1,000 to 2,000 pixels, uneven light, contrast and colour of a phone, sensor noise, JPEG 40 to 95
15% of the pages get only steps 1 and 3's size and JPEG. colour=True returns BGR with a phone's tint."""
import cv2
import numpy as np

FULL = 3300                                                    # long side of a 300 dpi letter page
Z = np.clip(np.round(np.array([-3.2, *np.interp((np.arange(1, 255) + .5) / 256, *(lambda x: (np.cumsum(np.exp(-x * x / 2)) / np.exp(-x * x / 2).sum(), x))(np.linspace(-4, 4, 4001))), 3.2]) * 32) + 128, 0, 255).astype(np.uint8)


def draw(rng):
    """All random choices, always the same number of them in the same order."""
    u = rng.random(16); plain = u[0] < .15; shake = u[1] < .3
    return {"plain": bool(plain), "detail": int(800 + 224 * u[2]), "size": int(1000 + 1000 * u[3]), "jpeg": int(40 + 55 * u[4]), "blur": 0. if plain or shake else 3 * float(u[5]) ** 1.5, "shake": 9 * float(u[6]) if shake and not plain else 0.,
            "angle": 180 * float(u[7]), "light": 0. if plain else .55 * float(u[8]), "light_angle": 6.283 * float(u[9]), "shadow": bool(u[10] < .25 and not plain), "shadow_at": .2 + .6 * float(u[11]), "gamma": 1. if plain else .75 + .6 * float(u[12]),
            "paper": 1. if plain else .7 + .3 * float(u[13]), "noise": 0. if plain else 7 * float(u[14]) ** 1.5, "tint": 0. if plain else 2 * float(u[15]) - 1}


STRONGEST = {"plain": False, "detail": 800, "size": 1000, "jpeg": 40, "blur": 3., "shake": 0., "angle": 45., "light": .55, "light_angle": .8, "shadow": True, "shadow_at": .5, "gamma": 1.35, "paper": .7, "noise": 7., "tint": 1.}


def light_field(p):
    y, x = np.mgrid[0:1:24j, 0:1:24j]; c, s = np.cos(p["light_angle"]), np.sin(p["light_angle"]); t = c * (x - .5) + s * (y - .5); f = 1 - p["light"] * (t - t.min()) / max(np.ptp(t), 1e-6)
    if p["shadow"]: f = f * (1 - .3 / (1 + np.exp(-(-s * (x - .5) + c * (y - .5) + .5 - p["shadow_at"]) * 25)))
    return (f * 255).astype(np.uint8)


def apply(gray, p, rng, colour=False):
    long = max(gray.shape); s = p["detail"] / long; g = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else gray
    px = max(g.shape) / FULL                                   # one pixel of a 300 dpi page, in this picture
    if p["blur"] * px > .15: g = cv2.GaussianBlur(g, (0, 0), p["blur"] * px)
    if p["shake"] * px > .8:
        n, a, k = p["shake"] * px, np.radians(p["angle"]), np.zeros((9, 9), np.float32)
        for t in np.linspace(-n / 2, n / 2, 25):               # a line of light, spread over the nearest pixels
            x, y = 4 + t * np.cos(a), 4 + t * np.sin(a); i, j = int(x), int(y); fx, fy = x - i, y - j; k[j, i] += (1 - fx) * (1 - fy); k[j, i + 1] += fx * (1 - fy); k[j + 1, i] += (1 - fx) * fy; k[j + 1, i + 1] += fx * fy
        g = cv2.filter2D(g, -1, k / k.sum(), borderType=cv2.BORDER_REPLICATE)
    s = p["size"] / max(g.shape); g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA); h, w = g.shape
    if not p["plain"]:
        g = cv2.LUT(g, np.clip(255 * p["paper"] * (np.arange(256) / 255) ** p["gamma"], 0, 255).astype(np.uint8))
        g = cv2.multiply(g, cv2.resize(light_field(p), (w, h), interpolation=cv2.INTER_LINEAR), scale=1 / 255)
        if p["noise"] > .3:
            z = np.clip((np.arange(256) - 128.) / 32 * p["noise"] + 128, 0, 255).astype(np.uint8); g = cv2.addWeighted(g, 1, cv2.LUT(np.frombuffer(rng.bytes(h * w), np.uint8).reshape(h, w), z[Z]), 1, -128)
    if colour: b = 1 + .12 * p["tint"]; g = cv2.merge([cv2.convertScaleAbs(g, alpha=min(1, 1 / b)), cv2.convertScaleAbs(g, alpha=.98), cv2.convertScaleAbs(g, alpha=min(1, b))]) if not p["plain"] else cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    return cv2.imdecode(cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, p["jpeg"]])[1], cv2.IMREAD_COLOR if colour else cv2.IMREAD_GRAYSCALE)


def degrade(gray, rng, tell=False, colour=False):
    if gray.ndim != 2 or gray.dtype != np.uint8: raise ValueError("expected a grey uint8 page")
    p = draw(rng); out = apply(gray, p, rng, colour); return (out, p) if tell else out
