"""Pages with drawn binding or punched holes, for Task F. Returns the page and a mask of the holes."""
import cv2
import numpy as np

KINDS = ["round spiral", "square spiral", "slots", "two holes", "four holes", "torn spiral"]


def with_holes(gray, kind, seed=0, dpi=300):
    r = np.random.default_rng(seed); h, w = gray.shape; mm = dpi / 25.4; desk = r.uniform(15, 95); mask = np.zeros((h, w), np.uint8); left = r.random() < .75; pos = []
    x = r.uniform(5, 9) * mm; tilt = np.tan(np.radians(r.uniform(-2, 2)))
    if kind in ("round spiral", "square spiral", "slots", "torn spiral"):
        pitch = r.choice([8.47, 12.7]) * mm if kind != "slots" else 8.47 * mm; y = r.uniform(4, 12) * mm; sx, sy = {"round spiral": (4, 4), "torn spiral": (4, 4), "square spiral": (4, 4), "slots": (6, 3)}[kind]
        while y < h - 5 * mm: pos.append((x, y, sx * mm, sy * mm)); y += pitch
        if kind == "torn spiral": pos = [p for p in pos if r.random() > .15]
    else: n = 2 if kind == "two holes" else 4; pos = [(1.3 * x, h / 2 + (i - (n - 1) / 2) * 80 * mm, 6 * mm, 6 * mm) for i in range(n)]
    out = gray.astype(np.float32)
    for x0, y, sx, sy in pos:
        cx = x0 + tilt * (y - h / 2); cx = cx if left else w - cx
        a, b = int(max(cx - sx, 0)), int(max(y - sy, 0)); q = np.zeros((int(2 * sy) + 2, int(2 * sx) + 2), np.uint8); c = (int(round(cx)) - a, int(round(y)) - b)
        if kind in ("square spiral", "slots"): cv2.rectangle(q, (int(c[0] - sx / 2), int(c[1] - sy / 2)), (int(c[0] + sx / 2), int(c[1] + sy / 2)), 255, -1)
        else: cv2.ellipse(q, c, (int(sx / 2), int(sy / 2)), 0, 0, 360, 255, -1)
        if kind == "torn spiral" and r.random() < .3: q[:, :c[0]] = np.roll(q[:, :c[0]], int(r.integers(-3, 4)), 0)
        part = mask[b:b + q.shape[0], a:a + q.shape[1]]; np.maximum(part, q[:part.shape[0], :part.shape[1]], out=part)
    soft = cv2.GaussianBlur(mask, (0, 0), 1.2).astype(np.float32) / 255; shade = desk + r.normal(0, 6, (h // 40 + 1, w // 40 + 1)).astype(np.float32)
    out = out * (1 - soft) + cv2.resize(shade, (w, h)) * soft
    return np.clip(out, 0, 255).astype(np.uint8), mask
