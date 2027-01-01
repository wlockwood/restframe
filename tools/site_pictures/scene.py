"""The drawn scene that the site's example pictures are made from, and a
simulated camera that films it. Nothing here is real footage.

The scene is painted on the inside of a cylinder, so a turning camera sees it
with the perspective a real one would.
"""
import math
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

W, H = 960, 540  # a filmed frame
FOCAL = 840.0  # in frame pixels
DENSITY = 1260.0  # scene pixels per radian
TW, TH = 3400, 1340
HORIZON = 600
SS = 2  # the scene is drawn this much larger, then shrunk


def _noise(rng, size, cells):
    small = Image.fromarray((rng.random((cells[1], cells[0])) * 255).astype(np.uint8))
    return np.asarray(small.resize(size, Image.BICUBIC), dtype=np.float32) / 255 - 0.5


def _ridge(x, parts):
    return sum(a * math.sin(x * f + p) for a, f, p in parts)


def _wheel(d, x, y, r, width, color):
    d.ellipse((x - r, y - r, x + r, y + r), outline=color, width=width)
    for k in range(3):
        a = k * math.pi / 3 + 0.3
        d.line((x - r * math.cos(a), y - r * math.sin(a), x + r * math.cos(a), y + r * math.sin(a)), fill=color, width=1)


def background(lighthouse=True):
    """The still scene, as an RGB array."""
    rnd = random.Random(4)
    rng = np.random.default_rng(4)
    w, h, hz = TW * SS, TH * SS, HORIZON * SS
    t = np.linspace(0, 1, hz)[:, None, None] ** 1.3
    sky = np.array([64, 112, 168]) * (1 - t) + np.array([240, 196, 160]) * t
    arr = np.zeros((h, w, 3), np.float32)
    arr[:hz] = sky
    arr[hz:] = (58, 92, 66)
    cloud = _noise(rng, (w, hz), (26, 9)) + 0.5 * _noise(rng, (w, hz), (70, 24)) + 0.25 * _noise(rng, (w, hz), (180, 70))
    cover = np.clip((cloud - 0.10) * 3.2, 0, 0.85)[..., None] * (1 - t * 0.3)
    arr[:hz] = arr[:hz] * (1 - cover) + np.array([250, 244, 238]) * cover
    img = Image.fromarray(arr.astype(np.uint8))
    d = ImageDraw.Draw(img)

    def s(*v):
        return tuple(round(a * SS) for a in v)

    def land(parts, base, color, bottom=TH):
        pts = [(x * SS, (base - _ridge(x, parts)) * SS) for x in range(0, TW + 8, 8)]
        d.polygon(pts + [(w, bottom * SS), (0, bottom * SS)], fill=color)
        return lambda x: base - _ridge(x, parts)

    far = land([(46, 0.0045, 0.3), (24, 0.013, 1.0), (9, 0.041, 2.0)], HORIZON - 88, (126, 138, 166))
    for _ in range(420):  # snow and rock on the mountains
        x = rnd.uniform(0, TW)
        y = far(x) + rnd.uniform(3, 80) ** 1.0
        c = rnd.choice([(226, 230, 238), (98, 110, 138), (150, 160, 184)])
        n = rnd.uniform(5, 20)
        d.polygon(s(x, y, x + n, y + n * 0.9, x - n * 0.4, y + n * 1.1), fill=c)
    land([(18, 0.006, 2.0), (9, 0.019, 0.0)], HORIZON - 34, (86, 116, 112))
    d.rectangle(s(1930, HORIZON - 30, TW, HORIZON + 70), fill=(62, 122, 146))  # the sea
    for _ in range(420):
        x, y = rnd.uniform(1940, TW), rnd.uniform(HORIZON - 26, HORIZON + 62)
        n = rnd.uniform(8, 34)
        d.line(s(x, y, x + n, y), fill=rnd.choice([(150, 196, 204), (40, 92, 116), (206, 226, 226)]), width=3)
    near = land([(26, 0.0038, 1.4), (11, 0.012, 0.2)], HORIZON + 34, (92, 138, 78))
    for _ in range(2600):  # tufts of grass
        x = rnd.uniform(0, TW)
        y = rnd.uniform(near(x) + 5, HORIZON + 230)
        n = rnd.uniform(4, 11)
        d.line(s(x, y, x + rnd.uniform(-4, 4), y - n), fill=rnd.choice([(62, 106, 58), (132, 168, 92), (74, 118, 66), (170, 186, 104)]), width=4)

    def house(x, y, n, wall, roof):
        d.rectangle(s(x, y - n, x + n * 1.5, y), fill=wall)
        d.polygon(s(x - n * 0.14, y - n, x + n * 0.75, y - n * 1.72, x + n * 1.64, y - n), fill=roof)
        for k in range(5):
            f = k / 5
            d.line(s(x - n * 0.14 + f * n * 0.89, y - n - f * n * 0.72, x + n * 1.64 - f * n * 0.89, y - n - f * n * 0.72), fill=tuple(int(c * 0.78) for c in roof), width=3)
        for wx in (0.2, 1.0):
            d.rectangle(s(x + n * wx, y - n * 0.74, x + n * (wx + 0.3), y - n * 0.4), fill=(56, 74, 96), outline=(250, 246, 236), width=4)
        d.rectangle(s(x + n * 0.62, y - n * 0.62, x + n * 0.88, y), fill=(112, 66, 48))

    def tree(x, y, n):
        d.rectangle(s(x - n * 0.06, y - n * 0.5, x + n * 0.06, y), fill=(92, 66, 46))
        if rnd.random() < 0.5:
            for k in range(4):
                top, half = y - n * (1.25 - k * 0.24), n * (0.16 + k * 0.08)
                d.polygon(s(x, top, x - half, top + n * 0.36, x + half, top + n * 0.36), fill=(34 + k * 9, 82 + k * 9, 62 + k * 4))
        else:
            for _ in range(34):
                a, r = rnd.uniform(0, 6.28), n * 0.34 * math.sqrt(rnd.random())
                cx, cy, q = x + r * math.cos(a), y - n * 0.78 + r * math.sin(a), n * rnd.uniform(0.06, 0.15)
                d.ellipse(s(cx - q, cy - q, cx + q, cy + q), fill=rnd.choice([(46, 98, 54), (66, 122, 62), (92, 146, 72), (38, 82, 50)]))

    for x in sorted(rnd.uniform(0, 2040) for _ in range(34)):
        tree(x, near(x) + rnd.uniform(2, 20), rnd.uniform(44, 86))
    for x, n, wall, roof in [(300, 66, (232, 214, 184), (156, 70, 54)), (520, 54, (206, 218, 222), (82, 92, 118)),
                             (1010, 74, (240, 226, 196), (168, 84, 50)), (1180, 58, (222, 190, 166), (110, 64, 60)),
                             (1660, 64, (236, 232, 220), (70, 98, 110)), (2280, 62, (238, 214, 190), (150, 62, 52))]:
        house(x, near(x) + 46, n, wall, roof)
    if lighthouse:
        x, y = 1930, near(1930) + 40
        d.polygon(s(x - 34, y, x - 21, y - 268, x + 21, y - 268, x + 34, y), fill=(240, 234, 222))
        for a, b in ((0.18, 0.36), (0.54, 0.72)):
            lo, hi = 34 - 13 * a, 34 - 13 * b
            d.polygon(s(x - lo, y - 268 * a, x - hi, y - 268 * b, x + hi, y - 268 * b, x + lo, y - 268 * a), fill=(186, 70, 58))
        d.rectangle(s(x - 30, y - 278, x + 30, y - 266), fill=(70, 66, 74))
        d.rectangle(s(x - 16, y - 312, x + 16, y - 278), fill=(255, 220, 128), outline=(70, 66, 74), width=5)
        d.polygon(s(x - 24, y - 312, x, y - 342, x + 24, y - 312), fill=(126, 48, 42))
        for k in range(3):
            d.rectangle(s(x - 5, y - 60 - 84 * k, x + 5, y - 44 - 84 * k), fill=(56, 74, 96))
    for x in range(40, TW, 84):  # a fence along the road
        y = HORIZON + 196 + 5 * math.sin(x * 0.006)
        y2 = HORIZON + 196 + 5 * math.sin((x + 84) * 0.006)
        for dy in (-34, -18):
            d.line(s(x, y + dy, x + 84, y2 + dy), fill=(214, 200, 176), width=8)
        d.rectangle(s(x - 4, y - 44, x + 4, y + 4), fill=(190, 172, 146))
    road = [(x * SS, (HORIZON + 226 + 6 * math.sin(x * 0.004)) * SS) for x in range(0, TW + 20, 20)]
    edge = [(x, y + 132 * SS) for x, y in road]
    d.polygon(road + edge[::-1], fill=(112, 108, 108))
    for x in range(0, TW, 130):
        y = HORIZON + 290 + 6 * math.sin(x * 0.004)
        d.polygon(s(x, y, x + 64, y, x + 64, y + 7, x, y + 7), fill=(238, 228, 196))
    for _ in range(1500):  # gravel
        x, y = rnd.uniform(0, TW), HORIZON + rnd.uniform(236, 352)
        n = rnd.uniform(1.5, 4)
        d.ellipse(s(x, y, x + n * 1.6, y + n), fill=rnd.choice([(86, 82, 84), (146, 142, 138), (98, 94, 92)]))
    lower = HORIZON + 360
    d.rectangle(s(0, lower, TW, TH), fill=(64, 108, 62))
    for _ in range(3600):
        x, y = rnd.uniform(0, TW), rnd.uniform(lower, TH)
        n = rnd.uniform(8, 22)
        d.line(s(x, y, x + rnd.uniform(-7, 7), y - n), fill=rnd.choice([(44, 84, 48), (96, 144, 74), (52, 96, 54), (136, 166, 84)]), width=5)
    for _ in range(420):
        x, y = rnd.uniform(0, TW), rnd.uniform(lower + 6, TH)
        n = rnd.uniform(3, 6)
        d.ellipse(s(x - n, y - n, x + n, y + n), fill=rnd.choice([(244, 214, 92), (236, 236, 244), (214, 98, 110)]))
    small = np.asarray(img.resize((TW, TH), Image.LANCZOS), np.float32)
    grain = (_noise(rng, (TW, TH), (TW // 3, TH // 3)) * 14 + _noise(rng, (TW, TH), (TW // 11, TH // 11)) * 12)[..., None]
    return np.clip(small + grain, 0, 255)


def cyclist(size, turn):
    """A cyclist as an RGBA picture `size` pixels high. `turn` moves the pedals."""
    n = size * 2
    img = Image.new("RGBA", (round(n * 1.15), n))
    d = ImageDraw.Draw(img)
    u = n / 200
    dark, red, skin, blue = (26, 26, 34, 255), (214, 58, 44, 255), (226, 176, 140, 255), (40, 62, 120, 255)

    def p(*v):
        return tuple(a * u for a in v)

    for x in (48, 176):
        _wheel(d, x * u, 156 * u, 38 * u, round(6 * u), dark)
    for seg in ((48, 156, 84, 104), (84, 104, 150, 104), (84, 104, 108, 156), (48, 156, 108, 156), (108, 156, 150, 104), (176, 156, 150, 90), (150, 90, 166, 84)):
        d.line(p(*seg), fill=(244, 196, 60, 255), width=round(6 * u))
    d.line(p(72, 98, 96, 98), fill=dark, width=round(8 * u))
    hip = (86, 94)
    for phase, color in ((math.pi, (30, 46, 92, 255)), (0, blue)):
        a = turn + phase
        foot = (108 + 15 * math.cos(a), 156 + 15 * math.sin(a))
        mx, my = (hip[0] + foot[0]) / 2, (hip[1] + foot[1]) / 2
        knee = (mx + 24, my - 8)
        d.line(p(*hip, *knee), fill=color, width=round(15 * u))
        d.line(p(*knee, *foot), fill=color, width=round(11 * u))
        d.line(p(foot[0] - 5, foot[1] + 3, foot[0] + 12, foot[1] + 3), fill=dark, width=round(7 * u))
    d.line(p(86, 92, 122, 46), fill=red, width=round(28 * u))
    d.line(p(120, 54, 142, 78, 164, 84), fill=red, width=round(10 * u), joint="curve")
    d.ellipse(p(116, 10, 146, 42), fill=skin)
    d.pieslice(p(110, 2, 150, 42), 175, 365, fill=(250, 250, 252, 255))
    return np.asarray(img.resize((img.width // 2, size), Image.LANCZOS), np.float32)


def van(size):
    """A delivery van as an RGBA picture `size` pixels high."""
    img = Image.new("RGBA", (round(size * 4.4), size * 2))
    d = ImageDraw.Draw(img)
    u = size / 100
    dark = (30, 30, 38, 255)

    def box(x0, y0, x1, y1, color):
        d.rectangle((x0 * u, y0 * u, x1 * u, y1 * u), fill=color)

    box(4, 8, 300, 166, (236, 180, 52, 255))
    d.polygon([(x * u, y * u) for x, y in ((300, 30), (372, 34), (408, 92), (432, 102), (432, 166), (300, 166))], fill=(222, 92, 50, 255))
    d.polygon([(x * u, y * u) for x, y in ((318, 46), (364, 48), (392, 92), (318, 92))], fill=(70, 104, 134, 255))
    box(4, 120, 300, 136, (46, 78, 130, 255))
    for k in range(4):  # parcels painted on the side
        x = 30 + 66 * k
        box(x, 40, x + 44, 92, (250, 240, 214, 255))
        box(x + 17, 40, x + 27, 92, (196, 66, 52, 255))
        box(x, 60, x + 44, 68, (196, 66, 52, 255))
    box(418, 112, 432, 126, (255, 246, 200, 255))
    for x in (74, 350):
        d.ellipse(((x - 30) * u, 134 * u, (x + 30) * u, 194 * u), fill=dark)
        d.ellipse(((x - 13) * u, 151 * u, (x + 13) * u, 177 * u), fill=(176, 180, 190, 255))
    return np.asarray(img.resize((img.width // 2, size), Image.LANCZOS), np.float32)


def kite(size, lean):
    img = Image.new("RGBA", (size * 2, size * 2))
    d = ImageDraw.Draw(img)
    u = size / 50
    pts = [(50, 4), (80, 40), (50, 92), (20, 40)]
    d.polygon([(x * u, y * u) for x, y in pts], fill=(226, 62, 52, 255))
    d.polygon([(50 * u, 4 * u), (80 * u, 40 * u), (50 * u, 40 * u)], fill=(250, 198, 62, 255))
    d.polygon([(50 * u, 40 * u), (50 * u, 92 * u), (20 * u, 40 * u)], fill=(44, 96, 168, 255))
    img = img.rotate(lean, resample=Image.BICUBIC)
    return np.asarray(img.resize((size, size), Image.LANCZOS), np.float32)


def paste(scene, sprite, x, y):
    """Lay an RGBA `sprite` over a copy of `scene`, with its corner at x, y."""
    x, y = round(x), round(y)
    h, w = sprite.shape[:2]
    x0, x1 = max(x, 0), min(x + w, scene.shape[1])
    y0, y1 = max(y, 0), min(y + h, scene.shape[0])
    if x1 <= x0 or y1 <= y0:
        return scene
    cut = sprite[y0 - y:y1 - y, x0 - x:x1 - x]
    a = cut[..., 3:] / 255
    out = scene.copy()
    out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1 - a) + cut[..., :3] * a
    return out


def film(scene, yaw, pitch=0.0, roll=0.0, barrel=0.0, near=None, slide=0.0):
    """The scene as the camera sees it. Angles are in degrees from the middle.

    `barrel` bends the picture like a wide lens. `near` is an RGBA layer that
    shifts by `slide` scene pixels, as close things do when the camera moves.
    """
    yaw, pitch, roll = (math.radians(a) for a in (yaw, pitch, roll))
    x = (np.arange(W) + 0.5 - W / 2)[None, :].repeat(H, 0)
    y = (np.arange(H) + 0.5 - H / 2)[:, None].repeat(W, 1)
    if barrel:  # the model the solver uses, so the amount can be checked
        s = 1 / (1 + barrel * (x * x + y * y) / W ** 2)
        x, y = x * s, y * s
    x, y = x / FOCAL, y / FOCAL
    x, y = x * math.cos(roll) - y * math.sin(roll), x * math.sin(roll) + y * math.cos(roll)
    y, z = y * math.cos(pitch) + math.sin(pitch), math.cos(pitch) - y * math.sin(pitch)
    u = (np.arctan2(x, z) + yaw) * DENSITY + TW / 2
    v = y / np.hypot(x, z) * DENSITY + HORIZON + 120

    def sample(src, u, v):
        u, v = np.clip(u, 0, TW - 1.001), np.clip(v, 0, TH - 1.001)
        i, j = u.astype(np.int32), v.astype(np.int32)
        a, b = (u - i)[..., None], (v - j)[..., None]
        return (src[j, i] * (1 - a) + src[j, i + 1] * a) * (1 - b) + (src[j + 1, i] * (1 - a) + src[j + 1, i + 1] * a) * b

    out = sample(scene, u, v)
    if near is not None:
        layer = sample(near, u + slide, v)
        a = layer[..., 3:] / 255
        out = out * (1 - a) + layer[..., :3] * a
    return out


def shake(n, size=1.0):
    """Small hand movements: yaw, pitch and roll in degrees."""
    return (size * (0.30 * math.sin(n * 0.31) + 0.12 * math.sin(n * 0.83)),
            size * (0.55 * math.sin(n * 0.23 + 1) + 0.16 * math.sin(n * 0.71)),
            size * (0.50 * math.sin(n * 0.17 + 2)))


def ease(t):
    return t * t * (3 - 2 * t)


def finish(picture, seed, grain=2.0):
    """Add sensor noise and round to a picture."""
    noise = np.random.default_rng(seed).normal(0, grain, picture.shape[:2])[..., None]
    return Image.fromarray(np.clip(picture + noise, 0, 255).astype(np.uint8))
