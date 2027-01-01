"""The shots that the example pictures are made from, as folders of PNG files."""
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from scene import DENSITY, HORIZON, TH, TW, background, cyclist, ease, film, finish, kite, paste, shake, van

ROAD = HORIZON + 96  # top of a cyclist 210 high who is on the road
RIDER = 210


@lru_cache(1)
def scene():
    return background()


def degrees_to_x(angle):
    return TW / 2 + math.radians(angle) * DENSITY


def with_rider(x, turn):
    sprite = cyclist(RIDER, turn)
    return paste(scene(), sprite, x - sprite.shape[1] / 2, ROAD)


def sweep(n, frames, reach):
    return -reach + 2 * reach * ease(n / (frames - 1))


def pan(n, frames=120, reach=34, **options):
    """A hand-held pan that follows a cyclist."""
    a, b, c = shake(n)
    x = degrees_to_x(sweep(n, frames, reach)) - 230 + 460 * n / (frames - 1)
    return film(with_rider(x, n * 0.45), sweep(n, frames, reach) + a, b, c, **options)


def drift(n):
    """The same pan, while the camera changes its exposure and color."""
    t = n / 119
    gain = np.array([0.72 + 0.62 * t, 0.74 + 0.52 * t, 0.84 + 0.30 * t]) * (1 + 0.05 * math.sin(n * 0.35))
    return expose(pan(n), gain * (1.35 if n > 64 else 1))


def expose(picture, gain):
    return np.clip((picture / 255) ** 2.2 * gain, 0, 1) ** (1 / 2.2) * 255


def pulse(n):
    """The pan, in light that keeps getting a little brighter and darker."""
    return expose(pan(n), np.array([1.08, 0.95, 0.66]) ** math.sin(n * 1.3) * (1 + 0.20 * math.sin(n * 1.3)))


def turn(n):
    """A shorter pan, for comparing projections."""
    return pan(n, 90, 19)


def brief(n):
    """A short shot of a van, which hides the middle of the road for most of it."""
    a, b, c = shake(n)
    view = paste(scene(), van(210), 1180 + 10.5 * n, ROAD + 4)
    return film(view, -3 + 8 * ease(n / 49) + a, b, c)


def flicker(n):
    """Light that comes and goes on one side of the scene, as from fireworks."""
    a, b, c = shake(n)
    picture = film(scene(), -14 + 28 * ease(n / 79) + a, b, c)
    x = (np.arange(picture.shape[1]) / picture.shape[1])[None, :, None]
    burst = max(0, math.sin(n * 0.9)) ** 2 * 2.6
    side = np.clip(1.25 - 2.2 * np.abs(x - 0.15 - 0.7 * ((n // 7) % 2)), 0, 1)
    return expose(picture, 0.42 + burst * side * np.array([1.0, 0.82, 0.6]))


def barrel(n):
    """The same pan through a lens that bulges the picture."""
    return pan(n, barrel=-0.30)


def still(n):
    """A narrow pan. The cyclist waits at first, then rides off."""
    a, b, c = shake(n)
    x = 1560 + 9.5 * max(0, n - 58) + 0.09 * max(0, n - 58) ** 2
    return film(with_rider(x, max(0, n - 58) * 0.45), -4 + 10 * ease(n / 99) + a, b, c)


def back(n):
    """Out to one side and back again, twice as far as the frame is wide."""
    a, b, c = shake(n, 1.6)
    t = n / 139
    return film(scene(), 38 * math.sin(2 * math.pi * t) + a, 4 * math.sin(4 * math.pi * t) + b, c)


def whip(n):
    """A pan with a fast swing in the middle."""
    a, b, c = shake(n)
    t = n / 69
    return film(scene(), -30 + 60 / (1 + math.exp(-(t - 0.5) * 34)) + a, b, c)


@lru_cache(1)
def posts():
    """Close things, on a layer of their own."""
    from PIL import Image, ImageDraw
    img = Image.new("RGBA", (TW, TH))
    d = ImageDraw.Draw(img)
    for k, x in enumerate(range(120, TW, 210)):
        top = HORIZON + 30 + 24 * math.sin(k * 2.1)
        d.rectangle((x, top, x + 26, TH), fill=(132, 92, 62, 255))
        d.rectangle((x + 17, top, x + 26, TH), fill=(96, 64, 44, 255))
        d.polygon(((x - 5, top), (x + 13, top - 20), (x + 31, top)), fill=(168, 122, 82, 255))
        for y in range(int(top) + 14, TH, 34):
            d.line((x + 3, y, x + 14, y + 6), fill=(84, 56, 38, 255), width=3)
    return np.asarray(img, np.float32)


def sidestep(n):
    """A pan whose camera also slides sideways a little, past near posts."""
    a, b, c = shake(n, 0.6)
    t = n / 89
    return film(scene(), -16 + 32 * ease(t) + a, b, c, near=posts(), slide=13 * ease(t))


def fly(n):
    """A kite that keeps flying the same figure. The camera sways with it."""
    # It starts part-way through a turn and stops part-way through another.
    a = 2 * math.pi * n / 72
    x = 1700 + 330 * math.sin(a) + 60 * max(0, 14 - n) / 14
    y = 300 + 100 * math.sin(2 * a)
    view = paste(scene(), kite(120, 24 * math.cos(a)), x, y)
    return film(view, 9 * math.sin(a), -7 + 1.5 * math.sin(a + 1), 0.8 * math.sin(a + 2))


CLIPS = {"pan": (pan, 120), "drift": (drift, 120), "barrel": (barrel, 120), "still": (still, 100), "back": (back, 140),
         "whip": (whip, 70), "sidestep": (sidestep, 90), "fly": (fly, 118),
         "pulse": (pulse, 120), "turn": (turn, 90),
         "brief": (brief, 50), "flicker": (flicker, 80)}


def shoot(job):
    name, first, last, folder = job
    make, _ = CLIPS[name]
    for n in range(first, last):
        finish(make(n), n).save(Path(folder) / f"{n:04}.png", compress_level=1)


def main(out, names):
    jobs = []
    for name in names or CLIPS:
        folder = Path(out) / name
        folder.mkdir(parents=True, exist_ok=True)
        frames = CLIPS[name][1]
        jobs += [(name, n, min(n + 10, frames), folder) for n in range(0, frames, 10)]
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(shoot, jobs))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
