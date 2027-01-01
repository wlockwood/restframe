"""Compare Restframe's Rust solver with experimental OpenCV trackers."""
import argparse
import csv
import os
from pathlib import Path
import struct
import subprocess
from time import perf_counter

import cv2
import numpy as np
from features import orb, orb_affine, rotation, sift
from flow import dis
from pathfit import optimize

CENTER = np.array([[1., 0., .5], [0., 1., .5], [0., 0., 1.]])
INDEX = np.linalg.inv(CENTER)
ROOT = Path(__file__).resolve().parents[2]


class Restframe:
    def __init__(self):
        exe = "tracker_pipe.exe" if os.name == "nt" else "tracker_pipe"
        self.proc = subprocess.Popen([ROOT / "target/release/examples" / exe],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def close(self):
        self.proc.stdin.close()
        self.proc.stdout.close()
        if self.proc.wait():
            raise RuntimeError("Rust tracker exited abnormally")

    def solve(self, a, b, model=2, seed=None):
        h, w = a.shape
        assert a.shape == b.shape and a.dtype == b.dtype == np.uint8
        initial = np.eye(3) if seed is None else CENTER @ seed @ INDEX
        self.proc.stdin.write(struct.pack("<BII9d", model, w, h, *initial.flat)
                              + a.tobytes() + b.tobytes())
        self.proc.stdin.flush()
        values = np.frombuffer(self.proc.stdout.read(80), dtype="<f8")
        if len(values) != 10:
            raise RuntimeError("Short reply from Rust tracker")
        if values[9] < .35 or not np.isfinite(values).all():
            return None
        return INDEX @ values[:9].reshape(3, 3) @ CENTER


def corners(shape):
    h, w = shape
    return np.array([[0., 0.], [w-1., 0.], [0., h-1.], [w-1., h-1.]])


def error(shape, actual, truth):
    pts = corners(shape)[None]
    diff = cv2.perspectiveTransform(pts, actual) - cv2.perspectiveTransform(pts, truth)
    return np.linalg.norm(diff, axis=2).max()


def methods(lk):
    def refine(a, b, detect):
        seed = detect(a, b)
        return None if seed is None else lk.solve(a, b, seed=seed)

    def adaptive(a, b):
        forward = lk.solve(a, b)
        if forward is not None:
            back = lk.solve(b, a)
            if back is not None and error(a.shape, back @ forward, np.eye(3)) < .75:
                return forward
        return dis(a, b)

    return dict(raw=lambda a, b: lk.solve(a, b, 0),
                contrast=lambda a, b: lk.solve(a, b, 1), gain=lk.solve,
                orb_affine=orb_affine, orb_lk=lambda a, b: refine(a, b, orb_affine),
                orb=orb, sift=sift, rotation=rotation, dis=dis,
                dis_affine=lambda a, b: dis(a, b, True),
                dis_lk=lambda a, b: refine(a, b, dis), adaptive=adaptive)


def synthetic(n):
    # Render both views from a larger background to avoid artificial black borders.
    h, w = 270, 480
    for i in range(n):
        rng = np.random.default_rng(740 + i)
        texture = np.zeros((h+200, w+200), np.float32)
        for scale in (1, 4, 16, 48):
            noise = rng.normal(0, 26, tuple(s//scale for s in texture.shape))
            texture += cv2.resize(noise, texture.shape[::-1], interpolation=cv2.INTER_CUBIC)
        texture = np.clip(128 + texture, 0, 255).astype(np.uint8)
        a = texture[100:-100, 100:-100].copy()
        crop = np.array([[1., 0., -100.], [0., 1., -100.], [0., 0., 1.]])
        for degrees, label in [(.5, "yaw0.5"), (2, "yaw2"), (5, "yaw5"),
                               (2, "exposure"), (2, "foreground"), (2, "focal")]:
            f = w * (.70 if label == "focal" else 1.)
            k = np.array([[f, 0., (w-1)/2], [0., f, (h-1)/2], [0., 0., 1.]])
            axis = np.array([rng.uniform(-.4, .4), (-1.)**i, rng.uniform(-.2, .2)])
            r = cv2.Rodrigues(axis * np.deg2rad(degrees) / np.linalg.norm(axis))[0]
            truth = k @ r @ np.linalg.inv(k)
            b = cv2.warpPerspective(texture, truth @ crop, (w, h))
            if label == "exposure":
                b = np.clip(.55*b + 20, 0, 255).astype(np.uint8)
            if label == "foreground":
                b[75:195, 150:330] = a[75:195, 100:280]
            yield label, i, a, b, truth


def video(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        size = tuple(round(s*480/max(gray.shape)) for s in gray.shape[::-1])
        frames.append(cv2.resize(gray, size, interpolation=cv2.INTER_AREA))
    cap.release()
    if len(frames) < 31:
        raise ValueError("Need at least 31 decoded frames")
    return frames


def detail(frame):
    x = np.log1p(frame.astype(np.float32))
    return x - cv2.GaussianBlur(x, (0, 0), 3)


def correlation(a, b, matrix):
    h, w = a.shape
    if not np.isfinite(matrix).all():
        return None
    warped = cv2.warpPerspective(detail(b), matrix, (w, h),
                                 flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                                 borderValue=float("nan"))
    mask = np.isfinite(warped)
    if mask.mean() < .6:
        return None
    x, y = detail(a)[mask], warped[mask]
    if min(x.std(), y.std()) < 1e-6:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def chain(links):
    result = np.eye(3)
    for link in links:
        if link is None:
            return None
        result = link @ result
    return result


def bridge(frames, lk):
    """Try direct flow, splitting unsupported jumps down to 3-frame intervals."""
    a, b = frames[0], frames[-1]
    seed = dis(a, b)
    if seed is not None:
        refined = lk.solve(a, b, seed=seed)
        if refined is not None and error(a.shape, refined, seed) <= 2:
            return refined
        return seed
    if len(frames) <= 4:
        return None
    mid = len(frames)//2
    left = bridge(frames[:mid+1], lk)
    if left is None:
        return None
    return chain([left, bridge(frames[mid:], lk)])


def paths(frames, lk):
    start = perf_counter()
    yield "bridge", bridge(frames, lk), perf_counter()-start
    edges = []
    for name, solve in [('gain_chain', lk.solve), ('dis_chain', dis)]:
        start = perf_counter()
        links = [solve(a, b) for a, b in zip(frames, frames[1:])]
        elapsed = perf_counter()-start
        yield name, chain(links), elapsed
        edges = [(i, i+1, m) for i, m in enumerate(links)]
    # Include all costs from the DIS chain through joint optimization.
    start = perf_counter()
    keys = [(i, i+15, dis(frames[i], frames[i+15])) for i in (0, 15)]
    keytime = perf_counter()-start
    yield 'dis_keys', chain([m for _, _, m in keys]), keytime
    start = perf_counter()
    extra = [(i, i+step, dis(frames[i], frames[i+step]))
             for step in (5, 10, 30) for i in range(0, 31-step, 5)]
    result = optimize(31, edges+keys+extra, frames[0].shape)
    yield 'joint', result[-1], elapsed+keytime+perf_counter()-start


def run(args, lk, writer):
    trackers = methods(lk)
    frames = video(args.clip)
    print(len(frames), frames[0].shape, flush=True)
    for solve in trackers.values():
        solve(frames[0], frames[1])

    def record(label, index, name, a, b, matrix, seconds, truth=None):
        score = None
        if matrix is not None:
            score = correlation(a, b, matrix) if truth is None else error(a.shape, matrix, truth)
        writer.writerow([label, index, name, score, seconds*1000])

    def compare(label, index, a, b, truth=None):
        for name, solve in trackers.items():
            start = perf_counter()
            matrix = solve(a, b)
            record(label, index, name, a, b, matrix, perf_counter()-start, truth)

    for case in synthetic(args.samples):
        compare(*case)
    print("Synthetic complete", flush=True)
    for i in np.linspace(0, len(frames)-31, min(args.windows, len(frames)-30), dtype=int):
        window = frames[i:i+31]
        for gap in (1, 30):
            compare(f"gap{gap}", i, window[0], window[gap])
        for name, matrix, seconds in paths(window, lk):
            record("gap30", i, name, window[0], window[-1], matrix, seconds)
        print("Window", i, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("clip", type=Path)
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--windows", type=int, default=14)
    parser.add_argument("--output", type=Path, default=ROOT / "target/tracking.csv")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(13)
    os.environ["RAYON_NUM_THREADS"] = "1"
    lk = Restframe()
    try:
        with args.output.open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["case", "index", "method", "score", "ms"])
            run(args, lk, writer)
    finally:
        lk.close()

