"""Check endpoint drift on a known continuous pan, using all 31 frames."""
import csv
import os
from pathlib import Path

import cv2
import numpy as np

from compare import ROOT, Restframe, error, paths


def sequence(i):
    rng = np.random.default_rng(502+i)
    # Render from a larger world, never resampling a previous frame.
    background = rng.integers(0, 256, size=(470, 680), dtype=np.uint8)
    background = cv2.GaussianBlur(background, (5, 5), 1.1)
    crop = np.array([[1., 0., -100.], [0., 1., -100.], [0., 0., 1.]])
    k = np.array([[480., 0., 239.5], [0., 480., 134.5], [0., 0., 1.]])
    frames = []
    for j in range(31):
        angle = np.deg2rad(5*j/30)
        axis = np.array([.15, (-1.)**i, .05])
        truth = k @ cv2.Rodrigues(angle*axis/np.linalg.norm(axis))[0] @ np.linalg.inv(k)
        frame = cv2.warpPerspective(background, truth @ crop, (480, 270))
        frames.append(frame)
    return frames, truth


if __name__ == "__main__":
    cv2.setNumThreads(1)
    os.environ["RAYON_NUM_THREADS"] = "1"
    lk = Restframe()
    try:
        with (ROOT / "target/path-check.csv").open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["case", "index", "method", "score", "ms"])
            for i in range(6):
                frames, truth = sequence(i)
                for name, result, elapsed in paths(frames, lk):
                    score = None if result is None else error(frames[0].shape, result, truth)
                    writer.writerow(["pan5", i, name, score, elapsed*1000])
    finally:
        lk.close()
