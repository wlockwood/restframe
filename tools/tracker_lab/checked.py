"""Cross-check 30-frame alignment using independent paths before accepting it."""
import argparse
import csv
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from check_path import sequence
from compare import ROOT, Restframe, chain, correlation, error, video
from flow import dis


def checked(frames, lk):
    shape = frames[0].shape
    candidates = []
    for gap in (30, 15, 10, 5):
        path = chain(dis(frames[i], frames[i+gap]) for i in range(0, 30, gap))
        if path is None:
            continue
        for prior in candidates:
            if error(shape, path, prior) <= 3:
                # Prefer the shorter composition when two routes agree.
                refined = lk.solve(frames[0], frames[-1], seed=prior)
                if refined is not None and error(shape, prior, refined) <= 2:
                    return refined
                return prior
        candidates.append(path)
    return None


def cases(clip):
    for i in range(6):
        frames, truth = sequence(i)
        yield "pan5", i, frames, truth
    for i in range(6, 18):
        frames, truth = sequence(i)
        yield "extra5", i, frames, truth
    frames = video(clip)
    for i in np.linspace(0, len(frames)-31, 14, dtype=int):
        yield "gap30", i, frames[i:i+31], None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("clip", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    os.environ["RAYON_NUM_THREADS"] = "1"
    lk = Restframe()
    try:
        with (ROOT / "target/checked.csv").open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["case", "index", "method", "score", "ms"])
            for label, i, frames, truth in cases(args.clip):
                if label == "extra5":
                    start = perf_counter()
                    keys = chain(dis(frames[j], frames[j+15]) for j in (0, 15))
                    ms = (perf_counter()-start)*1000
                    score = None if keys is None else error(frames[0].shape, keys, truth)
                    writer.writerow([label, i, "dis_keys", score, ms])
                start = perf_counter()
                matrix = checked(frames, lk)
                ms = (perf_counter()-start)*1000
                score = None
                if matrix is not None:
                    score = (correlation(frames[0], frames[-1], matrix) if truth is None
                             else error(frames[0].shape, matrix, truth))
                writer.writerow([label, i, "checked", score, ms])
    finally:
        lk.close()

