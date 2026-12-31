"""Score the native Panogif solvers on the same 31-frame windows as compare.py."""
import argparse
import csv
import os
from pathlib import Path
import struct
import subprocess

import cv2
import numpy as np

from compare import CENTER, INDEX, ROOT, correlation, video


METHODS = {1: "klt-ba", 2: "dis-ba", 3: "sift-ba"}


def benchmark(path, windows, selected):
    frames = video(path)
    h, w = frames[0].shape
    exe = "tracker_path_pipe.exe" if os.name == "nt" else "tracker_path_pipe"
    command = [ROOT / "target/release/examples" / exe]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as pipe:
        pipe.stdin.write(struct.pack("<II", w, h))
        for start in np.linspace(0, len(frames) - 31, min(windows, len(frames) - 30), dtype=int):
            window = frames[start:start + 31]
            body = b"".join(frame.tobytes() for frame in window)
            for mode, name in METHODS.items():
                if name not in selected:
                    continue
                pipe.stdin.write(bytes([mode]) + body)
                pipe.stdin.flush()
                values = np.frombuffer(pipe.stdout.read(120), dtype="<f8")
                if len(values) != 15:
                    raise RuntimeError("Short reply from Rust camera path solver")
                accepted = bool(np.isfinite(values[:9]).all())
                score = None
                if accepted:
                    warp = INDEX @ values[:9].reshape(3, 3) @ CENTER
                    score = correlation(window[0], window[-1], warp)
                ms, poses, rotation, inliers, outliers, rms = values[9:]
                yield (start, name, accepted, score, ms, poses, rotation, inliers, outliers, rms)
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError("Rust camera path solver exited abnormally")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "target/native-paths.csv")
    parser.add_argument("--windows", type=int, default=14)
    parser.add_argument("--solver", action="append", choices=tuple(METHODS.values()))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    os.environ.setdefault("RAYON_NUM_THREADS", "1")
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("start", "solver", "accepted", "correlation", "solve_ms",
                         "poses", "rotation", "inliers", "outliers", "rms_px"))
        for result in benchmark(args.video, args.windows, args.solver or METHODS.values()):
            writer.writerow(result)
            output.flush()
