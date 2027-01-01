"""Render synchronized native Panogif comparisons using Restframe and FFmpeg."""
import argparse
import os
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parents[2]
SOLVERS = ["affine-lk", "klt-ba", "dis-ba", "sift-ba"]


def compare(clip, out, cli, canvas, live, extra):
    out.mkdir(parents=True, exist_ok=True)
    # Windows FFmpeg builds may ship without a fontconfig configuration.
    font = ""
    if os.name == "nt":
        face = Path(os.environ["WINDIR"]) / "Fonts/arial.ttf"
        if face.is_file():
            escaped = face.as_posix().replace(":", r"\:")
            font = f"fontfile='{escaped}':"
    videos = []
    filters = []
    for i, solver in enumerate(SOLVERS):
        video = out / f"{solver}.mp4"
        start = time.perf_counter()
        command = [cli, "--video", clip, "--track-solver", solver,
                   "--canvas-mode", canvas, "--live-mode", live, "--output-file", video]
        subprocess.run(command + extra, check=True)
        print(f"{solver}: {time.perf_counter() - start:.2f} s", flush=True)
        videos.extend(["-i", video])
        filters.append(
            f"[{i}:v]setpts=PTS-STARTPTS,scale=640:360:force_original_aspect_ratio=decrease,"
            f"pad=640:360:(ow-iw)/2:(oh-ih)/2,setsar=1,"
            f"drawtext={font}text='{solver}':x=10:y=10:fontsize=18:fontcolor=white:"
            f"box=1:boxcolor=black@0.65[v{i}]"
        )
    filters.append("[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|640_0|0_360|640_360:shortest=1[out]")
    subprocess.run(["ffmpeg", "-v", "error", "-y", *videos, "-filter_complex",
                    ";".join(filters), "-map", "[out]", "-an", "-c:v", "libx264",
                    "-crf", "18", "-pix_fmt", "yuv420p", out / "comparison.mp4"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("out", type=Path, help="Dedicated folder for four renders and comparison.mp4")
    parser.add_argument("--cli", type=Path, default=ROOT / "target/release" /
                        ("restframe-cli.exe" if os.name == "nt" else "restframe-cli"))
    parser.add_argument("--canvas", default="motion-masked")
    parser.add_argument("--live", default="subject")
    parser.add_argument("--polish", action="store_true")
    args = parser.parse_args()
    compare(args.clip.resolve(), args.out.resolve(), args.cli.resolve(), args.canvas, args.live,
            ["--polish-to-canvas"] if args.polish else [])
