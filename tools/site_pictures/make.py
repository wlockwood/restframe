"""Make the example pictures on the site's "How it works" pages.

    cargo build --release --features cli --bin restframe-cli
    python tools/site_pictures/make.py

It films a drawn scene with a simulated camera (see clips.py), runs the shots
through restframe-cli with different settings, and writes the results to
site/img. It needs Python with NumPy and Pillow, and FFmpeg. To include the
picture of AI tracking, set ORT_DYLIB_PATH and RESTFRAME_MODELS_DIR as well.

Look at the pictures after running it. The pages describe what is in them.
"""
import argparse
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

import clips

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "site" / "img"
WIDE = 1400

KLT = ["--track-solver", "klt-ba"]
MASK = ["--canvas-mode", "motion-masked"]
MEDOID = ["--canvas-mode", "medoid"]
STILL = ["--no-show-live"]
KITE = (0.28, 0.06, 0.82, 0.56)  # where the kite flies


def only(n):
    return ["--start-frame", str(n), "--end-frame", str(n)]


def runs():
    """Name of the result, the shot, and the settings."""
    for solver in ("klt", "dis", "sift") + (("ml",) if os.environ.get("RESTFRAME_MODELS_DIR") else ()):
        yield f"trk-{solver}", "pan", ["--track-solver", f"{solver}-ba", *MASK, *only(60), "--diagnostic", "tracks", "--full-canvas"]
    for solver in ("affine-lk", "klt-ba"):
        yield f"whip-{solver}", "whip", ["--track-solver", solver, *MEDOID, *only(69), *STILL]
        yield f"back-{solver}", "back", ["--track-solver", solver, "--canvas-mode", "first-writer", *only(139)]
    for model in ("raw", "local-contrast", "gain-bias", "auto"):
        yield f"tm-{model}", "flicker", ["--track-solver", "affine-lk", "--track-model", model, *MEDOID, *only(79), *STILL]
    for name, extra in (("on", []), ("off", ["--no-lens-correction"])):
        yield f"lens-{name}", "barrel", [*KLT, *MEDOID, *only(119), *STILL, *extra]
    for name, extra in (("on", []), ("off", ["--no-exposure-equalize"])):
        yield f"exposure-{name}", "drift", [*KLT, *MEDOID, *only(119), *STILL, *extra]
    for mode in ("first-writer", "medoid", "motion-masked"):
        yield f"canvas-{mode}", "brief", [*KLT, "--canvas-mode", mode, *only(49), *STILL]
    yield "wait", "still", [*KLT, *MASK, *only(99), *STILL]
    for shape in ("planar", "cylindrical"):
        yield f"shape-{shape}", "turn", [*KLT, *MASK, "--projection", shape, *only(89), *STILL]
    for name, extra in (("off", []), ("polish", ["--polish-to-canvas"]), ("mesh", ["--mesh"])):
        yield f"seam-{name}", "sidestep", [*KLT, *MEDOID, *only(89), "--diagnostic", "seam", *extra]
    for room in (0, 25, 100):
        yield f"room-{room}", "pan", [*KLT, *MASK, "--live-mode", "subject", "--crop-room", str(room), *only(60)]
    for mode in ("box", "feathered", "subject", "viewfinder"):
        # A bright frame, without exposure matching, so that its edge shows.
        yield f"live-{mode}", "pulse", [*KLT, *MASK, "--live-mode", mode, *only(59), "--no-exposure-equalize", "--full-canvas"]
    yield "plain", "pan", [*KLT, *MASK, "--live-mode", "subject", "--full-canvas", *only(60)]
    for view in ("matte", "seam"):
        yield f"view-{view}", "pan", [*KLT, *MASK, "--diagnostic", view, *only(60), "--full-canvas"]
    for color in ("black", "charcoal", "transparent"):
        yield f"bg-{color}", "pan", [*KLT, *MASK, "--bg-mode", color, *only(48)]
    yield "whole", "pan", [*KLT, *MASK, "--live-mode", "viewfinder", "--full-canvas", *only(48)]
    yield "reveal", "pan", [*KLT, *MASK, "--live-mode", "viewfinder"]
    yield "loop-trim", "fly", [*KLT, *MASK, "--live-mode", "subject", "--trim-for-loop"]
    yield "loop-full", "fly", [*KLT, *MASK, "--live-mode", "subject", "--full-canvas"]
    for name in ("gif", "mp4", "mp4-h265", "mov"):
        yield f"as-{name}", "pan", [*KLT, *MASK, "--live-mode", "viewfinder", "--format", name]


def render(cli, work, job):
    name, clip, options = job
    out = work / "out" / name
    out.mkdir(parents=True, exist_ok=True)
    for old in out.iterdir():
        old.unlink()
    form = [] if "--format" in options else ["--format", "png"]
    # The AI models know photos, not drawings, so only the picture about them uses them.
    env = dict(os.environ, RESTFRAME_NO_DOWNLOAD="1")
    if name != "trk-ml":
        env["RESTFRAME_MODELS_DIR"] = str(work / "no-models")
    done = subprocess.run([cli, "--dir", work / "clips" / clip, "--output-dir", out, "--output-name", "f", *form, *options],
                          env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if done.returncode:
        raise SystemExit(f"{name} failed:\n{done.stderr[-800:]}")
    said = [line.strip() for line in (done.stdout + done.stderr).replace("\r", "\n").splitlines()]
    return [f"{name}: {line}" for line in said if line.startswith(("Trim for", "Corrected", "No subject", "ML ")) or "Trim for loop:" in line]


class Pictures:
    def __init__(self, work):
        self.out = work / "out"
        self.clips = work / "clips"

    def result(self, name, n=None):
        files = sorted((self.out / name).glob("f_*.png"))
        return Image.open(files[0] if n is None else self.out / name / f"f_{n:05}.png")

    def shot(self, clip, n):
        return Image.open(self.clips / clip / f"{n:04}.png")

    @staticmethod
    def save(name, picture, width=WIDE, box=None):
        """`box` is the part to keep, in fractions of the picture."""
        if box:
            w, h = picture.size
            picture = picture.crop((round(box[0] * w), round(box[1] * h), round(box[2] * w), round(box[3] * h)))
        if picture.width > width:
            picture = picture.resize((width, round(picture.height * width / picture.width)), Image.LANCZOS)
        picture = picture if name.startswith("bg-transparent") else picture.convert("RGB")
        picture.save(SITE / f"{name}.webp", quality=80, method=6)


def tinted(earlier, later):
    """Two pictures over each other: orange, blue, and gray where they match."""
    a, b = earlier.convert("L"), later.convert("L")
    return Image.merge("RGB", (a, Image.blend(a, b, 0.5), b))


def video(target, folder, pattern, first, width, loops=1):
    """A small H.264 copy of a PNG sequence for the page."""
    command = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", "24", "-start_number", str(first), "-i", folder / pattern,
               "-vf", f"loop={loops - 1}:size=999:start=0,scale={width}:-2:flags=lanczos", "-c:v", "libx264", "-crf", "25",
               "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", SITE / target]
    subprocess.run(command, check=True)


def draw(p):
    save, result, shot = p.save, p.result, p.shot

    # Decode
    frame = shot("pan", 60)
    save("decode-full", frame, 960)
    save("decode-gray", frame.convert("L").resize((480, 270), Image.LANCZOS))
    cell = (112, 126)
    strip = Image.new("RGB", (12 * cell[0], 3 * (cell[1] + 10) - 10), (20, 24, 36))
    for row, step in enumerate((1, 2, 4)):
        for k in range(0, 12, step):
            part = shot("pan", 2 + k).crop((210, 180, 530, 540)).resize(cell, Image.LANCZOS)
            strip.paste(part, (k * cell[0] + 1, row * (cell[1] + 10)))
    save("decode-rate", strip)

    # Track
    for name in ("klt", "dis", "sift", "ml"):
        if (p.out / f"trk-{name}").exists():
            save(f"track-{name}", result(f"trk-{name}"), box=(0.26, 0, 0.755, 1))
    for solver in ("affine-lk", "klt-ba"):
        save(f"track-whip-{solver}", result(f"whip-{solver}"))
    for model in ("raw", "gain-bias", "local-contrast", "auto"):
        save(f"track-light-{model}", result(f"tm-{model}"), 1000)
    for n in (30, 31, 37):
        save(f"track-flicker-{n}", shot("flicker", n), 480)

    # Revisits
    a, b = shot("back", 20), shot("back", 54)
    save("revisit-apart", tinted(a, b), 960)
    save("revisit-together", tinted(a, line_up("back", 20, 54)), 960)
    for solver in ("affine-lk", "klt-ba"):
        save(f"revisit-{solver}", result(f"back-{solver}"))

    # Optimize
    save("lens-bent", shot("barrel", 60), 960)
    save("lens-straight", shot("pan", 60), 960)
    for name in ("off", "on"):
        save(f"lens-{name}", result(f"lens-{name}"))

    # Exposure
    for name in ("off", "on"):
        save(f"exposure-{name}", result(f"exposure-{name}"))
    save("exposure-early", shot("drift", 30), 640)
    save("exposure-late", shot("drift", 100), 640)

    # Build
    for n in (0, 45, 119):
        save(f"build-{n}", result("reveal", n))
    for mode in ("first-writer", "medoid", "motion-masked"):
        save(f"canvas-{mode}", result(f"canvas-{mode}"), 1200)
    save("canvas-wait", result("wait"), 1200)
    for shape in ("planar", "cylindrical"):
        save(f"shape-{shape}", result(f"shape-{shape}"))
    off = result("seam-off").size
    for name in ("off", "polish", "mesh"):
        seam = result(f"seam-{name}")
        # Parallax correction leaves a margin around the canvas.
        x, y = (seam.width - off[0]) // 2, (seam.height - off[1]) // 2
        seam = seam.crop((x, y, x + off[0], y + off[1]))
        save(f"seam-{name}", seam, box=(0.27, 0.18, 0.75, 0.84))

    # Subject
    for room in (0, 25, 100):
        save(f"room-{room}", result(f"room-{room}"))
    save("crop-by-hand", framed(result("plain")))
    save("crop-result", result("plain").crop(crop_box(result("plain"))))

    # Loop. The frame that would follow the last one is compared with the first.
    trimmed = sorted((p.out / "loop-trim").glob("f_*.png"))
    first, last = (int(f.stem[2:]) for f in (trimmed[0], trimmed[-1]))
    save("loop-seam-full", tinted(result("loop-full", 0), result("loop-full", 117)), 1000, KITE)
    save("loop-seam-trim", tinted(result("loop-full", first), result("loop-full", last + 1)), 1000, KITE)

    # Render
    for mode in ("box", "feathered", "subject", "viewfinder"):
        save(f"live-{mode}", result(f"live-{mode}"))
    for mode in ("box", "feathered"):
        save(f"live-{mode}-close", result(f"live-{mode}"), box=(0.18, 0.40, 0.34, 0.78))
    for view in ("matte", "seam"):
        save(f"view-{view}", result(f"view-{view}"))
    save("view-tracks", result("trk-klt"))
    save("view-off", result("plain"))
    for color in ("black", "charcoal", "transparent"):
        save(f"bg-{color}", result(f"bg-{color}"))
    save("reveal-gradual", result("reveal", 48))
    save("reveal-whole", result("whole"))

    # Finalize: the same frame from each file, close up
    for name, file in (("gif", "f.gif"), ("mp4", "f.mp4"), ("mp4-h265", "f.mp4"), ("mov", "f.mov")):
        still = p.out / f"as-{name}" / "still.png"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", p.out / f"as-{name}" / file, "-vf", "select=eq(n\\,60)",
                        "-frames:v", "1", still], check=True)
        print(f"{file:6} {name:9} {(p.out / f'as-{name}' / file).stat().st_size / 1e6:6.1f} MB")
        if name not in ("gif", "mp4"):
            continue  # the others look the same as MP4
        close = Image.open(still).convert("RGB").crop((1000, 20, 1240, 170)).resize((960, 600), Image.NEAREST)
        close.save(SITE / f"format-{name}.webp", lossless=True)

    video("panogif.mp4", p.out / "reveal", "f_%05d.png", 0, 1400)
    save("panogif-poster", result("reveal", 74))
    video("loop-full.mp4", p.out / "loop-full", "f_%05d.png", 0, 960, 3)
    video("loop-trim.mp4", p.out / "loop-trim", "f_%05d.png", first, 960, 3)
    save("loop-poster", result("loop-full", 40), 960)


def line_up(clip, a, b):
    """Frame `b` of a shot as seen from where the camera was in frame `a`.

    Restframe works this out from the pictures. Here the answer is known.
    """
    import math

    import numpy as np

    def turn(n):
        sway = clips.shake(n, 1.6)
        t = n / 139
        yaw, pitch, roll = (math.radians(v) for v in (38 * math.sin(2 * math.pi * t) + sway[0], 4 * math.sin(4 * math.pi * t) + sway[1], sway[2]))
        ry = np.array([[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]])
        rx = np.array([[1, 0, 0], [0, math.cos(pitch), math.sin(pitch)], [0, -math.sin(pitch), math.cos(pitch)]])
        rz = np.array([[math.cos(roll), -math.sin(roll), 0], [math.sin(roll), math.cos(roll), 0], [0, 0, 1]])
        return ry @ rx @ rz

    from scene import FOCAL, H, W
    k = np.array([[FOCAL, 0, W / 2], [0, FOCAL, H / 2], [0, 0, 1]])
    m = k @ turn(b).T @ turn(a) @ np.linalg.inv(k)
    m /= m[2, 2]
    picture = Image.open(CLIPS / clip / f"{b:04}.png").convert("RGB")
    return picture.transform(picture.size, Image.PERSPECTIVE, tuple(m.flatten()[:8]), Image.BICUBIC)


def crop_box(picture):
    w, h = picture.size
    return round(w * 0.30) // 2 * 2, round(h * 0.12) // 2 * 2, round(w * 0.72) // 2 * 2, round(h * 0.86) // 2 * 2


def framed(picture):
    """The crop tool, drawn the way the app shows it."""
    picture = picture.convert("RGB")
    box = crop_box(picture)
    shown = ImageChops.multiply(picture, Image.new("RGB", picture.size, (88, 88, 96)))
    shown.paste(picture.crop(box), box)
    d = ImageDraw.Draw(shown)
    d.rectangle((box[0], box[1], box[2] - 1, box[3] - 1), outline=(255, 255, 255), width=3)
    xs, ys = (box[0], (box[0] + box[2]) // 2, box[2]), (box[1], (box[1] + box[3]) // 2, box[3])
    for x in xs:
        for y in ys:
            if (x, y) != (xs[1], ys[1]):
                d.rounded_rectangle((x - 9, y - 9, x + 9, y + 9), 4, fill=(96, 180, 230), outline=(255, 255, 255), width=2)
    return shown


def main():
    global CLIPS
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    suffix = ".exe" if os.name == "nt" else ""
    args.add_argument("--cli", type=Path, default=ROOT / "target" / "release" / f"restframe-cli{suffix}")
    args.add_argument("--work", type=Path, default=ROOT / "target" / "site_pictures", help="folder for the shots and results")
    args.add_argument("--keep", action="store_true", help="use the shots and results that are already in the work folder")
    args.add_argument("--only", nargs="+", metavar="NAME", help="film and render only these, such as live-box, and redraw everything")
    args = args.parse_args()
    CLIPS = args.work / "clips"
    SITE.mkdir(parents=True, exist_ok=True)
    if not args.keep:
        jobs = [job for job in runs() if not args.only or job[0] in args.only]
        clips.main(CLIPS, sorted({job[1] for job in jobs}))
        with ThreadPoolExecutor(3) as pool:
            for notes in pool.map(lambda job: render(args.cli, args.work, job), jobs):
                print(*notes, sep="\n", end="\n" if notes else "")
    draw(Pictures(args.work))


if __name__ == "__main__":
    main()
