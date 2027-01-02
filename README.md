![Restframe](assets/restframe-logo.svg)

# Restframe: Hold the world still. Let the frame move.

Restframe stabilizes video by pinning the scene in place instead of the frame. As the camera pans, the picture moves across the canvas and leaves what it has already seen behind it, so the shot builds its own panorama while the action keeps playing.

![A sunset clip shown twice. Above, the ordinary video: its frame holds still while the coast slides past. Below, the Restframe version: the coast holds still while the frame moves right, building a wide panorama.](assets/compare-sunset.webp)

<sub>Original clip: [Mixkit](https://mixkit.co/free-stock-video/seabird-flying-over-water-1926/).</sub>

The result is called a **panogif**, and Restframe opens in **Panogif** mode. Save it as a GIF, a video or a set of pictures. The GUI and CLI share the same renderer.

**Border Fill (experimental)** reconstructs uncovered edges after rotation or stabilization using nearby video frames. The DaVinci Resolve OpenFX plugin continues to provide border fill only.

Written in pure Rust, no C++ shim, no OFX SDK dependency. The C ABI is bound directly.

---

## Download for Windows

Get the zip for your processor from the [latest release](https://github.com/wlockwood/restframe/releases/latest): `restframe-windows-x64.zip` for most computers, or `restframe-windows-arm64.zip` for those with a Snapdragon processor. Extract it, run `Install FFmpeg.cmd` if you do not have FFmpeg, and open `restframe-gui.exe`. Restframe downloads its AI models when it first starts, about 90 MB. The plugins are not included. On macOS and Linux, build from source.

---

## Quick Start & Building

Requires **Rust 1.88** or newer. ML support is built in by default; see [ML models and GPU](#ml-models-and-gpu) for the files it needs at run time.

For a minimal build without ML, add `--no-default-features` and name the features you want, for example `--no-default-features --features gui`. The OpenFX plugin does not use ML, and its install scripts leave it out.

> [!TIP]
> **Debug vs. Release Builds**:
> * `cargo build` and `cargo run` create unoptimized debug binaries in `target/debug/`.
> * `cargo build --release` and `cargo run --release` create optimized binaries in `target/release/`.
> * For smooth video playback, real-time scrubbing, and fast exports, always run with `--release`.

### 1. Standalone GUI (`restframe-gui`)

Restframe includes a standalone desktop application with interactive viewport controls, timeline scrubber, and batch exporter:

```bash
# Build & Run (Release mode — recommended for real-time playback):
cargo run --release --bin restframe-gui --features gui

# Build & Run (Debug mode):
cargo run --bin restframe-gui --features gui

# Compile standalone executable only:
cargo build --release --bin restframe-gui --features gui
# Windows binary: target\release\restframe-gui.exe
# macOS / Linux:  target/release/restframe-gui
```

### 2. OpenFX Plugin (for DaVinci Resolve)

```bash
# Compile the release OFX dynamic library (no ML):
cargo build --release --no-default-features
```

Then install the bundle into your system or user OpenFX directory:

```powershell
# Windows — elevated PowerShell for system-wide install:
.\packaging\install.ps1

# ...or per-user without admin rights:
.\packaging\install.ps1 -Destination "$env:USERPROFILE\OFX"
[Environment]::SetEnvironmentVariable('OFX_PLUGIN_PATH', "$env:USERPROFILE\OFX", 'User')
```

```bash
# macOS / Linux — build into your own folder (without sudo, which usually cannot find Rust):
./packaging/install.sh ~/OFX

# Then copy it to where Resolve looks. macOS:
sudo mkdir -p /Library/OFX/Plugins && sudo cp -R ~/OFX/Restframe.ofx.bundle /Library/OFX/Plugins/
# Linux:
sudo mkdir -p /usr/OFX/Plugins && sudo cp -R ~/OFX/Restframe.ofx.bundle /usr/OFX/Plugins/
```

### 3. Tests & Micro-Benchmarks

The [progress timing benchmark](docs/progress-timing.md) covers the phases and ETA estimates shown during previews and export.

```bash
# Run core unit and integration tests:
cargo test

# Run kernel micro-benchmarks at 1080p and 4K:
cargo run --release --example bench

# Run a ~30-second CPU, GPU, memory, and disk benchmark for Restframe:
cargo run --release --bin restframe-cli -- --benchmark
```

---

## Standalone GUI Application

The standalone GUI (`restframe-gui`) provides a visual workbench for video processing without requiring DaVinci Resolve:

### Panogif controls

The recommended solver is **Adaptive (Auto + DIS) + BA**. It checks KLT against dense motion and uses [AI matching](#ml-models-and-gpu) when available. When a turn fails to line up or the camera path jumps, it can revisit an entire interval and compare the repaired path against the original. **Affine LK** gives the original planar result, and its **Track model** menu lets you compare photometric models. In the CLI, a `--motion-mode` or `--track-model` other than the default selects Affine LK, because only that solver uses them. The [native benchmark](tools/tracker_lab/README.md#native-panogif-camera-paths) compares coverage, timing and overlap on the fireworks clip. Poor tracking during a flash can still produce a convincing inlier count. Inspect stationary edges with the seam overlay.

| Control | What to choose |
|---|---|
| Solver | KLT tracks corners over time. DIS uses a dense grid of patches. RootSIFT matches distinctive details across large jumps. All three fit a global camera path with bundle adjustment (BA). |
| Projection | Auto uses a cylinder for rotation sweeps over 45° and follows the dominant pan direction. Affine LK always uses a plane, and so do shots whose movement is not a turn or a zoom, such as walking past a wall. |
| Wrap 360° loop | For horizontal sweeps of at least 330°, Auto wraps only if at least two corroborated background pairs agree with a median alignment error of at most 2.5% of the longer frame dimension. Otherwise it keeps the full strip. Choose Cylindrical with wrapping enabled or Stacked 360° to override the check. Check the seam overlay for doubled scenery. |
| Auto break point | Chooses cuts together across all rows, preferring places that keep foreground masks clear. Turn it off to set the angle by hand. This changes the spatial cut, independently of Trim for loop. |
| Flatten rows | For a horizontal 360° pan, choose **Stacked 360°**, **2** rows and **Natural**. **Straighten** shifts columns vertically to reduce broad waves, using the same curve on every lap. Reduce it if a roofline bends. **Edge trim** limits the total height cropped from the top and bottom of each row. Lower it if the subject gets clipped. **Original** resets both controls to zero, the default. The controls also work on a single cylindrical 360° strip. In the CLI, use `--projection stacked-360 --stack-rows 2 --straighten-360 80 --trim-360 18` for the same preset. |
| Buildings | Choose **Buildings** to give long rooflines and railings priority over the outline of the strip. Restframe looks for repeated edges in overlapping 45° views. It combines them into one correction shared across all rows and laps. **Follow straight edges** lets you compare the effect at the same strength and trim. If different edges bend in opposite directions, lower **Straighten** to find a compromise. The CLI equivalent of the Buildings preset is `--structure-360 --trim-360 18`. |
| Zooming | Needs no setting. The BA solvers measure the zoom of every frame if a fixed focal length does not explain the shot, so you can zoom or switch lenses while filming. AI matching also finds its way across zooms too fast to follow. While a person fills most of the picture, the tracker can follow them instead of the background, and those frames end up in the wrong place. |
| Canvas | The default is the ML mask when the [AI models](#ml-models-and-gpu) can run, and Medoid otherwise. With Affine LK, the CLI always defaults to First view. First view keeps the first observation. Medoid chooses a real sample near the typical color. Motion mask excludes suspected foreground when background samples exist. Use a BA solver for motion cues. |
| Whole panorama from the start | Shows the finished canvas on every frame and plays the current frame over it. Off by default, so the canvas is revealed as the camera moves. In the CLI, pass `--full-canvas`. |
| Trim for loop | Cuts the export to the frames that loop with the least visible jump. It compares the finished output, including a few frames either side of the jump so that motion carries on in the same direction, and prefers longer loops. A loop is at least a quarter of the shot, or one second. The whole panorama shows throughout. Restframe reports the frames it chose and how visible the jump is: a shot that never returns to where it was stays nearly whole, with a jump. In the CLI, pass `--trim-for-loop`; `--start-frame` and `--end-frame` limit the search. |
| Crop to the subject | Shows only the part of the canvas the subject passes through. The crop covers the whole shot and does not move. Off by default. **Breathing room** sets the space on each side as a percentage of the subject's size in one frame, so it means the same at any resolution. Lower is tighter. The default is 25%. In the CLI, pass `--crop-to-subject` or `--crop-room 40`. |
| Crop by hand | Keeps the part of the finished panorama that you choose. The preview shows the whole canvas with a frame over it. Drag the edges or corners, drag inside to move it, or type the numbers in the side panel. Enter or **Done** keeps the crop and Esc goes back to the previous one. Exports save exactly the framed part, in every format, with even sides where the canvas allows. The crop stays put for the whole clip and is removed when you open another one. It replaces **Crop to the subject**, which it can start from, and batches leave it out. Only in the GUI. |
| Live frame | Full box preserves the frame. Feathered box softens its edges. Subject cutout and Subject + viewfinder work best with a clean plate. |
| Overlay | Tracks shows accepted points in green and rejected points in red. Matte shows subject opacity. Seam difference amplifies misalignment and exposure changes. Overlays also appear in exports. |
| Refine alignment | Optional translation refinement against the revealed background, capped at two pixels per axis. |
| Correct lens distortion | On by default. Restframe measures barrel or pincushion distortion from how the background moves through the frame, so it needs no lens profile. It corrects a shot only if the distortion also explains parts of the shot it was not measured on, and does so better than a shot without distortion could. Otherwise the frames are used as they are. Small pans, zooms, walking shots and stabilized footage are usually left alone. The corrected frames have slightly curved edges. Turning it off does not repeat the tracking. Needs a BA solver. In the CLI, pass `--no-lens-correction` to turn it off. |
| Correct parallax | Experimental 16 × 9 mesh for small local shifts. Strong depth changes and occlusions can still leave seams. |

Camera analysis uses the entire shot, including frames outside the export range. Unsupported poses leave the accumulated background visible. Split unrelated shots before processing. The canvas has a 2 GiB limit. Clean plates sample up to 31 evenly spaced frames within a separate 192 MiB source cache. Parts of the canvas that fewer than five of them show get more, within another 192 MiB. Every reachable frame contributes to reveal timing. If the background is never visible, a real observed color remains, but with the ML mask a small scrap of a person is filled from its surroundings.

The subject is whatever moves against the still scene, which works for people, animals, vehicles or fireworks. If MODNet is installed, its people mask is used where it follows the movement, so ropes, shadows and bystanders do not widen the crop, and where a person holds still. If several things move, the crop keeps the largest areas of movement. If nothing stands out, Restframe says so and shows the whole canvas.

### Watching the work

While Restframe prepares a preview, exports or runs a batch, it shows what it is working on. Every picture comes from the job itself:

| Phase | Picture |
|---|---|
| Decode, Read tracking frames | The frame being read. |
| Track camera | The frame with the points being followed. Green dots are used, and rose crosses are ignored. Affine LK shows two neighboring frames laid over each other instead. |
| Match revisits | Two frames of the same place beside each other, with lines between the details they share. The earlier frame then moves to where it belongs on the later one. Orange is the earlier frame, blue is the later one, and gray is where they match. An arrow and the caption say how the camera moved between them. A ring means that it points at the same place again. |
| Optimize camera path | The same overlay at full detail as each step lines the frames up. In a wide enough view, a map also shows the path before (dashed) and now (solid). |
| Build panorama | Each frame landing on the canvas, then the background being refined. |
| Find loop | Each frame as it will look, then the start of the chosen loop laid over its end. The timeline marks the part that is kept. |
| Render and write | The finished frames. |

Previews and batches show the work in the main view. Exports show a small picture in the sidebar, where **Enlarge** moves it to the main view. **Show the work** turns it off. The work never waits for the pictures.

### CLI example

```sh
cargo build --release --features cli --bin restframe-cli
target/release/restframe-cli --video shot.mp4 --track-solver klt-ba --projection auto --canvas-mode motion-masked --live-mode subject --output-file result.mp4
python tools/tracker_lab/render_grid.py shot.mp4 scratch/comparison
```

`--mode panorama` makes one still picture of the scene instead, as PNG, TIFF or JPEG:

```sh
restframe-cli --dir burst --mode panorama --output-file scene.tif
```

`--fps` sets how fast images play. A video keeps its own rate without it. With it, the video keeps its speed, and frames are dropped or repeated.

Use `--help` for all choices, including `--full-canvas`, `--no-lens-correction`, `--mesh`, `--polish-to-canvas` and `--diagnostic`. The comparison script writes four labeled solver renders into a synchronized grid with FFmpeg. Use a dedicated output directory because rerunning replaces those files.

### Batch processing

Run the same settings over many videos, one after another. A video that fails is reported and the next one starts.

In the GUI, choose **Batch videos…**, then **Add videos…** to select files or **Add folder…** for every video directly inside a folder. You can also drop files or a folder of videos on the window. The batch uses the settings from the main panel as they are when you start it.

```sh
restframe-cli --video-dir footage
restframe-cli --videos a.mp4 b.mov --output-dir results --format gif
```

- Results are named `<video>_restframe` and saved beside each video, or in the folder you choose. Image formats get a folder per video. If a folder has `a.mov` and `a.mp4`, the names become `a_mov_restframe` and `a_mp4_restframe`.
- Videos that already have a result are skipped, so running a batch again retries only what failed. Restframe does not check which settings made a result. Use **Replace existing results** or `--overwrite` after changing them.
- The progress bar gives each video a width in proportion to its frames. Green lines separate the videos, and orange lines separate the [phases of each](docs/progress-timing.md#progress-bar) by how long they usually take.
- Folder scans leave out earlier `_restframe` results and do not look in subfolders.
- Frames are unpacked to the temp folder, one video at a time, and deleted afterwards. If Restframe crashes or is ended, the next start deletes what it left there, and any unfinished result. Long or 4K videos can need tens of gigabytes. Set the `TMP` environment variable to use another drive (`TMPDIR` on Linux and macOS). On Windows a video fails if less than 2 GB is left.
- The CLI exits with 1 if any video failed or the batch was cancelled. With `--progress-json`, each line has an `item` with the video's state, and only the last line has `is_complete` set.

### ML models and GPU

Restframe gets the AI models and ONNX Runtime, which runs them, by itself. The app does it when it starts and something is missing, and the CLI does it before the first export that uses them. That is about 90 MB, once. Every file is pinned to one version and checked against its SHA-256 checksum. Until then, or without an internet connection, Restframe uses KLT and the medoid.

| What | From | License |
|---|---|---|
| `disk.onnx`, `lightglue_disk.onnx` | [LightGlue-ONNX v1.0.0](https://github.com/fabio-sim/LightGlue-ONNX/releases/tag/v1.0.0) | Apache 2.0 |
| `modnet.onnx` | [Xenova/modnet](https://huggingface.co/Xenova/modnet) | Apache 2.0 |
| ONNX Runtime 1.24.4 (1.23.2 on Intel Macs) | NuGet on Windows, [GitHub](https://github.com/microsoft/onnxruntime/releases) elsewhere | MIT |
| DirectML 1.15.4, on Windows | [NuGet](https://www.nuget.org/packages/Microsoft.AI.DirectML/1.15.4) | Microsoft's own |

- `restframe-cli --ml-download` gets them ahead of time, for example on a server. It needs `curl`, and `tar` on macOS and Linux.
- To stop automatic downloads, turn them off in **Settings**, pass `--no-download`, or set `RESTFRAME_NO_DOWNLOAD=1`, which covers the app and the CLI.
- `--ml-download-superpoint`, or the button in **Settings**, gets SuperPoint. That never happens by itself, because its license allows only noncommercial research.

They are kept in `restframe/models` and `restframe/runtime-1` in the platform data directory, such as `%LOCALAPPDATA%\restframe` on Windows. A `models` folder beside the program or one folder up is used first. `--ml-models-dir` or `RESTFRAME_MODELS_DIR` selects another folder for the models. To use an ONNX Runtime of your own (1.22 or newer), set `ORT_DYLIB_PATH` to its shared library or put it beside the program.

| Graph | Expected tensors |
|---|---|
| `disk.onnx` | Float input [1,3,H,W] in [0,1], padded to multiples of 16. Restframe repeats its grayscale frame in all three channels. Outputs `keypoints` in pixel coordinates and float `descriptors` [1,N,128]. |
| `lightglue_disk.onnx` | The same as `lightglue_sp.onnx`, with `desc0`, `desc1` [1,N,128]. |
| `superpoint.onnx` | One grayscale float input [1,1,H,W] in [0,1], padded to multiples of eight. Outputs `keypoints` in pixel coordinates and float `descriptors` [1,N,256]. |
| `lightglue_sp.onnx` | Normalized float `kpts0`, `kpts1` [1,N,2] and float `desc0`, `desc1` [1,N,256]. Outputs int64 `matches` or `matches0` with two indices per row or a leading batch index, plus float `mscores`, `mscores0` or `scores`. |
| `modnet.onnx` | RGB float [1,3,512,512] in [−1,1]. The first output is a 512 × 512 foreground alpha map. |

`--track-solver ml-ba` combines keyframe inference with KLT. `--canvas-mode ml` uses MODNet. While a model is missing, its choice in the GUI is off, and the CLI falls back to KLT tracking or the medoid canvas with a warning. Otherwise both are the default. To turn them off, pass `--track-solver klt-ba --canvas-mode medoid` or choose those in the GUI.

The tracker needs a point detector and the LightGlue model trained for it: DISK or SuperPoint. With both installed, Restframe uses SuperPoint.

| | DISK | SuperPoint |
|---|---|---|
| License | Apache 2.0 | Noncommercial research only, and you may not pass it on |
| Frames placed within 2 pixels, 20 frames apart | 64.3% | 65.0% |
| The same in the dark | 67% | 76% |
| The same with flashes | 54% | 38% |
| Time to match two new frames, RTX 4070 Ti with CUDA | 36 ms | 15 ms |
| The same on a Ryzen 9 9950X CPU | 0.4 s | 0.1 s |

The first three rows come from 84 generated shots whose camera movement is known. KLT alone places 53.4% of those frames. On 13 real clips the two scored nearly the same.

The names in the LightGlue-ONNX release are `disk.onnx` and `disk_lightglue_fused_cpu.onnx`, or `superpoint.onnx` and `superpoint_lightglue_fused_cpu.onnx`. Despite their names, these matchers also run on CUDA.

Restframe matches the 512 strongest SuperPoint points of each frame, or the 1,024 strongest DISK points. DirectML and QNN compile a model again whenever its input size changes, which took far longer than the matching itself. On those devices frames with fewer points are filled up with blank ones, and the sizes are set when the model is opened. That works for inputs whose dimensions are named as in the sources above: `num_keypoints0` and `num_keypoints1`, `height` and `width`. With other names it still runs, but more slowly.

#### CUDA (NVIDIA GPUs)

Restframe tries CUDA first and falls back to the CPU with a message. On Windows, put these in one folder and point `ORT_DYLIB_PATH` at the `onnxruntime.dll` in it:

- the DLLs from the `onnxruntime-win-x64-gpu_cuda12` [ONNX Runtime release](https://github.com/microsoft/onnxruntime/releases)
- the DLLs from NVIDIA's `nvidia-cuda-runtime-cu12`, `nvidia-cublas-cu12` and `nvidia-cudnn-cu12` wheels on PyPI (a wheel is a zip archive)

This was tested with ONNX Runtime 1.32.0 and an RTX 4070 Ti. With SuperPoint, a 150-frame 720×1280 export with `--track-solver ml-ba --canvas-mode ml` took about 5.5 s with CUDA and 15.5 s on a Ryzen 9 9950X CPU.

#### Windows releases

`.\packaging\build_win_release.ps1` builds for x64 and ARM64 and writes `restframe-windows-x64.zip` and `restframe-windows-arm64.zip` to `target\windows-release`. FFmpeg is not included. Restframe downloads ONNX Runtime and the models, and the zips have the Visual C++ runtime that ONNX Runtime needs. The Windows build scripts replace your own folder names in the programs, and stop if one is left.

To also write `restframe-windows-x64-ai.zip` and `restframe-windows-arm64-ai.zip`, for computers without internet access, run `restframe-cli --ml-download`, download `Microsoft.ML.OnnxRuntime.DirectML` and `Microsoft.AI.DirectML` from NuGet, and pass `-ModelsDir "$env:LOCALAPPDATA\restframe\models" -Nupkg <both files>`. They contain DISK, LightGlue and MODNet. The script leaves SuperPoint out, because its license does not let you pass it on.

#### Windows on ARM64 (NPU and GPU)

Build the native ARM64 GUI and CLI with ML enabled using `.\packaging\build_win_arm64.ps1` (or directly with `cargo build --release --target aarch64-pc-windows-msvc --features gui --bin restframe-gui --bin restframe-cli`). When cross-compiling from an x64 Windows PC, install Visual Studio's C++ ARM64 build tools component.

Restframe downloads the DirectML version by itself. To use the NPU, or another version, put the Windows ARM64 ONNX Runtime DLLs beside `restframe-gui.exe` and `restframe-cli.exe` (or pass `-Nupkg` / `-RuntimeDir` to `build_win_arm64.ps1`, or point `ORT_DYLIB_PATH` at `onnxruntime.dll`):

- **Qualcomm Snapdragon NPU & Adreno GPU (QNN):** download `Microsoft.ML.OnnxRuntime.QNN` (or `Qualcomm.ML.OnnxRuntime.QNN`) from NuGet (a `.nupkg` is a zip archive) and extract `runtimes/win-arm64/native/` (`onnxruntime.dll`, `QnnHtp.dll`, `QnnGpu.dll`, `QnnSystem.dll`, `QnnHtpPrepare.dll`, and the `QnnHtpV*` libraries). By default Restframe tries the Hexagon NPU (`QnnHtp.dll`, FP16) first, then the Adreno GPU (`QnnGpu.dll`), then the CPU. Fixed-shape `modnet.onnx` maps cleanly to the NPU, whereas dynamic-shape graphs (the point detector and LightGlue) may fall back to GPU or CPU depending on your QNN/ONNX Runtime version.
- **DirectML (any Windows DirectX 12 GPU, ARM64 or x64):** extract `runtimes/win-arm64/native/onnxruntime.dll` from `Microsoft.ML.OnnxRuntime.DirectML` and `DirectML.dll` from `Microsoft.AI.DirectML` (`runtimes/win-arm64/native/` or `bin/arm64-win/`) into the same folder. Restframe preloads the bundled `DirectML.dll` before loading ONNX Runtime and enables the sequential, non-memory-pattern session options DirectML requires.
- **DirectML with masks on the Snapdragon NPU:** keep the DirectML files above, ONNX Runtime 1.24.1 or newer, and add a folder named `npu` inside the models folder. MODNet then runs on the NPU, while the point detector and LightGlue stay on the GPU. If the NPU does not work, Restframe uses the GPU. The folder needs:
  - from `runtimes/win-arm64/native/` in the NuGet package `Qualcomm.ML.OnnxRuntime.QNN` 2.x: `onnxruntime_providers_qnn.dll`, `QnnHtp.dll`, `QnnSystem.dll`, `QnnHtpV73Stub.dll`, `libQnnHtpV73Skel.so` and `libqnnhtpv73.cat`
  - `modnet.onnx` compiled for the chip with `packaging/compile_npu_model.py`, which is set up for the Snapdragon X Elite

`restframe-cli --ml-check` times the tracking models and MODNet on each device, and compares the masks with the CPU's. When a model is slow on a graphics processor, Restframe also times it on the CPU and keeps the faster one, separately for each model. `RESTFRAME_ML_DEVICE=cpu` puts everything on the CPU. The NPU path has been checked in Qualcomm's emulator, not yet on a real NPU.

| Variable | Effect |
|---|---|
| `RESTFRAME_ML_DEVICE` | Select the inference backend: `auto` (default: the `npu` folder for MODNet, then CUDA, then QNN NPU/GPU, then DirectML GPU, then CPU), `cpu`, `cuda`, `gpu`, `npu`, `qnn` / `qnn-npu`, `qnn-gpu`, `directml` / `dml`, or `directml-npu`. |
| `RESTFRAME_ML_THREADS=<n>` | ONNX Runtime threads. The default is 2 on GPU/NPU. On CPU it is three quarters of the physical cores, from 2 to 12. A core count chosen in the GUI's **Settings** overrides this on CPU. |

### Experimental border fill

Switch to **Border Fill (experimental)** for rotation, zoom, temporal search, wipe comparisons and hole diagnostics. The OpenFX controls are described below.

### Media & Export Support

- **Video Files**: Open MP4, MOV, MKV, AVI, WebM with automatic audio stream extraction and asynchronous background decoding.
- **Image Sequences**: Open folders of numbered PNG, JPEG, TIFF, or OpenEXR frames with an in-RAM LRU cache. Photos are turned upright as the EXIF tag of the first one says. The exported ones must all be the same size.
- **Built-in Demo**: Launches with a synthetic animated moving sequence when no footage is loaded.
- **Export preview**. Open **Export** to adjust quality, encoding speed, maximum size and frame rate under **Output options**. **Preview export** loops the first 30 output frames of the selected range or trimmed loop, without sound. Changing a setting prepares a fresh sample. Press Space to pause and use the arrow keys to inspect frames. Turn off the preview to return to the editor view. The sample uses the selected encoder and scales playback to at most 1024 pixels on the longer side. Compression can vary slightly in a longer video.
- **Batch Sequence & Video Exporter**: An export never replaces a file it is made from. It stops with an error instead.
  - **Animated GIF (`.gif`)**: One palette for the whole clip, chosen from a sample of its frames. Frames are compressed in parallel, and pixels that hardly change are not stored again. At most 50 fps, because browsers slow down faster GIFs.
  - **Animated WebP (`.webp`)**: Full color and see-through areas, in smaller files than GIF.
  - **Video Containers**: MP4 (H.264 / AAC), MP4 (H.265 / AAC), MP4 (AV1 / AAC), QuickTime MOV (ProRes 422 / PCM Audio, or 422 HQ at high quality) with audio stream multiplexing.
  - **Image Sequences**: Lossless PNG, high-quality JPEG, and uncompressed TIFF. Sound is saved beside them as a WAV file of the exported frames.

In the app, an export uses the camera path, panorama, subject and loop that the preview has already worked out. If the preview is still working on them, the export waits and shows that progress as its own. Settings changed since then only repeat the steps they affect. **Re-fold canvas** starts over for both. Batches, the CLI, and Affine LK with the other Panogif options at their defaults work everything out themselves.

---

## Using Restframe as a Rust Library

Add `restframe` to your `Cargo.toml`:

```toml
[dependencies]
restframe = { path = "path/to/restframe" }
```

### Key Modules & Capabilities

- **[`restframe::math`](src/math.rs)**: Hand-rolled 3×3 projective transform matrix `Mat3`, 2D vector `Vec2`, and 6-parameter affine linear system solver (`solve6`).
- **[`restframe::motion`](src/motion.rs)**: 4-level pyramidal inverse-compositional Lucas-Kanade optical flow solver with Huber loss residual gating.
- **[`restframe::trajectory`](src/trajectory.rs)**: Consecutive-frame motion link storage, chain composition forward/backward, and agreement gating.
- **[`restframe::photometric`](src/photometric.rs)**: Linear-light per-channel gain estimator, transfer function conversions (`sRGB`, `Rec.709`), and median exposure reference composition.
- **[`restframe::panorama`](src/panorama.rs)**: Multi-frame stationary background canvas layout planner, center-outward folding, and first-writer vs. consensus weighting.
- **[`restframe::panogif`](src/panogif.rs)**: Progressive canvas layout, clean plates, live compositing and diagnostics.
- **[`restframe::infill`](src/infill.rs)**: Smooth harmonic boundary PDE diffusion (pull-push algorithm) for filling residual holes.
- **[`restframe::stitch`](src/stitch.rs)**: Cell accumulator `Accum`, ghost rejection gates, and parallel 2-pass exact squared Euclidean Distance Transform.
- **[`restframe::image`](src/image.rs)**: Typed buffer views `ImageView`, scanline writers `RowWriter`, and bilinear interpolation kernels.

---

## Parameters & Controls (OpenFX & GUI)

| Parameter | Identifier | Description |
|---|---|---|
| **Input / Transform Mode** | `transformMode` | `Apply Here`: Plugin performs rotation/shift analytically.<br>`Pre-Transformed`: Inpaints footage already transformed upstream. |
| **Rotation** | `rotation` | Counter-clockwise rotation angle in degrees. |
| **Scale & Pan** | `scale`, `panX`, `panY` | Zoom factor and horizontal/vertical canvas translation. |
| **Motion Mode** | `motionMode` | `Hybrid`: LK optical flow seeded with analytic estimate (recommended).<br>`Estimated`: Pure optical flow tracking.<br>`Analytic`: Direct geometric curves. |
| **Temporal Window** | `temporalWindow` | Maximum search radius in frames for temporal donors ($0\dots 30$). |
| **Search Future Frames** | `useFuture` | Searches forward in time ($T+k$) as well as backward ($T-k$). |
| **Match Exposure** | `matchExposure` | Measures linear-light channel gains between frames to eliminate brightness drift. |
| **Temporal Decay** | `temporalDecay` | Recency weight falloff ($0.05\dots 1.00$) for temporal frame contributions. |
| **Panorama Span** | `panoramaSpan` | Number of frames composited into the multi-frame background canvas ($0\dots 480$). |
| **First-Writer Weight** | `panoramaFirstWriter` | `0.0` = Pure consensus average across all frames.<br>`1.0` = First writer wins completely (sharpest reference pixels). |
| **Border Source** | `borderSource` | Blend balance between streaming nearest frames (`0.0`) and panorama consensus (`1.0`). |
| **Ghost Rejection** | `ghostThreshold` | Maximum allowed luma deviation to discard transient foreground moving objects ($0.00\dots 1.00$). |
| **Seam Feather** | `featherWidth` | Width in pixels over which each contributing frame fades out towards its edge. |
| **Fallback Infill** | `fallbackFill` | `Diffuse`: Harmonic boundary PDE diffusion (soft, directionless).<br>`Extend`: Nearest Voronoi pixel stretch.<br>`Mirror`: Seam reflection.<br>`Transparent`: Zero alpha for downstream comp. |
| **Diagnostic View** | `debugView` | `Off`, `FillMask` (green filled / magenta hole), `TemporalDepth` (heatmap), `BorderOrigin` (source path). |

---

## How It Works

```text
        +-- clipGetImage(T)  --> coverage mask -> hole list -> distance field
        |
        |   once per run, cached on the instance:
render -+-- consecutive links W(n -> n+1) --> chained camera path
        |        |                                    |
        |        v                                    v
        |   fold every frame in span ------> MOTION PANORAMA (consensus)
        |                                             |
        |   per frame, chain-seeded:                  |
        +-- clipGetImage(T±1, T±2, ...) --> accumulate (nearest)
        |                                             |
        |                          Border Source blends the two
        |                                             v
        +--------------------------------------> resolve: choose source,
                                                  fallback, single blit
```

### 1. Matrix Chain & Alignment
- **Canonical Space Transform**: The user transform `M` is defined in resolution-independent space and conjugated into pixel coordinates so render scale and pixel aspect ratio never affect the math.
- **Chained Optical Flow**: Alignment between distant frames is composed from consecutive 1-frame links `W(T -> T±k)` using a 4-level luma pyramid with Huber-clipped residuals, defeating capture-range limits and preventing large moving foreground objects from throwing off the solve.

### 2. Motion Panorama Canvas
- Every frame in a run is inverse-transformed and folded into a stationary background canvas anchored to the reference frame's source space.
- A 2 GB ceiling (`DEFAULT_BUDGET_CELLS = 64 << 20`, 32 bytes/cell) is enforced by trimming the temporal frame range outward from the reference rather than downscaling spatial resolution, preserving 1:1 crispness.

### 3. Progressive Panorama (Panogif)
- Renders directly in stationary canvas coordinates: the camera motion is removed, the scene stands still, and the live video frame travels across the accumulated scenery.
- The whole-shot renderer stores reveal timing separately from color. Scrubbing changes the visibility threshold without rebuilding the plate. The legacy incremental renderer clears cells revealed after the target frame.

### 4. Ghost Rejection & Photometric Alignment
- **Luminance Deviation Gate**: The initial sample anchors consensus for a hole pixel; transient foreground objects deviating past `Ghost Rejection` are discarded.
- **Linear-Light Gain Normalization**: Measures per-channel exposure gains on overlapping regions in linear light, placing contributing frames into the reference frame's exposure before compositing.

### 5. Seams & Infill
- **Vector Distance Transform**: 2-pass parallel exact squared Euclidean Distance Transform (Felzenszwalb & Huttenlocher) computes both the blend weight and Voronoi site coordinates simultaneously.
- **Harmonic Infill (`Diffuse`)**: Multiscale pull-push harmonic PDE boundary diffusion fills any residual unreachable corners without directional streaking.

---

## Codebase Layout

| Module / Path | Description |
|---|---|
| [`src/ofx/`](src/ofx/) | Raw C ABI bindings: types, suite vtables, string constants, host globals. |
| [`src/plugin.rs`](src/plugin.rs) | OFX plugin entry point, action dispatcher, descriptor, lifecycle. |
| [`src/clip.rs`](src/clip.rs) | RAII wrapper `Image` managing `clipGetImage` / `clipReleaseImage`. |
| [`src/render.rs`](src/render.rs) | Render orchestration, coordinate mapping, and temporal search loop. |
| [`src/params.rs`](src/params.rs) | Parameter definitions, handles, descriptions, and per-render snapshots. |
| [`src/motion.rs`](src/motion.rs) | 4-level image pyramids & inverse-compositional Lucas-Kanade optical flow. |
| [`src/warp.rs`](src/warp.rs) | Inverse warp kernels, row indexers, and scanline blit compositors. |
| [`src/stitch.rs`](src/stitch.rs) | Cell accumulator `Accum`, ghost gates, and parallel 2-pass EDT. |
| [`src/trajectory.rs`](src/trajectory.rs) | Inter-frame camera path links, chain composition, agreement gate. |
| [`src/panorama.rs`](src/panorama.rs) | Panorama canvas layout planning, center-outward folding, consensus sampling. |
| [`src/panogif.rs`](src/panogif.rs) | Progressive panorama canvas engine, live frame overlay, fast rewind. |
| [`src/photometric.rs`](src/photometric.rs) | Linear-light channel gain estimation, exposure chain composition. |
| [`src/infill.rs`](src/infill.rs) | Harmonic PDE diffusion infill for residual holes. |
| [`src/instance.rs`](src/instance.rs) | Per-instance scratch arena and cross-render link cache. |
| [`src/image.rs`](src/image.rs) | Typed buffer views `ImageView`, `RowWriter`, bilinear samplers. |
| [`src/math.rs`](src/math.rs) | Projective matrix `Mat3`, vector `Vec2`, 6×6 linear system solver. |
| [`src/viewer.rs`](src/viewer.rs) | Pictures of the work in progress, made only while something displays them. |
| [`src/bin/restframe_gui/`](src/bin/restframe_gui/) | Standalone desktop GUI application with eframe/egui. |
| [`examples/bench.rs`](examples/bench.rs) | Micro-benchmarks for 1080p and 4K kernel throughput. |
| [`tests/`](tests/) | End-to-end integration test suites for pipeline and panorama fill. |

---

## License

Dual-licensed under either **MIT** or **Apache-2.0** at your option.
