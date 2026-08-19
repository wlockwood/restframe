# Teffy — Temporal Border Fill & Progressive Panorama

An OpenFX plugin for DaVinci Resolve (and a standalone cross-platform GUI & Rust library) that removes the black wedges left by an arbitrary rotation (horizon levelling, a 45° dutch, a stabilisation solve) **without zooming in and without smearing a blur across the edge**, as well as an un-panned **Progressive Panorama (Panogif)** generator.

The uncovered pixels are synthesised from the footage itself: neighbouring frames are registered to the current one along the camera path, back-projected into the hole, and stitched with photometric exposure alignment, ghost rejection, and a feathered seam. If the camera moved at all — and for a handheld shot that needs levelling, it did — the content that belongs in those corners was visible a few frames ago.

Written in pure Rust, no C++ shim, no OFX SDK dependency. The C ABI is bound directly.

---

## Quick Start & Building

Requires **Rust 1.77** or newer. The only core runtime dependency is `rayon`.

> [!TIP]
> **Debug vs. Release Builds**:
> * `cargo build` and `cargo run` create unoptimized debug binaries in `target/debug/`.
> * `cargo build --release` and `cargo run --release` create optimized binaries in `target/release/`.
> * For smooth video playback, real-time scrubbing, and fast exports, always run with `--release`.

### 1. Standalone GUI (`teffy-gui`)

Teffy includes a standalone desktop application with interactive viewport controls, timeline scrubber, and batch exporter:

```bash
# Build & Run (Release mode — recommended for real-time playback):
cargo run --release --bin teffy-gui --features gui

# Build & Run (Debug mode):
cargo run --bin teffy-gui --features gui

# Compile standalone executable only:
cargo build --release --bin teffy-gui --features gui
# Windows binary: target\release\teffy-gui.exe
# macOS / Linux:  target/release/teffy-gui
```

### 2. OpenFX Plugin (for DaVinci Resolve)

```bash
# Compile the release OFX dynamic library:
cargo build --release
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
# macOS / Linux — system-wide install:
sudo ./packaging/install.sh

# ...or per-user:
./packaging/install.sh ~/OFX
export OFX_PLUGIN_PATH=~/OFX
```

### 3. Tests & Micro-Benchmarks

```bash
# Run full automated test suite (56 unit tests + integration tests):
cargo test

# Run kernel micro-benchmarks at 1080p and 4K:
cargo run --release --example bench
```

---

## Standalone GUI Application

The standalone GUI (`teffy-gui`) provides a visual workbench for video processing without requiring DaVinci Resolve:

### Dual Operating Modes

1. **🎯 Temporal Border Fill Mode**:
   - **Interactive Geometry**: Live counter-clockwise rotation slider, angle presets (`-90°`, `0°`, `+90°`, `180°`), uniform scale zoom, and subpixel pan translation.
   - **Temporal SIMD Search**: Configurable search window radius, forward/backward bidirectional search, temporal decay weighting, and photometric exposure matching.
   - **Interactive Viewport**: Real-time zoom & pan, interactive Before/After **Wipe Split** bar, Side-by-Side comparison, and diagnostic masks (`Fill Mask`, `Temporal Depth Heatmap`, `Border Origin`).
   - **Seamless Compositing**: Vector distance transform edge feathering, ghost outlier rejection, and fallback infill (`Diffuse`, `Extend`, `Mirror`, `Transparent`).

2. **🎞 Progressive Panorama (Panogif) Studio**:
   - **Fixed-Scene Shot Un-Panner**: Inverts camera motion and composites every frame into a single expanding stationary canvas anchored to frame 0.
   - **Wandering Live Frame Overlay**: Toggle the live video frame drifting over the accumulated scenery, or view the clean progressive background canvas alone.
   - **Photometric Normalization**: Linear-light gain matching across overlapping frames to eliminate auto-exposure drift banding.
   - **Real-Time Live HUD Diagnostics**: Displays swept canvas dimensions ($W \times H\text{ px}$), budget scale factor, live RAM usage ($N\text{ MB} / 2{,}048\text{ MB}$ budget), tracked run frame range, and scene coverage percentage.
   - **Instantaneous Scrubbing**: $O(1)$ instant reverse scrubbing without re-decoding past frames.

### Media & Export Support

- **Video Files**: Open MP4, MOV, MKV, AVI, WebM with automatic audio stream extraction and asynchronous background decoding.
- **Image Sequences**: Open folders of numbered PNG, JPEG, TIFF, or OpenEXR frames with an in-RAM LRU cache.
- **Built-in Demo**: Launches with a synthetic animated moving sequence when no footage is loaded.
- **Batch Sequence & Video Exporter**:
  - **Animated GIF (`.gif`)**: 2-pass differential palette optimization (`palettegen` + `paletteuse`) for crystal-clear looping Panogif animations.
  - **Video Containers**: MP4 (H.264 / AAC), MP4 (H.265 / AAC), QuickTime MOV (ProRes 422 HQ / PCM Audio) with audio stream multiplexing.
  - **Image Sequences**: Lossless PNG, high-quality JPEG, and uncompressed TIFF.

---

## Using Teffy as a Rust Library

Add `teffy` to your `Cargo.toml`:

```toml
[dependencies]
teffy = { path = "path/to/teffy" }
```

### Key Modules & Capabilities

- **[`teffy::math`](src/math.rs)**: Hand-rolled 3×3 projective transform matrix `Mat3`, 2D vector `Vec2`, and 6-parameter affine linear system solver (`solve6`).
- **[`teffy::motion`](src/motion.rs)**: 4-level pyramidal inverse-compositional Lucas-Kanade optical flow solver with Huber loss residual gating.
- **[`teffy::trajectory`](src/trajectory.rs)**: Consecutive-frame motion link storage, chain composition forward/backward, and agreement gating.
- **[`teffy::photometric`](src/photometric.rs)**: Linear-light per-channel gain estimator, transfer function conversions (`sRGB`, `Rec.709`), and median exposure reference composition.
- **[`teffy::panorama`](src/panorama.rs)**: Multi-frame stationary background canvas layout planner, center-outward folding, and first-writer vs. consensus weighting.
- **[`teffy::panogif`](src/panogif.rs)**: Progressive panorama canvas accumulator, anchor layout sizing, live frame overlay, and $O(1)$ fast rewind.
- **[`teffy::infill`](src/infill.rs)**: Smooth harmonic boundary PDE diffusion (pull-push algorithm) for filling residual holes.
- **[`teffy::stitch`](src/stitch.rs)**: Cell accumulator `Accum`, ghost rejection gates, and parallel 2-pass exact squared Euclidean Distance Transform.
- **[`teffy::image`](src/image.rs)**: Typed buffer views `ImageView`, scanline writers `RowWriter`, and bilinear interpolation kernels.

---

## Parameters & Controls (OpenFX & GUI)

| Parameter | Identifier | Description |
|---|---|---|
| **Input / Transform Mode** | `transformMode` | `Apply Here`: Plugin performs rotation/shift analytically.<br>`Pre-Transformed`: Inpaints footage already transformed upstream. |
| **Rotation** | `rotation` | Counter-clockwise rotation angle in degrees. |
| **Scale & Pan** | `scale`, `panX`, `panY` | Zoom factor and horizontal/vertical canvas translation. |
| **Motion Mode** | `motionMode` | `Hybrid`: LK optical flow seeded with analytic estimate (recommended).<br>`Estimated`: Pure optical flow tracking.<br>`Analytic`: Direct geometric curves. |
| **Temporal Window** | `temporalWindow` | Maximum search radius in frames for temporal donors ($0\dots 32$). |
| **Search Future Frames** | `useFuture` | Searches forward in time ($T+k$) as well as backward ($T-k$). |
| **Match Exposure** | `matchExposure` | Measures linear-light channel gains between frames to eliminate brightness drift. |
| **Temporal Decay** | `temporalDecay` | Recency weight falloff ($0.50\dots 1.00$) for temporal frame contributions. |
| **Panorama Span** | `panoramaSpan` | Number of frames composited into the multi-frame background canvas ($0\dots 480$). |
| **First-Writer Weight** | `panoramaFirstWriter` | `0.0` = Pure consensus average across all frames.<br>`1.0` = First writer wins completely (sharpest reference pixels). |
| **Border Source** | `borderSource` | Blend balance between streaming nearest frames (`0.0`) and panorama consensus (`1.0`). |
| **Ghost Rejection** | `ghostThreshold` | Maximum allowed luma deviation to discard transient foreground moving objects ($0.01\dots 1.00$). |
| **Seam Feather** | `featherWidth` | Alpha blend transition width in pixels across native footage seams. |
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
        +--------------------------------------> resolve: seam blend,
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
- Cells record the earliest frame that ever saw each area. $O(1)$ fast rewind allows scrubbing backwards with zero re-decode overhead.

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
| [`src/bin/teffy_gui/`](src/bin/teffy_gui/) | Standalone desktop GUI application with eframe/egui. |
| [`examples/bench.rs`](examples/bench.rs) | Micro-benchmarks for 1080p and 4K kernel throughput. |
| [`tests/`](tests/) | End-to-end integration test suites for pipeline and panorama fill. |

---

## License

Dual-licensed under either **MIT** or **Apache-2.0** at your option.
