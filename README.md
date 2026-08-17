# Teffy — Temporal Border Fill

An OpenFX plugin for DaVinci Resolve that removes the black wedges left by an
arbitrary rotation (horizon levelling, a 45° dutch, a stabilisation solve)
**without zooming in and without smearing a blur across the edge**.

The uncovered pixels are synthesised from the footage itself: neighbouring frames
are registered to the current one, back-projected into the hole, and stitched
with ghost rejection and a feathered seam. If the camera moved at all — and for a
handheld shot that needs levelling, it did — the content that belongs in those
corners was visible a few frames ago.

Written in Rust, no C++ shim, no OFX SDK dependency. The C ABI is bound directly.

---

## Build

Requires Rust 1.77 or newer. The only runtime dependency is `rayon`.

```bash
cargo build --release
cargo test            # 19 tests: geometry, estimator, and full-pipeline
cargo run --release --example bench   # per-kernel timings at 1080p and UHD
```

`cargo test` includes end-to-end tests that run the real warp/accumulate/resolve
path over synthetic buffers — including a frame with a **negative-origin**
bounds rect, which is what a host hands you when a region of definition extends
past the project rectangle and where stride arithmetic usually breaks first.

## Install

An OFX host will not load a bare shared library. It scans for directories named
`*.ofx.bundle` and loads `Contents/<Arch>/<Name>.ofx` from inside — an ordinary
DLL/dylib/so with a different extension.

```text
Teffy.ofx.bundle/
└── Contents/
    ├── Info.plist              (required on macOS, harmless elsewhere)
    ├── Win64/Teffy.ofx         Windows
    ├── MacOS/Teffy.ofx         macOS (universal or arm64)
    └── Linux-x86-64/Teffy.ofx  Linux
```

The scripts build, assemble and install in one step:

```powershell
# Windows — elevated PowerShell for the system-wide location
.\packaging\install.ps1

# ...or per-user, no admin:
.\packaging\install.ps1 -Destination "$env:USERPROFILE\OFX"
[Environment]::SetEnvironmentVariable('OFX_PLUGIN_PATH', "$env:USERPROFILE\OFX", 'User')
```

```bash
# macOS / Linux
sudo ./packaging/install.sh            # system-wide
./packaging/install.sh ~/OFX           # per-user; then export OFX_PLUGIN_PATH=~/OFX
```

Default search paths, which Resolve scans on launch:

| Platform | Path |
|---|---|
| Windows | `C:\Program Files\Common Files\OFX\Plugins` |
| macOS | `/Library/OFX/Plugins` |
| Linux | `/usr/OFX/Plugins` |

`OFX_PLUGIN_PATH` (a `;`-separated list on Windows, `:` elsewhere) is searched in
addition and is the way to install without admin rights.

Restart Resolve. The effect appears in the **OpenFX** library under the group
**Teffy**. On macOS the install script strips the quarantine attribute and
ad-hoc signs the bundle; Resolve silently refuses bundles that fail either check.

---

## Using it

Two ways in, chosen by the **Input** parameter:

**Apply Rotation Here** — set the plugin's own Rotation (and Pan/Pivot) and let
it do the transform. The uncovered region is then known *analytically*: a canvas
pixel is a hole exactly when its back-projection falls outside the source. No
detection heuristic, no threshold to tune.

**Pre-Transformed** — the footage arrives already rotated or stabilised, borders
and all. The plugin detects them by alpha/luma and a 4-connected flood from the
frame edge, so a genuinely dark object in the middle of the shot is not mistaken
for a hole.

Then:

- **Temporal Search** — how many neighbouring frames may be consulted. Raise it
  until the corners fill; each frame costs one clip fetch and one alignment.
- **Alignment** — `Hybrid` (default) seeds the Lucas-Kanade estimator with the
  analytic prediction from the parameter curves and refines it. Use `Analytic`
  only if you have an exact camera solve keyed onto the curves.
- **Ghosting Rejection** — lower is stricter: fewer smeared moving objects in the
  border, more pixels left to the residual fill.
- **Seam Feather** — width of the cross-fade where reconstruction meets footage.
- **Diagnostic View** — `Fill Mask` paints reconstructed pixels green and
  unrecoverable ones magenta. Tune the search window against this, then set it
  back to Off.

---

## How it works

```text
        +-- clipGetImage(T)   --> coverage mask -> hole list -> distance field
        |
render -+-- clipGetImage(T-1) --\
        |   clipGetImage(T+1)    >-- align --> inverse warp --> accumulate
        |   clipGetImage(T-2) --/                                   |
        |        ...                                                v
        +--------------------------------------------> resolve: seam blend,
                                                        fallback, single blit
```

### One matrix chain, derived once

```text
canvas --M(T)^-1--> source(T) --W(T -> T-k)--> source(T-k)
```

`M` is the user transform, built in *canonical* (resolution-independent) space
and conjugated once into pixel space so render scale and pixel aspect ratio never
appear again downstream:

```text
M_pixel = A^-1 · M_canonical · A        where A: pixel -> canonical
```

That conjugation is why a 45° rotation stays circular on anamorphic media and
means the same thing at proxy resolution. `W` comes from the parameter curves,
from Lucas-Kanade, or from LK seeded by the curves. The composed matrix is what
the kernel receives, so a historical sample costs **one 3×3 transform and one
bilinear tap**.

### Alignment

A Baker–Matthews inverse-compositional affine solve on a 4-level luma pyramid.
The 6×6 Hessian is built once per level from the template's steepest-descent
images and reused across iterations, so each iteration is one warp plus a
6-vector accumulation. Residuals are clipped (Huber-like) and outliers past
0.25 luma dropped, which is what keeps a truck driving through frame from
dragging the solve with it.

Each historical frame is aligned **directly** to `T` rather than chained through
the intermediates — no compounding drift across a 30-frame window, and the coarse
pyramid level absorbs the larger baseline. The `analytic_seed_beats_identity_on_a_large_baseline`
test pins exactly that case.

### Ghost rejection

Temporal consensus rejection: the nearest historical sample establishes the consensus anchor
for a hole pixel, and subsequent historical frames must agree with that anchor within
`Ghosting Rejection` (luma deviation). If a moving foreground object (e.g. car or person)
temporarily passes through the background, its samples diverge from the established anchor
and are dropped as outliers, while genuine revealed background content reliably populates
the border.

### Seams

Two feathers, both cheap:

- **Per-contributor**, from each frame's own rectangle edge — computed
  analytically from the sampled coordinate, so no distance transform is needed
  and each contributing frame fades out instead of ending in a hard edge.
- **Against the native footage**, from a parallel exact squared Euclidean Distance Transform
  (Felzenszwalb & Huttenlocher). Storing the *offset* to the nearest native pixel rather than
  the scalar distance costs one extra `i16` per pixel and pays for three things at
  once: the blend weight, exact Voronoi site recovery, and the residual fill
  (`Extend` reads that pixel, `Mirror` reflects through it).

### Performance

- **Zero allocation in the steady state.** Every buffer lives in a per-instance
  `Scratch` arena that is only ever grown. A 4K render would otherwise churn
  ~200 MB per frame through the allocator, and rayon workers contending on
  `malloc` is a hard ceiling on scaling.
- **Parallel exact EDT.** 2-pass separable Felzenszwalb-Huttenlocher distance transform
  with site recovery, parallelized across all cores in both sweeps.
- **Direct row blit on native spans.** In `PreTransformed` mode with identity canvas transforms,
  native scanline slices are copied directly rather than interpolated.
- **Compacted hole set.** Accumulators are indexed by a compacted hole list, not
  by frame position — a 5° levelling touches ~8% of the frame, so the hot array
  is ~12× smaller and read as a linear stream.
- **Two images resident at most**, regardless of the search window: each
  historical frame is released as soon as it has been folded in. `Image` is an
  RAII guard around `clipGetImage`/`clipReleaseImage`, so "released exactly once"
  is a property of the type — it survives `?`, `break`, and unwinding.
- **Early exit.** The temporal loop stops the moment the border is covered.
- **Rayon over scanlines**, plus a single write pass over the destination:
  native and reconstructed pixels are produced in the same scanline loop.

See [`docs/gpu-notes.md`](docs/gpu-notes.md) for the SIMD state of play and the
CUDA/OpenCL/Metal port.

---

## OFX conformance notes

- **`kOfxImageEffectPropTemporalClipAccess = 1`** on both the effect and the
  Source clip. Without it the host may refuse `clipGetImage` at any time other
  than the render time, and the whole plugin is a no-op.
- **`GetFramesNeeded`** declares the `[T-k, T+k]` dependency. Skipping this
  action is the classic reason a temporal plugin "works in the timeline but
  renders black on the farm".
- **`GetRegionsOfInterest`** requests the full source RoD. A border pixel on the
  left can be filled by content that was on the right two seconds ago, so a
  window-local RoI is wrong.
- **`kOfxImageEffectInstancePropFrameVarying = 1`** in clip preferences, or hosts
  will re-use a cached frame when only its neighbours changed.
- **Tiling refused** (`SupportsTiles = 0`) deliberately — a tile-local region of
  interest is meaningless when a hole is filled from arbitrary source pixels.
- **`kOfxImageEffectRenderInstanceSafe`**, not `FullySafe`: the instance owns a
  reused scratch arena, and rayon already saturates the machine inside a single
  render.
- **Panics never cross the ABI.** Every action body is wrapped in `catch_unwind`
  and converted to `kOfxStatFailed`. Unwinding into the host is UB and, in
  Resolve, a crash that takes the project with it. `panic = "abort"` would be the
  other option, and it would take the host down on purpose.
- **RGBA only**, 8/16-bit integer and 32-bit float, rejected up front with
  `kOfxStatErrFormat` rather than paying a per-pixel component-count branch.

## Layout

| Path | |
|---|---|
| `src/ofx/` | raw C ABI: types, suite vtables, string constants, host globals |
| `src/plugin.rs` | action dispatcher, describe, instance lifecycle |
| `src/clip.rs` | `Image` RAII around `clipGetImage`/`clipReleaseImage` |
| `src/render.rs` | render orchestration and all coordinate-system derivation |
| `src/motion.rs` | pyramid + inverse-compositional Lucas-Kanade |
| `src/warp.rs` | inverse-warp kernels, generic over pixel depth |
| `src/stitch.rs` | accumulator, ghost gates, vector distance transform |
| `src/instance.rs` | per-instance scratch arena |
| `src/image.rs` | typed buffer views, bilinear samplers |
| `src/math.rs` | `Mat3`/`Vec2`, 6×6 solver |

`glam` is available behind the `glam-interop` feature (`From<Mat3> for
glam::DMat3`) but is not used by the core: the warp needs an exact projective
inverse and inlined scalar ops, and pinning a linear-algebra crate's API across
versions buys nothing for a single 3×3.

## Known limits

- The motion model is a **global affine**. Parallax, rolling shutter and
  independently moving backgrounds are outside it; those regions fall to the
  ghost gate and then to the residual fill. A homography (`Mat3` is already
  projective and `transform_point` already divides by `w`) or a coarse
  block-wise mesh would be the next step.
- **Static camera, static scene** — nothing was ever revealed, so nothing can be
  recovered. Diagnostic View will be solid magenta. That is a correct answer, not
  a bug.
- The estimator is **not cached across renders**. Alignments are recomputed per
  frame, which costs ~`k` pyramid builds. Caching is tempting but the host is
  free to render frames out of order and on several threads, so a correct cache
  needs a keyed, size-bounded store rather than a `last_frame` field.
