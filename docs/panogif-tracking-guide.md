# Panogif Tracking, Subject Separation & Parallax Implementation Guide

This guide specifies how to upgrade Restframe's **Progressive Panorama (Panogif)** engine (`src/panogif.rs`, `render_panogif_frame` in `src/engine/pipeline.rs`) to support five selectable tracking solvers side by side, clean-plate subject separation, and a roadmap for handling walking-camera parallax.

> **Design constraints**
> - **Panogif is the priority.** OpenFX border fill (`src/render.rs`, `src/params.rs`) remains intact and untouched by default.
> - **Keep existing solvers.** The current pyramidal inverse-compositional affine Lucas–Kanade solver (`src/motion.rs`, `src/tracking.rs`) stays selectable so every new solver can be A/B compared visually on real footage.
> - **Lean core binary.** `Cargo.toml` currently has a single core runtime dependency (`rayon`). All non-ML solvers are pure Rust with zero C++/OpenCV runtime dependencies. The ML tracker (and optional ML subject matte) lives behind the Cargo feature `ml`, which uses `ort` (ONNX Runtime). It is on by default; `--no-default-features` leaves it out.

---

## 1. Overview & Key Architectural Insight

Panogif differs fundamentally from streaming stabilization: `render_panogif_frame` in `src/engine/pipeline.rs` **already solves the whole clip's trajectory upfront** before `panogif::plan_all` sizes the canvas. That removes the causal 1-frame chaining constraint and exposes two separate problems that must be decoupled:

1. **Pairwise / multi-frame correspondence** — finding reliable background motion despite rotation, blur, exposure swings, and moving foreground objects.
2. **Global trajectory & projection** — solving consistent camera poses across hundreds or thousands of frames without drift, keystone blow-up, or permanent tracking breaks.

### What Restframe's benchmark measured

The [saved pair and path results](../tools/tracker_lab/comparison.csv) cover synthetic rotations and 14 windows from `PXL_20260705_051300432.mp4`. Synthetic scores are median worst-corner errors in tracking pixels, where lower is better. Real scores measure correlation of image detail over the overlap, where higher is better. Moving fireworks can affect correlation even with correct camera motion. Medians and lower percentiles exclude rejected estimates, so compare coverage and shared windows too. The [benchmark report](../tools/tracker_lab/README.md) describes the metric, timing and reproduction steps.

| Method | `yaw0.5` (px) | `yaw2` (px) | `yaw5` (px) | `exposure` (px) | `foreground` (px) | `focal` (px) | `gap1` corr | `gap30` corr (cov) | `gap30_p10` | `gap30` ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `raw` (current LK) | 1.055 | 4.914 | 51.920 | 22.705 | 4.430 | 7.162 | 0.745 | 0.524 (13/14) | 0.010 | 22.0 |
| `gain` (current LK) | 1.056 | 4.890 | 31.375 | 5.016 | 4.554 | 7.320 | 0.745 | 0.471 (14/14) | 0.009 | 30.8 |
| `gain_chain` (1-frame) | — | — | — | — | — | — | — | 0.369 (13/14) | 0.008 | 490.5 |
| `dis` (single pair) | 0.037 | 0.042 | 0.101 | 0.190 | 0.078 | 0.046 | 0.745 | 0.587 (11/14) | 0.351 | 18.4 |
| `dis_chain` (1-frame) | — | — | — | — | — | — | — | 0.337 (12/14) | 0.014 | 551.2 |
| `dis_keys` (skip links) | — | — | — | — | — | — | — | 0.511 (12/14) | 0.343 | 35.8 |
| `joint` (31-frame fit) | — | — | — | — | — | — | — | 0.502 (13/14) | 0.260 | 819.4 |
| `sift` (`_valid` 45% gate) | 0.016 | 0.030 | 0.055 | 0.037 | 0.033 | 0.030 | 0.708 (3/14) | — (0/14) | — | 20.5 |
| `rotation` (SIFT + SO(3)) | 0.009 | 0.013 | 0.014 | 0.010 | 0.012 | 3.326 | 0.736 | 0.549 (10/14) | 0.275 | 20.8 |
| `orb` (single pair) | 1.348 | 1.301 | 1.812 | 1.105 | 0.351 | 0.895 | 0.745 | 0.600 (6/14) | 0.591 | 5.7 |

### Codex recommendation for Panogif

**Test DIS keyframes first and keep affine LK selectable for adjacent frames.** I would bring the keyframe portion of Phase 5 forward to the first comparison with Phase 2. The guide proposes `KltRotationBa` as a default because it can reuse the Rust pyramid and maintain tracks across frames. The lab tested neither that implementation nor whole-clip bundle adjustment. I would keep the existing default until both candidates have rendered the four clips in Section 6.

1. **Start with two 15-frame jumps across a 30-frame gap.** Fit a robust homography to forward/backward-consistent DIS samples, falling back to affine when perspective lacks support. Holding flow fixed at 2° reduced synthetic error from 5.371 px with affine to 0.042 px with the projective fit. On the fireworks clip, two jumps beat chained gain/bias LK on 8 of 11 shared windows, with a median paired correlation gain of 0.072. Chaining DIS every frame won only 2 of 12. Adjacent DIS and gain/bias LK both scored 0.745. Treat 15 frames as a starting interval for this footage and shorten it when overlap falls.
2. **Keep the simple keyframe path as a control.** Across [six continuous pans](../tools/tracker_lab/path-check.csv) and [twelve additional seeds](../tools/tracker_lab/checked.csv), two jumps achieved 0.119 px median and 0.152 px maximum worst-corner error at 5°. On the initial six, chained LK scored 12.649 px median and the joint fit scored 0.216 px. The joint fit recovered one more real window overall than two jumps, but took 819 ms versus 36 ms per uncached endpoint. Test whole-clip optimization on long pans and revisits where loop closure could justify its cost.
3. **Use LK refinement and independent checks selectively.** Direct DIS followed by LK beat chained gain/bias LK on 9 of 10 shared windows. Yet the recursive variant with bounded refinement missed one synthetic pan by 70.525 px. Limiting the correction cannot validate a bad seed. Requiring two routes to agree within 3 px brought that case to 0.126 px but left only 9 of 14 real windows usable. Cross-check questionable long jumps, retry nearer frames on disagreement and leave unsupported regions unfilled.
4. **Keep sparse features for comparison and recovery.** ORB's 0.600 median covered only 6 of 14 long gaps. SIFT homography accepted none, while rotation fitting with the same descriptors accepted 10. The geometry, minimum support and spatial checks all changed. Vary one at a time before blaming the 45% threshold. Rotation fitting was excellent with known intrinsics, but focal mismatch raised its 2° error from 0.013 to 3.326 px. Test focal estimation before relying on it for unknown cameras.

For the default decision, compare the same windows and report rejection counts, worst corner drift, visible seam jumps, loop closure and total render time. Inspect the live frame against stationary background edges before enabling subject masking. The current evidence covers one dark clip and synthetic pure rotations at a 480-pixel long edge. The OpenCV prototype does not establish native Rust speed, clean-plate quality or walking-camera performance.

### Unified Pipeline Architecture

Every new solver feeds a shared correspondence graph and global optimizer so solvers can be swapped cleanly while reusing geometry, projection, clean-plate synthesis, and compositing:

```mermaid
flowchart LR
    F["Input TrackFrames (luma8)"] --> S["Selected TrackSolver (5 options)"]
    S -->|"AffineLk legacy path"| T["Trajectory (1-frame Links)"]
    S -->|"Multi-frame tracks + skip edges + fg masks"| G["CorrespondenceGraph"]
    G --> R["RANSAC (3-pt SO(3) / 4-pt H)"]
    R --> BA["Global BA (SO(3)+f or regularized H)"]
    BA --> CP["CameraPath (direct anchor <-> frame warps)"]
    T --> P["PanoGifPlan (Planar / Cylindrical)"]
    CP --> P
    P --> C["Clean-Plate Canvas (FirstWriter / Medoid / Masked)"]
    G -->|"outlier masks"| C
    G -->|"outlier masks"| L["Live Frame Compositor (Box / Feathered / Cutout)"]
    C --> L
    L --> OUT["Output FrameBuffer"]
```

---

## 2. The 5 Solver Options

All proposals from the design discussion are distilled into **5 selectable `TrackSolver` options** so you can evaluate pure-Rust speed, dense flow robustness, feature matching, and ML correspondence directly on real videos.

| `TrackSolver` | Algorithm | Motion Model | Dependencies | Cost | Best Footage | Known Weakness |
|---|---|---|---|---|---|---|
| `AffineLk` *(existing)* | Pyramidal IC-LK (`src/motion.rs`) + `TrackModel` | 6-DOF affine (chained) | Pure Rust (`rayon`) | Low | Small planar shifts; regression baseline | Keystones/drifts on rotation (`>1°`), biased by large foregrounds |
| `KltRotationBa` *(recommended default)* | Grid Shi-Tomasi + ZNCC patch KLT + keyframe RootSIFT loop closure + Global BA | `SO(3)` + shared `f` (H fallback) | Pure Rust (`rayon`) | Low–med | General handheld pans, moving subjects, night/exposure swings, long clips | Weak on severe motion blur or completely textureless sky/walls |
| `DisKeyframeBa` *(Claude's idea, fixed)* | Pure-Rust DIS inverse-search patch flow on adaptive skip-links/keyframes + RANSAC + Global BA | `SO(3)` + shared `f` or H | Pure Rust (`rayon`) | Medium | Soft/organic scenes with weak corners (foliage, clouds, water, mild blur) | Slower than sparse KLT; no native wide-baseline revisit descriptors |
| `SiftRotationBa` *(Codex's best matcher + BA)* | Local-contrast DoG + RootSIFT + 3-pt `SO(3)` LO-RANSAC + skip/revisit matching + Global BA | `SO(3)` + shared `f` (H fallback) | Pure Rust (`rayon`) | Medium | Fast whip-pans, large frame jumps, scale/zoom shifts, abrupt exposure flips | Weaker on dark, heavily compressed, or severely blurred frames |
| `SuperPointLightGlueBa` *(ML heavyweight)* | SuperPoint + LightGlue via ONNX Runtime on keyframes (optional KLT in-between) + Global BA | `SO(3)` + shared `f` (H fallback) | `--features ml` (`ort` + ~40–50 MB weights) | High (CPU) / Med (GPU EP) | Brutal night/fireworks, repetitive textures, wide revisit loops, extreme blur | Extra runtime/model download; excluded from default lean build |

### What Was Folded In or Dropped

- **Phase correlation:** Translation-only, no rotation/perspective, poor foreground rejection. Folded in only as an optional cheap coarse translation seed when a consecutive pair fails initial tracking.
- **ECC alignment:** Redundant with the existing `TrackModel::GainBias` LK solver and still suffers from narrow capture range and foreground bias.
- **ORB without BA:** Fast (`~5.7 ms`) but struggled on dark/blurred footage (`6/14` on `gap30`). Its loop-closure role is better served by RootSIFT on keyframes (or LightGlue with `--features ml`).
- **Raw chained DIS + homography:** Explicitly **not** offered as a standalone mode because chaining 1-frame 8-DOF homographies drifted worse than existing LK (`dis_chain`: `0.337` vs `gain_chain`: `0.369`). DIS is included *with* keyframe/skip-links and Global BA (`DisKeyframeBa`).

---

### Detailed Design of Each Solver

#### Option 1: `AffineLk` (Existing — Keep Intact)
- **Implementation:** Keep `src/motion.rs`, `src/tracking.rs`, `probe_track_model`, and `ensure_pipeline_links` unchanged.
- **Sub-options:** Retain `TrackModel::{Auto, Raw, LocalContrast, GainBias, StaticPrior}` — expose them in the GUI/CLI when `TrackSolver::AffineLk` is active (and optionally reuse `LocalContrast` normalization as a toggle for the other classical solvers).
- **Role:** Fast control group for A/B visual comparison and backwards compatibility with OpenFX border fill.

#### Option 2: `KltRotationBa` (Recommended Pure-Rust Default)
Why this is the strongest pure-Rust design for Panogif: it reuses Restframe's existing `Pyramid` in `src/motion.rs`, produces **true multi-frame landmark tracks** (keeping one background corner alive across 20–100+ frames directly constrains long-range drift), rejects moving foregrounds naturally, cancels local flashes/auto-exposure per patch, and unlocks cylindrical/spherical projection for wide pans.

1. **Grid-distributed corner detection:**
   - Divide the `TrackFrame` (long edge ~480–640 px) into an `8 × 6` grid.
   - Compute Shi-Tomasi minimum eigenvalue $\lambda_{\min}$ on level 0 (using existing image gradients).
   - Pick up to 6–8 corners per cell (total ~250–400 active points) with minimum spatial separation (~10–12 px) and a local texture floor. This prevents corners from clustering on a single bright firework or moving subject.
2. **Patch tracking (2-DOF inverse-compositional translational LK):**
   - For each active corner, extract an `11 × 11` (or `15 × 15`) patch from the template pyramid.
   - Normalize each patch to **zero-mean, unit-variance (ZNCC)** so both global auto-exposure *and* spatially local flashes cancel out inside the patch.
   - Run 4–6 IC-LK iterations coarse-to-fine down the pyramid (using only a `2 × 2` Hessian per patch — far simpler and faster than the global `6 × 6` solve).
   - **Pixel budget:** `300 × 15² ≈ 67.5k` pixels vs. dense LK's `480 × 270 ≈ 129.6k`.
3. **Validation & replenishment:**
   - Track both forward (`n -> n+1`) and backward (`n+1 -> n`). Discard any point with round-trip error `> 1.0 px` or normalized cross-correlation `< 0.75`.
   - Record **per-frame outlier flags** for points that pass FB consistency (i.e. tracked cleanly) but fail the background `SO(3)` RANSAC model — those outliers are free foreground-motion seeds for subject separation (Section 4).
   - Replenish corners only in grid cells that fall below their quota as the camera pans into new scenery.
4. **Keyframe loop closure & break bridging:**
   - Select keyframes every ~15–20 frames, whenever tracked-inlier count drops below 60% of quota, and on both sides of any low-inlier break (blur/flash/cut).
   - Run the pure-Rust RootSIFT extractor (shared with Option 4) **only on keyframes**.
   - Match keyframes whose predicted poses overlap (spatial neighbor check) plus a lightweight global thumbnail/descriptor shortlist for return-pass loop closure when a shot pans back over previously seen scenery.
5. **Global optimization:**
   - Feed all multi-frame KLT tracks + keyframe matches into the shared `SO(3) + f` sparse Levenberg–Marquardt BA (Section 3).

#### Option 3: `DisKeyframeBa` (Claude's Idea, Fixed for Panogif)
Ports OpenCV's **Dense Inverse Search (DIS)** optical flow algorithm to pure Rust (~500–700 LOC) on top of `Pyramid`, **without** relying on raw 1-frame homography chaining.

1. **Coarse-to-fine inverse-search patch flow:**
   - At each pyramid level (coarsest to finest), tile the image with overlapping `8 × 8` (or `12 × 12`) patches at stride `4`.
   - Precompute each template patch's mean-normalized intensities and `2 × 2` spatial gradient Hessian.
   - Run 6–12 fast translational IC-LK iterations initialized from the upsampled coarser flow field.
   - Densify via weighted patch averaging (optional light variational smoothing pass if benchmarking shows seam noise on flat regions).
2. **Texture gating & forward-backward check (matching `tools/tracker_lab/flow.py`):**
   - Compute flow both `a -> b` and `b -> a`.
   - Sample on a regular grid (`step = max(4, min(h, w) / 32)`), keep only points where `cornerMinEigenVal >= max(1e-5, 0.02 * p90)` and FB error `<= max(1.5, 0.007 * min(h, w))`.
3. **Adaptive skip-link & keyframe graph (fixing the chaining drift):**
   - Compute consecutive 1-frame pairs as backup, *plus* multi-frame skip links at strides `5, 10, 15, 30` (mirroring `paths()`/`bridge()` in `tools/tracker_lab/compare.py`).
   - If a long skip link fails RANSAC validation, recursively bisect it (`bridge`) down to 3-frame gaps.
   - Store dense FB-consistent flow residuals relative to the fitted background transform as a dense foreground probability seed for Section 4.
4. **Global optimization:**
   - Feed all validated skip-link and consecutive correspondences into the shared Global BA (`SO(3) + f` by default, `SO(3)` with a focal length per frame when the shot zooms, or weakly-regularized 8-DOF homography when planar motion dominates).

#### Option 4: `SiftRotationBa` (Codex's Best Feature Matcher + BA)
Pure-Rust **DoG + RootSIFT** matcher paired with a relaxed inlier gate and 3-point `SO(3)` LO-RANSAC + Global BA.

1. **Pre-processing:** Optionally run Restframe's existing `local_contrast` pass (`src/motion.rs`) on dark/high-dynamic-range footage before pyramid construction so dimly lit static background retains repeatable extrema next to bright light sources.
2. **Pure-Rust DoG + RootSIFT (~450–600 LOC):**
   - Build a Gaussian octave/scale-space pyramid (3 octaves, 3 scales/octave) with Difference-of-Gaussians (DoG) extrema detection, Taylor sub-pixel refinement, edge-ratio filtering (Hessian trace²/det), and dominant orientation assignment.
   - Extract 128-D SIFT descriptors, then apply **RootSIFT normalization** (`L1`-normalize, take element-wise `sqrt`, then optionally `L2`-normalize) — consistently improves matching accuracy over raw L2-SIFT at negligible cost.
3. **Matching & relaxed foreground-aware validation:**
   - Lowe ratio test (`0.78`) + mutual nearest neighbor check (matching `tools/tracker_lab/features.py`).
   - Test **3-point `SO(3)` LO-RANSAC** at **20% and 45% minimum inlier ratios** with the same spatial-spread guard in both runs. Require inliers to span ≥4–5 cells of a `4 × 3` grid or ≥12% convex-hull area to reduce the influence of a cluster on one moving object.
4. **Graph topology:**
   - Match consecutive pairs, skip-links (`±5, ±15, ±30`), and overlapping keyframe pairs for loop closure and break recovery.
   - Optionally compute descriptors on a *sparse* frame schedule (every 2–4 frames) and interpolate/KLT-refine intermediate frames if full per-frame SIFT is too slow on long clips.
5. **Global optimization:**
   - Shared `SO(3) + f` sparse LM BA (re-estimating `f` jointly so non-`w` lenses no longer incur the `focal = 3.326` error seen in `features.py`).

#### Option 5: `SuperPointLightGlueBa` (ML Heavyweight, `--features ml`)
Optional backend for footage that defeats every classical tracker (extreme night noise, heavy fireworks/strobes, repetitive architecture, large viewpoint revisits).

1. **Feature-gated dependencies in `Cargo.toml`:**
   ```toml
   [dependencies.ort]
   version = "2.0.0-rc.9" # pin exact tested version when implementing
   optional = true
   default-features = false
   features = ["std", "ndarray", "load-dynamic"]

   [features]
   ml = ["dep:ort"] # optionally add ml-directml / ml-coreml / ml-cuda EPs
   ```
   - Core `restframe`, default `restframe-gui`, `restframe-cli`, and the OpenFX DLL **do not compile or link ONNX Runtime** unless `--features ml` is enabled.
2. **Inference schedule (keeping runtime practical):**
   - Resize input frames to `480–640 px` on the longer edge (matching `TrackFrame` conventions), grayscale float32 `[1, 1, H, W]` for SuperPoint.
   - **Recommended fast mode:** Run SuperPoint + LightGlue on **keyframes** (every 5–10 frames, plus frames adjacent to low-inlier gaps) and bridge in-between frames with fast pure-Rust `KltRotationBa` patches — typically 5–10× faster than running LightGlue on every frame while preserving virtually all loop-closure and break-bridging strength.
   - **Full mode (option):** Run SuperPoint once per frame (cached in RAM/disk by frame hash) and LightGlue on consecutive + skip + revisit pairs.
3. **Model weight management:**
   - Export/bundle standard ONNX graphs (`superpoint.onnx` ~5 MB + `lightglue_sp.onnx` ~25–45 MB, fp16/fp32).
   - Store under platform app-data directory (`%LOCALAPPDATA%\restframe\models\` on Windows, `~/.local/share/restframe/models/` on Linux, `~/Library/Application Support/restframe/models/` on macOS), or allow `--ml-models-dir <PATH>`.
   - If the feature is disabled or model files are absent, keep the UI entry visible (marked *"Requires `--features ml`"* or *"Download/set models dir"*) and fall back gracefully without panicking.
4. **Global optimization:**
   - Feed LightGlue correspondences (weighted by match confidence score) into the exact same `SO(3) + f` RANSAC and Global BA.

---

## 3. Shared Core Architecture & Rust Module Layout

### New Modules

```text
src/
  solver/
    mod.rs      # TrackSolver enum, SolveConfig, CorrespondenceGraph, solve_camera_path()
    klt.rs      # Grid Shi-Tomasi detector, ZNCC patch IC-LK, FB check, track builder
    dis.rs      # Pure-Rust DIS coarse-to-fine inverse-search patch flow + densification
    sift.rs     # Pure-Rust DoG scale-space, RootSIFT descriptors, ratio+mutual matcher
    ml.rs       # #[cfg(feature = "ml")] ONNX Runtime SuperPoint + LightGlue sessions
    ransac.rs   # 3-pt SO(3) Kabsch/SVD, 4-pt DLT homography, LO-RANSAC, focal estimator
    ba.rs       # Sparse LM Bundle Adjustment (SO(3)+f primary, regularized H fallback)
    fg_mask.rs  # Foreground probability masks (outlier tracks + flow residuals + diff)
```

### Core Types (`src/solver/mod.rs`)

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum TrackSolver {
    /// Existing pyramidal inverse-compositional affine LK (`src/motion.rs`).
    AffineLk = 0,
    /// Grid Shi-Tomasi + ZNCC patch KLT + keyframe RootSIFT + SO(3)+f BA.
    #[default]
    KltRotationBa = 1,
    /// Pure-Rust DIS flow on adaptive skip-links/keyframes + RANSAC + BA.
    DisKeyframeBa = 2,
    /// Pure-Rust DoG/RootSIFT + relaxed SO(3) LO-RANSAC + BA.
    SiftRotationBa = 3,
    /// ONNX SuperPoint + LightGlue on keyframes + BA (requires `--features ml`).
    SuperPointLightGlueBa = 4,
}

/// Multi-frame correspondence graph emitted by Options 2–5.
pub struct CorrespondenceGraph {
    pub num_frames: usize,
    pub frame_size: (u32, u32), // TrackFrame dimensions
    pub tracks: Vec<FeatureTrack>,
    pub pairwise_edges: Vec<PairwiseEdge>,
    /// Per-frame points rejected as moving foreground by RANSAC, reused in Sec. 4.
    pub outlier_points: Vec<Vec<(f32, f32)>>,
    /// Optional dense flow-residual foreground map (for DisKeyframeBa).
    pub dense_fg_hints: Vec<Option<Vec<u8>>>,
}

pub struct FeatureTrack {
    pub id: u32,
    /// Sorted (frame_idx, x, y, weight) observations at full-resolution pixels.
    pub obs: Vec<(usize, f64, f64, f32)>,
    pub inlier: bool,
}

pub struct PairwiseEdge {
    pub src: usize,
    pub dst: usize,
    pub matches: Vec<(f64, f64, f64, f64, f32)>, // (x0, y0, x1, y1, weight)
    pub seed_warp: Option<Mat3>,                 // src -> dst
}
```

### Direct `CameraPath` vs. Legacy `Trajectory`

`Trajectory` in `src/trajectory.rs` currently stores only consecutive 1-frame `Link`s (`W(n -> n+1)`), which causes two problems for global BA:
1. A single bad link breaks `Trajectory::reach` permanently, even if keyframe matching bridged right over it.
2. Re-chaining `W(0 -> 1) · ... · W(n-1 -> n)` wastes work and prevents storing exact `SO(3)` rotations + focal length.

Introduce a parallel `CameraPath` struct (leaving `Trajectory` intact for `AffineLk` and border fill):

```rust
#[derive(Clone, Copy, Debug)]
pub struct CameraPose {
    /// Rotation from camera n into anchor camera coordinates (SO(3)).
    pub rot: [[f64; 3]; 3],
    /// Estimated focal length in full-resolution pixels (shared or per-frame).
    pub focal: f64,
    /// Principal point (default: frame center).
    pub cx: f64,
    pub cy: f64,
    /// Equivalent planar homography `frame n -> anchor`, valid for planar projection.
    pub to_anchor: Mat3,
    /// Solver confidence in 0..1.
    pub confidence: f32,
}

pub struct CameraPath {
    pub anchor: FrameIx,
    /// Direct pose per frame (`None` only for truly unreachable frames across a hard cut).
    pub poses: Vec<Option<CameraPose>>,
    /// Focal length used for cylindrical/spherical projection.
    pub shared_focal: f64,
    /// True if poses come from SO(3)+f BA; false if relaxed to 8-DOF homography / affine.
    pub is_rotational: bool,
}
```

`panogif::plan_all`, `fold_under`, and `render` accept a `&CameraPath` (with a trivial `CameraPath::from_trajectory(&traj, ...)` adapter for `AffineLk`).

### Rotation RANSAC & Focal Length Initialization (`src/solver/ransac.rs`)

1. **Initial focal length `f`:**
   - Start from `f_0 = max(w, h)` (typical ~50°–60° horizontal FOV fallback).
   - For the first 5–10 pairwise homographies with non-trivial rotation, also solve the **Bougnoux / Brown–Lowe orthogonality constraint** (from the rows/columns of $H_{ij}$ with zero principal point assumption) and take the median across valid estimates, clamped to `[0.4 * max_dim, 4.0 * max_dim]`.
2. **3-point `SO(3)` LO-RANSAC:**
   - Lift `features.py::rotation()` directly to Rust: back-project matched 2D points to unit rays via $K^{-1}$, sample 3 pairs, solve the `3 × 3` Kabsch/SVD rotation (ensure $\det(R) = +1$), score angular/pixel reprojection error with MSAC truncation (`threshold ≈ 2.5 px` at tracking resolution).
   - Refine on all inliers (2–3 SVD refits).
   - Enforce spatial spread (`≥ 5` occupied cells of a `4 × 3` grid or convex-hull area `≥ 12%`) and minimum support (`≥ max(8, 20% of matches)`).
3. **Zoom:** If rotations with one focal length do not fit, each link is fitted with a rotation and a change of focal length, and BA solves 4 unknowns per frame. At the center of the frame, turning shrinks the picture by the same factor in both directions, so a homography and its inverse give the zoom between two frames without knowing the focal length.
4. **Fallback when that fails too (planar translation):**
   - Run 4-point normalized DLT homography RANSAC with `flow.py::_valid()` determinant/convexity/edge-scale guards.

### Sparse Bundle Adjustment (`src/solver/ba.rs`)

- **Primary model (`SO(3) + shared f`):**
  - Unknowns: `3 * (M - 1) + 1` scalar parameters for $M$ connected frames (frame `anchor` fixed at $R = I$): 3-vector axis-angle tangent updates $\delta\omega_n \in \mathfrak{so}(3)$ via $R_n \leftarrow \exp([\delta\omega_n]_\times) R_n$, plus $\delta\log f$ (optimizing $\log f$ enforces positivity and improves conditioning).
  - For each multi-frame `FeatureTrack`, compute the mean unit-ray landmark direction $\bar{\mathbf{d}}_j$ on the unit sphere (or update it with a Schur-complement step per LM iteration), and minimize spherical/reprojection residuals using a **Huber / `soft_l1` robust loss** (`f_scale ≈ 2.5 px`).
  - Why this solves cleanly in pure Rust: for a 300-frame clip, the reduced pose Hessian is only `900 × 900`, symmetric positive definite, and **mostly banded/sparse** (consecutive connections + occasional loop-closure blocks). A pure-Rust sparse Cholesky (or damped block-Jacobi preconditioned conjugate gradient, PCG) solves each LM step in a few milliseconds with zero external linear algebra crates.
- **Secondary fallback (`weakly-regularized 8-DOF homography`):**
  - Triggered automatically (or via flag) if median BA reprojection residual exceeds `2.5×` threshold after convergence (e.g. heavy zoom or strong planar truck shot).
  - Mirrors `tools/tracker_lab/pathfit.py`, adding a small Tikhonov prior penalizing projective keystone ($h_{20}, h_{21}$) and anisotropic shear on short edges so it never blows up like unregularized chaining.
- **Post-BA diagnostics:** Record per-frame median residual, max yaw sweep, and inlier fraction for the GUI HUD.

### Cylindrical / Spherical Projection in `src/panogif.rs`

Once `CameraPath` carries `R_n ∈ SO(3)` and `shared_focal`, add a `Projection` enum to `PanoGifPlan`:

```rust
pub enum Projection {
    Auto,        // Planar if total yaw/pitch sweep <= 45°, else Cylindrical
    Planar,      // Existing frame-0 tangent plane (Mat3)
    Cylindrical, // x = f * atan2(ray.x, ray.z), y = f * ray.y / hypot(ray.x, ray.z)
}
```

- Planar projection explodes toward infinity as yaw approaches `90°`, forcing `plan_all` to hit `MAX_CANVAS_DIM` and heavily downscale the canvas.
- Cylindrical projection keeps horizontal pans crisp up to `180°–360°` with just a few lines of trig in `fold_under` and `render` (when `Projection::Planar`, the fast `Mat3` affine/projective path runs unchanged).
- **Optional Direct Frame-to-Canvas Polish:** After the global BA trajectory is solved, optionally run 2–3 iterations of clamped (`±2 px`) gain-invariant IC-LK aligning each frame directly against the already-composited background canvas to erase any sub-pixel residual seam without reintroducing drift.

---

## 4. Subject Separation: Disappearing from the Canvas & Popping in Active Frames

### Why the Subject Currently Sticks to the Canvas

In `src/panogif.rs` today:
1. `PanoGif` is strictly **first-writer-wins** (`fold_under` checks `if *mark != NO_WRITER { continue; }`). If a moving person, pet, or vehicle is standing anywhere in Frame 0 — or enters newly revealed pan edges — it gets **permanently baked into the background canvas**.
2. `panogif::render` draws the entire **opaque rectangular live frame** over the canvas, producing a visible hard-edged box wherever exposure or alignment shifts slightly.

### Core Data-Structure Change: Decouple *Reveal Timing* from *Canvas Color*

Because Panogif already analyzes the whole clip before rendering Frame 0, split `writer: Vec<u32>` conceptually into:
- **`first_seen: Vec<u32>`** — earliest frame index that ever covered canvas cell `i`. This preserves the progressive unveiling animation **and keeps `O(1)` instant reverse scrubbing (`rewind_to`)**.
- **`clean_color: Vec<Rgba>`** — the clean background color computed across *all* frames covering cell `i` (before *or* after `first_seen[i]`).
- **Render rule:** Cell `i` is visible on the canvas iff `first_seen[i] <= current_frame`, displaying `clean_color[i]`.

```mermaid
flowchart LR
    ALL["All frames covering canvas tile"] --> FG["Foreground Mask / Weights p_fg(x,y)"]
    ALL --> MED["Exposure-Normalized Sample Stack"]
    FG --> MED
    MED -->|"Temporal Medoid (or masked medoid)"| CC["clean_color[i]"]
    ALL -->|"min frame index"| FS["first_seen[i]"]
    CC --> REN["Render cell i if first_seen[i] <= T"]
    FS --> REN
    REN --> COMP["Composite Active Subject (Box / Feathered / Cutout)"]
```

### Part A: Making the Subject Disappear from the Canvas (3 Progressive Tiers)

#### Tier 1 (Zero-ML, Immediate Win) — Tiled Temporal Medoid Clean Plate
- **Problem with averaging (`src/panorama.rs`):** Consensus averaging blurs moving subjects into faint translucent ghosts.
- **Better:** Pick the **temporal medoid** — the actual real pixel sample among all exposure-normalized frames covering cell `i` whose color minimizes L1 distance to the per-channel median.
  - Produces crisp, real pixel texture (zero ghost blur).
  - Completely eliminates any subject occupying a given background pixel `< 50%` of the time.
- **Memory safety:** Never store all frames' full sample stacks across the entire canvas at once. Process the canvas in **256 × 256 cell tiles** (collecting samples only from frames whose bounding box overlaps that tile), keeping peak scratch memory well under the 2 GB `PANOGIF_BUDGET_CELLS` ceiling.
- **Optional acceleration:** Cap samples per pixel to ~25–35 evenly-spaced covering frames so long static holds stay fast while spanning the full clip duration.

#### Tier 2 (Zero-ML, Handles Tracked/Lingering Subjects >50% Occupancy) — Motion-Outlier Masked Clean Plate
When the camera actively tracks a subject, it can occupy the center of its own local background for *more* than 50% of the overlapping frames — fooling a raw median.
1. Build a per-frame **foreground probability map** $p_{\text{fg}}(x, y) \in [0, 1]$ (`src/solver/fg_mask.rs`) by fusing:
   - **RANSAC outlier tracks** from `CorrespondenceGraph::outlier_points` (splatted as soft Gaussian disks around each moving point).
   - **Dense flow residuals** (from `DisKeyframeBa` when active, or coarse block residual against the background warp).
   - **Exposure-matched temporal difference** against Tier 1's preliminary clean plate (in perceptual luma + chroma so shadows don't explode while colored clothing pops strongly).
   - **Post-process:** Morphological close + moderate dilation (covers subject limbs/edges) + downsampled bilateral/box smoothing.
2. Re-score each cell's candidate samples with weight $w = (1 - p_{\text{fg}})^2$:
   - **Hard exclusion rule:** Whenever *at least one* covering frame has $p_{\text{fg}} < 0.5$, discard all samples with $p_{\text{fg}} \ge 0.5$ before taking the weighted medoid. This cleanly erases even a slow subject seen on 80% of frames using the 20% of frames where the background peeks through (bidirectional: future frames erase Frame 0's subject, and past frames erase the final frame's subject).
3. **Residual never-uncovered footprint:** If a cell has $p_{\text{fg}} \ge 0.5$ in *every* frame (e.g. a very short pan where the subject never leaves its starting spot), fill only that masked footprint using Restframe's existing harmonic PDE infill (`src/infill.rs`) — or blend back to the clean unmasked pixel if the user prefers zero hallucination.

#### Tier 3 (Optional `--features ml`) — ONNX Subject Segmentation / Matting
Reuses the exact same `ort` runtime from Option 5 (`src/solver/ml.rs`):
- Run a lightweight portrait/salient-object matting model (e.g. MODNet, RMBG-1.4, or BiRefNet-lite) or an optional user-clicked point/box prompt tracker.
- Produces a razor-sharp alpha matte $\alpha_{\text{ml}}(x, y)$ that excludes the subject cleanly **even when it pauses completely still** (where motion outliers drop to zero).
- Feeds both the clean plate (`p_fg = alpha_ml`) and the live compositor below.

### Part B: Making the Subject Best Show Up in Active Frames

Extend `LiveFrame` in `src/panogif.rs` with a `LiveCompositeMode` enum:

| Mode | Behavior | When to Use |
|---|---|---|
| `FullBox` *(existing)* | Draws the entire opaque live frame rectangle on top of the canvas. | Debugging alignment seams; classic "wandering window" panogif look. |
| `FeatheredBox` | Distance-feathers the outer ~16–32 px of the live rectangle, **boosting alpha back to 1.0 wherever `\|live - clean_canvas\|` is high** so the subject never turns ghostly near frame edges. | Low-effort polish that hides exposure/seam edges while preserving motion blur & context. |
| `SubjectCutout` *(recommended default for subject focus)* | Computes an edge-aware foreground matte $\alpha_{\text{fg}}$ combining exposure-matched background subtraction (`\|I_live - I_canvas\|` in luma+chroma) + `p_fg` motion mask + morphological cleanup + fast guided filter (or $\alpha_{\text{ml}}$ when `--features ml` is active). Composites **only the subject** onto the static clean canvas. | Makes the subject pop effortlessly across an unbroken stationary world with no drifting rectangle. |
| `SubjectPlusViewfinder` | Draws `SubjectCutout` at 100% plus a subtle translucent border outline (or slight vignette) tracing the live camera rectangle. | Keeps the kinetic feel of camera tracking without hard background seam cuts. |

#### Exposure Decoupling Tip
When `panogif_exposure` is enabled:
- Fit per-frame exposure gains **strictly on background pixels** (`p_fg < 0.2`) so a bright/dark subject crossing the frame never biases canvas brightness or difference matting.
- Optionally add a `live_exposure_strength` scalar (`0.0–1.0`): matching the live background at `1.0` eliminates seam edges during `SubjectCutout`, while keeping the subject closer to its native exposure prevents dramatic backlighting/fireworks swings from crushing or blowing out the subject.

---

## 5. Stretch Goal: Walking Camera & 3D Parallax

### Why Every Single-`Mat3` Solver Breaks on a Walking Camera

When the camera translates sideways ($\mathbf{t} \neq \mathbf{0}$) past near and far objects, image displacement is depth-dependent:

$$\Delta\mathbf{x} \propto \frac{\mathbf{t}}{Z}$$

No global `3 × 3` matrix — affine, homography, or `SO(3)` — can simultaneously align a lamppost at 3 m and a building at 100 m. Trying to force a single matrix causes either ghosting/double-vision on foreground objects or severe background warp distortion.

### Practical 3-Tier Roadmap

#### Tier 1 (Practical Target): Spatially-Varying Mesh Warp (APAP / MeshFlow)
Divide each frame into a coarse **`16 × 9` quad mesh** (vertices in frame coordinates) and generalize `FrameWarp`:

```rust
pub enum FrameWarp {
    /// Fast path: exact projective matrix (Planar SO(3) / H / AffineLk).
    Projective(Mat3),
    /// Spatially-varying quad mesh warp for mild-to-moderate walking parallax.
    Mesh(GridWarp),
}

pub struct GridWarp {
    pub cols: usize, // e.g. 16
    pub rows: usize, // e.g. 9
    /// Canvas-space coordinates for each `(rows + 1) × (cols + 1)` vertex.
    pub dst_vertices: Vec<(f64, f64)>,
}
```

How to solve `dst_vertices` cleanly from data you already have:
1. Initialize every vertex from the global `SO(3) + f` (or homography) solution.
2. Compute per-vertex residual offsets from the already-available `KltRotationBa`, `DisKeyframeBa`, or `SuperPointLightGlueBa` inlier correspondences using **Moving DLT (APAP)** — Gaussian-weighted local homographies centered on each vertex — or **MeshFlow** (median local motion vector propagated to nearby vertices + spatial smoothness).
3. Add an **As-Similar-As-Possible (ASAP)** / Laplacian smoothness term so textureless cells follow nearby textured geometry smoothly without folding triangles (check Jacobian determinant `> 0.1` per quad).
4. Smooth vertex trajectories lightly over time so stationary canvas seams don't shimmer frame-to-frame.
5. In `fold_under` and `render`, keep `FrameWarp::Projective` on the existing fast path; for `Mesh`, rasterize each quad into the canvas (or maintain a coarse inverse grid lookup into frame source coordinates).

#### Tier 2 (Polish for Sharp Depth Edges): Optimal Seam Finding + Multi-Band Blending
Even a great mesh warp leaves small jumps right along sharp occlusion boundaries (e.g. a tree trunk crossing a distant facade).
- **Optimal seam cutting:** When blending two overlapping tiles/frames in the clean plate, run dynamic programming (cheap vertical/horizontal seam) or min-cut/graph-cut along pixels minimizing color difference + gradient mismatch so seams hide in low-contrast regions.
- **2-band / Laplacian pyramid blending:** Blend low frequencies over a wide radius (eliminating exposure transitions) and high frequencies over a tight radius (preserving razor-sharp detail without ghosting).

#### Tier 3 (Research Horizon — Out of Scope for Initial Implementation)
Combining monocular depth estimation (e.g. Depth Anything V2 via `ort`) with sparse SfM poses enables **multi-plane / layered depth warping** (splitting near foreground planes from the far panorama background). Treat this as future research only after Tier 1 & Tier 2 prove worthwhile on real walking clips.

---

## 6. Integration, Controls & Visual Eyeball Evaluation

### GUI Controls (`src/bin/restframe_gui/app.rs`)

Add these controls inside the Panogif panel (near the existing `track_model`, `panogif_exposure`, and `panogif_show_live` controls around lines 2412–2423 and 2726–2741):

- **Track Solver** (`ComboBox`):
  - `Affine LK (Legacy)` — reveals the existing `Track Model` dropdown (`Auto`, `Raw luma`, `Local contrast`, `Gain + bias`, `Static prior`).
  - `KLT + SO(3) BA (Recommended)`
  - `DIS Keyframe + BA`
  - `RootSIFT + SO(3) BA`
  - `SuperPoint + LightGlue + BA` *(disabled with tooltip if compiled without `--features ml` or weights missing)*
- **Projection**: `Auto` / `Planar` / `Cylindrical`
- **Canvas Mode**: `First Writer` / `Clean Plate (Medoid)` / `Clean Plate (Motion-Masked)` / `Clean Plate (ML Mask)`
- **Active Frame**: `Full Box` / `Feathered Box` / `Subject Cutout` / `Subject + Viewfinder`
- **Diagnostic overlays** (for fast visual debugging):
  - *Tracks:* green inliers, red RANSAC outliers (shows immediately if foreground is hijacking the solve).
  - *Foreground matte:* grayscale or magenta overlay of `p_fg` / `α_fg`.
  - *Seam diff:* amplified `|live - canvas|` heatmap to spot 0.5–2 px alignment errors instantaneously.

### CLI Flags (`src/bin/restframe_cli/main.rs`)

Keep CLI names aligned with the existing `--track-model` and `--motion-mode` conventions:

```text
--track-solver <affine-lk|klt-ba|dis-ba|sift-ba|ml-ba>   (default: klt-ba)
--projection <auto|planar|cylindrical>                   (default: auto)
--canvas-mode <first-writer|medoid|motion-masked|ml>     (default: first-writer)
--live-mode <box|feathered|subject|viewfinder>           (default: box)
--ml-models-dir <DIR>                                    (optional, with --features ml)
--polish-to-canvas                                       (optional 2–3 iter ±2 px LK polish)
```

### Side-by-Side Visual Eyeball Harness

Once the CLI flags are wired up, render all 5 solvers identically on the same clip and stack them with `ffmpeg` for immediate side-by-side human inspection:

```bash
# 1. Render each solver on the same clip (add --features ml if testing ml-ba)
for solver in affine-lk klt-ba dis-ba sift-ba ml-ba; do
  target/release/restframe-cli \
    --video "$CLIP" \
    --mode panogif \
    --track-solver "$solver" \
    --canvas-mode motion-masked \
    --live-mode subject \
    --output-file "scratch/eval/${solver}.mp4"
done

# 2. Label and tile into a synchronized comparison grid (example: 2x2 for the 4 pure-Rust solvers)
ffmpeg -y \
  -i scratch/eval/affine-lk.mp4 \
  -i scratch/eval/klt-ba.mp4 \
  -i scratch/eval/dis-ba.mp4 \
  -i scratch/eval/sift-ba.mp4 \
  -filter_complex "\
    [0:v]drawtext=text='AffineLK':x=16:y=16:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.6[v0];\
    [1:v]drawtext=text='KLT+SO(3)BA':x=16:y=16:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.6[v1];\
    [2:v]drawtext=text='DIS-Key+BA':x=16:y=16:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.6[v2];\
    [3:v]drawtext=text='SIFT+SO(3)BA':x=16:y=16:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.6[v3];\
    [v0][v1][v2][v3]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0[out]" \
  -map "[out]" -c:v libx264 -crf 18 -pix_fmt yuv420p scratch/eval/compare_2x2.mp4
```

### Recommended 4-Clip Test Suite

1. **Night fireworks / extreme exposure swings:** `PXL_20260705_051300432.mp4` (already in repo root). Tests local flash immunity, auto-exposure normalization, and foreground explosion rejection.
2. **Wide handheld pan (`>90°`):** Tests focal-length estimation, absence of keystone blow-up, and `Cylindrical` vs. `Planar` projection.
3. **Tracked moving subject with pan-back loop closure:** Person/pet/vehicle crossing frame and returning over seen background. Tests loop closure, `motion-masked` clean plate erasing the subject from Frame 0, and `SubjectCutout` compositing.
4. **Walking camera parallax clip:** Sideways motion past near poles/trees and far buildings. Baseline test for whether Tier 1 mesh warping (`GridWarp`) is worth prioritizing.

---

## 7. Phased Implementation Roadmap

Ship incrementally so each phase is independently testable and produces visual results right away:

| Phase | Deliverables | Exit Criteria / Verification |
|---|---|---|
| **1. Shared Geometry & Solver Skeleton** | `src/solver/{mod.rs, ransac.rs, ba.rs}`, `CameraPath`, `TrackSolver::AffineLk` adapter, GUI/CLI dropdowns | Existing `AffineLk` renders bit-identical panogifs; synthetic `SO(3)+f` unit test recovers known rotations and focal length to `< 0.05 px` even with 40% random outlier tracks. |
| **2. `KltRotationBa` + Cylindrical Canvas** | `src/solver/klt.rs`, `Projection::{Auto, Planar, Cylindrical}` in `src/panogif.rs`, `first_seen` vs. `clean_color` split | Outperforms `AffineLk` visibly on wide pans and `PXL_20260705_051300432.mp4`; `>90°` synthetic pan stays bounded and crisp in cylindrical mode. |
| **3. Subject Separation (Tiers 1–2)** | Tiled temporal medoid clean plate, `src/solver/fg_mask.rs` (outlier-masked clean plate), `LiveCompositeMode::{FullBox, FeatheredBox, SubjectCutout, SubjectPlusViewfinder}`, background-only exposure fit | Synthetic moving box disappears completely from `clean_color` (including Frame 0!) and renders sharply in `SubjectCutout`; `rewind_to` remains `O(1)` exact. |
| **4. `SiftRotationBa` & Loop Closure** | `src/solver/sift.rs` (DoG + RootSIFT), keyframe revisit matching wired into both `KltRotationBa` and `SiftRotationBa`, break bridging across cut/blur frames | Synthetic pan-out-and-back test closes the loop with `< 0.5 px` seam error. Compare coverage and alignment on shared `gap30` windows against the SIFT rotation baseline (10/14). |
| **5. `DisKeyframeBa`** | `src/solver/dis.rs` (pure-Rust DIS inverse-search flow + skip-link bridging), wired into shared `ba.rs` and `fg_mask.rs` | Matches OpenCV DIS's synthetic accuracy within ~0.2 px without OpenCV; visibly holds up on low-corner foliage/motion-blur footage. |
| **6. ML Backend (`--features ml`) & Parallax Stretch** | `src/solver/ml.rs` (SuperPoint + LightGlue + optional matting model via `ort`), `FrameWarp::Mesh` (APAP/MeshFlow), optional seam-cutting + multi-band blend | Default build remains pure Rust (`rayon` only); `--features ml` runs gracefully with fallback when weights are absent; side-by-side 4-clip visual evaluation picks defaults. |
