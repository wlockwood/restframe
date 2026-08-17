# Mapping the pixel loops to SIMD and GPU

The CPU pipeline was written so that this port is mechanical rather than a
rewrite. This note records where the seams are.

## What is already vectorised

Two kernels dominate the profile, and both are shaped for the vector unit
already:

| Kernel | File | Shape |
|---|---|---|
| `sample_bilinear` | `src/image.rs` | four `[f32; 4]` fetches, two lerps over a fixed 4-lane loop → one `mulps`/`addps` pair per lerp |
| `accumulate_frame` | `src/warp.rs` | one 3×3 transform + one tap + one weighted add per hole pixel, no cross-pixel dependencies |

(`sample_bilinear_q8` exists and is tested but is **not** on the render path —
see its doc comment for why an integer sampler feeding an `f32` accumulator does
not pay for itself.)

Build with `-C target-cpu=x86-64-v2` (the floor the install scripts use) or
`native` for a machine-local build. The channel loops are deliberately indexed
rather than iterator-chained; that is what lets LLVM widen them, and it is why
those two functions carry an `#[allow(clippy::needless_range_loop)]`.

The one place explicit intrinsics would still pay is the *gather*: four
independent `pixel()` reads at scattered addresses. On AVX2, `_mm256_i32gather_ps`
over eight neighbouring destination pixels at once is worth roughly 1.3–1.6× on
the warp, at the cost of an `is_x86_feature_detected!` dispatch and a scalar
fallback path. It is not in the current code because the win is real but modest
and the correctness surface doubles.

## Why the structure ports cleanly

Every pass is a **destination-driven inverse warp**: each output pixel reads from
wherever it likes and writes only to itself. No scatter, no cross-pixel
dependency, no ordering requirement. That is the property a GPU needs, and it is
also what makes the rayon version trivially correct.

Two passes are *not* in that shape, and they are the ones to plan around:

- **`distance_transform`** (`src/stitch.rs`) — two sequential sweeps, inherently
  order-dependent. **This is already the largest serial cost on CPU**: 16 ms at
  UHD, 26% of the frame, on one core of a 32-thread machine (`cargo run
  --release --example bench`). On GPU, replace it with a jump-flood algorithm
  (JFA): `log2(max_dim)` ping-pong passes, each fully parallel, producing the
  same nearest-native-pixel vector field. On CPU the equivalent is the separable
  Felzenszwalb–Huttenlocher exact EDT with site recovery, which is parallel in
  both passes and exact rather than Danielsson-approximate.
- **`build_hole_list`** — a serial compaction. On GPU either drop the compaction
  entirely and run the accumulator over the full frame (simpler, wastes work
  proportional to coverage) or use a parallel prefix-sum scan.

The Lucas-Kanade estimator ports as-is: the per-pixel steepest-descent
accumulation is a reduction into 6 floats, which is a textbook segmented reduce,
and the 6×6 solve stays on the host.

## OFX GPU hooks

OFX exposes GPU rendering through render-action properties rather than a separate
API. The plugin declares support in `describe`, and at render time the host tells
you which path it chose and hands you device pointers instead of host pointers.

| Property | Meaning |
|---|---|
| `OfxImageEffectPropOpenCLRenderSupported` | `"true"` / `"false"` / `"needed"` |
| `OfxImageEffectPropCudaRenderSupported` | ditto (Resolve on Windows/Linux) |
| `OfxImageEffectPropMetalRenderSupported` | ditto (Resolve on macOS) |
| `OfxImageEffectPropOpenCLEnabled` (render in-args) | this render is on OpenCL |
| `OfxImageEffectPropCudaEnabled` / `...MetalEnabled` | this render is on CUDA / Metal |
| `OfxImageEffectPropOpenCLCommandQueue` | `cl_command_queue` to enqueue onto |
| `OfxImageEffectPropMetalCommandQueue` | `id<MTLCommandQueue>` |

When a GPU flag is set on the render in-args, `OfxImagePropData` is a **device**
pointer — a `cl_mem`, a CUDA device pointer, or an `id<MTLBuffer>`. You must not
touch it from the host.

### Where that lands in this codebase

The dispatch point is `render_typed` in `src/render.rs`. Everything above it —
instance lookup, parameter snapshot, `Image` RAII fetch/release, the whole
geometry derivation in `Ctx::model_at` — is device-agnostic and stays put. The
geometry work is the part that is genuinely fiddly (render scale, pixel aspect
ratio, the canonical↔pixel conjugation) and it produces a handful of `Mat3`
values that become kernel constants.

A GPU path is then:

1. In `describe`, set the appropriate `...RenderSupported` property to `"true"`.
2. In `render`, check the `...Enabled` in-args before choosing `render_typed`.
3. Upload nothing: the images are already device-resident. Upload only the
   matrices and scalars — under 200 bytes of uniforms per frame.
4. Port the four kernels. `mark_coverage`, `build_prior`, `accumulate_frame` and
   `resolve` are each a single `__kernel void` over the render window; the
   `Accum` struct maps directly to a `float4 sum; float weight; float anchor;
   uint layers;` buffer.
5. Replace the distance transform with JFA as above.

The temporal loop itself stays on the host — it is one `clipGetImage` per frame
and a kernel launch, and the alignment solve is 6 floats.

### Expected shape of the win

The CPU cost is roughly linear in `holes × frames_consulted`. A 5° levelling on
1080p with an 8-frame window touches ~1.7 M hole-samples; a 45° dutch on 4K with
a 30-frame window touches ~250 M. The first is comfortably real-time on a modern
CPU; the second is where the GPU port stops being optional.

Note that `MIN_INLIER_RATIO` and the ghost-rejection gate make the temporal loop
**data-dependent** — it exits early once the border is covered. Preserve that on
GPU with an atomic remaining-hole counter read back between frames, or accept the
worst case and always run the full window. Reading back a single `uint` per frame
is the cheaper of the two in practice.
