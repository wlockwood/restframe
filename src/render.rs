//! The render action: fetch, align, accumulate, stitch.
//!
//! ## Geometry, once, so the kernels don't have to think about it
//!
//! OFX has two coordinate systems. *Canonical* coordinates are
//! resolution-independent project units; *pixel* coordinates are what image
//! buffers are actually addressed in, and the two differ by the render scale and
//! the pixel aspect ratio:
//!
//! ```text
//!   x_pixel = x_canonical * renderScale.x / par
//!   y_pixel = y_canonical * renderScale.y
//! ```
//!
//! User parameters are naturally canonical (a 45-degree rotation must mean the
//! same thing at proxy and full resolution, and it must be a *circular* rotation
//! even on anamorphic media). Warp kernels are naturally pixel-space. So the
//! canonical transform `M` is conjugated once, up front:
//!
//! ```text
//!   M_pixel = A^-1 * M_canonical * A          where A: pixel -> canonical
//! ```
//!
//! and nothing downstream ever mentions render scale or PAR again.
//!
//! ## The chain
//!
//! ```text
//!   canvas --M(T)^-1--> source(T) --W(T -> T-k)--> source(T-k)
//! ```
//!
//! `W` comes from the parameter curves, from Lucas-Kanade, or from LK seeded by
//! the curves. The composed matrix is what the accumulation kernel gets, so a
//! historical sample costs exactly one 3x3 transform and one bilinear tap.

use crate::clip::{Clip, Image, ImageSpec, PixelDepth};
use crate::image::Component;
use crate::instance::{Instance, Scratch};
use crate::math::{v2, Mat3, Vec2};
use crate::motion::estimate_affine;
use crate::ofx::consts::*;
use crate::ofx::host::effect_suite;
use crate::ofx::types::*;
use crate::ofx::Props;
use crate::params::{MotionMode, ParamValues, TransformMode};
use crate::stitch::{
    build_hole_list, distance_transform_with_scratch, flood_border_holes,
    reject_implausible_detection,
};
use crate::warp::{
    accumulate_frame, build_row_index, detect_empty, mark_coverage, resolve, ResolveParams,
};

/// Luma/alpha below this counts as "no content" when detecting pre-transformed
/// borders. One 8-bit code value.
const EMPTY_EPS: f32 = 0.004;

/// Level-0 width of the alignment pyramids. Registration of a global affine does
/// not benefit from full resolution, and this bounds the estimator's cost
/// independently of the delivery format.
const ALIGN_BASE_WIDTH: usize = 480;
const ALIGN_LEVELS: usize = 4;

/// Below this inlier fraction the Lucas-Kanade solution is not trustworthy and
/// we fall back to the analytic prediction.
const MIN_INLIER_RATIO: f32 = 0.10;

/// Above this detected hole fraction, `PreTransformed` border detection is
/// treated as a misfire and the frame passes through untouched. A 45-degree
/// dutch uncovers ~17% of the frame, so anything approaching the whole frame is
/// a black/near-black frame, not a border.
const MAX_DETECTED_HOLE_FRACTION: f64 = 0.90;

pub fn render(effect: OfxImageEffectHandle, in_args: Props) -> OfxStatus {
    let Some(inst) = instance_from(effect) else {
        return OFX_STAT_ERR_BAD_HANDLE;
    };
    let Some(time) = in_args.get_double(PROP_TIME, 0) else {
        return OFX_STAT_ERR_VALUE;
    };
    let Some(window) = in_args.get_rect_i(IE_PROP_RENDER_WINDOW) else {
        return OFX_STAT_ERR_VALUE;
    };
    let scale = in_args
        .get_point_d(IE_PROP_RENDER_SCALE)
        .unwrap_or(OfxPointD { x: 1.0, y: 1.0 });

    if window.is_empty() {
        return OFX_STAT_OK;
    }
    if !inst.source.is_connected() {
        return OFX_STAT_FAILED;
    }

    let params = inst.params.snapshot(time);

    // Both images are held for the whole render; `Image` releases on drop, so
    // every `return` below is leak-free by construction.
    let Some(dst_img) = inst.output.image(time) else {
        return OFX_STAT_FAILED;
    };
    let Some(dst_spec) = dst_img.spec() else {
        return OFX_STAT_ERR_FORMAT;
    };
    let Some(src_img) = inst.source.image(time) else {
        return OFX_STAT_FAILED;
    };
    let Some(src_spec) = src_img.spec() else {
        return OFX_STAT_ERR_FORMAT;
    };

    if !dst_spec.rgba || !src_spec.rgba || dst_spec.depth != src_spec.depth {
        // We declare `supportsMultipleClipDepths = 0` and RGBA-only, so this is
        // a host contract violation rather than something to work around.
        return OFX_STAT_ERR_FORMAT;
    }

    let window = window.intersect(&dst_spec.bounds);
    if window.is_empty() {
        return OFX_STAT_OK;
    }

    let ctx = Ctx {
        effect,
        source: inst.source,
        handles: &inst.params,
        params,
        time,
        window,
        scale,
    };

    let mut guard = inst
        .scratch
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    match dst_spec.depth {
        PixelDepth::Float => {
            render_typed::<f32>(&ctx, &src_img, &src_spec, &dst_img, &dst_spec, &mut guard)
        }
        PixelDepth::Byte => {
            render_typed::<u8>(&ctx, &src_img, &src_spec, &dst_img, &dst_spec, &mut guard)
        }
        PixelDepth::Short => {
            render_typed::<u16>(&ctx, &src_img, &src_spec, &dst_img, &dst_spec, &mut guard)
        }
    }
}

struct Ctx<'a> {
    effect: OfxImageEffectHandle,
    source: Clip,
    /// Borrowed from the instance for the duration of this render action.
    handles: &'a crate::params::Handles,
    params: ParamValues,
    time: OfxTime,
    window: OfxRectI,
    scale: OfxPointD,
}

impl<'a> Ctx<'a> {
    /// `A`: pixel coordinates -> canonical coordinates.
    fn pixel_to_canonical(&self, par: f64) -> Mat3 {
        let sx = if self.scale.x.abs() < 1e-9 { 1.0 } else { self.scale.x };
        let sy = if self.scale.y.abs() < 1e-9 { 1.0 } else { self.scale.y };
        let par = if par.abs() < 1e-9 { 1.0 } else { par };
        Mat3::scale(par / sx, 1.0 / sy)
    }

    /// The source-to-canvas transform at `t`, in pixel space.
    fn model_at(&self, t: OfxTime, rod: OfxRectI, par: f64) -> Mat3 {
        let g = self.handles.geometry_at(t);
        let a = self.pixel_to_canonical(par);
        let a_inv = a.inverse();
        let pivot_pix = Vec2 {
            x: rod.x1 as f64 + g.center.0 * rod.width() as f64,
            y: rod.y1 as f64 + g.center.1 * rod.height() as f64,
        };
        let pivot_can = a.transform_point(pivot_pix);
        let m_can = Mat3::similarity(pivot_can, g.rotation, g.scale, v2(g.pan.0, g.pan.1));
        a_inv * m_can * a
    }

    fn aborted(&self) -> bool {
        unsafe { (effect_suite().abort)(self.effect) != 0 }
    }
}

fn render_typed<C: Component>(
    ctx: &Ctx,
    src_img: &Image,
    src_spec: &ImageSpec,
    dst_img: &Image,
    dst_spec: &ImageSpec,
    scratch: &mut Scratch,
) -> OfxStatus {
    let (Some(src), Some(dst)) = (
        src_img.view::<C>(src_spec),
        dst_img.writer::<C>(dst_spec),
    ) else {
        return OFX_STAT_ERR_MEMORY;
    };

    let win = ctx.window;
    let w = win.width() as usize;
    let h = win.height() as usize;
    let p = &ctx.params;

    scratch.ensure_frame(w, h);

    // ---- Geometry -------------------------------------------------------
    let par = src_spec.pixel_aspect;
    let m_now = match p.transform_mode {
        TransformMode::ApplyHere => ctx.model_at(ctx.time, src_spec.rod, par),
        // The footage already carries the transform; the canvas *is* source
        // pixel space. The parameter curves still describe inter-frame motion,
        // which is what the analytic seed below uses.
        TransformMode::PreTransformed => Mat3::IDENTITY,
    };
    let canvas_to_src_now = m_now.inverse();
    // Feather is authored in full-resolution pixels.
    let feather = p.feather * ctx.scale.x.max(1e-3) as f32;

    // ---- Pass 1: where is the current frame missing? --------------------
    match p.transform_mode {
        TransformMode::ApplyHere => {
            mark_coverage(&src, canvas_to_src_now, win, &mut scratch.mask);
        }
        TransformMode::PreTransformed => {
            detect_empty(&src, win, &mut scratch.candidate, EMPTY_EPS);
            let Scratch {
                candidate,
                mask,
                stack,
                ..
            } = &mut *scratch;
            flood_border_holes(candidate, w, h, mask, stack);
            // A fade-to-black frame detects as 100% border; filling it would
            // replace correct footage with the previous shot.
            reject_implausible_detection(mask, MAX_DETECTED_HOLE_FRACTION);
        }
    }

    {
        let Scratch { mask, holes, .. } = &mut *scratch;
        build_hole_list(mask, holes);
    }
    let n_holes = scratch.holes.len();
    scratch.ensure_holes(n_holes);

    {
        let Scratch { mask, off, dt, .. } = &mut *scratch;
        // A `false` return means no native pixel exists to extend from; `off` is
        // then all sentinel and `resolve` falls back to transparent rather than
        // treating it as a real offset.
        let _reachable = distance_transform_with_scratch(mask, w, h, off, dt);
    }
    {
        let Scratch {
            holes, row_start, ..
        } = &mut *scratch;
        build_row_index(holes, w, h, row_start);
    }

    // ---- Temporal reconstruction ----------------------------------------
    let mut frames_used: u32 = 0;
    if n_holes > 0 && p.temporal_window > 0 {
        let Scratch {
            holes,
            accum,
            template,
            probe,
            ..
        } = &mut *scratch;
        let holes: &[u32] = &holes[..n_holes];
        let accum = &mut accum[..n_holes];

        let estimating = p.motion_mode != MotionMode::Analytic;
        let template_ready = if estimating {
            let ok = template.build(&src, src_spec.bounds, ALIGN_BASE_WIDTH, ALIGN_LEVELS);
            if ok {
                template.prepare_template();
            }
            ok
        } else {
            false
        };

        let mut remaining = n_holes;
        let signs: &[i32] = if p.use_future { &[-1, 1] } else { &[-1] };

        'search: for step in 1..=p.temporal_window {
            for &sign in signs {
                if ctx.aborted() {
                    return OFX_STAT_FAILED;
                }
                let dt = sign * step;
                let tk = ctx.time + dt as f64;

                let Some(img) = ctx.source.image(tk) else {
                    continue;
                };
                let Some(spec) = img.spec() else { continue };
                if spec.depth != src_spec.depth || !spec.rgba {
                    continue;
                }
                let Some(hist) = img.view::<C>(&spec) else {
                    continue;
                };

                // Analytic prediction: source(T) -> source(T-k).
                let w_analytic = match p.transform_mode {
                    TransformMode::ApplyHere => {
                        ctx.model_at(tk, spec.rod, spec.pixel_aspect).inverse() * m_now
                    }
                    TransformMode::PreTransformed => {
                        // Difference of the baked transforms, which is the
                        // residual inter-frame motion the curves imply.
                        ctx.model_at(tk, spec.rod, spec.pixel_aspect).inverse()
                            * ctx.model_at(ctx.time, src_spec.rod, par)
                    }
                };

                let w_frame = if estimating && template_ready {
                    let seed = if p.motion_mode == MotionMode::Hybrid {
                        w_analytic
                    } else {
                        Mat3::IDENTITY
                    };
                    if probe.build(&hist, spec.bounds, ALIGN_BASE_WIDTH, ALIGN_LEVELS) {
                        let a = estimate_affine(template, probe, seed);
                        if a.inlier_ratio >= MIN_INLIER_RATIO {
                            a.warp
                        } else {
                            w_analytic
                        }
                    } else {
                        w_analytic
                    }
                } else {
                    w_analytic
                };

                let canvas_to_hist = w_frame * canvas_to_src_now;
                let frame_weight = p.temporal_decay.powi(step);

                let newly = accumulate_frame(
                    &hist,
                    canvas_to_hist,
                    win,
                    holes,
                    accum,
                    feather,
                    frame_weight,
                    p.ghost_threshold,
                    p.transform_mode == TransformMode::PreTransformed,
                    EMPTY_EPS,
                );
                frames_used += 1;
                remaining = remaining.saturating_sub(newly);

                // `img` (and therefore the OFX handle) is released here, so at
                // most two source images are resident at any time regardless of
                // the search window.
                drop(img);

                if remaining == 0 {
                    break 'search;
                }
            }
        }
    }

    // ---- Single write pass ----------------------------------------------
    let Scratch {
        mask,
        off,
        holes,
        accum,
        row_start,
        ..
    } = &mut *scratch;
    resolve(
        &dst,
        &src,
        canvas_to_src_now,
        win,
        mask,
        off,
        &holes[..n_holes],
        &accum[..n_holes],
        row_start,
        &ResolveParams {
            feather,
            fallback: p.fallback,
            debug: p.debug,
            max_layers: frames_used.max(1),
        },
    );

    OFX_STAT_OK
}

// ---------------------------------------------------------------------------
// Instance data plumbing
// ---------------------------------------------------------------------------

pub fn instance_from<'a>(effect: OfxImageEffectHandle) -> Option<&'a Instance> {
    let mut props: OfxPropertySetHandle = std::ptr::null_mut();
    let st = unsafe { (effect_suite().getPropertySet)(effect, &mut props) };
    if st != OFX_STAT_OK || props.is_null() {
        return None;
    }
    let raw = Props(props).get_pointer(PROP_INSTANCE_DATA, 0)?;
    if raw.is_null() {
        return None;
    }
    // SAFETY: the pointer was produced by `Box::into_raw` in
    // `kOfxActionCreateInstance` and is only freed in
    // `kOfxActionDestroyInstance`, which the host will not interleave with a
    // render on the same instance.
    Some(unsafe { &*(raw as *const Instance) })
}

/// True when the effect provably cannot change a pixel, so the host can drop it
/// from the graph entirely.
///
/// Worth answering: an effect sitting at its defaults is the normal state while
/// a colourist is still deciding, and without this the host pays for a full
/// temporal render — up to 60 clip fetches and as many alignments — to hand back
/// a copy of its input.
///
/// Only the `ApplyHere` path can claim this. `PreTransformed` looks at the image
/// to decide where the borders are, and "there are no borders" is not knowable
/// without doing the work.
pub fn is_pass_through(inst: &Instance, time: OfxTime) -> bool {
    let p = inst.params.snapshot(time);
    p.debug == crate::params::DebugView::Off
        && p.transform_mode == TransformMode::ApplyHere
        // Sub-thousandth-of-a-degree rotation and sub-hundredth-pixel pan cannot
        // uncover a pixel, but keep the tolerances tight: claiming identity when
        // we are not is a silent wrong-output bug with no way to see it.
        && p.rotation.abs() < 1e-9
        && (p.scale - 1.0).abs() < 1e-9
        && p.pan.0.abs() < 1e-6
        && p.pan.1.abs() < 1e-6
}

/// Number of neighbouring frames the effect may ask for at `time`. Used by
/// `GetFramesNeeded` so the host schedules and caches the right frames.
pub fn temporal_reach(inst: &Instance, time: OfxTime) -> (f64, f64) {
    let k = inst.params.temporal_window.get_int(time).clamp(0, 30) as f64;
    let future = inst.params.use_future.get_bool(time);
    (time - k, if future { time + k } else { time })
}
