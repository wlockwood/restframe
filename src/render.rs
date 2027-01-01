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

use std::sync::atomic::Ordering;

use crate::clip::{Clip, Image, ImageSpec, PixelDepth};
use crate::image::{Component, ImageView};
use crate::infill;
use crate::tracking::{self, TrackModel};
use crate::instance::{Cache, Footage, Instance, PanoSettings, Scratch};
use crate::math::{v2, Mat3, Vec2};
use crate::motion::{estimate_affine_with, Pyramid};
use crate::panorama::{self, Panorama, DEFAULT_BUDGET_CELLS};
use crate::trajectory::{frame_index, Chain, FrameIx, Link, Trajectory};
use crate::ofx::consts::*;
use crate::ofx::host::effect_suite;
use crate::ofx::types::*;
use crate::ofx::Props;
use crate::params::{MotionMode, ParamValues, TransformMode};
use crate::photometric::{estimate_gain, Correction, GainOpts, TransferFn};
use crate::stitch::{
    build_hole_list, distance_transform_with_scratch, flood_border_holes,
    reject_implausible_detection,
};
use crate::warp::{
    accumulate_frame, build_row_index, detect_empty, mark_coverage, resolve, PanoSource,
    ResolveParams,
};

/// Luma/alpha below this counts as "no content" when detecting pre-transformed
/// borders. One 8-bit code value.
const EMPTY_EPS: f32 = 0.004;

/// Subsampling for the exposure measurement, in pixels.
///
/// The estimate is a median over the overlap, so it wants sample *spread* far
/// more than sample count: at 8 a 1080p pair still yields ~32k usable ratios per
/// channel, which is more than enough to place a median, for about 1.5% of the
/// pixels. Finer strides cost real milliseconds per contributor and move the
/// answer by well under a percent.
const EXPOSURE_STRIDE: usize = 8;

/// Refuse to reconcile two frames whose exposures are further apart than this.
///
/// Beyond roughly four stops the correction stops being a fix: pushing that hard
/// amplifies noise by the same factor and drives anything bright out of range,
/// so the "corrected" pixel is worse than the mismatched one it replaced.
const MAX_EXPOSURE_RATIO: f32 = 16.0;

/// Measure the exposure taking `from` into `to`, over the region they share.
///
/// Deliberately a *direct* measurement of the exact pair being combined rather
/// than a chain of consecutive links: both images are already resident here, so
/// there is nothing to amortise, and measuring the pair directly cannot
/// accumulate the drift a composed chain does. (See [`crate::photometric`] for
/// why the consecutive-link form exists for callers that lack the overlap.)
///
/// Returns [`Correction::NONE`] when the pair cannot be measured or when the
/// answer is too extreme to be a correction.
fn measure_exposure<C: Component>(
    from: &ImageView<'_, C>,
    to: &ImageView<'_, C>,
    from_to_to: Mat3,
    enabled: bool,
    tf: TransferFn,
) -> Correction {
    if !enabled {
        return Correction::NONE;
    }
    let opts = GainOpts {
        stride: EXPOSURE_STRIDE,
        ..Default::default()
    };
    match estimate_gain(from, to, from_to_to, tf, &opts) {
        Some(fit) if fit.link.confidence > 0.0 => {
            let chain = crate::photometric::PhotoChain {
                gain: fit.link.gain,
                confidence: fit.link.confidence,
                min_confidence: fit.link.confidence,
                hops: 1,
            };
            if chain.magnitude() <= MAX_EXPOSURE_RATIO {
                Correction::new(chain, tf)
            } else {
                Correction::NONE
            }
        }
        _ => Correction::NONE,
    }
}

/// Which transfer function the buffers are in.
///
/// Float clips are scene-linear by OFX convention; integer clips are not. Note
/// this is an assumption about the host's delivery, not a measurement.
fn transfer_for(depth: PixelDepth) -> TransferFn {
    match depth {
        PixelDepth::Float => TransferFn::Linear,
        _ => TransferFn::Bt709,
    }
}

/// Level-0 width of the alignment pyramids. Registration of a global affine does
/// not benefit from full resolution, and this bounds the estimator's cost
/// independently of the delivery format.
const ALIGN_BASE_WIDTH: usize = 480;
const ALIGN_LEVELS: usize = 4;

/// Below this inlier fraction the Lucas-Kanade solution is not trustworthy and
/// we fall back to the analytic prediction.
const MIN_INLIER_RATIO: f32 = 0.10;

/// How far, in source pixels, a refined alignment may land from the chained
/// prediction before it is discarded.
///
/// This is the gate the inlier ratio cannot supply. Measured on a synthetic
/// 35 px/frame pan, a direct solve at `k >= 3` misses by 190–400 px *while
/// reporting 0.89–0.98 inliers* — it has converged, beautifully, onto the wrong
/// alignment. Distance from the prediction is the only cheap signal that
/// separates the two, and a genuine refinement of a chained seed moves by a
/// pixel or two, never by a hundred.
const REFINE_TOL_PX: f64 = 6.0;

/// A consecutive-frame link is only believed if the estimator locked on well.
/// These are one-frame baselines, so a low inlier ratio means a cut, a flash, or
/// a whip pan — all of which should break the chain rather than poison it.
const MIN_LINK_INLIERS: f32 = 0.35;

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

    // Locked in this order, always, and only here. See `Instance::cache`.
    let mut guard = inst
        .scratch
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut cache = inst
        .cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    if inst.source_changed.swap(false, Ordering::AcqRel) {
        cache.forget();
    }
    // The camera path and the panorama are measured in pixels of the frames as
    // delivered, so a proxy of another size needs its own.
    let footage = Footage {
        bounds: src_spec.bounds,
        depth: src_spec.depth,
        scale: (scale.x, scale.y),
    };
    if cache.footage != Some(footage) {
        cache.invalidate();
        cache.footage = Some(footage);
    }

    let (g, c) = (&mut *guard, &mut *cache);
    match dst_spec.depth {
        PixelDepth::Float => {
            render_typed::<f32>(&ctx, &src_img, &src_spec, &dst_img, &dst_spec, g, c)
        }
        PixelDepth::Byte => render_typed::<u8>(&ctx, &src_img, &src_spec, &dst_img, &dst_spec, g, c),
        PixelDepth::Short => {
            render_typed::<u16>(&ctx, &src_img, &src_spec, &dst_img, &dst_spec, g, c)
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

    /// First and last frame of the Source clip, as integer indices.
    ///
    /// Falls back to a generous window around the render time if the host does
    /// not publish the property: over-reaching costs a few failed
    /// `clipGetImage` calls, which the walk already treats as "stop here",
    /// whereas under-reaching would silently truncate the panorama.
    fn clip_frame_range(&self) -> (FrameIx, FrameIx) {
        let here = frame_index(self.time);
        let Some(props) = self.source.props() else {
            return (here - MAX_SPAN_FALLBACK, here + MAX_SPAN_FALLBACK);
        };
        match (
            props.get_double(CLIP_PROP_FRAME_RANGE, 0),
            props.get_double(CLIP_PROP_FRAME_RANGE, 1),
        ) {
            (Some(lo), Some(hi)) if hi >= lo => (frame_index(lo), frame_index(hi)),
            _ => (here - MAX_SPAN_FALLBACK, here + MAX_SPAN_FALLBACK),
        }
    }
}

/// Used only when the host does not publish a clip frame range.
const MAX_SPAN_FALLBACK: FrameIx = crate::params::MAX_PANO_SPAN as FrameIx;

/// Fetch frame `t` and build its alignment pyramid.
///
/// The image is released before returning: a pyramid is a decimated *copy*, so
/// nothing downstream needs the host buffer to stay alive, and holding one open
/// per frame of a 400-frame walk would be untenable.
fn pyramid_at<C: Component>(
    ctx: &Ctx,
    t: OfxTime,
    expect: &ImageSpec,
    pyr: &mut Pyramid,
    prepare: bool,
    model: TrackModel,
) -> bool {
    let Some(img) = ctx.source.image(t) else {
        return false;
    };
    let Some(spec) = img.spec() else { return false };
    if spec.depth != expect.depth || !spec.rgba {
        return false;
    }
    let Some(view) = img.view::<C>(&spec) else {
        return false;
    };
    if !pyr.build(&view, spec.bounds, ALIGN_BASE_WIDTH, ALIGN_LEVELS) {
        return false;
    }
    // Both sides of a solve must be prepared identically, so this runs whether
    // the pyramid is destined to be the template or the input.
    tracking::prepare(pyr, model, &view, None);
    if prepare {
        pyr.prepare_template();
    }
    true
}

/// Solve every consecutive-frame link needed to connect `lo..=hi`.
///
/// One walk outward in each direction from `reference`, aligning each frame to
/// the one before it. Every solve is a one-frame baseline, which is the whole
/// point: that is the only regime where the estimator is reliable, and
/// composing the results reaches any distance (see [`crate::trajectory`]).
///
/// A link that fails to solve is recorded as [`Link::UNKNOWN`] and terminates
/// that direction — beyond a cut or a whip pan there is nothing to chain to.
/// The rest of that direction is marked `UNKNOWN` too, so the dead span is
/// remembered rather than re-walked on every subsequent render.
#[allow(clippy::too_many_arguments)]
fn ensure_links<C: Component>(
    ctx: &Ctx,
    reference: FrameIx,
    lo: FrameIx,
    hi: FrameIx,
    src_spec: &ImageSpec,
    scratch: &mut Scratch,
    traj: &mut Trajectory,
    model: TrackModel,
) {
    if (lo..hi).all(|n| traj.has(n)) {
        return;
    }

    // --- Backward: reference-1 down to lo.
    // Each step solves W(n+1 -> n) and stores its inverse as link n.
    if lo < reference {
        let mut missing_start: Option<FrameIx> = None;
        for n in (lo..reference).rev() {
            if traj.has(n) {
                if !traj.usable(n) {
                    // Encountered an existing cut/dead link between reference and lo.
                    // Cannot chain past it, so no further backward links can be reached.
                    break;
                }
            } else {
                missing_start = Some(n);
                break;
            }
        }

        if let Some(start_n) = missing_start {
            let mut have_roll = pyramid_at::<C>(ctx, (start_n + 1) as OfxTime, src_spec, &mut scratch.roll, true, model);
            let mut dead_from: Option<FrameIx> = None;
            for n in (lo..=start_n).rev() {
                if ctx.aborted() {
                    break;
                }
                if !have_roll {
                    dead_from = Some(n);
                    break;
                }
                if traj.has(n) {
                    if !traj.usable(n) {
                        dead_from = Some(n);
                        break;
                    }
                    if !pyramid_at::<C>(ctx, n as OfxTime, src_spec, &mut scratch.roll, true, model) {
                        dead_from = Some(n);
                        break;
                    }
                    continue;
                }
                if !pyramid_at::<C>(ctx, n as OfxTime, src_spec, &mut scratch.probe, false, model) {
                    dead_from = Some(n);
                    break;
                }
                let a = estimate_affine_with(
                    &scratch.roll,
                    &scratch.probe,
                    Mat3::IDENTITY,
                    model.align_opts(),
                );
                if a.inlier_ratio < MIN_LINK_INLIERS {
                    dead_from = Some(n);
                    break;
                }
                traj.insert(
                    n,
                    Link {
                        warp: a.warp.inverse(),
                        confidence: a.inlier_ratio.min(1.0),
                    },
                    reference,
                );
                // The frame just solved becomes the template for the next step.
                std::mem::swap(&mut scratch.roll, &mut scratch.probe);
                scratch.roll.prepare_template();
                have_roll = true;
            }
            // Only the pair that actually failed is marked unsolvable. The walk
            // stops here because the rolling template cannot step past a break,
            // which says nothing about the pairs beyond it — and marking those
            // `UNKNOWN` asserts something never measured, permanently. One bad
            // link used to poison every link to the end of the clip, so a single
            // whip pan at frame 244 left every later frame with a one-frame
            // `reach`: no panorama, no temporal fill, and a panogif canvas
            // exactly the size of the frame. They are reachable from an anchor
            // on their own side of the break, so leave them absent to be solved
            // then. A host that has stopped the render may hand out no more
            // frames, which says nothing about this pair either.
            if let Some(from) = dead_from.filter(|_| !ctx.aborted()) {
                traj.insert(from, Link::UNKNOWN, reference);
            }
        }
    }

    // --- Forward: reference up to hi - 1. Solving W(n -> n+1) directly.
    if hi > reference {
        let mut missing_start: Option<FrameIx> = None;
        for n in reference..hi {
            if traj.has(n) {
                if !traj.usable(n) {
                    // Encountered a known cut/dead link forward.
                    break;
                }
            } else {
                missing_start = Some(n);
                break;
            }
        }

        if let Some(start_n) = missing_start {
            let mut have_roll = pyramid_at::<C>(ctx, start_n as OfxTime, src_spec, &mut scratch.roll, true, model);
            let mut dead_from: Option<FrameIx> = None;
            for n in start_n..hi {
                if ctx.aborted() {
                    break;
                }
                if !have_roll {
                    dead_from = Some(n);
                    break;
                }
                if traj.has(n) {
                    if !traj.usable(n) {
                        dead_from = Some(n);
                        break;
                    }
                    if !pyramid_at::<C>(ctx, (n + 1) as OfxTime, src_spec, &mut scratch.roll, true, model) {
                        dead_from = Some(n);
                        break;
                    }
                    continue;
                }
                if !pyramid_at::<C>(ctx, (n + 1) as OfxTime, src_spec, &mut scratch.probe, false, model) {
                    dead_from = Some(n);
                    break;
                }
                let a = estimate_affine_with(
                    &scratch.roll,
                    &scratch.probe,
                    Mat3::IDENTITY,
                    model.align_opts(),
                );
                if a.inlier_ratio < MIN_LINK_INLIERS {
                    dead_from = Some(n);
                    break;
                }
                traj.insert(
                    n,
                    Link {
                        warp: a.warp,
                        confidence: a.inlier_ratio.min(1.0),
                    },
                    reference,
                );
                std::mem::swap(&mut scratch.roll, &mut scratch.probe);
                scratch.roll.prepare_template();
                have_roll = true;
            }
            if let Some(from) = dead_from.filter(|_| !ctx.aborted()) {
                // Same reasoning as the backward walk above.
                traj.insert(from, Link::UNKNOWN, reference);
            }
        }
    }
}

/// Build, or reuse, the motion panorama covering the run around `reference`.
///
/// Returns `true` when a usable panorama is available. The buffer survives
/// between renders, so this is a no-op for every frame after the first in a run
/// — which is what makes a whole-shot composite affordable at all.
///
/// The camera path must already be solved for the requested span; `render_typed`
/// does that once for every consumer.
fn ensure_panorama<C: Component>(
    ctx: &Ctx,
    reference: FrameIx,
    src_spec: &ImageSpec,
    cache: &mut Cache,
) -> bool {
    let p = &ctx.params;
    if p.pano_span <= 0 {
        return false;
    }

    let settings = PanoSettings {
        span: p.pano_span,
        first_writer: p.pano_first_writer,
        ghost_threshold: p.ghost_threshold,
        feather: p.feather,
        match_exposure: p.match_exposure,
        transform_mode: p.transform_mode,
    };
    if cache.pano_settings != Some(settings) {
        cache.panorama = Panorama::new();
        cache.pano_settings = Some(settings);
    }

    // Still inside the run we already composited? Then nothing to do, unless
    // the host stopped us half way. That one is carried on with, around the
    // frame it was started from.
    let kept = cache.panorama.plan.filter(|plan| (plan.lo..=plan.hi).contains(&reference));
    if kept.is_some() && cache.panorama.complete {
        return cache.panorama.contributors() > 0;
    }
    let reference = kept.map_or(reference, |plan| plan.reference);

    let (clip_lo, clip_hi) = ctx.clip_frame_range();
    let want_lo = (reference - p.pano_span as FrameIx).max(clip_lo);
    let want_hi = (reference + p.pano_span as FrameIx).min(clip_hi);
    if ctx.aborted() {
        return false;
    }

    // A cut inside the requested span truncates it: `reach` reports the
    // contiguous run of solved links around the reference.
    let (reach_lo, reach_hi) = cache.trajectory.reach(reference);
    let lo = want_lo.max(reach_lo);
    let hi = want_hi.min(reach_hi);

    let Some(plan) = kept.or_else(|| {
        panorama::plan(
            &cache.trajectory,
            reference,
            lo,
            hi,
            src_spec.bounds,
            DEFAULT_BUDGET_CELLS,
            p.pano_span,
        )
    }) else {
        return false;
    };
    cache.panorama.reset_to(plan);

    // Fold outward from the reference so the consensus anchor comes from the
    // frames whose exposure best matches the one being rendered.
    let reject_empty = p.transform_mode == TransformMode::PreTransformed;
    let feather = p.feather * ctx.scale.x.max(1e-3) as f32;
    let tf = transfer_for(src_spec.depth);

    // The reference frame stays resident for the whole fold: every contributor
    // is measured against it, so the canvas ends up in one exposure instead of
    // being a patchwork of whatever auto-exposure was doing at the time.
    let ref_img = p
        .match_exposure
        .then(|| ctx.source.image(reference as OfxTime))
        .flatten();
    let ref_view: Option<ImageView<'_, C>> = ref_img.as_ref().and_then(|img| {
        let spec = img.spec()?;
        if spec.depth != src_spec.depth || !spec.rgba {
            return None;
        }
        img.view::<C>(&spec)
    });

    for n in cache.panorama.fold_order() {
        if ctx.aborted() {
            return false;
        }
        let Some(chain) = cache.trajectory.chain(n, reference) else {
            continue;
        };
        let Some(img) = ctx.source.image(n as OfxTime) else {
            continue;
        };
        let Some(spec) = img.spec() else { continue };
        if spec.depth != src_spec.depth || !spec.rgba {
            continue;
        }
        let Some(view) = img.view::<C>(&spec) else {
            continue;
        };
        let photo = match &ref_view {
            Some(rv) => measure_exposure(&view, rv, chain.warp, p.match_exposure, tf),
            None => Correction::NONE,
        };
        cache.panorama.fold(
            n,
            &view,
            chain.warp,
            1.0,
            feather,
            p.ghost_threshold,
            reject_empty,
            EMPTY_EPS,
            p.pano_first_writer,
            &photo,
        );
    }

    if ctx.aborted() {
        return false;
    }
    cache.panorama.complete = true;
    cache.panorama.contributors() > 0
}

fn render_typed<C: Component>(
    ctx: &Ctx,
    src_img: &Image,
    src_spec: &ImageSpec,
    dst_img: &Image,
    dst_spec: &ImageSpec,
    scratch: &mut Scratch,
    cache: &mut Cache,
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
        let Scratch { mask, holes, row_start, .. } = &mut *scratch;
        build_hole_list(mask, holes);
        build_row_index(holes, w, h, row_start);
    }
    let n_holes = scratch.holes.len();
    scratch.ensure_holes(n_holes);

    if n_holes == 0 {
        let rp = ResolveParams {
            fallback: p.fallback,
            debug: p.debug,
            max_layers: 1,
            pano: None,
            border_source: p.border_source,
        };
        let Scratch {
            mask,
            off,
            holes,
            accum,
            row_start,
            residual,
            ..
        } = &mut *scratch;
        resolve(
            &dst,
            &src,
            canvas_to_src_now,
            win,
            mask,
            off,
            &holes[..0],
            &accum[..0],
            row_start,
            &rp,
            residual,
        );
        return OFX_STAT_OK;
    }

    if p.fallback.copies_nearest() {
        let Scratch { mask, off, dt, .. } = &mut *scratch;
        let _ = distance_transform_with_scratch(mask, w, h, off, dt);
    }

    // ---- Camera path ------------------------------------------------------
    // Solved once for the widest range anything downstream will ask about. The
    // streaming search needs it just as much as the panorama does: without a
    // chained seed it is back to a direct large-baseline solve, which is the
    // failure this whole path exists to avoid. Doing it here means the union is
    // walked once rather than once per consumer.
    let t_ix = frame_index(ctx.time);

    // `Auto` runs on whatever the selector has committed to; while it is still
    // measuring, the historical behaviour stands. Links solved under different
    // photometric models are not interchangeable, so a change of model — the
    // user's or the selector's — discards the cached path and re-solves.
    let model = match p.track_model {
        TrackModel::Auto => cache.auto_track.chosen().unwrap_or(TrackModel::Raw),
        m => m,
    };
    if cache.track_effective != Some(model) {
        // The panorama is placed by the path it was built with.
        cache.invalidate();
        cache.track_effective = Some(model);
    }

    {
        let (clip_lo, clip_hi) = ctx.clip_frame_range();
        let search = if p.temporal_window > 0 {
            p.temporal_window as FrameIx
        } else {
            0
        };
        let reach = search.max(p.pano_span as FrameIx);
        if reach > 0 {
            let lo = (t_ix - reach).max(clip_lo);
            let hi = (t_ix + reach).min(clip_hi);
            ensure_links::<C>(
                ctx,
                t_ix,
                lo,
                hi,
                src_spec,
                scratch,
                &mut cache.trajectory,
                model,
            );
        }
    }
    if ctx.aborted() {
        return OFX_STAT_FAILED;
    }

    // ---- Motion panorama -------------------------------------------------
    let pano_needed = p.pano_span > 0
        && (p.border_source > 0.0
            || p.debug == crate::params::DebugView::BorderOrigin
            || p.debug == crate::params::DebugView::TemporalDepth);
    let pano_ready = pano_needed && ensure_panorama::<C>(ctx, t_ix, src_spec, cache);
    if ctx.aborted() {
        return OFX_STAT_FAILED;
    }

    // ---- Temporal reconstruction ----------------------------------------
    // Skipped outright when the panorama is already answering and the user has
    // asked for pure consensus: the search would fetch and align a frame per
    // step to produce a value that `blend_sources` then weights at zero.
    let want_nearest = p.border_source < 1.0 || !pano_ready;
    let mut frames_used: u32 = 0;
    if n_holes > 0 && p.temporal_window > 0 && want_nearest {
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
                tracking::prepare(template, model, &src, None);
            }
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

                // Analytic prediction: source(T) -> source(T-k). With static
                // transform curves this is identity, which is exactly why it
                // cannot be the only seed available.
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

                // The chained camera path beats both the curves and a direct
                // solve at this baseline. Prefer it as the prediction; fall back
                // to the curves only where the chain has a gap.
                let predicted: Option<Chain> = cache.trajectory.chain(t_ix, t_ix + dt as FrameIx);
                let seed_chain = predicted.unwrap_or(Chain {
                    warp: w_analytic,
                    confidence: 0.0,
                    hops: step as u32,
                });

                let w_frame = if estimating && template_ready {
                    let seed = match p.motion_mode {
                        // Pure estimation is the one mode that must ignore the
                        // prediction, because that is what the user asked for.
                        MotionMode::Estimated => Mat3::IDENTITY,
                        _ => seed_chain.warp,
                    };
                    if probe.build(&hist, spec.bounds, ALIGN_BASE_WIDTH, ALIGN_LEVELS) {
                        tracking::prepare(probe, model, &hist, None);
                        let a = estimate_affine_with(template, probe, seed, model.align_opts());
                        // Two gates, because neither alone is sufficient: the
                        // inlier ratio catches a solve that never locked, and
                        // the agreement check catches one that locked onto the
                        // wrong thing — which is the failure that actually
                        // happens at these baselines, and which reports a
                        // *high* inlier ratio while doing it.
                        let locked = a.inlier_ratio >= MIN_INLIER_RATIO;
                        let believable = predicted.is_none()
                            || seed_chain.agrees_with(&a.warp, spec.bounds, REFINE_TOL_PX);
                        if locked && believable {
                            a.warp
                        } else {
                            seed_chain.warp
                        }
                    } else {
                        seed_chain.warp
                    }
                } else {
                    seed_chain.warp
                };

                // Auto's measurement happens here rather than in the link
                // walker: `dt = +/-1` is a consecutive pair, and both frames are
                // already in memory, so every candidate can be solved and scored
                // without a single extra fetch.
                if p.track_model == TrackModel::Auto
                    && cache.auto_track.is_probing()
                    && dt.abs() == 1
                    && template_ready
                {
                    for candidate in TrackModel::CANDIDATES {
                        let mut cand_t = Pyramid::new();
                        let mut cand_i = Pyramid::new();
                        let built = cand_t.build(&src, src_spec.bounds, ALIGN_BASE_WIDTH, ALIGN_LEVELS)
                            && cand_i.build(&hist, spec.bounds, ALIGN_BASE_WIDTH, ALIGN_LEVELS);
                        if !built {
                            cache.auto_track.record(candidate, None);
                            continue;
                        }
                        tracking::prepare(&mut cand_t, candidate, &src, None);
                        tracking::prepare(&mut cand_i, candidate, &hist, None);
                        cand_t.prepare_template();
                        // The cycle check solves the other way round as well.
                        cand_i.prepare_template();
                        let scored = tracking::solve_and_score(
                            candidate,
                            &cand_t,
                            &cand_i,
                            Mat3::IDENTITY,
                            &src,
                            &hist,
                            src_spec.bounds,
                            transfer_for(src_spec.depth),
                            true,
                        );
                        cache.auto_track.record(candidate, scored.map(|(_, _, sc)| sc));
                    }
                    cache.auto_track.finish_pair();
                }

                let canvas_to_hist = w_frame * canvas_to_src_now;
                let frame_weight = p.temporal_decay.powi(step);

                // Both images are in hand right here, and `w_frame` is exactly
                // the map between them, so this is the one place the exposure
                // relationship can be measured for free and without drift.
                let photo = measure_exposure(
                    &hist,
                    &src,
                    w_frame.inverse(),
                    p.match_exposure,
                    transfer_for(src_spec.depth),
                );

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
                    &photo,
                    p.nearest_priority,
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
    // The panorama is anchored to its reference frame, so the canvas chain runs
    // canvas -> source(T) -> reference -> cells.
    let pano_src = if pano_ready {
        cache
            .panorama
            .plan
            .and_then(|plan| cache.trajectory.chain(t_ix, plan.reference))
            .and_then(|to_ref| {
                cache
                    .panorama
                    .canvas_to_cells(canvas_to_src_now, to_ref.warp)
                    .map(|canvas_to_cells| PanoSource {
                        pano: &cache.panorama,
                        canvas_to_cells,
                    })
            })
    } else {
        None
    };
    let max_layers = frames_used.max(cache.panorama.contributors() as u32).max(1);

    let Scratch {
        mask,
        off,
        holes,
        accum,
        row_start,
        residual,
        diffuse,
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
            fallback: p.fallback,
            debug: p.debug,
            max_layers,
            pano: pano_src,
            border_source: p.border_source,
        },
        residual,
    );

    // Whatever no frame could reach is interpolated from what the frame does
    // contain, rather than smeared outward from the boundary.
    if p.debug == crate::params::DebugView::Off && p.fallback == crate::params::FallbackFill::Diffuse {
        infill::diffuse_into_with_scratch(&dst, win, residual, diffuse);
    }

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
    let (mut lo, mut hi) = (time - k, if future { time + k } else { time });

    // The panorama reaches further than the search window and in *both*
    // directions regardless of Use Future, because a composite is built from
    // the whole run. Declaring less than we fetch is the classic reason a
    // temporal plugin renders correctly in the timeline and black on the farm.
    let span = inst
        .params
        .pano_span
        .get_int(time)
        .clamp(0, crate::params::MAX_PANO_SPAN) as f64;
    if span > 0.0 {
        lo = lo.min(time - span);
        hi = hi.max(time + span);
    }
    (lo, hi)
}
