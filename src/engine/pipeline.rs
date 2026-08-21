//! Standalone execution harness for the Teffy engine.
//!
//! Invokes pure-Rust algorithms (`warp`, `stitch`, `motion`) on generic `f32`
//! RGBA buffers without needing OpenFX or DaVinci Resolve.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;
use crate::image::{ImageView, RowWriter};
use crate::math::{v2, Mat3, Vec2};
use crate::motion::{estimate_affine, Pyramid};
use crate::infill;
use crate::ofx::OfxRectI;
use crate::panogif::{self, LiveFrame, PanoGif, PANOGIF_BUDGET_CELLS};
use crate::photometric::{
    estimate_gain, median_exposure_reference, Correction, GainOpts, PhotoChain, PhotoLink,
    PhotoTrajectory, TransferFn,
};
use crate::panorama::{plan, Panorama, DEFAULT_BUDGET_CELLS};
use crate::params::{DebugView, FallbackFill, MotionMode, TransformMode};
use crate::tracking::{self, AutoSelect, TrackModel};
use crate::stitch::{
    build_hole_list, distance_transform_with_scratch, flood_border_holes,
    reject_implausible_detection, Accum, DtScratch,
};
use crate::trajectory::{Chain, Link, Trajectory};
use crate::warp::{
    accumulate_frame, build_row_index, detect_empty, mark_coverage, resolve, PanoSource,
    ResolveParams,
};

const EMPTY_EPS: f32 = 0.004;
const ALIGN_BASE_WIDTH: usize = 480;
const ALIGN_LEVELS: usize = 4;
const MIN_INLIER_RATIO: f32 = 0.10;
const MAX_DETECTED_HOLE_FRACTION: f64 = 0.90;

/// In-memory RGBA float image buffer (`[0.0, 1.0]` normalized).
#[derive(Clone)]
pub struct FrameBuffer {
    pub width: u32,
    pub height: u32,
    pub data: Vec<f32>, // 4 floats per pixel (RGBA)
}

impl FrameBuffer {
    pub fn new(width: u32, height: u32) -> Self {
        let size = (width as usize) * (height as usize) * 4;
        Self {
            width,
            height,
            data: vec![0.0; size],
        }
    }

    pub fn from_rgba8(width: u32, height: u32, rgba8: &[u8]) -> Self {
        let mut fb = Self::new(width, height);
        let n = (width as usize) * (height as usize) * 4;
        let src = &rgba8[..n.min(rgba8.len())];
        for (f, &b) in fb.data.iter_mut().zip(src.iter()) {
            *f = b as f32 / 255.0;
        }
        fb
    }

    pub fn to_rgba8(&self) -> Vec<u8> {
        let n = (self.width as usize) * (self.height as usize) * 4;
        let mut out = vec![0u8; n];
        out.par_chunks_mut(4096)
            .zip(self.data.par_chunks(4096))
            .for_each(|(out_chunk, in_chunk)| {
                for (b, &f) in out_chunk.iter_mut().zip(in_chunk.iter()) {
                    *b = (f.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                }
            });
        out
    }

    #[inline]
    pub fn rect(&self) -> OfxRectI {
        OfxRectI {
            x1: 0,
            y1: 0,
            x2: self.width as i32,
            y2: self.height as i32,
        }
    }

    #[inline]
    pub fn row_bytes(&self) -> isize {
        self.width as isize * 4 * std::mem::size_of::<f32>() as isize
    }

    pub fn view(&self) -> ImageView<'_, f32> {
        unsafe {
            ImageView::new(self.data.as_ptr(), self.row_bytes(), self.rect())
                .expect("Valid frame buffer view")
        }
    }

    pub fn writer(&mut self) -> RowWriter<f32> {
        let rect = self.rect();
        let row_bytes = self.row_bytes();
        unsafe {
            RowWriter::new(self.data.as_mut_ptr(), row_bytes, rect)
                .expect("Valid frame buffer writer")
        }
    }
}

/// Pipeline Parameter settings.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct GuiParams {
    pub transform_mode: TransformMode,
    /// Degrees counter-clockwise
    pub rotation_degrees: f64,
    pub scale: f64,
    pub pan_x: f64,
    pub pan_y: f64,
    pub center_x: f64,
    pub center_y: f64,

    pub motion_mode: MotionMode,
    pub temporal_window: i32,
    pub use_future: bool,
    pub temporal_decay: f32,

    pub pano_span: i32,
    pub pano_first_writer: f32,
    /// How strongly the temporally nearest frame that saw a border pixel owns
    /// it. 1.0 hands it that frame outright; 0.0 averages the whole window.
    pub nearest_priority: f32,
    pub border_source: f32,

    pub feather: f32,
    pub ghost_threshold: f32,
    pub fallback: FallbackFill,
    pub debug: DebugView,

    /// Measure each borrowed frame's exposure against the frame being rendered
    /// and correct it before it fills the border.
    pub match_exposure: bool,
    /// Which photometric model the camera-path solve assumes. `Auto` measures
    /// the candidates on this footage and commits to the winner.
    pub track_model: TrackModel,

    /// Progressive panorama mode: render in canvas space with the shot's
    /// earliest view of each area underneath the live frame. Takes over the
    /// whole render path — the border-fill controls do not apply.
    pub panogif: bool,
    /// Put every frame into the anchor frame's exposure before compositing, so
    /// auto-exposure drift does not band the canvas.
    pub panogif_exposure: bool,
    /// Composite the live drifting frame rectangle on top of the progressive canvas.
    pub panogif_show_live: bool,
    /// Background fill for uncovered canvas area: 0 = Black, 1 = Dark Charcoal, 2 = Transparent.
    pub panogif_bg_mode: u8,
}

impl Default for GuiParams {
    fn default() -> Self {
        Self {
            transform_mode: TransformMode::ApplyHere,
            rotation_degrees: 5.0,
            scale: 1.0,
            pan_x: 0.0,
            pan_y: 0.0,
            center_x: 0.5,
            center_y: 0.5,
            motion_mode: MotionMode::Hybrid,
            temporal_window: 12,
            use_future: true,
            temporal_decay: 0.85,
            pano_span: 48,
            pano_first_writer: 0.0,
            nearest_priority: 1.0,
            border_source: 0.6,
            feather: 12.0,
            ghost_threshold: 0.15,
            fallback: FallbackFill::Diffuse,
            debug: DebugView::Off,
            match_exposure: true,
            track_model: TrackModel::Auto,
            panogif: false,
            panogif_exposure: true,
            panogif_show_live: true,
            panogif_bg_mode: 0,
        }
    }
}

/// Scratch buffers to reuse across render passes and avoid allocations.
#[derive(Default)]
pub struct PipelineScratch {
    pub mask: Vec<u8>,
    pub candidate: Vec<u8>,
    pub off: Vec<[i16; 2]>,
    pub holes: Vec<u32>,
    pub row_start: Vec<u32>,
    pub accum: Vec<Accum>,
    pub stack: Vec<u32>,
    pub residual: Vec<u8>,
    pub diffuse: Vec<crate::image::Rgba>,
    pub dt: DtScratch,
    pub template: Pyramid,
    pub probe: Pyramid,
    pub roll: Pyramid,
    pub traj: Trajectory,
    pub panorama: Panorama,
    pub panogif: PanoGif,
    pub photo: PhotoTrajectory,
    /// Candidate comparison, while `TrackModel::Auto` is still deciding.
    pub auto_track: AutoSelect,
    /// The model the links currently in `traj` were actually solved with.
    pub track_effective: Option<TrackModel>,
    /// (run start, run end, width, height, motion mode) the canvas was laid
    /// out for. A tracking break ends a run, so crossing one relays the canvas.
    pub panogif_key: Option<(i64, i64, u32, u32, MotionMode)>,
    /// Cells are stored already corrected, so toggling this re-folds the canvas.
    pub panogif_exposure_on: Option<bool>,
    /// Frame whose exposure the canvas is expressed in. Chosen for the smallest
    /// worst-case correction, so it is usually not the geometric anchor.
    pub photo_reference: i64,

    pub last_motion_mode: Option<MotionMode>,
    pub last_pano_span: i32,
    pub last_pano_ghost: f32,
    pub last_pano_transform: Option<TransformMode>,

    pub cached_frame_idx: Option<usize>,
    pub cached_geom: Option<(TransformMode, i64, i64, i64, i64, i64, i64)>,
    pub cached_temporal: Option<(i32, bool, i64, i64)>,
    pub cached_n_holes: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PanogifStats {
    pub canvas_w: usize,
    pub canvas_h: usize,
    pub scale: f64,
    pub anchor: i64,
    pub run_lo: i64,
    pub run_hi: i64,
    pub through: Option<i64>,
    pub coverage: f64,
    pub memory_bytes: usize,
}

impl PipelineScratch {
    pub fn panogif_stats(&self) -> Option<PanogifStats> {
        let plan = self.panogif.plan?;
        Some(PanogifStats {
            canvas_w: plan.w,
            canvas_h: plan.h,
            scale: plan.scale,
            anchor: plan.anchor,
            run_lo: plan.lo,
            run_hi: plan.hi,
            through: self.panogif.through(),
            coverage: self.panogif.coverage(),
            memory_bytes: plan.cells() * 20,
        })
    }

    pub fn ensure_frame(&mut self, w: usize, h: usize) {
        let n = w * h;
        if self.mask.len() < n {
            self.mask.resize(n, 0);
            self.candidate.resize(n, 0);
            self.off.resize(n, [0, 0]);
        }
        self.dt.ensure(w, h);
    }

    pub fn ensure_holes(&mut self, n_holes: usize) {
        if self.accum.len() < n_holes {
            self.accum.resize(n_holes, Accum::EMPTY);
        }
        self.accum[..n_holes].fill(Accum::EMPTY);
    }
}

pub trait FrameSource {
    fn get_frame(&self, index: isize) -> Option<Arc<FrameBuffer>>;
    /// Total frames available. Panogif needs the whole run up front to size a
    /// canvas that will not change dimensions as the shot pans.
    fn source_len(&self) -> usize;
}

const MIN_LINK_INLIERS: f32 = 0.35;

#[inline]
fn is_cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|c| c.load(Ordering::Relaxed))
}

/// Build a template/input pyramid pair under one tracking model.
fn build_pair(
    template: &mut Pyramid,
    input: &mut Pyramid,
    t_fb: &FrameBuffer,
    i_fb: &FrameBuffer,
    model: TrackModel,
    weight: Option<&[f32]>,
    input_as_template: bool,
) -> bool {
    if !template.build(&t_fb.view(), t_fb.rect(), ALIGN_BASE_WIDTH, ALIGN_LEVELS) {
        return false;
    }
    if !input.build(&i_fb.view(), i_fb.rect(), ALIGN_BASE_WIDTH, ALIGN_LEVELS) {
        return false;
    }
    tracking::prepare(template, model, &t_fb.view(), weight);
    tracking::prepare(input, model, &i_fb.view(), None);
    template.prepare_template();
    // The cycle-consistency check solves the pair backwards, which makes the
    // input the template for that solve. Without its steepest-descent images
    // `estimate_affine` skips every level and silently returns the seed, so the
    // check would compare a real warp against the identity and measure the
    // frame's motion rather than a round-trip error. Only the probe needs this.
    if input_as_template {
        input.prepare_template();
    }
    true
}

/// Measure the tracking candidates on a few pairs and commit, before anything
/// expensive depends on the answer.
///
/// This has to happen up front. Deciding lazily, as links are solved, means the
/// whole camera path gets solved under a provisional model and then thrown away
/// and solved again the moment the selector makes up its mind — on an 865 frame
/// 1080x1920 clip that second pass was ~25 s of pure waste. Sixteen pairs are
/// cheap; 864 solved twice is not.
fn probe_track_model(
    source: &impl FrameSource,
    reference: isize,
    lo: isize,
    hi: isize,
    scratch: &mut PipelineScratch,
    cancel: Option<&AtomicBool>,
) {
    if !scratch.auto_track.is_probing() {
        return;
    }

    // Consecutive pairs nearest the frame being rendered, since that is the
    // footage the choice will actually be used on.
    let mut pairs: Vec<isize> = Vec::new();
    let mut n = reference;
    while pairs.len() < tracking::PROBE_PAIRS && n < hi - 1 {
        pairs.push(n);
        n += 1;
    }
    let mut n = reference - 1;
    while pairs.len() < tracking::PROBE_PAIRS && n >= lo {
        pairs.push(n);
        n -= 1;
    }

    for n in pairs {
        if is_cancelled(cancel) {
            return;
        }
        let (Some(a), Some(b)) = (source.get_frame(n), source.get_frame(n + 1)) else {
            continue;
        };
        let rect = a.rect();
        for candidate in TrackModel::CANDIDATES {
            let PipelineScratch { roll, probe, .. } = scratch;
            if !build_pair(roll, probe, &a, &b, candidate, None, true) {
                scratch.auto_track.record(candidate, None);
                continue;
            }
            let scored = tracking::solve_and_score(
                candidate,
                &scratch.roll,
                &scratch.probe,
                Mat3::IDENTITY,
                &a.view(),
                &b.view(),
                rect,
                TransferFn::Bt709,
                true,
            );
            scratch
                .auto_track
                .record(candidate, scored.map(|(_, _, sc)| sc));
        }
        scratch.auto_track.finish_pair();
        if !scratch.auto_track.is_probing() {
            break;
        }
    }

    // Commit on whatever was measurable, even if the clip was too short to
    // supply a full probe run.
    if scratch.auto_track.is_probing() {
        scratch.auto_track.commit();
    }
}

/// Solve one consecutive pair under the model in force.
///
/// The model is settled before this is ever called — see [`probe_track_model`] —
/// so there is one solve per pair and the cached links are all from the same
/// model.
fn solve_link(
    scratch: &mut PipelineScratch,
    t_fb: &FrameBuffer,
    i_fb: &FrameBuffer,
    model: TrackModel,
) -> Option<(Mat3, f32)> {
    let effective = if model == TrackModel::Auto {
        scratch.auto_track.chosen().unwrap_or(TrackModel::Raw)
    } else {
        model
    };
    let PipelineScratch { roll, probe, .. } = scratch;
    if !build_pair(roll, probe, t_fb, i_fb, effective, None, false) {
        return None;
    }
    let a = crate::motion::estimate_affine_with(roll, probe, Mat3::IDENTITY, effective.align_opts());
    Some((a.warp, a.inlier_ratio))
}

#[allow(clippy::too_many_arguments)]
fn ensure_pipeline_links(
    source: &impl FrameSource,
    reference: isize,
    lo: isize,
    hi: isize,
    scratch: &mut PipelineScratch,
    motion_mode: MotionMode,
    track_model: TrackModel,
    cancel: Option<&AtomicBool>,
) {
    if motion_mode == MotionMode::Analytic {
        return;
    }

    if track_model == TrackModel::Auto {
        probe_track_model(source, reference, lo, hi, scratch, cancel);
        if is_cancelled(cancel) {
            return;
        }
    }

    let settled = if track_model == TrackModel::Auto {
        scratch.auto_track.chosen()
    } else {
        Some(track_model)
    };
    if let Some(m) = settled {
        if scratch.track_effective != Some(m) {
            scratch.traj.clear();
            scratch.photo.clear();
            scratch.track_effective = Some(m);
        }
    }

    let lo_i = lo as i64;
    let hi_i = hi as i64;
    let ref_i = reference as i64;

    if (lo_i..hi_i).all(|n| scratch.traj.has(n)) {
        return;
    }

    // --- Backward: reference-1 down to lo
    if lo < reference {
        let mut missing_start: Option<isize> = None;
        for n in (lo..reference).rev() {
            if scratch.traj.has(n as i64) {
                if !scratch.traj.usable(n as i64) {
                    break;
                }
            } else {
                missing_start = Some(n);
                break;
            }
        }

        if let Some(start_n) = missing_start {
            let mut dead_from: Option<isize> = None;
            for n in (lo..=start_n).rev() {
                if is_cancelled(cancel) {
                    return;
                }
                if scratch.traj.has(n as i64) {
                    if !scratch.traj.usable(n as i64) {
                        dead_from = Some(n);
                        break;
                    }
                    continue;
                }
                let (Some(curr_fb), Some(next_fb)) = (source.get_frame(n), source.get_frame(n + 1)) else {
                    dead_from = Some(n);
                    break;
                };
                let Some((warp, inl)) = solve_link(scratch, &next_fb, &curr_fb, track_model)
                else {
                    dead_from = Some(n);
                    break;
                };
                if inl < MIN_LINK_INLIERS {
                    dead_from = Some(n);
                    break;
                }
                scratch.traj.insert(
                    n as i64,
                    Link {
                        warp: warp.inverse(),
                        confidence: inl.min(1.0),
                    },
                    ref_i,
                );
            }
            if let Some(from) = dead_from {
                scratch.traj.insert(from as i64, Link::UNKNOWN, ref_i);
            }
        }
    }

    // --- Forward: reference up to hi - 1
    if hi > reference {
        let mut missing_start: Option<isize> = None;
        for n in reference..hi {
            if scratch.traj.has(n as i64) {
                if !scratch.traj.usable(n as i64) {
                    break;
                }
            } else {
                missing_start = Some(n);
                break;
            }
        }

        if let Some(start_n) = missing_start {
            let mut dead_from: Option<isize> = None;
            for n in start_n..hi {
                if is_cancelled(cancel) {
                    return;
                }
                if scratch.traj.has(n as i64) {
                    if !scratch.traj.usable(n as i64) {
                        dead_from = Some(n);
                        break;
                    }
                    continue;
                }
                let (Some(curr_fb), Some(next_fb)) = (source.get_frame(n), source.get_frame(n + 1)) else {
                    dead_from = Some(n);
                    break;
                };
                let Some((warp, inl)) = solve_link(scratch, &curr_fb, &next_fb, track_model)
                else {
                    dead_from = Some(n);
                    break;
                };
                if inl < MIN_LINK_INLIERS {
                    dead_from = Some(n);
                    break;
                }
                scratch.traj.insert(
                    n as i64,
                    Link {
                        warp,
                        confidence: inl.min(1.0),
                    },
                    ref_i,
                );
            }
            if let Some(from) = dead_from {
                scratch.traj.insert(from as i64, Link::UNKNOWN, ref_i);
            }
        }
    }
}

/// Build, or reuse, the motion panorama covering the run around `reference`.
pub fn ensure_pipeline_panorama(
    source: &impl FrameSource,
    reference: isize,
    win: OfxRectI,
    scratch: &mut PipelineScratch,
    params: &GuiParams,
    cancel: Option<&AtomicBool>,
) -> bool {
    if params.pano_span <= 0 || is_cancelled(cancel) {
        return false;
    }

    if let Some(p) = scratch.panorama.plan {
        if scratch.panorama.contributors() > 0
            && p.span == params.pano_span
            && scratch.panorama.first_writer == params.pano_first_writer
            && reference as i64 >= p.lo
            && reference as i64 <= p.hi
        {
            return true;
        }
    }

    let ref_i = reference as i64;
    let (reach_lo, reach_hi) = scratch.traj.reach(ref_i);
    let want_lo = (ref_i - params.pano_span as i64).max(0);
    let want_hi = ref_i + params.pano_span as i64;
    let lo = want_lo.max(reach_lo);
    let hi = want_hi.min(reach_hi);

    let Some(p) = plan(
        &scratch.traj,
        ref_i,
        lo,
        hi,
        win,
        DEFAULT_BUDGET_CELLS,
        params.pano_span,
    ) else {
        return false;
    };

    if !scratch.panorama.reset_to(p) && scratch.panorama.first_writer != params.pano_first_writer {
        scratch.panorama.clear();
    }

    let reject_empty = params.transform_mode == TransformMode::PreTransformed;
    let feather = params.feather;
    let ref_view = params
        .match_exposure
        .then(|| source.get_frame(reference))
        .flatten();
    for n in scratch.panorama.fold_order() {
        if is_cancelled(cancel) {
            return false;
        }
        let Some(chain) = scratch.traj.chain(n, ref_i) else {
            continue;
        };
        let Some(fb) = source.get_frame(n as isize) else {
            continue;
        };
        let view = fb.view();
        let photo = match &ref_view {
            Some(rv) => measure_exposure(&view, &rv.view(), chain.warp, params.match_exposure),
            None => Correction::NONE,
        };
        scratch.panorama.fold(
            n,
            &view,
            chain.warp,
            1.0,
            feather,
            params.ghost_threshold,
            reject_empty,
            EMPTY_EPS,
            params.pano_first_writer,
            &photo,
        );
    }

    scratch.panorama.contributors() > 0
}

const EXPOSURE_STRIDE: usize = 8;
const MAX_EXPOSURE_RATIO: f32 = 16.0;

fn measure_exposure(
    from: &ImageView<'_, f32>,
    to: &ImageView<'_, f32>,
    from_to_to: Mat3,
    enabled: bool,
) -> Correction {
    if !enabled {
        return Correction::NONE;
    }
    let opts = GainOpts {
        stride: EXPOSURE_STRIDE,
        ..Default::default()
    };
    match estimate_gain(from, to, from_to_to, TransferFn::Bt709, &opts) {
        Some(fit) if fit.link.confidence > 0.0 => {
            let chain = PhotoChain {
                gain: fit.link.gain,
                confidence: fit.link.confidence,
                min_confidence: fit.link.confidence,
                hops: 1,
            };
            if chain.magnitude() <= MAX_EXPOSURE_RATIO {
                Correction::new(chain, TransferFn::Bt709)
            } else {
                Correction::NONE
            }
        }
        _ => Correction::NONE,
    }
}

pub fn ensure_photo_links(
    source: &impl FrameSource,
    lo: i64,
    hi: i64,
    scratch: &mut PipelineScratch,
    cancel: Option<&AtomicBool>,
) {
    // Stride 8, matching the render path: the estimate is a median over the
    // overlap, so it wants sample spread far more than sample count. The default
    // stride of 3 takes ~7x as many samples and moves the answer by well under a
    // percent, which on a 1080x1920 clip is tens of seconds of setup for nothing.
    let opts = GainOpts {
        stride: 8,
        ..Default::default()
    };
    for n in lo..hi {
        if scratch.photo.has(n) {
            continue;
        }
        if is_cancelled(cancel) {
            return;
        }
        let Some(link) = scratch.traj.chain(n, n + 1) else {
            scratch.photo.insert(n, PhotoLink::UNKNOWN, lo);
            continue;
        };
        let (Some(a), Some(b)) = (source.get_frame(n as isize), source.get_frame(n as isize + 1))
        else {
            scratch.photo.insert(n, PhotoLink::UNKNOWN, lo);
            continue;
        };
        let fit = estimate_gain(&a.view(), &b.view(), link.warp, TransferFn::Bt709, &opts);
        scratch
            .photo
            .insert(n, fit.map_or(PhotoLink::UNKNOWN, |f| f.link), lo);
    }
}

fn photo_into_anchor(
    scratch: &PipelineScratch,
    params: &GuiParams,
    n: i64,
    reference: i64,
) -> Correction {
    if !params.panogif_exposure {
        return Correction::NONE;
    }
    match scratch.photo.chain(n, reference) {
        Some(c) if c.min_confidence > 0.0 && c.magnitude() <= 12.0 => {
            Correction::new(c, TransferFn::Bt709)
        }
        _ => Correction::NONE,
    }
}

/// Render one frame of progressive-panorama ("panogif") mode.
pub fn render_panogif_frame(
    current_index: usize,
    source: &impl FrameSource,
    params: &GuiParams,
    scratch: &mut PipelineScratch,
    cancel: Option<&AtomicBool>,
) -> Option<FrameBuffer> {
    let total = source.source_len();
    if total == 0 {
        return None;
    }
    let current_fb = source.get_frame(current_index as isize)?;
    let frame_rect = current_fb.rect();

    if scratch.last_motion_mode != Some(params.motion_mode) {
        scratch.traj.clear();
        scratch.photo.clear();
        scratch.panorama = Panorama::new();
        scratch.panogif = PanoGif::new();
        scratch.panogif_key = None;
        scratch.last_motion_mode = Some(params.motion_mode);
        scratch.cached_frame_idx = None;
    }

    ensure_pipeline_links(
        source,
        current_index as isize,
        0,
        (total as isize - 1).max(0),
        scratch,
        params.motion_mode,
        params.track_model,
        cancel,
    );
    if is_cancelled(cancel) {
        return None;
    }

    let (run_lo, run_hi) = scratch.traj.reach(current_index as i64);
    let run_lo = run_lo.max(0);
    let run_hi = run_hi.min(total as i64 - 1).max(run_lo);

    if params.panogif_exposure {
        ensure_photo_links(source, run_lo, run_hi, scratch, cancel);
        if is_cancelled(cancel) {
            return None;
        }
        scratch.photo_reference = median_exposure_reference(&scratch.photo, run_lo, run_hi);
    } else {
        scratch.photo_reference = run_lo;
    }

    let key = (
        run_lo,
        run_hi,
        current_fb.width,
        current_fb.height,
        params.motion_mode,
    );
    let exposure_changed = scratch.panogif_exposure_on != Some(params.panogif_exposure);
    if scratch.panogif_key != Some(key) || !scratch.panogif.is_valid() || exposure_changed {
        scratch.panogif_exposure_on = Some(params.panogif_exposure);
        let layout = panogif::plan_all(
            &scratch.traj,
            run_lo,
            run_lo,
            run_hi,
            frame_rect,
            PANOGIF_BUDGET_CELLS,
        )?;
        scratch.panogif.reset_to(layout);
        scratch.panogif_key = Some(key);
    }

    let plan = scratch.panogif.plan?;
    let target = (current_index as i64).clamp(plan.lo, plan.hi);

    if scratch.panogif.through().is_some_and(|t| t > target) {
        scratch.panogif.rewind_to(target);
    }
    let start = scratch.panogif.through().map_or(plan.lo, |t| t + 1);
    for n in start..=target {
        if is_cancelled(cancel) {
            return None;
        }
        let Some(chain) = scratch.traj.chain(n, plan.anchor) else {
            continue;
        };
        let Some(fb) = source.get_frame(n as isize) else {
            continue;
        };
        let photo = photo_into_anchor(scratch, params, n, scratch.photo_reference);
        scratch
            .panogif
            .fold_under(n, &fb.view(), chain.warp, 0.5, &photo);
    }

    let mut dst_fb = FrameBuffer::new(plan.w as u32, plan.h as u32);
    let live_view = current_fb.view();
    let live_photo = photo_into_anchor(scratch, params, current_index as i64, scratch.photo_reference);
    let bg_color = match params.panogif_bg_mode {
        1 => [0.12, 0.12, 0.14, 1.0], // Dark charcoal
        2 => [0.0, 0.0, 0.0, 0.0],    // Transparent
        _ => [0.0, 0.0, 0.0, 1.0],    // Black
    };

    let live = if params.panogif_show_live {
        scratch
            .traj
            .chain(plan.anchor, current_index as i64)
            .map(|c| LiveFrame {
                view: &live_view,
                canvas_to_src: c.warp * plan.to_anchor(),
                photo: live_photo,
            })
    } else {
        None
    };

    panogif::render(
        &dst_fb.writer(),
        plan.rect(),
        &scratch.panogif,
        live,
        bg_color,
    );

    Some(dst_fb)
}

/// Render a single frame with cancellation support.
pub fn render_frame_cancellable(
    current_index: usize,
    source: &impl FrameSource,
    params: &GuiParams,
    scratch: &mut PipelineScratch,
    cancel: Option<&AtomicBool>,
) -> Option<FrameBuffer> {
    if is_cancelled(cancel) {
        return None;
    }
    if params.panogif {
        return render_panogif_frame(current_index, source, params, scratch, cancel);
    }
    let current_fb = source.get_frame(current_index as isize)?;
    let w = current_fb.width as usize;
    let h = current_fb.height as usize;
    let win = current_fb.rect();

    scratch.ensure_frame(w, h);

    let mut dst_fb = FrameBuffer::new(current_fb.width, current_fb.height);
    let src_view = current_fb.view();
    let dst_writer = dst_fb.writer();

    if scratch.last_motion_mode != Some(params.motion_mode) {
        scratch.traj.clear();
        scratch.panorama = Panorama::new();
        scratch.last_motion_mode = Some(params.motion_mode);
        scratch.cached_frame_idx = None;
    }

    if scratch.last_pano_span != params.pano_span
        || scratch.last_pano_ghost != params.ghost_threshold
        || scratch.last_pano_transform != Some(params.transform_mode)
    {
        scratch.panorama = Panorama::new();
        scratch.last_pano_span = params.pano_span;
        scratch.last_pano_ghost = params.ghost_threshold;
        scratch.last_pano_transform = Some(params.transform_mode);
    }

    let pivot = Vec2 {
        x: win.x1 as f64 + params.center_x * win.width() as f64,
        y: win.y1 as f64 + params.center_y * win.height() as f64,
    };

    let m_now = match params.transform_mode {
        TransformMode::ApplyHere => Mat3::similarity(
            pivot,
            params.rotation_degrees.to_radians(),
            params.scale,
            v2(params.pan_x, params.pan_y),
        ),
        TransformMode::PreTransformed => Mat3::IDENTITY,
    };
    let canvas_to_src_now = m_now.inverse();

    let geom_key = (
        params.transform_mode,
        (params.rotation_degrees * 1000.0) as i64,
        (params.scale * 1000.0) as i64,
        (params.pan_x * 10.0) as i64,
        (params.pan_y * 10.0) as i64,
        (params.center_x * 1000.0) as i64,
        (params.center_y * 1000.0) as i64,
    );
    let temp_key = (
        params.temporal_window,
        params.use_future,
        (params.temporal_decay * 1000.0) as i64,
        (params.ghost_threshold * 1000.0) as i64,
    );

    let can_reuse_accum = scratch.cached_frame_idx == Some(current_index)
        && scratch.cached_geom == Some(geom_key)
        && scratch.cached_temporal == Some(temp_key);

    let n_holes = if can_reuse_accum {
        scratch.cached_n_holes
    } else {
        if is_cancelled(cancel) {
            return None;
        }

        match params.transform_mode {
            TransformMode::ApplyHere => {
                mark_coverage(&src_view, canvas_to_src_now, win, &mut scratch.mask[..w * h]);
            }
            TransformMode::PreTransformed => {
                detect_empty(&src_view, win, &mut scratch.candidate[..w * h], EMPTY_EPS);
                let PipelineScratch {
                    candidate,
                    mask,
                    stack,
                    ..
                } = scratch;
                flood_border_holes(&candidate[..w * h], w, h, &mut mask[..w * h], stack);
                reject_implausible_detection(&mut mask[..w * h], MAX_DETECTED_HOLE_FRACTION);
            }
        }

        {
            let PipelineScratch { mask, holes, .. } = scratch;
            build_hole_list(&mask[..w * h], holes);
        }
        let holes_count = scratch.holes.len();
        scratch.ensure_holes(holes_count);

        if holes_count > 0 {
            let PipelineScratch { mask, off, dt, .. } = scratch;
            let _ = distance_transform_with_scratch(
                &mask[..w * h],
                w,
                h,
                &mut off[..w * h],
                dt,
            );

            let PipelineScratch {
                holes, row_start, ..
            } = scratch;
            build_row_index(holes, w, h, row_start);

            let total_span = params.temporal_window.max(params.pano_span) as isize;
            if total_span > 0 {
                let lo = (current_index as isize - total_span).max(0);
                let hi = current_index as isize + total_span;
                ensure_pipeline_links(
                    source,
                    current_index as isize,
                    lo,
                    hi,
                    scratch,
                    params.motion_mode,
                    params.track_model,
                    cancel,
                );
            }

            if is_cancelled(cancel) {
                return None;
            }

            let template_ready = if params.motion_mode == MotionMode::Estimated {
                let ok = scratch.template.build(&src_view, win, ALIGN_BASE_WIDTH, ALIGN_LEVELS);
                if ok {
                    scratch.template.prepare_template();
                }
                ok
            } else {
                false
            };

            if params.temporal_window > 0 {
                let PipelineScratch {
                    holes,
                    accum,
                    traj,
                    template,
                    probe,
                    ..
                } = scratch;
                let holes_slice = &holes[..holes_count];
                let accum_slice = &mut accum[..holes_count];

                let mut remaining = holes_count;
                let signs: &[isize] = if params.use_future { &[-1, 1] } else { &[-1] };

                'search: for step in 1..=params.temporal_window as isize {
                    if is_cancelled(cancel) {
                        return None;
                    }
                    for &sign in signs {
                        let target_idx = current_index as isize + sign * step;
                        if target_idx < 0 {
                            continue;
                        }
                        let Some(hist_fb) = source.get_frame(target_idx) else {
                            continue;
                        };
                        if hist_fb.width != current_fb.width || hist_fb.height != current_fb.height {
                            continue;
                        }
                        let hist_view = hist_fb.view();

                        let predicted = traj.chain(current_index as i64, target_idx as i64);
                        let seed_chain = predicted.unwrap_or(Chain {
                            warp: Mat3::IDENTITY,
                            confidence: 0.0,
                            hops: step as u32,
                        });

                        let w_frame = if params.motion_mode == MotionMode::Estimated {
                            if template_ready && probe.build(&hist_view, win, ALIGN_BASE_WIDTH, ALIGN_LEVELS) {
                                let a = estimate_affine(template, probe, Mat3::IDENTITY);
                                if a.inlier_ratio >= MIN_INLIER_RATIO {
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

                        let canvas_to_hist = w_frame * canvas_to_src_now;
                        let frame_weight = params.temporal_decay.powi(step as i32);
                        let photo = measure_exposure(
                            &hist_view,
                            &src_view,
                            w_frame.inverse(),
                            params.match_exposure,
                        );

                        let newly = accumulate_frame(
                            &hist_view,
                            canvas_to_hist,
                            win,
                            holes_slice,
                            accum_slice,
                            params.feather,
                            frame_weight,
                            params.ghost_threshold,
                            params.transform_mode == TransformMode::PreTransformed,
                            EMPTY_EPS,
                            &photo,
                            params.nearest_priority,
                        );
                        remaining = remaining.saturating_sub(newly);

                        if remaining == 0 {
                            break 'search;
                        }
                    }
                }
            }
        }

        if is_cancelled(cancel) {
            return None;
        }

        scratch.cached_frame_idx = Some(current_index);
        scratch.cached_geom = Some(geom_key);
        scratch.cached_temporal = Some(temp_key);
        scratch.cached_n_holes = holes_count;
        holes_count
    };

    if n_holes == 0 {
        let rp = ResolveParams {
            feather: params.feather,
            fallback: params.fallback,
            debug: params.debug,
            max_layers: 1,
            pano: None,
            border_source: 0.0,
        };
        let PipelineScratch {
            mask,
            off,
            holes,
            accum,
            row_start,
            residual,
            ..
        } = scratch;
        resolve(
            &dst_writer,
            &src_view,
            canvas_to_src_now,
            win,
            &mask[..w * h],
            &off[..w * h],
            &holes[..0],
            &accum[..0],
            row_start,
            &rp,
            residual,
        );
        return Some(dst_fb);
    }

    if is_cancelled(cancel) {
        return None;
    }

    let pano_ready = ensure_pipeline_panorama(source, current_index as isize, win, scratch, params, cancel);
    let pano_src = if pano_ready {
        scratch
            .panorama
            .plan
            .and_then(|plan| scratch.traj.chain(current_index as i64, plan.reference))
            .and_then(|to_ref| {
                scratch
                    .panorama
                    .canvas_to_cells(canvas_to_src_now, to_ref.warp)
                    .map(|canvas_to_cells| PanoSource {
                        pano: &scratch.panorama,
                        canvas_to_cells,
                    })
            })
    } else {
        None
    };

    if is_cancelled(cancel) {
        return None;
    }

    let rp = ResolveParams {
        feather: params.feather,
        fallback: params.fallback,
        debug: params.debug,
        max_layers: (params.temporal_window as u32 * if params.use_future { 2 } else { 1 }).max(1),
        pano: pano_src,
        border_source: params.border_source,
    };

    {
        let PipelineScratch {
            mask,
            off,
            holes,
            accum,
            row_start,
            residual,
            diffuse,
            ..
        } = scratch;
        resolve(
            &dst_writer,
            &src_view,
            canvas_to_src_now,
            win,
            &mask[..w * h],
            &off[..w * h],
            &holes[..n_holes],
            &accum[..n_holes],
            row_start,
            &rp,
            residual,
        );

        if params.debug == DebugView::Off {
            infill::diffuse_into(&dst_writer, win, residual, diffuse);
        }
    }

    Some(dst_fb)
}

/// Render a single frame using the Teffy pipeline (non-cancellable wrapper).
pub fn render_frame(
    current_index: usize,
    source: &impl FrameSource,
    params: &GuiParams,
    scratch: &mut PipelineScratch,
) -> Option<FrameBuffer> {
    render_frame_cancellable(current_index, source, params, scratch, None)
}
