//! Standalone execution harness for the Restframe engine.
//!
//! Invokes pure-Rust algorithms (`warp`, `stitch`, `motion`) on generic `f32`
//! RGBA buffers without needing OpenFX or DaVinci Resolve.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::progress::{Progress, Stage};
use rayon::prelude::*;

use crate::image::{lerp_rgba, store_rgba, Component, ImageView, Rgba, RowWriter};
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
use crate::viewer::{Grey, Pair, Painting, Scene, COMPARISON, STEADY};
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

/// In-memory RGBA8 image buffer (4 bytes per pixel).
///
/// Every core kernel (`ImageView<C>`, `warp`, `panorama`, `panogif`,
/// `photometric`, `motion`) is already generic over `C: Component`, so keeping
/// 8-bit video and image-sequence frames in `u8` quarters RAM usage and memory
/// bandwidth while matching the display and export byte format directly.
#[derive(Clone)]
pub struct FrameBuffer {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>, // 4 bytes per pixel (RGBA8)
}

impl FrameBuffer {
    pub fn new(width: u32, height: u32) -> Self {
        let size = (width as usize) * (height as usize) * 4;
        Self {
            width,
            height,
            data: vec![0; size],
        }
    }

    pub fn from_rgba8(width: u32, height: u32, rgba8: &[u8]) -> Self {
        let mut fb = Self::new(width, height);
        let n = (width as usize) * (height as usize) * 4;
        let copy_len = n.min(rgba8.len());
        fb.data[..copy_len].copy_from_slice(&rgba8[..copy_len]);
        fb
    }

    pub fn from_rgba8_vec(width: u32, height: u32, mut data: Vec<u8>) -> Self {
        let n = (width as usize) * (height as usize) * 4;
        if data.len() != n {
            data.resize(n, 0);
        }
        Self { width, height, data }
    }

    #[inline]
    pub fn as_rgba8(&self) -> &[u8] {
        &self.data
    }

    pub fn to_rgba8(&self) -> Vec<u8> {
        self.data.clone()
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
        self.width as isize * 4
    }

    pub fn view(&self) -> ImageView<'_, u8> {
        unsafe {
            ImageView::new(self.data.as_ptr(), self.row_bytes(), self.rect())
                .expect("Valid frame buffer view")
        }
    }

    pub fn writer(&mut self) -> RowWriter<u8> {
        let rect = self.rect();
        let row_bytes = self.row_bytes();
        unsafe {
            RowWriter::new(self.data.as_mut_ptr(), row_bytes, rect)
                .expect("Valid frame buffer writer")
        }
    }
}

/// One frame at camera-path-solving resolution, stored as 1-channel 8-bit luma.
///
/// The solver only ever looks at luma at roughly `ALIGN_BASE_WIDTH`. Storing
/// 1 byte per pixel instead of replicated RGBA8 quarters track cache memory and
/// feeds `Pyramid::build_luma8` directly with zero dot products.
pub struct TrackFrame {
    pub width: u32,
    pub height: u32,
    /// 8-bit greyscale, row-major (`width * height`).
    pub luma: Vec<u8>,
    /// Full-resolution pixels per tracking pixel. Warps solved here are lifted
    /// with `tracking::track_to_full`.
    pub scale: f64,
}

impl TrackFrame {
    #[inline]
    pub fn rect(&self) -> OfxRectI {
        OfxRectI {
            x1: 0,
            y1: 0,
            x2: self.width as i32,
            y2: self.height as i32,
        }
    }

    /// Expand to RGBA8 solely for the rare 16-pair `probe_track_model` scoring
    /// step where `estimate_gain` takes an `ImageView<'_, u8>`.
    pub fn to_rgba8(&self) -> Vec<u8> {
        let mut rgba = vec![0u8; (self.width as usize) * (self.height as usize) * 4];
        for (i, &g) in self.luma.iter().enumerate() {
            let o = i * 4;
            rgba[o] = g;
            rgba[o + 1] = g;
            rgba[o + 2] = g;
            rgba[o + 3] = 255;
        }
        rgba
    }
}

impl Grey {
    pub(crate) fn of_track(frame: &TrackFrame) -> Self {
        Self { width: frame.width as usize, height: frame.height as usize, luma: frame.luma.clone() }
    }
}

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
    pub pano: super::options::PanoOptions,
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
            // Zero. A tilt is a fine thing for the demo clip to show off and a
            // bad thing for "Reset to defaults" to apply to someone's footage;
            // the GUI's demo loader sets its own angle instead.
            rotation_degrees: 0.0,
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
            panogif: true,
            pano: Default::default(),
            panogif_exposure: true,
            panogif_show_live: true,
            panogif_bg_mode: 0,
        }
    }
}

/// Scratch buffers to reuse across render passes and avoid allocations.
#[derive(Default)]
pub struct PipelineScratch {
    /// Shared with the UI so a long first render can say what it is doing.
    pub progress: Arc<Progress>,
    pub mask: Vec<u8>,
    pub candidate: Vec<u8>,
    pub off: Vec<[i16; 2]>,
    pub holes: Vec<u32>,
    pub row_start: Vec<u32>,
    pub accum: Vec<Accum>,
    pub stack: Vec<u32>,
    pub residual: Vec<u8>,
    pub diffuse: infill::DiffuseScratch,
    pub dt: DtScratch,
    pub template: Pyramid,
    pub probe: Pyramid,
    pub roll: Pyramid,
    pub traj: Trajectory,
    pub panorama: Panorama,
    pub panogif: PanoGif,
    pub(super) shot: Option<super::projected::Shot>,
    /// Reused canvas buffer for dirty-rect updates across consecutive frames.
    pub(super) canvas_cache: Option<super::projected::CanvasCache>,
    /// Strictly monotonic counter for `CanvasCache` renders on this scratch.
    pub(super) canvas_serial: u64,
    /// Where other renders of the same clip look for `shot`, and leave theirs.
    pub shared: Option<Arc<super::shared::SharedSetup>>,
    panogif_model: Option<TrackModel>,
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
    /// Frames in the clip, which may turn out to be more once it is unpacked.
    pub last_source_len: usize,
    pub last_pano_ghost: f32,
    pub last_pano_transform: Option<TransformMode>,
    pub last_pano_match_exposure: bool,
    pub last_pano_feather: f32,

    /// The frame whose holes and fill are in the buffers above. `None` while
    /// they are being replaced, since a cancelled render leaves them mixed.
    pub cached_frame_idx: Option<usize>,
    pub cached_geom: Option<GeometryKey>,
    pub cached_temporal: Option<TemporalKey>,
    pub cached_n_holes: usize,
}

/// The settings that decide where the holes are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeometryKey {
    transform_mode: TransformMode,
    rotation_degrees: f64,
    scale: f64,
    pan: (f64, f64),
    center: (f64, f64),
}

/// The settings that decide what neighbouring frames put into them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TemporalKey {
    window: i32,
    use_future: bool,
    decay: f32,
    feather: f32,
    ghost_threshold: f32,
    match_exposure: bool,
    nearest_priority: f32,
    track_model: TrackModel,
    motion_mode: MotionMode,
    want_nearest: bool,
    /// Together with the window, how far the camera path has to reach.
    pano_span: i32,
    offsets: bool,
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
    pub tracking: Option<(f64, f64, f64)>,
    pub unsupported: usize,
    pub missing_pose: bool,
    pub projection: panogif::Projection,
    pub crop: SubjectCrop,
    /// Where the subject moves across the shot, once it has been searched for.
    pub subject: Option<panogif::SubjectExtent>,
    /// True once subject detection has run on this panorama.
    pub subject_searched: bool,
    /// The part of the canvas that is shown, however it was chosen.
    pub area: OfxRectI,
    /// How far lens correction moved the corners, as a fraction of their
    /// distance from the center. `None` if the frames are used as they are.
    pub lens: Option<f64>,
    /// True when the rotation path covers nearly a full 360° circle or more.
    pub is_360: bool,
    pub closure: crate::solver::Closure,
    /// True when a cylindrical canvas is wrapped modulo 360°.
    pub wrapped_360: bool,
    /// Active seam / break / rotation angle in degrees (`0..360`).
    pub seam_degrees: f64,
    /// Number of full turns covered by the shot (`sweep / 360°`).
    pub turns: f64,
}

/// The outcome of [`PanoOptions::crop_subject`](super::options::PanoOptions::crop_subject).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum SubjectCrop {
    #[default]
    Off,
    /// Nothing stood out, so the whole canvas is shown.
    NotFound,
    /// Size of the output.
    Cropped { w: usize, h: usize },
}

impl PipelineScratch {
    pub fn panogif_stats(&self) -> Option<PanogifStats> {
        if let Some(shot) = &self.shot {
            return shot.stats;
        }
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
            tracking: None,
            unsupported: 0,
            missing_pose: false,
            projection: panogif::Projection::Planar,
            crop: SubjectCrop::Off,
            subject: None,
            subject_searched: false,
            area: plan.rect(),
            lens: None,
            is_360: false,
            closure: Default::default(),
            wrapped_360: false,
            seam_degrees: 0.0,
            turns: 0.0,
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

    fn fps(&self) -> f32 {
        30.0
    }

    /// A frame at solving resolution, when the source can supply one.
    ///
    /// Defaulted so sources without a tracking copy — image sequences, the demo
    /// generator — keep working on full-resolution frames unchanged.
    fn get_track_frame(&self, _index: isize) -> Option<Arc<TrackFrame>> {
        None
    }

    /// Wait until frame `index` can be read, or every frame if it is `None`.
    /// Returns false if cancelled first.
    ///
    /// A video is unpacked in the background. A frame that is only late must not
    /// be taken for one that is missing, because the camera path and the
    /// panorama are kept, and would keep the gap.
    fn wait_for(&self, _index: Option<usize>, _progress: &Progress, _cancelled: &dyn Fn() -> bool) -> bool {
        true
    }

    /// A hint that these frames are about to be read, one after another.
    fn prefetch(&self, _frames: std::ops::Range<usize>) {}

    /// A hint that these specific frame indices are about to be read.
    fn prefetch_indices(&self, indices: &[usize]) {
        for &index in indices {
            self.prefetch(index..index + 1);
        }
    }
}

/// Asks for the next few frames whenever a pass over a clip runs out of them, so
/// that they are decoded side by side.
#[derive(Default)]
pub struct ReadAhead {
    /// The frames asked for last.
    asked: std::ops::Range<usize>,
}

impl ReadAhead {
    /// Fits in the smallest cache a source keeps, with room to spare.
    const FRAMES: usize = 8;

    /// Call before reading `index`, in a pass that stops short of `end`.
    pub fn before(&mut self, source: &impl FrameSource, index: usize, end: usize) {
        if !self.asked.contains(&index) {
            self.asked = index..(index + Self::FRAMES).min(end);
            source.prefetch(self.asked.clone());
        }
    }

    pub fn frames(&self) -> std::ops::Range<usize> {
        self.asked.clone()
    }
}

/// A source whose frames are waited for one by one.
struct Patient<'a, S> {
    source: &'a S,
    progress: Arc<Progress>,
    cancel: Option<&'a AtomicBool>,
}

impl<S: FrameSource> Patient<'_, S> {
    fn wait(&self, index: isize) -> Option<()> {
        let index = usize::try_from(index).ok().filter(|&index| index < self.source_len())?;
        self.source.wait_for(Some(index), &self.progress, &|| is_cancelled(self.cancel)).then_some(())
    }
}

impl<S: FrameSource> FrameSource for Patient<'_, S> {
    fn get_frame(&self, index: isize) -> Option<Arc<FrameBuffer>> {
        self.wait(index)?;
        self.source.get_frame(index)
    }

    fn fps(&self) -> f32 {
        self.source.fps()
    }
    fn source_len(&self) -> usize {
        self.source.source_len()
    }
    fn get_track_frame(&self, index: isize) -> Option<Arc<TrackFrame>> {
        self.wait(index)?;
        self.source.get_track_frame(index)
    }
    fn prefetch(&self, frames: std::ops::Range<usize>) {
        self.source.prefetch(frames);
    }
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
    while pairs.len() < tracking::PROBE_PAIRS && n < hi {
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
        // Probe on the tracking copy as well, so the choice is measured on the
        // same signal it will be used with. Scoring stays a like-for-like
        // comparison because every candidate is judged in the same space.
        let track = match (source.get_track_frame(n), source.get_track_frame(n + 1)) {
            (Some(a), Some(b)) => Some((a, b)),
            _ => None,
        };
        let track_rgba = track.as_ref().map(|(a, b)| {
            let a_rgba = a.to_rgba8();
            let b_rgba = b.to_rgba8();
            (a_rgba, b_rgba, a.rect(), b.rect())
        });
        // Recorded together, so that a pair cut short by a cancel counts for nothing.
        let mut scores = Vec::with_capacity(TrackModel::CANDIDATES.len());
        for candidate in TrackModel::CANDIDATES {
            let built = match &track {
                Some((a, b)) => {
                    let PipelineScratch { roll, probe, .. } = scratch;
                    build_track_pair(roll, probe, a, b, candidate, true)
                }
                None => false,
            };
            let scored = if built {
                let (a_rgba, b_rgba, a_rect, b_rect) = track_rgba.as_ref().unwrap();
                let a_view = unsafe {
                    ImageView::<u8>::new(a_rgba.as_ptr(), a_rect.width() as isize * 4, *a_rect)
                        .expect("Valid track rgba view")
                };
                let b_view = unsafe {
                    ImageView::<u8>::new(b_rgba.as_ptr(), b_rect.width() as isize * 4, *b_rect)
                        .expect("Valid track rgba view")
                };
                tracking::solve_and_score(
                    candidate,
                    &scratch.roll,
                    &scratch.probe,
                    Mat3::IDENTITY,
                    &a_view,
                    &b_view,
                    *a_rect,
                    TransferFn::Bt709,
                    true,
                )
            } else {
                let (Some(fa), Some(fb)) = (source.get_frame(n), source.get_frame(n + 1)) else {
                    if is_cancelled(cancel) {
                        return;
                    }
                    scores.push((candidate, None));
                    continue;
                };
                let rect = fa.rect();
                let PipelineScratch { roll, probe, .. } = scratch;
                if !build_pair(roll, probe, &fa, &fb, candidate, None, true) {
                    scores.push((candidate, None));
                    continue;
                }
                tracking::solve_and_score(
                    candidate,
                    &scratch.roll,
                    &scratch.probe,
                    Mat3::IDENTITY,
                    &fa.view(),
                    &fb.view(),
                    rect,
                    TransferFn::Bt709,
                    true,
                )
            };
            scores.push((candidate, scored.map(|(_, _, sc)| sc)));
        }
        for (candidate, score) in scores {
            scratch.auto_track.record(candidate, score);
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

/// Which frame `PipelineScratch::roll` holds part-way through a link walk, and
/// whether it was built from the tracking copy or the delivery frame. The two
/// are in different coordinates, so a pyramid of one cannot stand in for the
/// other.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Rolled {
    frame: isize,
    tracked: bool,
}

/// Build one side of a link solve under `model`.
///
/// Template and input are prepared identically, which is what lets the input of
/// one solve serve as the template of the next.
fn build_link_side<C: Component>(
    pyr: &mut Pyramid,
    view: &ImageView<'_, C>,
    rect: OfxRectI,
    model: TrackModel,
) -> bool {
    if !pyr.build(view, rect, ALIGN_BASE_WIDTH, ALIGN_LEVELS) {
        return false;
    }
    tracking::prepare(pyr, model, view, None);
    true
}

/// Build one side of a link solve directly from a 1-channel `TrackFrame`.
fn build_track_side(pyr: &mut Pyramid, t: &TrackFrame, model: TrackModel) -> bool {
    if !pyr.build_luma8(&t.luma, t.width as usize, t.height as usize, ALIGN_BASE_WIDTH, ALIGN_LEVELS)
    {
        return false;
    }
    if model.normalizes() {
        pyr.normalize_local(tracking::LOCAL_CONTRAST_RADIUS);
    }
    pyr.clear_weight();
    true
}

/// Solve one consecutive pair under the model in force.
///
/// The model is settled before this is ever called — see [`probe_track_model`] —
/// so there is one solve per pair and the cached links are all from the same
/// model.
///
/// With `reuse_roll` the template is taken from `scratch.roll` as it stands
/// instead of being rebuilt. On success the input has been moved into
/// `scratch.roll`, ready to be the next pair's template.
fn solve_link(
    scratch: &mut PipelineScratch,
    full: Option<(&FrameBuffer, &FrameBuffer)>,
    track: Option<(&TrackFrame, &TrackFrame)>,
    model: TrackModel,
    reuse_roll: bool,
) -> Option<(Mat3, f32)> {
    let effective = if model == TrackModel::Auto {
        scratch.auto_track.chosen().unwrap_or(TrackModel::Raw)
    } else {
        model
    };
    let PipelineScratch { roll, probe, .. } = scratch;

    // Solve on the tracking copy when the source has one. It is the same pixels
    // level 0 would have decimated to, so the solve is unchanged; the warp comes
    // back in that copy's coordinates and has to be lifted.
    let scale = if let Some((t, i)) = track {
        if !reuse_roll && !build_track_side(roll, t, effective) {
            return None;
        }
        if !build_track_side(probe, i, effective) {
            return None;
        }
        t.scale
    } else {
        let (t, i) = full?;
        if !reuse_roll && !build_link_side(roll, &t.view(), t.rect(), effective) {
            return None;
        }
        if !build_link_side(probe, &i.view(), i.rect(), effective) {
            return None;
        }
        1.0
    };

    // Done here rather than after the swap below, so the last frame of a walk
    // never pays for gradients nothing will use.
    roll.prepare_template();
    let a = crate::motion::estimate_affine_with(roll, probe, Mat3::IDENTITY, effective.align_opts());
    std::mem::swap(roll, probe);
    Some((tracking::track_to_full(a.warp, scale), a.inlier_ratio))
}

/// Build a template/input pair from solving-resolution frames.
fn build_track_pair(
    template: &mut Pyramid,
    input: &mut Pyramid,
    t: &TrackFrame,
    i: &TrackFrame,
    model: TrackModel,
    input_as_template: bool,
) -> bool {
    if !build_track_side(template, t, model) {
        return false;
    }
    if !build_track_side(input, i, model) {
        return false;
    }
    template.prepare_template();
    if input_as_template {
        input.prepare_template();
    }
    true
}

/// Show how a frame lines up with the next one. `warp` takes full-size pixels of
/// frame `n` to frame `n + 1`.
fn show_link(progress: &Progress, source: &impl FrameSource, n: isize, warp: Mat3) {
    progress.viewer().offer(Stage::Tracking, COMPARISON, || {
        let load = |n: isize| {
            if let Some(track) = source.get_track_frame(n) {
                let size = (f64::from(track.width) * track.scale, f64::from(track.height) * track.scale);
                return Some((Arc::new(Grey::of_track(&track)), size));
            }
            let frame = source.get_frame(n)?;
            let small = Grey::of_rgba(frame.width as usize, frame.height as usize, &frame.data)?;
            Some((Arc::new(small), (f64::from(frame.width), f64::from(frame.height))))
        };
        let ((earlier, (w, h)), (later, _)) = (load(n)?, load(n + 1)?);
        Some(Scene::Aligned(Pair {
            earlier,
            later,
            frames: (n as usize, n as usize + 1),
            warp: Mat3::scale(1.0 / w, 1.0 / h) * warp * Mat3::scale(w, h),
        }))
    });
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

    let link_total = (hi - lo).max(0) as usize;
    let mut attempted = 0;
    if track_model == TrackModel::Auto && scratch.auto_track.is_probing() {
        scratch.progress.enter(Stage::Tracking);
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
            scratch.panorama = Panorama::new();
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
            let mut rolled: Option<Rolled> = None;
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
                // Prefer the solving-resolution copy, and when it exists do not
                // touch the delivery frames at all — decoding both would make
                // the tracking copy pure overhead instead of a saving.
                scratch.progress.set(Stage::Tracking, attempted, link_total);
                attempted += 1;
                let tb = source.get_track_frame(n);
                let ta = source.get_track_frame(n + 1);
                let tracked = ta.is_some() && tb.is_some();
                let reuse = rolled == Some(Rolled { frame: n + 1, tracked });
                let solved = match (&ta, &tb) {
                    (Some(a), Some(b)) => solve_link(
                        scratch,
                        None,
                        Some((a.as_ref(), b.as_ref())),
                        track_model,
                        reuse,
                    ),
                    _ => {
                        let (Some(curr_fb), Some(next_fb)) =
                            (source.get_frame(n), source.get_frame(n + 1))
                        else {
                            dead_from = Some(n);
                            break;
                        };
                        solve_link(scratch, Some((&next_fb, &curr_fb)), None, track_model, reuse)
                    }
                };
                let Some((warp, inl)) = solved else {
                    dead_from = Some(n);
                    break;
                };
                rolled = Some(Rolled { frame: n, tracked });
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
                show_link(&scratch.progress, source, n, warp.inverse());
            }
            // A frame that was given up on because of a cancel says nothing.
            if let Some(from) = dead_from.filter(|_| !is_cancelled(cancel)) {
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
            let mut rolled: Option<Rolled> = None;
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
                scratch.progress.set(Stage::Tracking, attempted, link_total);
                attempted += 1;
                let ta = source.get_track_frame(n);
                let tb = source.get_track_frame(n + 1);
                let tracked = ta.is_some() && tb.is_some();
                let reuse = rolled == Some(Rolled { frame: n, tracked });
                let solved = match (&ta, &tb) {
                    (Some(a), Some(b)) => solve_link(
                        scratch,
                        None,
                        Some((a.as_ref(), b.as_ref())),
                        track_model,
                        reuse,
                    ),
                    _ => {
                        let (Some(curr_fb), Some(next_fb)) =
                            (source.get_frame(n), source.get_frame(n + 1))
                        else {
                            dead_from = Some(n);
                            break;
                        };
                        solve_link(scratch, Some((&curr_fb, &next_fb)), None, track_model, reuse)
                    }
                };
                let Some((warp, inl)) = solved else {
                    dead_from = Some(n);
                    break;
                };
                rolled = Some(Rolled { frame: n + 1, tracked });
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
                show_link(&scratch.progress, source, n, warp);
            }
            // A frame that was given up on because of a cancel says nothing.
            if let Some(from) = dead_from.filter(|_| !is_cancelled(cancel)) {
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

    let kept = scratch.panorama.plan.filter(|p| {
        p.span == params.pano_span
            && scratch.panorama.first_writer == params.pano_first_writer
            && (p.lo..=p.hi).contains(&(reference as i64))
    });
    if kept.is_some() && scratch.panorama.complete {
        return scratch.panorama.contributors() > 0;
    }

    // One that was cancelled half way is carried on with, around the frame it
    // was started from.
    let ref_i = kept.map_or(reference as i64, |p| p.reference);
    let reference = ref_i as isize;
    let (reach_lo, reach_hi) = scratch.traj.reach(ref_i);
    let want_lo = (ref_i - params.pano_span as i64).max(0);
    let want_hi = ref_i + params.pano_span as i64;
    let lo = want_lo.max(reach_lo);
    let hi = want_hi.min(reach_hi);

    let Some(p) = kept.or_else(|| plan(
        &scratch.traj,
        ref_i,
        lo,
        hi,
        win,
        DEFAULT_BUDGET_CELLS,
        params.pano_span,
    )) else {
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
    let order = scratch.panorama.fold_order();
    let total = order.len();
    for (done, n) in order.into_iter().enumerate() {
        scratch.progress.set(Stage::Panorama, done, total);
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

    // A frame that arrived too late to be read leaves this unfinished.
    if is_cancelled(cancel) {
        return false;
    }
    scratch.panorama.complete = true;
    scratch.panorama.contributors() > 0
}

/// Merge the frames around the middle of `range` into one still picture of the
/// scene. `background` shows where no frame looked. `None` if cancelled, or if
/// there is nothing to merge.
pub fn render_consensus_panorama(
    range: std::ops::RangeInclusive<usize>,
    source: &impl FrameSource,
    params: &GuiParams,
    background: Rgba,
    scratch: &mut PipelineScratch,
    cancel: Option<&AtomicBool>,
) -> Option<FrameBuffer> {
    if !source.wait_for(None, &scratch.progress, &|| is_cancelled(cancel)) {
        return None;
    }
    let (first, last) = (*range.start() as isize, (*range.end()).min(source.source_len().checked_sub(1)?) as isize);
    let (center, span) = ((first + last) / 2, params.pano_span as isize);
    let win = source.get_frame(center)?.rect();
    let (lo, hi) = ((center - span).max(first), (center + span).min(last));
    ensure_pipeline_links(source, center, lo, hi, scratch, params.motion_mode, params.track_model, cancel);
    if !ensure_pipeline_panorama(source, center, win, scratch, params, cancel) {
        return None;
    }
    let panorama = &scratch.panorama;
    let plan = panorama.plan?;
    let mut picture = FrameBuffer::new(plan.w as u32, plan.h as u32);
    picture.data.par_chunks_exact_mut(plan.w * 4).enumerate().for_each(|(y, row)| {
        for x in 0..plan.w {
            let color = panorama.cell(x, y).map_or(background, |c| lerp_rgba(&background, &c, c[3].clamp(0.0, 1.0)));
            store_rgba(row, x, &color);
        }
    });
    Some(picture)
}

const EXPOSURE_STRIDE: usize = 8;
const MAX_EXPOSURE_RATIO: f32 = 16.0;

fn measure_exposure(
    from: &ImageView<'_, u8>,
    to: &ImageView<'_, u8>,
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
    // Reuse the previous step's `n + 1` frame as `n` to halve cache lookups.
    let mut prev: Option<(i64, Arc<FrameBuffer>)> = None;
    let total = (hi - lo).max(0) as usize;
    for (done, n) in (lo..hi).enumerate() {
        if scratch.photo.has(n) {
            continue;
        }
        if is_cancelled(cancel) {
            return;
        }
        scratch.progress.set(Stage::Exposure, done, total);
        let Some(link) = scratch.traj.chain(n, n + 1) else {
            scratch.photo.insert(n, PhotoLink::UNKNOWN, lo);
            prev = None;
            continue;
        };
        let a = match prev.take() {
            Some((idx, fb)) if idx == n => fb,
            _ => match source.get_frame(n as isize) {
                Some(fb) => fb,
                None => {
                    scratch.photo.insert(n, PhotoLink::UNKNOWN, lo);
                    continue;
                }
            },
        };
        let Some(b) = source.get_frame(n as isize + 1) else {
            scratch.photo.insert(n, PhotoLink::UNKNOWN, lo);
            continue;
        };
        let fit = estimate_gain(&a.view(), &b.view(), link.warp, TransferFn::Bt709, &opts);
        scratch
            .photo
            .insert(n, fit.map_or(PhotoLink::UNKNOWN, |f| f.link), lo);
        prev = Some((n + 1, b));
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

/// A rendered frame either borrowed from `PipelineScratch`'s persistent canvas
/// cache or freshly owned.
pub(crate) enum RenderedFrame<'a> {
    Borrowed {
        frame: &'a FrameBuffer,
        serial: u64,
        dirty: Option<&'a [OfxRectI]>,
    },
    Owned(FrameBuffer),
}

impl std::ops::Deref for RenderedFrame<'_> {
    type Target = FrameBuffer;
    fn deref(&self) -> &FrameBuffer {
        match self {
            Self::Borrowed { frame, .. } => frame,
            Self::Owned(fb) => fb,
        }
    }
}

impl RenderedFrame<'_> {
    pub(crate) fn into_owned(self) -> FrameBuffer {
        match self {
            Self::Borrowed { frame, .. } => frame.clone(),
            Self::Owned(fb) => fb,
        }
    }

    pub(crate) fn serial(&self) -> Option<u64> {
        match self {
            Self::Borrowed { serial, .. } => Some(*serial),
            Self::Owned(_) => None,
        }
    }

    pub(crate) fn dirty(&self) -> Option<&[OfxRectI]> {
        match self {
            Self::Borrowed { dirty, .. } => *dirty,
            Self::Owned(_) => None,
        }
    }
}

/// Render one frame of progressive-panorama ("panogif") mode, borrowing the
/// persistent canvas buffer when possible.
pub(crate) fn render_panogif_frame_ref<'a>(
    current_index: usize,
    source: &impl FrameSource,
    params: &GuiParams,
    scratch: &'a mut PipelineScratch,
    cancel: Option<&AtomicBool>,
) -> Option<RenderedFrame<'a>> {
    // The canvas is sized for the whole shot, so all of it has to be there. How
    // long the shot is may only be known then.
    if !source.wait_for(None, &scratch.progress, &|| is_cancelled(cancel)) {
        return None;
    }
    let total = source.source_len();
    if current_index >= total {
        return None;
    }
    let current_fb = source.get_frame(current_index as isize)?;
    let frame_rect = current_fb.rect();
    scratch.traj.ensure_capacity(total);
    scratch.photo.ensure_capacity(total);

    if scratch.last_motion_mode != Some(params.motion_mode) {
        scratch.traj.clear();
        scratch.photo.clear();
        scratch.panorama = Panorama::new();
        scratch.panogif = PanoGif::new();
        scratch.panogif_key = None;
        scratch.last_motion_mode = Some(params.motion_mode);
        scratch.cached_frame_idx = None;
    }

    if params.pano.solver == crate::solver::TrackSolver::AffineLk {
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
        scratch.progress.reuse(&[Stage::Tracking]);
    }
    if !super::projected::legacy(params) {
        scratch.panogif = PanoGif::new();
        scratch.panogif_key = None;
        return super::projected::render_ref(current_index, source, params, scratch, &current_fb, &|| is_cancelled(cancel))
            .map(|(frame, serial, dirty)| RenderedFrame::Borrowed { frame, serial, dirty });
    }
    scratch.shot = None;
    scratch.canvas_cache = None;
    if scratch.panogif_model != Some(params.track_model) {
        scratch.panogif_key = None;
        scratch.panogif_model = Some(params.track_model);
    }

    let (run_lo, run_hi) = scratch.traj.reach(current_index as i64);
    let run_lo = run_lo.max(0);
    let run_hi = run_hi.min(total as i64 - 1).max(run_lo);

    if params.panogif_exposure {
        ensure_photo_links(source, run_lo, run_hi, scratch, cancel);
        if is_cancelled(cancel) {
            return None;
        }
        scratch.progress.reuse(&[Stage::Exposure]);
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
    for (done, n) in (start..=target).enumerate() {
        scratch.progress.set(Stage::Panorama, done, (target - start + 1) as usize);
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
        // While playing, each frame adds only itself. That is not worth showing.
        if target - start >= 8 {
            let canvas = &scratch.panogif;
            scratch.progress.viewer().offer(Stage::Panorama, STEADY, || {
                let to_canvas = plan.from_anchor() * chain.warp;
                let (w, h) = (f64::from(fb.width), f64::from(fb.height));
                let outline = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)].map(|(x, y)| {
                    let p = to_canvas.transform_point(v2(x, y));
                    ((p.x / plan.w as f64) as f32, (p.y / plan.h as f64) as f32)
                });
                Some(Scene::Canvas {
                    image: Arc::new(canvas.picture()?),
                    state: Painting::Landed { frame: n as usize, outline: outline.into() },
                })
            });
        }
    }

    scratch.progress.enter(Stage::Rendering);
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

    Some(RenderedFrame::Owned(dst_fb))
}

/// Render one frame of progressive-panorama ("panogif") mode.
pub fn render_panogif_frame(
    current_index: usize,
    source: &impl FrameSource,
    params: &GuiParams,
    scratch: &mut PipelineScratch,
    cancel: Option<&AtomicBool>,
) -> Option<FrameBuffer> {
    render_panogif_frame_ref(current_index, source, params, scratch, cancel).map(RenderedFrame::into_owned)
}

/// Render a single frame with cancellation support, borrowing from
/// `scratch.canvas_cache` on projected panogif renders.
pub(crate) fn render_frame_ref<'a>(
    current_index: usize,
    source: &impl FrameSource,
    params: &GuiParams,
    scratch: &'a mut PipelineScratch,
    cancel: Option<&AtomicBool>,
) -> Option<RenderedFrame<'a>> {
    if is_cancelled(cancel) {
        return None;
    }
    scratch.progress.viewer().set_clip(source.source_len());
    if params.panogif {
        return render_panogif_frame_ref(current_index, source, params, scratch, cancel);
    }
    render_frame_non_panogif(current_index, source, params, scratch, cancel).map(RenderedFrame::Owned)
}

/// Render a single frame with cancellation support.
pub fn render_frame_cancellable(
    current_index: usize,
    source: &impl FrameSource,
    params: &GuiParams,
    scratch: &mut PipelineScratch,
    cancel: Option<&AtomicBool>,
) -> Option<FrameBuffer> {
    render_frame_ref(current_index, source, params, scratch, cancel).map(RenderedFrame::into_owned)
}

fn render_frame_non_panogif(
    current_index: usize,
    source: &impl FrameSource,
    params: &GuiParams,
    scratch: &mut PipelineScratch,
    cancel: Option<&AtomicBool>,
) -> Option<FrameBuffer> {
    let source = &Patient { source, progress: Arc::clone(&scratch.progress), cancel };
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

    if scratch.last_source_len != source.source_len() {
        scratch.panorama = Panorama::new();
        scratch.cached_frame_idx = None;
        scratch.last_source_len = source.source_len();
    }

    if scratch.last_pano_span != params.pano_span
        || scratch.last_pano_ghost != params.ghost_threshold
        || scratch.last_pano_transform != Some(params.transform_mode)
        || scratch.last_pano_match_exposure != params.match_exposure
        || scratch.last_pano_feather != params.feather
    {
        scratch.panorama = Panorama::new();
        scratch.last_pano_span = params.pano_span;
        scratch.last_pano_ghost = params.ghost_threshold;
        scratch.last_pano_transform = Some(params.transform_mode);
        scratch.last_pano_match_exposure = params.match_exposure;
        scratch.last_pano_feather = params.feather;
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

    let pano_needed = params.pano_span > 0
        && (params.border_source > 0.0
            || params.debug == DebugView::BorderOrigin
            || params.debug == DebugView::TemporalDepth);
    let want_nearest = params.border_source < 1.0 || !pano_needed;

    let geom_key = GeometryKey {
        transform_mode: params.transform_mode,
        rotation_degrees: params.rotation_degrees,
        scale: params.scale,
        pan: (params.pan_x, params.pan_y),
        center: (params.center_x, params.center_y),
    };
    let temp_key = TemporalKey {
        window: params.temporal_window,
        use_future: params.use_future,
        decay: params.temporal_decay,
        feather: params.feather,
        ghost_threshold: params.ghost_threshold,
        match_exposure: params.match_exposure,
        nearest_priority: params.nearest_priority,
        track_model: params.track_model,
        motion_mode: params.motion_mode,
        want_nearest,
        pano_span: params.pano_span,
        offsets: params.fallback.copies_nearest(),
    };

    let can_reuse_accum = scratch.cached_frame_idx == Some(current_index)
        && scratch.cached_geom == Some(geom_key)
        && scratch.cached_temporal == Some(temp_key);

    let (n_holes, pano_ready) = if can_reuse_accum {
        let h = scratch.cached_n_holes;
        let pr = h > 0
            && pano_needed
            && ensure_pipeline_panorama(source, current_index as isize, win, scratch, params, cancel);
        (h, pr)
    } else {
        if is_cancelled(cancel) {
            return None;
        }

        // Set again once everything below is in place.
        scratch.cached_frame_idx = None;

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
        build_row_index(&scratch.holes, w, h, &mut scratch.row_start);

        let mut pano_ready = false;
        if holes_count > 0 {
            if params.fallback.copies_nearest() {
                let PipelineScratch { mask, off, dt, .. } = scratch;
                let _ = distance_transform_with_scratch(&mask[..w * h], w, h, &mut off[..w * h], dt);
            }

            let total_span = params.temporal_window.max(params.pano_span) as isize;
            if total_span > 0 {
                let lo = (current_index as isize - total_span).max(0);
                let hi = (current_index as isize + total_span).min(source.source_len() as isize - 1);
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

            // Build panorama before streaming so pure-consensus mode skips the
            // per-frame search loop altogether.
            pano_ready = pano_needed
                && ensure_pipeline_panorama(source, current_index as isize, win, scratch, params, cancel);
            if is_cancelled(cancel) {
                return None;
            }

            scratch.progress.enter(Stage::Rendering);
            let run_streaming = params.border_source < 1.0 || !pano_ready;
            let template_ready = if run_streaming && params.motion_mode == MotionMode::Estimated {
                let ok = scratch.template.build(&src_view, win, ALIGN_BASE_WIDTH, ALIGN_LEVELS);
                if ok {
                    scratch.template.prepare_template();
                }
                ok
            } else {
                false
            };

            if run_streaming && params.temporal_window > 0 {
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
        (holes_count, pano_ready)
    };

    if n_holes == 0 {
        let rp = ResolveParams {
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

        if params.debug == DebugView::Off && params.fallback == FallbackFill::Diffuse {
            infill::diffuse_into_with_scratch(&dst_writer, win, residual, diffuse);
        }
    }

    Some(dst_fb)
}

/// Render a single frame using the Restframe pipeline (non-cancellable wrapper).
pub fn render_frame(
    current_index: usize,
    source: &impl FrameSource,
    params: &GuiParams,
    scratch: &mut PipelineScratch,
) -> Option<FrameBuffer> {
    render_frame_cancellable(current_index, source, params, scratch, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::sequence::ImageSequence;
    use crate::motion::estimate_affine_with;

    const LEN: usize = 9;

    /// The synthetic clip, optionally with a half-size tracking copy.
    struct Clip {
        seq: ImageSequence,
        track: bool,
    }

    impl Clip {
        fn new(track: bool) -> Clip {
            Clip { seq: ImageSequence::synthetic_demo(160, 240, LEN), track }
        }
    }

    impl FrameSource for Clip {
        fn source_len(&self) -> usize {
            LEN
        }
        fn get_frame(&self, i: isize) -> Option<Arc<FrameBuffer>> {
            usize::try_from(i).ok().and_then(|i| self.seq.get_or_load(i))
        }
        fn get_track_frame(&self, i: isize) -> Option<Arc<TrackFrame>> {
            if !self.track {
                return None;
            }
            let fb = self.get_frame(i)?;
            let (w, h) = (fb.width / 2, fb.height / 2);
            let mut luma = Vec::with_capacity((w * h) as usize);
            let view = fb.view();
            for y in 0..h as i32 {
                for x in 0..w as i32 {
                    luma.push((crate::math::luma(&view.pixel(x * 2, y * 2)) * 255.0 + 0.5) as u8);
                }
            }
            Some(Arc::new(TrackFrame { width: w, height: h, luma, scale: 2.0 }))
        }
    }

    #[test]
    fn border_fill_resolves_native_rows_on_the_first_frame() {
        let source = Clip::new(false);
        let params = GuiParams {
            panogif: false,
            rotation_degrees: 0.0,
            ..GuiParams::default()
        };
        let original = source.get_frame(0).unwrap();
        let output = render_frame(0, &source, &params, &mut PipelineScratch::default()).unwrap();
        assert_eq!(output.data, original.data);
    }

    /// Sets `stop` after a number of reads, as a user changing their mind would,
    /// and has no frames from then on, as when they are still being unpacked.
    struct Impatient<'a> {
        clip: Clip,
        reads_left: std::cell::Cell<usize>,
        stop: &'a AtomicBool,
    }

    impl FrameSource for Impatient<'_> {
        fn source_len(&self) -> usize {
            LEN
        }
        fn get_frame(&self, i: isize) -> Option<Arc<FrameBuffer>> {
            let left = self.reads_left.get();
            self.reads_left.set(left.saturating_sub(1));
            if left == 0 {
                self.stop.store(true, Ordering::Relaxed);
                return None;
            }
            self.clip.get_frame(i)
        }
    }

    fn border_fill() -> GuiParams {
        GuiParams { panogif: false, rotation_degrees: 8.0, track_model: TrackModel::Raw, ..GuiParams::default() }
    }

    /// Wherever a render is cancelled, the next one must come out as if it never
    /// happened: no holes of another frame, and no half-built panorama.
    #[test]
    fn a_cancelled_render_leaves_nothing_behind() {
        let params = border_fill();
        let tilted = GuiParams { rotation_degrees: -20.0, ..params };
        let clean = Clip::new(false);
        let want = |index, params| render_frame(index, &clean, params, &mut PipelineScratch::default()).unwrap().data;
        let (first, other) = (want(4, &params), want(4, &tilted));
        for reads in [1, 5, 12, 20, 30, 40] {
            let stop = AtomicBool::new(false);
            let source = Impatient { clip: Clip::new(false), reads_left: usize::MAX.into(), stop: &stop };
            let mut scratch = PipelineScratch::default();
            let draw = |params: &GuiParams, scratch: &mut PipelineScratch| {
                render_frame_cancellable(4, &source, params, scratch, Some(&stop)).map(|frame| frame.data)
            };
            assert!(draw(&params, &mut scratch).unwrap() == first);
            // Only a new panorama reads enough to be stopped late.
            scratch.panorama = Panorama::new();
            source.reads_left.set(reads);
            let stopped = draw(&tilted, &mut scratch).is_none();
            assert!(stopped || reads > 12, "read {reads} was never reached");
            source.reads_left.set(usize::MAX);
            stop.store(false, Ordering::Relaxed);
            assert!(draw(&params, &mut scratch).unwrap() == first, "after {reads} reads");
            assert!(draw(&tilted, &mut scratch).unwrap() == other, "after {reads} reads");
        }
    }

    /// The same for the very first render, which also solves the camera path and
    /// picks the tracking model.
    #[test]
    fn a_cancelled_first_render_leaves_nothing_behind() {
        for track_model in [TrackModel::Raw, TrackModel::Auto] {
            let params = GuiParams { track_model, ..border_fill() };
            let want = render_frame(4, &Clip::new(false), &params, &mut PipelineScratch::default()).unwrap().data;
            for reads in [1, 2, 3, 4, 7, 12, 18, 25] {
                let stop = AtomicBool::new(false);
                let source = Impatient { clip: Clip::new(false), reads_left: reads.into(), stop: &stop };
                let mut scratch = PipelineScratch::default();
                assert!(render_frame_cancellable(4, &source, &params, &mut scratch, Some(&stop)).is_none());
                stop.store(false, Ordering::Relaxed);
                source.reads_left.set(usize::MAX);
                let next = render_frame_cancellable(4, &source, &params, &mut scratch, Some(&stop)).unwrap();
                assert!(next.data == want, "{track_model:?}, after {reads} reads");
            }
        }
    }

    /// Some containers claim fewer frames than they hold, which only shows once
    /// the video is unpacked.
    #[test]
    fn frames_found_later_are_used() {
        struct Growing(Clip, std::cell::Cell<usize>);
        impl FrameSource for Growing {
            fn source_len(&self) -> usize {
                self.1.get()
            }
            fn get_frame(&self, i: isize) -> Option<Arc<FrameBuffer>> {
                self.0.get_frame(i).filter(|_| i < self.1.get() as isize)
            }
        }
        let params = border_fill();
        let want = render_frame(4, &Clip::new(false), &params, &mut PipelineScratch::default()).unwrap().data;
        let source = Growing(Clip::new(false), 6.into());
        let mut scratch = PipelineScratch::default();
        assert!(render_frame(4, &source, &params, &mut scratch).unwrap().data != want);
        source.1.set(LEN);
        assert!(render_frame(4, &source, &params, &mut scratch).unwrap().data == want);
    }

    /// Changing a setting must give what a fresh start with it would.
    #[test]
    fn every_border_fill_setting_reaches_the_picture() {
        let source = Clip::new(false);
        // Once with the panorama filling the border, once with an average of the
        // nearest frames.
        let nearest =
            GuiParams { border_source: 0.0, pano_span: 0, temporal_window: 3, nearest_priority: 0.0, ..border_fill() };
        let short = GuiParams { pano_span: 2, temporal_window: 1, ..border_fill() };
        for base in [border_fill(), nearest, short] {
            let mut scratch = PipelineScratch::default();
            let before = render_frame(4, &source, &base, &mut scratch).unwrap().data;
            for (name, params) in [
                ("feather", GuiParams { feather: 40.0, ..base }),
                ("rotation", GuiParams { rotation_degrees: 8.0004, ..base }),
                ("pan", GuiParams { pan_x: 0.04, ..base }),
                ("model", GuiParams { track_model: TrackModel::LocalContrast, ..base }),
                ("fallback", GuiParams { fallback: FallbackFill::Extend, ..base }),
                ("shorter span", GuiParams { pano_span: 1, ..base }),
                ("longer span", GuiParams { pano_span: 7, ..base }),
            ] {
                render_frame(4, &source, &base, &mut scratch).unwrap();
                let kept = render_frame(4, &source, &params, &mut scratch).unwrap().data;
                let fresh = render_frame(4, &source, &params, &mut PipelineScratch::default()).unwrap().data;
                assert!(kept == fresh, "{name} was changed, but not everything followed");
                assert!(name != "feather" || fresh != before);
            }
        }
    }

    /// The last frames have few neighbours, and none of them past the end.
    #[test]
    fn the_track_model_is_chosen_from_frames_that_exist() {
        let source = Clip::new(false);
        let params = GuiParams { track_model: TrackModel::Auto, ..border_fill() };
        let mut scratch = PipelineScratch::default();
        render_frame(LEN - 1, &source, &params, &mut scratch).unwrap();
        let mut full = PipelineScratch::default();
        probe_track_model(&source, 0, 0, LEN as isize - 1, &mut full, None);
        assert_eq!(scratch.auto_track.chosen(), full.auto_track.chosen());
        assert!(!scratch.traj.has(LEN as i64 - 1), "solved a link to a frame past the end");
    }

    #[test]
    fn a_consensus_panorama_is_wider_than_its_frames() {
        let source = Clip::new(false);
        let params = GuiParams { panogif: false, ..GuiParams::default() };
        let draw = |range, background| {
            render_consensus_panorama(range, &source, &params, background, &mut PipelineScratch::default(), None).unwrap()
        };
        let whole = draw(0..=LEN - 1, [0.0; 4]);
        assert!(whole.width > 160 && whole.height > 240, "{} x {}", whole.width, whole.height);
        let pixels = whole.data.as_chunks::<4>().0;
        assert!(pixels.iter().filter(|p| p[3] == 255).count() > 160 * 240);
        assert!(pixels.iter().any(|p| p[3] == 0));
        assert!(draw(0..=LEN - 1, [0.0, 0.0, 0.0, 1.0]).data.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
        assert_eq!(draw(3..=3, [0.0; 4]).data, source.get_frame(3).unwrap().data);
    }

    /// `W(a -> b)` from pyramids built fresh for this pair alone.
    fn fresh(src: &Clip, a: isize, b: isize, model: TrackModel) -> Mat3 {
        let (mut t, mut i) = (Pyramid::new(), Pyramid::new());
        let scale = if src.track {
            let (fa, fb) = (src.get_track_frame(a).unwrap(), src.get_track_frame(b).unwrap());
            assert!(build_track_side(&mut t, &fa, model));
            assert!(build_track_side(&mut i, &fb, model));
            fa.scale
        } else {
            let (fa, fb) = (src.get_frame(a).unwrap(), src.get_frame(b).unwrap());
            assert!(build_link_side(&mut t, &fa.view(), fa.rect(), model));
            assert!(build_link_side(&mut i, &fb.view(), fb.rect(), model));
            1.0
        };
        t.prepare_template();
        let a = estimate_affine_with(&t, &i, Mat3::IDENTITY, model.align_opts());
        tracking::track_to_full(a.warp, scale)
    }

    fn assert_walk_matches_fresh(src: &Clip, model: TrackModel, presolved: Option<i64>) {
        let (reference, last) = (4isize, LEN as isize - 1);
        let mut scratch = PipelineScratch { track_effective: Some(model), ..Default::default() };
        if let Some(n) = presolved {
            let link = Link { warp: Mat3::IDENTITY, confidence: 1.0 };
            scratch.traj.insert(n, link, reference as i64);
        }
        ensure_pipeline_links(src, reference, 0, last, &mut scratch, MotionMode::Hybrid, model, None);

        let rect = src.get_frame(0).unwrap().rect();
        for n in 0..last {
            if presolved == Some(n as i64) {
                continue;
            }
            // The backward walk solves the pair the other way and inverts it.
            let want = if n < reference {
                fresh(src, n + 1, n, model).inverse()
            } else {
                fresh(src, n, n + 1, model)
            };
            let got = scratch.traj.get(n as i64).expect("link was solved");
            assert!(got.confidence > 0.0, "{} link {n} did not solve", model.name());
            let off = tracking::cycle_error(got.warp, want.inverse(), rect);
            assert!(off < 1e-3, "{} link {n} is off by {off} px", model.name());
        }
    }

    /// Carrying the pyramid from one link to the next is an optimisation, so it
    /// has to give the links a fresh pair of pyramids would.
    #[test]
    fn rolled_pyramids_give_the_same_links() {
        for track in [false, true] {
            let src = Clip::new(track);
            for model in [TrackModel::Raw, TrackModel::LocalContrast, TrackModel::GainBias] {
                assert_walk_matches_fresh(&src, model, None);
            }
        }
    }

    /// Stepping over an already-solved link leaves the wrong frame in `roll`.
    #[test]
    fn a_skipped_link_does_not_reuse_a_stale_pyramid() {
        let src = Clip::new(false);
        for presolved in [2, 5] {
            assert_walk_matches_fresh(&src, TrackModel::Raw, Some(presolved));
        }
    }
}
