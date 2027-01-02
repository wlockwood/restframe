//! Cached whole-shot tracking and rendering for Panogif.
use super::pipeline::{
    FrameBuffer, FrameSource, GuiParams, PanogifStats, PipelineScratch, ReadAhead, SubjectCrop, TrackFrame,
};
use rayon::prelude::*;
use crate::math::Mat3;
use crate::panogif::{
    CanvasMode, CleanPlate, Diagnostic, FrameRects, Layout360, LiveCompositeMode, LoopTrim,
    PlateFrame, PlateStep, ProjectedPlan, Projection, StructureGuide, SubjectExtent, PANOGIF_BUDGET_CELLS,
};
use crate::ofx::OfxRectI;
use crate::params::MotionMode;
use crate::photometric::TransferFn;
use crate::progress::{Progress, Stage};
use crate::solver::{self, CameraPath, TrackSolver};
use crate::tracking::TrackModel;
use crate::viewer::{Grey, Painting, Pair, Scene, COMPARISON, FOOTAGE, STEADY};
use std::ops::RangeInclusive;
use std::sync::Arc;

#[derive(Clone, PartialEq)]
struct SolveKey {
    size: (usize, usize),
    len: usize,
    solver: TrackSolver,
    ml_tracking: bool,
    affine: Option<(MotionMode, TrackModel, usize, usize)>,
}

#[derive(Clone, PartialEq)]
struct PlateKey {
    projection: Projection,
    layout_360: Layout360,
    canvas: CanvasMode,
    exposure: bool,
    mesh: bool,
    corrected: bool,
    polish: bool,
}

/// Room around the subject in which a cropped shot is compared. Fixed, so that
/// adjusting the crop does not repeat the search.
const LOOP_ROOM: f32 = 0.25;

#[derive(Clone, PartialEq)]
struct TrimKey {
    live: LiveCompositeMode,
    show_live: bool,
    /// The part of the canvas that was compared.
    area: OfxRectI,
    range: (usize, usize),
}

/// What has been worked out about a shot. Copies share the large parts.
#[derive(Clone)]
pub(super) struct Shot {
    key: SolveKey,
    path: Arc<CameraPath>,
    /// Observed lines depend on lens correction and the source of foreground masks.
    structure: Option<(bool, bool, Arc<StructureGuide>)>,
    plate: Option<(PlateKey, Arc<CleanPlate>)>,
    /// Where the subject goes on `plate`, once a crop has asked for it.
    subject: Option<Option<SubjectExtent>>,
    /// The loop last found on `plate`.
    trim: Option<(TrimKey, Option<LoopTrim>)>,
    unsupported: usize,
    anchor: usize,
    pub stats: Option<PanogifStats>,
}

impl Shot {
    fn plate_key(&self, params: &GuiParams) -> PlateKey {
        let opts = options(params);
        PlateKey {
            projection: opts.projection,
            layout_360: opts.layout_360,
            canvas: opts.canvas,
            exposure: params.panogif_exposure,
            mesh: opts.mesh,
            corrected: self.path.with_correction(opts.lens).lens.is_some(),
            polish: opts.polish,
        }
    }

    /// How many of the steps to a picture with these settings are done: the
    /// camera path, the panorama, and the search for the subject.
    fn steps_done(&self, key: &SolveKey, params: &GuiParams) -> usize {
        if self.key != *key {
            0
        } else if self.plate.as_ref().is_none_or(|plate| plate.0 != self.plate_key(params)) {
            1
        } else if params.pano.follows_subject() && self.subject.is_none() {
            2
        } else {
            STEPS
        }
    }

    /// Which frames to compare in a search for a loop, and what of them. Frames
    /// are counted from the first of the shot.
    fn trim_key(&self, params: &GuiParams, range: &RangeInclusive<usize>) -> Option<TrimKey> {
        let lo = self.stats.as_ref()?.run_lo as usize;
        let plate = &self.plate.as_ref()?.1;
        let from = (*range.start()).max(lo) - lo;
        let to = (*range.end()).checked_sub(lo)?.min(plate.plan.frames.len() - 1);
        if from > to {
            return None;
        }
        let canvas = (plate.plan.w, plate.plan.h);
        let subject = self.subject.flatten().filter(|_| params.pano.follows_subject());
        let area = match (params.pano.crop, subject) {
            (Some(crop), _) => crop.on(canvas),
            (None, Some(subject)) => subject.crop(LOOP_ROOM, canvas),
            (None, None) => whole(canvas),
        };
        Some(TrimKey {
            live: params.pano.live,
            show_live: params.panogif_show_live,
            area,
            range: (from, to),
        })
    }
}

const STEPS: usize = 3;

/// The settings that apply, as some do nothing with the original tracker.
fn options(params: &GuiParams) -> super::options::PanoOptions {
    let mut opts = params.pano;
    if opts.solver == TrackSolver::AffineLk {
        opts.mesh = false;
        opts.projection = Projection::Planar;
    }
    opts
}

pub(super) fn legacy(p: &GuiParams) -> bool {
    p.pano.solver == TrackSolver::AffineLk
        && !p.pano.polish
        && p.pano.canvas == CanvasMode::FirstWriter
        && !p.pano.full_canvas
        && !p.pano.crop_subject
        && p.pano.crop.is_none()
        && !p.pano.trim_loop
        && p.pano.live == LiveCompositeMode::FullBox
        && p.pano.diagnostic == Diagnostic::None
}

impl GuiParams {
    /// Whether rendering any frame builds the same camera path and panorama,
    /// so a seek can let a render in flight finish instead of cancelling it.
    pub fn seek_keeps_setup(&self) -> bool {
        self.panogif && !legacy(self)
    }
}

impl PipelineScratch {
    /// Find where the subject moves across the already-built panorama without
    /// rebuilding the plate or tracking. Reuses cached results via `SharedSetup`.
    pub fn find_subject(
        &mut self,
        source: &impl FrameSource,
        params: &GuiParams,
        cancelled: &(dyn Fn() -> bool + Sync),
    ) -> Option<Option<SubjectExtent>> {
        let opts = options(params);
        let shot = self.shot.as_mut()?;
        let lo = shot.stats.as_ref()?.run_lo as usize;
        if let Some(found) = shot.subject {
            self.progress.reuse(&[Stage::Subject]);
            if let Some(stats) = &mut shot.stats {
                stats.subject = found;
                stats.subject_searched = true;
            }
            return Some(found);
        }
        let shared = self.shared.clone();
        let turn = match &shared {
            Some(shared) => Some(shared.turn(&self.progress, cancelled)?),
            None => None,
        };
        if let Some(other) = turn.as_ref().and_then(|turn| turn.take()) {
            let same = |a: &Shot, b: &Shot| {
                a.key == b.key
                    && a.plate.as_ref().map(|p| &p.0) == b.plate.as_ref().map(|p| &p.0)
            };
            if same(shot, &other) && other.subject.is_some() {
                shot.subject = other.subject;
            }
        }
        if let Some(found) = shot.subject {
            self.progress.reuse(&[Stage::Subject]);
            if let Some(stats) = &mut shot.stats {
                stats.subject = found;
                stats.subject_searched = true;
            }
            if let Some(turn) = turn {
                turn.finish(Some(shot));
            }
            return Some(found);
        }
        let found = search_subject(shot, &self.progress, source, opts, lo, cancelled);
        if let Some(subject) = found {
            if !cancelled() {
                shot.subject = Some(subject);
                if let Some(stats) = &mut shot.stats {
                    stats.subject = subject;
                    stats.subject_searched = true;
                }
            }
        }
        if let Some(turn) = turn {
            turn.finish(Some(shot));
        }
        found.filter(|_| !cancelled())
    }

    /// Find the frames in `range` that loop best, with `params` as last given to
    /// a panogif render, whose camera path and panorama this uses. The result
    /// counts source frames. `None` if cancelled, not rendered, or too short.
    pub fn find_loop(
        &mut self,
        source: &impl FrameSource,
        params: &GuiParams,
        range: RangeInclusive<usize>,
        fps: f32,
        cancelled: &(dyn Fn() -> bool + Sync),
    ) -> Option<LoopTrim> {
        let shot = self.shot.as_mut()?;
        let key = shot.trim_key(params, &range)?;
        let lo = shot.stats.as_ref()?.run_lo as usize;
        let (from, to) = key.range;
        // Without the live frame the output is one still picture.
        if !params.panogif_show_live {
            return Some(LoopTrim { first: from + lo, last: to + lo, seam: 0.0 });
        }
        let known = |shot: &Shot| shot.trim.as_ref().filter(|t| t.0 == key).map(|t| t.1);
        let shared = self.shared.clone().filter(|_| known(shot).is_none());
        let turn = match &shared {
            Some(shared) => Some(shared.turn(&self.progress, cancelled)?),
            None => None,
        };
        // Another render may have searched the same panorama.
        if let Some(other) = turn.as_ref().and_then(|turn| turn.take()) {
            let same = |a: &Shot, b: &Shot| a.key == b.key && a.plate.as_ref().map(|p| &p.0) == b.plate.as_ref().map(|p| &p.0);
            if same(shot, &other) && known(&other).is_some() {
                shot.trim = other.trim;
            }
        }
        if let Some(found) = known(shot) {
            self.progress.reuse(&[Stage::Looping]);
            if let Some(turn) = turn {
                turn.finish(Some(shot));
            }
            return found;
        }
        let found = Self::search_loop(shot, &self.progress, source, params, &key, lo, fps, cancelled);
        if !cancelled() {
            shot.trim = Some((key, found));
        }
        if let Some(turn) = turn {
            turn.finish(Some(shot));
        }
        found.filter(|_| !cancelled())
    }

    #[allow(clippy::too_many_arguments)]
    fn search_loop(
        shot: &Shot,
        progress: &Arc<Progress>,
        source: &impl FrameSource,
        params: &GuiParams,
        key: &TrimKey,
        lo: usize,
        fps: f32,
        cancelled: &(dyn Fn() -> bool + Sync),
    ) -> Option<LoopTrim> {
        let plate = &shot.plate.as_ref()?.1;
        let (area, (from, to)) = (key.area, key.range);
        progress.enter(Stage::Looping);
        let mut ahead = ReadAhead::default();
        let found = plate
            .find_loop(
                shot.path.with_correction(params.pano.lens),
                area,
                params.pano.live,
                fps,
                from..=to,
                |n| {
                    progress.advance(Stage::Looping);
                    ahead.before(source, n + lo, to + lo + 1);
                    source.get_frame((n + lo) as isize)
                },
                &|n, picture| progress.viewer().offer(Stage::Looping, FOOTAGE, || {
                    Some(Scene::Finished { image: picture()?, frame: n + lo })
                }),
                cancelled,
            )
            .map(|t| LoopTrim { first: t.first + lo, last: t.last + lo, ..t });
        if cancelled() {
            return None;
        }
        if let Some(found) = &found {
            progress.viewer().announce(Stage::Looping, COMPARISON, || {
                let path = shot.path.with_correction(params.pano.lens);
                let end = |n: usize| {
                    let image = source.get_frame(n as isize)?;
                    let drawn = plate.output(path, area, params.pano.live, n - lo, Some(&image));
                    Grey::of_rgba(drawn.width as usize, drawn.height as usize, &drawn.data).map(Arc::new)
                };
                let ends = Pair {
                    earlier: end(found.first)?,
                    later: end(found.last + 1)?,
                    frames: (found.first, found.last),
                    warp: Mat3::IDENTITY,
                };
                Some(Scene::Looped { ends, seam: found.seam })
            });
        }
        found
    }
}

fn whole((w, h): (usize, usize)) -> OfxRectI {
    OfxRectI { x1: 0, y1: 0, x2: w as i32, y2: h as i32 }
}

fn tracking_image(fb: &FrameBuffer) -> TrackFrame {
    let (w, h) = (fb.width, fb.height);
    let scale = (w.max(h) as f64 / 480.0).max(1.);
    let width = ((w as f64 / scale).round() as u32).max(1);
    let height = ((h as f64 / scale).round() as u32).max(1);
    let small = image::imageops::resize(
        &image::ImageBuffer::<image::Rgba<u8>, _>::from_raw(w, h, fb.data.as_slice()).unwrap(),
        width,
        height,
        image::imageops::FilterType::Triangle,
    );
    TrackFrame {
        width,
        height,
        scale,
        luma: image::imageops::grayscale(&small).into_raw(),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct CanvasCacheKey {
    area: OfxRectI,
    bg: [u32; 4],
    live: LiveCompositeMode,
    diagnostic: Diagnostic,
    show_live: bool,
    lens: bool,
}

/// Persistent rendered canvas buffer allowing incremental dirty-rect updates
/// across consecutive frames when only the live frame and/or reveal advances.
pub(super) struct CanvasCache {
    plate: Arc<CleanPlate>,
    key: CanvasCacheKey,
    revealed: usize,
    live_rects: FrameRects,
    serial: u64,
    /// Dirty regions in output-buffer-local coordinates (`0..out_w, 0..out_h`),
    /// or `None` when the whole buffer was redrawn.
    last_dirty: Option<Vec<OfxRectI>>,
    buffer: FrameBuffer,
}

fn merge_dirty_rects(rects: &[Option<OfxRectI>], bounds: OfxRectI) -> Vec<OfxRectI> {
    let mut out: Vec<OfxRectI> = rects
        .iter()
        .flatten()
        .map(|r| r.intersect(&bounds))
        .filter(|r| !r.is_empty())
        .collect();
    let area_of = |r: &OfxRectI| i64::from(r.width()) * i64::from(r.height());
    let union_of = |a: &OfxRectI, b: &OfxRectI| OfxRectI {
        x1: a.x1.min(b.x1),
        y1: a.y1.min(b.y1),
        x2: a.x2.max(b.x2),
        y2: a.y2.max(b.y2),
    };
    let mut merged = true;
    while merged {
        merged = false;
        'outer: for i in 0..out.len() {
            for j in (i + 1)..out.len() {
                let u = union_of(&out[i], &out[j]);
                let overlaps = !out[i].intersect(&out[j]).is_empty();
                if overlaps || area_of(&u) <= area_of(&out[i]) + area_of(&out[j]) {
                    out[i] = u;
                    out.remove(j);
                    merged = true;
                    break 'outer;
                }
            }
        }
    }
    out
}

pub(super) fn render_ref<'a>(
    index: usize,
    source: &impl FrameSource,
    params: &GuiParams,
    scratch: &'a mut PipelineScratch,
    current: &FrameBuffer,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Option<(&'a FrameBuffer, u64, Option<&'a [OfxRectI]>)> {
    let size = (current.width as usize, current.height as usize);
    let opts = options(params);
    let len = source.source_len();
    let affine = (opts.solver == TrackSolver::AffineLk).then(|| {
        let (lo, hi) = scratch.traj.reach(index as i64);
        (
            params.motion_mode,
            params.track_model,
            lo.max(0) as usize,
            (hi as usize).min(len - 1),
        )
    });
    let (lo, hi) = affine.map_or((0, len - 1), |(_, _, a, b)| (a, b));
    let ml_tracking = opts.solver == TrackSolver::AdaptiveBa && super::options::ml_available(false);
    let key = SolveKey {
        size,
        len,
        solver: opts.solver,
        ml_tracking,
        affine,
    };
    let steps_done = |shot: &Shot| shot.steps_done(&key, params);
    let own = scratch.shot.as_ref().map_or(0, steps_done);
    let shared = scratch.shared.clone().filter(|_| own < STEPS);
    if let Some(shared) = shared {
        let turn = shared.turn(&scratch.progress, cancelled)?;
        if let Some(other) = turn.take().filter(|other| steps_done(other) > own) {
            scratch.shot = Some(other);
        }
        let prepared = prepare(source, params, scratch, current, &key, (lo, hi), cancelled);
        // Even if this was cancelled, some steps may be done.
        turn.finish(scratch.shot.as_ref());
        prepared?;
    } else {
        prepare(source, params, scratch, current, &key, (lo, hi), cancelled)?;
    }
    draw_ref(index, params, scratch, current, (lo, hi))
}

/// Do the steps for `params` that `scratch` has not done yet.
fn prepare(
    source: &impl FrameSource,
    params: &GuiParams,
    scratch: &mut PipelineScratch,
    current: &FrameBuffer,
    key: &SolveKey,
    (lo, hi): (usize, usize),
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Option<()> {
    let opts = options(params);
    let SolveKey { size, len, affine, .. } = *key;
    if !scratch.shot.as_ref().is_some_and(|s| s.key == *key) {
        scratch.shot = None;
        scratch.canvas_cache = None;
        let path = if affine.is_some() {
            let mut poses = vec![Some(Mat3::IDENTITY)];
            for n in lo..hi {
                let next = poses.last().copied().flatten()?
                    * scratch.traj.chain(n as i64 + 1, n as i64)?.warp;
                poses.push(Some(next));
            }
            CameraPath::from_affine(poses, size)
        } else {
            let mut frames = Vec::with_capacity(len);
            scratch.progress.set(Stage::Reading, 0, len);
            while frames.len() < len {
                if cancelled() {
                    return None;
                }
                let first = frames.len();
                scratch.progress.set(Stage::Reading, first, len);
                if let Some(track) = source.get_track_frame(first as isize) {
                    frames.push(Some(track));
                } else {
                    // Without a small copy, a few frames are shrunk side by side.
                    let mut ahead = ReadAhead::default();
                    ahead.before(source, first, len);
                    let full: Vec<_> = ahead.frames().map(|i| source.get_frame(i as isize)).collect();
                    frames.par_extend(full.into_par_iter().map(|frame| Some(Arc::new(tracking_image(&*frame?)))));
                }
                scratch.progress.viewer().offer(Stage::Reading, FOOTAGE, || {
                    let image = Grey::of_track(frames[first].as_ref()?);
                    Some(Scene::Frame { image, frame: first })
                });
            }
            solver::solve_camera_path(
                &frames,
                size,
                opts.solver,
                super::options::models_dir().as_deref(),
                cancelled,
                &scratch.progress,
            )?
        };
        scratch.shot = Some(Shot {
            key: key.clone(),
            path: Arc::new(path),
            structure: None,
            plate: None,
            subject: None,
            trim: None,
            unsupported: 0,
            anchor: lo,
            stats: None,
        });
    }
    // The path is solved, whether just now or by an earlier render.
    scratch.progress.reuse(&[Stage::Reading, Stage::Tracking, Stage::Revisits, Stage::Optimizing]);
    let shot = scratch.shot.as_mut()?;
    let plate_key = shot.plate_key(params);
    let path = shot.path.with_correction(opts.lens);
    if !shot.plate.as_ref().is_some_and(|p| p.0 == plate_key) {
        shot.plate = None;
        // It holds the old plate too, and both together can take gigabytes.
        scratch.canvas_cache = None;
        shot.subject = None;
        shot.trim = None;
        let progress = &scratch.progress;
        progress.set(Stage::Panorama, 0, hi - lo + 1);
        #[cfg(feature = "ml")]
        let mut matting = (opts.canvas == CanvasMode::Ml)
            .then(|| solver::ml::Matting::new(&super::options::models_dir()?))
            .flatten();
        #[cfg(feature = "ml")]
        let mut mattes = Vec::new();
        #[cfg(not(feature = "ml"))]
        let mattes = Vec::new();
        let layout = opts.layout_360;
        let use_structure = layout.structure_aware && layout.straighten_pct > 0
            && path.sweep >= 330_f64.to_radians()
            && matches!(opts.projection, Projection::Auto | Projection::Cylindrical | Projection::Stacked360);
        let corrected = path.lens.is_some();
        #[cfg(feature = "ml")]
        let ml = matting.is_some();
        #[cfg(not(feature = "ml"))]
        let ml = false;
        let detect = use_structure && !shot.structure.as_ref()
            .is_some_and(|(lens, masks, _)| *lens == corrected && *masks == ml);
        #[cfg(feature = "ml")]
        if let Some(model) = matting.as_mut().filter(|_| {
            detect || path.sweep >= 330_f64.to_radians() && opts.layout_360.seam_degrees.is_none()
                && match opts.projection {
                    Projection::Auto => opts.layout_360.wrap_360 && path.closure.verified(),
                    Projection::Cylindrical => opts.layout_360.wrap_360,
                    Projection::Stacked360 | Projection::LittlePlanet => true,
                    Projection::Planar => false,
                }
        }) {
            // Bound the extra decode work and reuse these masks in the plate.
            mattes.resize(path.rotations.len(), None);
            let stride = mattes.len().div_ceil(72).max(1);
            for i in (0..mattes.len()).step_by(stride) {
                if cancelled() { return None; }
                if let Some(frame) = source.get_frame((lo+i) as isize) {
                    mattes[i] = model.mask(&frame);
                }
            }
        }
        let guide = if use_structure {
            if detect {
                let mut guide = StructureGuide::default();
                // Interleave the same samples as the seam finder with one
                // intermediate frame. Never decode more than 144 samples.
                let n = path.rotations.len();
                let stride = n.div_ceil(72).max(1);
                for i in (0..n).filter(|i| i % stride == 0 || i % stride == stride / 2) {
                    if cancelled() { return None; }
                    let index = (lo + i) as isize;
                    if let Some(track) = source.get_track_frame(index)
                        .or_else(|| source.get_frame(index).map(|f| Arc::new(tracking_image(&f))))
                    {
                        guide.observe(path, current.rect(), i, &track, mattes.get(i).and_then(Option::as_ref));
                    }
                }
                shot.structure = Some((corrected, ml, Arc::new(guide)));
            }
            shot.structure.as_ref().map(|(_, _, guide)| guide.as_ref())
        } else { None };
        let mut plan = ProjectedPlan::with_padding(path, current.rect(), opts.projection,
            layout, PANOGIF_BUDGET_CELLS, if opts.mesh { 8. } else { 0. }, &mattes, guide)?;
        shot.unsupported = plan.frames.iter().filter(|frame| frame.is_none()).count();
        shot.anchor = lo + path.to_anchor.iter().position(Option::is_some)?;
        plan.polish = opts.polish;
        plan.fps = source.fps().max(1.0);
        if opts.mesh {
            plan.meshes = super::mesh::fit(path, size);
        }
        let mut ahead = ReadAhead::default();
        let plate = CleanPlate::build_cancellable(
            plan,
            path,
            opts.canvas,
            params.panogif_exposure.then_some(TransferFn::Bt709),
            cancelled,
            &mut |plate, step| {
                let viewer = progress.viewer();
                let scene = |state| Some(Scene::Canvas { image: Arc::new(plate.picture()), state });
                match step {
                    PlateStep::Landed(n) => viewer.offer(Stage::Panorama, STEADY, || {
                        scene(Painting::Landed { frame: n + lo, outline: plate.outline(n) })
                    }),
                    PlateStep::Cleaning { done, total } => viewer.insist(Stage::Panorama, STEADY, || {
                        scene(Painting::Cleaning { done, total })
                    }),
                    PlateStep::Cleaned => viewer.insist(Stage::Panorama, COMPARISON, || scene(Painting::Done)),
                }
            },
            |n| {
                if cancelled() {
                    return Err(());
                }
                progress.set(Stage::Panorama, n, hi - lo + 1);
                ahead.before(source, n + lo, hi + 1);
                let Some(pixels) = source.get_frame((n + lo) as isize) else {
                    return Ok(None);
                };
                #[cfg(feature = "ml")]
                let matte = mattes.get_mut(n).and_then(Option::take)
                    .or_else(|| matting.as_mut().and_then(|m| m.mask(&pixels)));
                #[cfg(not(feature = "ml"))]
                let matte = None;
                Ok(Some(PlateFrame { pixels, matte }))
            },
        )
        .ok()??;
        shot.plate = Some((plate_key, Arc::new(plate)));
    }
    if cancelled() {
        return None;
    }
    scratch.progress.reuse(&[Stage::Panorama]);
    let plate = &shot.plate.as_ref()?.1;
    if opts.follows_subject() && shot.subject.is_none() {
        let subject = search_subject(shot, &scratch.progress, source, opts, lo, cancelled)?;
        shot.subject = Some(subject);
    }
    let _ = plate;
    scratch.progress.reuse(&[Stage::Subject]);
    Some(())
}

fn search_subject(
    shot: &Shot,
    progress: &Progress,
    source: &impl FrameSource,
    opts: super::options::PanoOptions,
    lo: usize,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Option<Option<SubjectExtent>> {
    let plate = &shot.plate.as_ref()?.1;
    progress.enter(Stage::Subject);
    #[cfg(feature = "ml")]
    let mut matting = (opts.canvas != CanvasMode::Ml && super::options::ml_available(true))
        .then(|| solver::ml::Matting::new(&super::options::models_dir()?))
        .flatten();
    #[cfg(not(feature = "ml"))]
    let _ = opts;
    let subject = plate.find_subject(|n| {
        if cancelled() {
            return None;
        }
        let pixels = source.get_frame((n + lo) as isize)?;
        #[cfg(feature = "ml")]
        let matte = matting.as_mut().and_then(|m| m.mask(&pixels));
        #[cfg(not(feature = "ml"))]
        let matte = None;
        progress.advance(Stage::Subject);
        Some(PlateFrame { pixels, matte })
    });
    if cancelled() {
        return None;
    }
    Some(subject)
}

/// Draw one frame once everything is prepared, reusing the persistent canvas
/// buffer and updating only dirty rectangles when possible.
fn draw_ref<'a>(
    index: usize,
    params: &GuiParams,
    scratch: &'a mut PipelineScratch,
    current: &FrameBuffer,
    (lo, hi): (usize, usize),
) -> Option<(&'a FrameBuffer, u64, Option<&'a [OfxRectI]>)> {
    let opts = options(params);
    let shot = scratch.shot.as_mut()?;
    let path = shot.path.with_correction(opts.lens);
    let plate = &shot.plate.as_ref()?.1;
    let plan = &plate.plan;
    scratch.progress.enter(Stage::Rendering);
    let canvas = (plan.w, plan.h);
    let (area, crop) = match shot.subject.flatten().filter(|_| opts.follows_subject()) {
        _ if opts.crop.is_some() => (opts.crop?.on(canvas), SubjectCrop::Off),
        Some(subject) => {
            let area = subject.crop(opts.crop_room, canvas);
            let (w, h) = (area.width() as usize, area.height() as usize);
            (area, SubjectCrop::Cropped { w, h })
        }
        None => (
            whole(canvas),
            if opts.crop_subject { SubjectCrop::NotFound } else { SubjectCrop::Off },
        ),
    };
    let bg = match params.panogif_bg_mode {
        1 => [0.12, 0.12, 0.14, 1.0],
        2 => [0.; 4],
        _ => [0., 0., 0., 1.],
    };
    let show_live = params.panogif_show_live
        || matches!(
            opts.diagnostic,
            Diagnostic::ForegroundMatte | Diagnostic::SeamDiff
        );
    let live_view = show_live.then(|| current.view());
    let n = index - lo;
    let revealed = if opts.full_canvas || opts.trim_loop { hi - lo } else { n };
    let curr_live_rects = if show_live {
        plan.frames
            .get(n)
            .copied()
            .flatten()
            .map_or_else(FrameRects::default, |g| g.rects)
    } else {
        FrameRects::default()
    };
    let cache_key = CanvasCacheKey {
        area,
        bg: bg.map(f32::to_bits),
        live: opts.live,
        diagnostic: opts.diagnostic,
        show_live,
        lens: opts.lens,
    };

    let (out_w, out_h) = (area.width() as u32, area.height() as u32);
    let can_incremental = scratch.canvas_cache.as_ref().is_some_and(|cache| {
        Arc::ptr_eq(&cache.plate, plate)
            && cache.key == cache_key
            && opts.diagnostic != Diagnostic::Tracks
            && revealed >= cache.revealed
            && revealed - cache.revealed <= 8
    });

    scratch.canvas_serial = scratch.canvas_serial.wrapping_add(1).max(1);
    let next_serial = scratch.canvas_serial;

    if can_incremental {
        let cache = scratch.canvas_cache.as_mut().unwrap();
        let mut raw_dirty = Vec::with_capacity(8 + (revealed - cache.revealed) * 2);
        for &r in cache.live_rects.as_slice() {
            raw_dirty.push(Some(r));
        }
        for &r in curr_live_rects.as_slice() {
            raw_dirty.push(Some(r));
        }
        for r in (cache.revealed + 1)..=revealed {
            for &rect in plan.frame_rects(r) {
                raw_dirty.push(Some(rect));
            }
        }
        let dirty = merge_dirty_rects(&raw_dirty, area);
        let mut writer = cache.buffer.writer();
        writer.bounds = area;
        for &rect in &dirty {
            plate.render_region(
                &writer,
                rect,
                n,
                revealed,
                live_view.as_ref(),
                path,
                opts.live,
                opts.diagnostic,
                bg,
                1.,
            );
        }
        let local_dirty: Vec<OfxRectI> = dirty
            .into_iter()
            .map(|r| OfxRectI {
                x1: r.x1 - area.x1,
                y1: r.y1 - area.y1,
                x2: r.x2 - area.x1,
                y2: r.y2 - area.y1,
            })
            .collect();
        cache.revealed = revealed;
        cache.live_rects = curr_live_rects;
        cache.serial = next_serial;
        cache.last_dirty = Some(local_dirty);
    } else {
        let mut buffer = match scratch.canvas_cache.take() {
            Some(existing) if existing.buffer.width == out_w && existing.buffer.height == out_h => {
                existing.buffer
            }
            _ => FrameBuffer::new(out_w, out_h),
        };
        let mut writer = buffer.writer();
        writer.bounds = area;
        plate.render(
            &writer,
            n,
            revealed,
            live_view.as_ref(),
            path,
            opts.live,
            opts.diagnostic,
            bg,
            1.,
        );
        scratch.canvas_cache = Some(CanvasCache {
            plate: Arc::clone(plate),
            key: cache_key,
            revealed,
            live_rects: curr_live_rects,
            serial: next_serial,
            last_dirty: None,
            buffer,
        });
    }

    let good = path.inliers[n].len();
    let all = good + path.outliers[n].len();
    shot.stats = Some(PanogifStats {
        canvas_w: plan.w,
        canvas_h: plan.h,
        scale: plan.scale,
        anchor: shot.anchor as i64,
        unsupported: shot.unsupported,
        missing_pose: plan.frames[n].is_none(),
        projection: plan.projection,
        crop,
        subject: shot.subject.flatten(),
        subject_searched: shot.subject.is_some(),
        area,
        lens: path.lens.map(|lens| lens.corner_shift()),
        closure: path.closure,
        is_360: path.sweep >= 330_f64.to_radians(),
        wrapped_360: plan.wrapped_360,
        seam_degrees: plan.seam_degrees,
        turns: path.sweep / std::f64::consts::TAU,
        run_lo: lo as i64,
        run_hi: hi as i64,
        through: Some((lo + revealed) as i64),
        coverage: plate.coverage(revealed),
        memory_bytes: plan.w * plan.h * 20,
        tracking: (all > 0).then(|| {
            (
                path.residuals[n],
                good as f64 / all as f64,
                path.sweep.to_degrees(),
            )
        }),
    });
    scratch
        .canvas_cache
        .as_ref()
        .map(|c| (&c.buffer, c.serial, c.last_dirty.as_deref()))
}

#[cfg(test)]
mod tests {
    use super::super::options::{CropArea, PanoOptions};
    use super::super::pipeline::render_frame;
    use super::*;
    use std::cell::Cell;

    struct Still {
        frame: Arc<FrameBuffer>,
        reads: Cell<usize>,
        tracks: Cell<usize>,
    }

    impl FrameSource for Still {
        fn source_len(&self) -> usize {
            4
        }
        fn get_frame(&self, _: isize) -> Option<Arc<FrameBuffer>> {
            self.reads.set(self.reads.get() + 1);
            Some(self.frame.clone())
        }
        fn get_track_frame(&self, _: isize) -> Option<Arc<TrackFrame>> {
            self.tracks.set(self.tracks.get() + 1);
            Some(Arc::new(tracking_image(&self.frame)))
        }
    }

    #[test]
    fn scrubbing_and_overlay_changes_reuse_the_plate_and_camera_path() {
        let mut fb = FrameBuffer::new(160, 96);
        let mut seed = 7u32;
        for pixel in fb.data.as_chunks_mut::<4>().0 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let l = (seed >> 24) as u8;
            pixel.copy_from_slice(&[l, l, l, 255]);
        }
        let source = Still {
            frame: Arc::new(fb),
            reads: Cell::new(0),
            tracks: Cell::new(0),
        };
        let mut params = GuiParams::default();
        assert!(params.panogif);
        params.pano.solver = TrackSolver::KltRotationBa;
        params.pano.canvas = CanvasMode::Medoid;
        let mut scratch = PipelineScratch::default();
        let first = render_frame(3, &source, &params, &mut scratch).unwrap();
        assert_eq!(scratch.panogif_stats().unwrap().unsupported, 0);
        assert_eq!(source.tracks.get(), 4);
        let reads = source.reads.get();
        params.pano.diagnostic = Diagnostic::Tracks;
        let debug = render_frame(0, &source, &params, &mut scratch).unwrap();
        assert_ne!(first.data, debug.data);
        params.pano.diagnostic = Diagnostic::None;
        let repeat = render_frame(3, &source, &params, &mut scratch).unwrap();
        assert_eq!(first.data, repeat.data);
        assert_eq!(source.reads.get(), reads + 2);
        params.pano.full_canvas = true;
        render_frame(0, &source, &params, &mut scratch).unwrap();
        assert_eq!(scratch.panogif_stats().unwrap().through, Some(3));
        assert_eq!(source.reads.get(), reads + 3);
        assert!(!legacy(&GuiParams {
            pano: PanoOptions { full_canvas: true, ..PanoOptions::default() },
            ..GuiParams::default()
        }));
        params.pano.full_canvas = false;
        params.pano.canvas = CanvasMode::MotionMasked;
        render_frame(2, &source, &params, &mut scratch).unwrap();
        assert_eq!(source.reads.get(), reads + 8);
        assert_eq!(source.tracks.get(), 4);
    }

    /// A textured cylinder seen by a turning camera with barrel distortion.
    struct Barrel {
        tracks: Cell<usize>,
    }

    impl FrameSource for Barrel {
        fn source_len(&self) -> usize {
            40
        }
        fn get_frame(&self, i: isize) -> Option<Arc<FrameBuffer>> {
            const SIZE: (usize, usize) = (480, 270);
            let lens = solver::Lens::new(-0.25, SIZE);
            let mut fb = FrameBuffer::new(SIZE.0 as u32, SIZE.1 as u32);
            let turn = 0.022 * i as f64;
            let (sin, cos) = (0.08 * (turn * 7.0).sin()).sin_cos();
            // Blocks of random brightness, blended at their edges.
            let block = |x: i64, y: i64| {
                let h = (x.wrapping_mul(73_856_093) ^ y.wrapping_mul(19_349_663)).wrapping_mul(0x5bd1_e995);
                ((h >> 13) & 0xff) as f64
            };
            for (n, pixel) in fb.data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let (x, y) = ((n % SIZE.0) as f64 + 0.5, (n / SIZE.0) as f64 + 0.5);
                let p = lens.straighten(crate::math::v2(x, y));
                let (x, y) = ((p.x - 240.0) / 400.0, (p.y - 135.0) / 400.0);
                let (y, z) = (y * cos + sin, cos - y * sin);
                let u = 28.0 * (x.atan2(z) + turn) + 500.0;
                let v = 28.0 * y / x.hypot(z) + 500.0;
                let ramp = |t: f64| ((t.fract() - 0.5) * 8.0 + 0.5).clamp(0.0, 1.0);
                let (a, b, i, j) = (ramp(u), ramp(v), u as i64, v as i64);
                let row = |j| block(i, j) * (1.0 - a) + block(i + 1, j) * a;
                let l = (row(j) * (1.0 - b) + row(j + 1) * b) as u8;
                *pixel = [l, l, l, 255];
            }
            Some(Arc::new(fb))
        }
        fn get_track_frame(&self, i: isize) -> Option<Arc<TrackFrame>> {
            self.tracks.set(self.tracks.get() + 1);
            self.get_frame(i).map(|f| Arc::new(tracking_image(&f)))
        }
    }

    #[test]
    fn lens_correction_is_automatic_and_toggles_without_tracking_again() {
        let source = Barrel { tracks: Cell::new(0) };
        let mut params = GuiParams::default();
        params.pano.solver = TrackSolver::KltRotationBa;
        let mut scratch = PipelineScratch::default();
        let on = render_frame(20, &source, &params, &mut scratch).unwrap();
        let expected = solver::Lens::new(-0.25, (480, 270)).corner_shift();
        let shift = scratch.panogif_stats().unwrap().lens.expect("no lens found");
        assert!((shift - expected).abs() < 0.1 * expected, "{shift} {expected}");
        params.pano.lens = false;
        let off = render_frame(20, &source, &params, &mut scratch).unwrap();
        assert_eq!(scratch.panogif_stats().unwrap().lens, None);
        assert_ne!(on.data, off.data);
        params.pano.lens = true;
        assert_eq!(render_frame(20, &source, &params, &mut scratch).unwrap().data, on.data);
        assert_eq!(source.tracks.get(), 40);
    }

    /// A still scene that a red square crosses.
    struct Walk;

    impl FrameSource for Walk {
        fn source_len(&self) -> usize {
            8
        }
        fn get_frame(&self, i: isize) -> Option<Arc<FrameBuffer>> {
            let mut fb = FrameBuffer::new(160, 96);
            for (k, pixel) in fb.data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let (x, y) = (k % 160, k / 160);
                let l = (50 + (x / 8 * 37 + y / 8 * 53) % 90) as u8;
                let left = 30 + 8 * i as usize;
                let hit = (left..left + 12).contains(&x) && (40..60).contains(&y);
                *pixel = if hit { [230, 20, 20, 255] } else { [l, l, l, 255] };
            }
            Some(Arc::new(fb))
        }
        fn get_track_frame(&self, i: isize) -> Option<Arc<TrackFrame>> {
            self.get_frame(i).map(|f| Arc::new(tracking_image(&f)))
        }
    }

    #[test]
    fn a_loop_is_cut_from_the_shot_and_shows_the_whole_panorama() {
        let mut params = GuiParams::default();
        params.pano.solver = TrackSolver::KltRotationBa;
        params.pano.canvas = CanvasMode::Medoid;
        params.pano.trim_loop = true;
        assert!(!legacy(&GuiParams {
            pano: PanoOptions { trim_loop: true, ..PanoOptions::default() },
            ..GuiParams::default()
        }));
        let mut scratch = PipelineScratch::default();
        render_frame(0, &Walk, &params, &mut scratch).unwrap();
        assert_eq!(scratch.panogif_stats().unwrap().through, Some(7));
        *scratch.progress.viewer().record.lock().unwrap() = Some(Vec::new());
        let found = scratch.find_loop(&Walk, &params, 0..=7, 4.0, &|| false).unwrap();
        assert!(found.first < found.last && found.last <= 7, "{found:?}");
        let seen = scratch.progress.viewer().record.lock().unwrap().take().unwrap();
        let (last, compared) = seen.split_last().unwrap();
        // Each frame is shown as it will look, with the square in its place.
        assert_eq!(compared.len(), 8);
        for (n, picture) in compared.iter().enumerate() {
            let Scene::Finished { image, frame } = &picture.scene else { panic!("{picture:?}") };
            assert_eq!(*frame, n);
            let drawn = render_frame(n, &Walk, &params, &mut scratch).unwrap();
            assert_eq!((image.width, image.height), (drawn.width as usize, drawn.height as usize));
            let off = image.rgba.iter().zip(&drawn.data).filter(|(a, b)| a.abs_diff(**b) > 1).count();
            assert_eq!(off, 0, "frame {n}");
        }
        let Scene::Looped { ends, seam } = &last.scene else { panic!("{last:?}") };
        assert_eq!((ends.frames, *seam), ((found.first, found.last), found.seam));
        // The later end is the frame that would have come next.
        let next = render_frame(found.last + 1, &Walk, &params, &mut scratch).unwrap();
        assert_eq!(*ends.later, Grey::of_rgba(next.width as usize, next.height as usize, &next.data).unwrap());
        assert_eq!(scratch.find_loop(&Walk, &params, 0..=7, 4.0, &|| false), Some(found));
        params.panogif_show_live = false;
        let still = scratch.find_loop(&Walk, &params, 1..=6, 4.0, &|| false).unwrap();
        assert_eq!((still.first, still.last, still.seam), (1, 6, 0.0));
    }

    #[test]
    fn cropping_to_the_subject_shows_that_part_of_the_canvas() {
        let mut params = GuiParams::default();
        params.pano.solver = TrackSolver::KltRotationBa;
        params.pano.canvas = CanvasMode::Medoid;
        let mut scratch = PipelineScratch::default();
        let full = render_frame(5, &Walk, &params, &mut scratch).unwrap();
        assert_eq!(scratch.panogif_stats().unwrap().crop, SubjectCrop::Off);
        params.pano.crop_subject = true;
        let mut widths = Vec::new();
        for room in [0.0, 0.5, 50.0] {
            params.pano.crop_room = room;
            let cut = render_frame(5, &Walk, &params, &mut scratch).unwrap();
            let (w, h) = (cut.width as usize, cut.height as usize);
            assert_eq!(scratch.panogif_stats().unwrap().crop, SubjectCrop::Cropped { w, h });
            let extent = scratch.shot.as_ref().unwrap().subject.unwrap().unwrap();
            let area = extent.crop(room, (full.width as usize, full.height as usize));
            for y in 0..h {
                let from = ((y + area.y1 as usize) * full.width as usize + area.x1 as usize) * 4;
                assert_eq!(cut.data[y * w * 4..][..w * 4], full.data[from..][..w * 4]);
            }
            widths.push(w);
        }
        assert!(widths[0] < widths[1] && widths[1] < widths[2], "{widths:?}");
        assert_eq!(widths[2], full.width as usize);
    }

    #[test]
    fn find_subject_reuses_built_panorama_and_exposes_stats() {
        let mut params = GuiParams::default();
        params.pano.solver = TrackSolver::KltRotationBa;
        params.pano.canvas = CanvasMode::Medoid;
        let setup = Arc::<super::super::shared::SharedSetup>::default();
        let mut scratch = PipelineScratch::default();
        scratch.shared = Some(Arc::clone(&setup));
        let full = render_frame(5, &Walk, &params, &mut scratch).unwrap();
        let stats_before = scratch.panogif_stats().unwrap();
        assert!(!stats_before.subject_searched);
        assert!(stats_before.subject.is_none());

        let found = scratch.find_subject(&Walk, &params, &|| false).unwrap();
        assert!(found.is_some(), "expected moving subject on Walk");
        let stats_after = scratch.panogif_stats().unwrap();
        assert!(stats_after.subject_searched);
        assert_eq!(stats_after.subject, found);
        let canvas = (full.width as usize, full.height as usize);
        let tight = found.unwrap().tight_bounds(canvas);
        assert!(!tight.is_empty());
        assert!(found.unwrap().size() > 0.0);

        // Second scratch sharing setup reuses the cached subject without recomputing.
        let mut second = PipelineScratch::default();
        second.shared = Some(Arc::clone(&setup));
        render_frame(5, &Walk, &params, &mut second).unwrap();
        let stats_second = second.panogif_stats().unwrap();
        assert!(stats_second.subject_searched);
        assert_eq!(stats_second.subject, found);
    }

    #[test]
    fn cropping_by_hand_shows_that_part_of_the_canvas() {
        for solver in [TrackSolver::KltRotationBa, TrackSolver::AffineLk] {
            let mut params = GuiParams::default();
            params.pano.solver = solver;
            params.pano.full_canvas = true;
            let mut scratch = PipelineScratch::default();
            let full = render_frame(5, &Walk, &params, &mut scratch).unwrap();
            let canvas = (full.width as usize, full.height as usize);
            assert_eq!(scratch.panogif_stats().unwrap().area, whole(canvas));
            let area = OfxRectI { x1: 21, y1: 13, x2: 101, y2: 75 };
            params.pano.crop = CropArea::new(area, canvas);
            // The crop made by hand is the one that counts.
            params.pano.crop_subject = true;
            let cut = render_frame(5, &Walk, &params, &mut scratch).unwrap();
            assert_eq!((cut.width, cut.height), (80, 62));
            let stats = scratch.panogif_stats().unwrap();
            assert_eq!((stats.area, stats.crop, stats.canvas_w, stats.canvas_h), (area, SubjectCrop::Off, canvas.0, canvas.1));
            assert!(scratch.shot.as_ref().unwrap().subject.is_none(), "looked for a subject");
            for y in 0..62 {
                let from = ((y + 13) * canvas.0 + 21) * 4;
                assert!(cut.data[y * 320..][..320] == full.data[from..][..320], "row {y} with {solver:?}");
            }
            // It is no longer the progressive canvas of the original path.
            params.pano = PanoOptions { solver: TrackSolver::AffineLk, crop: params.pano.crop, ..PanoOptions::default() };
            assert!(!legacy(&params));
        }
    }

    #[test]
    fn a_loop_is_judged_by_the_part_that_is_shown() {
        let mut params = GuiParams::default();
        params.pano.solver = TrackSolver::KltRotationBa;
        params.pano.canvas = CanvasMode::Medoid;
        params.pano.trim_loop = true;
        let mut scratch = PipelineScratch::default();
        let full = render_frame(0, &Walk, &params, &mut scratch).unwrap();
        let canvas = (full.width as usize, full.height as usize);
        let seen = scratch.find_loop(&Walk, &params, 0..=7, 4.0, &|| false).unwrap();
        // The square that moves is further down.
        params.pano.crop = CropArea::new(OfxRectI { x1: 0, y1: 0, x2: canvas.0 as i32, y2: 30 }, canvas);
        render_frame(0, &Walk, &params, &mut scratch).unwrap();
        let hidden = scratch.find_loop(&Walk, &params, 0..=7, 4.0, &|| false).unwrap();
        assert!(hidden.seam < seen.seam * 0.5, "{hidden:?} against {seen:?}");
    }

    /// A camera that turns away and comes back, over a textured wall.
    struct Pan(Vec<Arc<FrameBuffer>>);

    impl Pan {
        fn new(frames: usize) -> Self {
            Self((0..frames).map(|n| {
                let turn = (n as f64 / (frames - 1) as f64 * std::f64::consts::PI).sin();
                let (left, top) = (turn * 150.0, turn * 14.0);
                let mut fb = FrameBuffer::new(240, 160);
                for (i, pixel) in fb.data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let (x, y) = ((i % 240) as f64 + left, (i / 240) as f64 + top);
                    let bricks = if (x / 23.0).floor() as i64 * 7 % 5 == (y / 17.0).floor() as i64 * 3 % 5 { 60.0 } else { 0.0 };
                    let l = 90.0 + bricks + 30.0 * (x * 0.21 + (y * 0.13).sin()).sin() + 25.0 * (y * 0.27 + x * 0.031).cos();
                    pixel.copy_from_slice(&[l as u8, (l * 0.9) as u8, (l * 0.7) as u8, 255]);
                }
                Arc::new(fb)
            }).collect())
        }
    }

    impl FrameSource for Pan {
        fn source_len(&self) -> usize {
            self.0.len()
        }
        fn get_frame(&self, n: isize) -> Option<Arc<FrameBuffer>> {
            self.0.get(usize::try_from(n).ok()?).cloned()
        }
    }

    /// Render one frame while something looks at the work all the time.
    fn watched(params: &GuiParams, source: &Pan) -> (FrameBuffer, PipelineScratch, Vec<Arc<crate::viewer::Picture>>) {
        let mut scratch = PipelineScratch::default();
        *scratch.progress.viewer().record.lock().unwrap() = Some(Vec::new());
        let frame = render_frame(source.0.len() / 2, source, params, &mut scratch).unwrap();
        let seen = scratch.progress.viewer().record.lock().unwrap().take().unwrap();
        (frame, scratch, seen)
    }

    /// Mean difference between the two tints where the frames overlap.
    fn mismatch(pair: &crate::viewer::Pair) -> f64 {
        let image = crate::viewer::overlay(pair, (0.5, 0.5), 1.0, (pair.later.width, pair.later.height));
        let both: Vec<_> = image.rgba.as_chunks::<4>().0.iter().filter(|p| p[0] != p[1] || p[1] != p[2]).collect();
        both.iter().map(|p| f64::from(p[0].abs_diff(p[2]))).sum::<f64>() / both.len().max(1) as f64
    }

    /// The frames line up with the given warp, and not with the opposite one.
    fn assert_lined_up(pair: &crate::viewer::Pair) {
        let wrong = crate::viewer::Pair { warp: pair.warp.inverse(), ..pair.clone() };
        let (right, wrong) = (mismatch(pair), mismatch(&wrong));
        assert!(right < 12.0, "{:?} differ by {right}", pair.frames);
        let moved = pair.warp.m[0][2].abs() * pair.later.width as f64;
        assert!(moved < 2.0 || right * 2.0 < wrong, "{:?}: {right} against {wrong}", pair.frames);
    }

    #[test]
    fn watching_shows_the_real_work_and_changes_nothing() {
        let source = Pan::new(60);
        let mut params = GuiParams { panogif: true, ..GuiParams::default() };
        params.pano.solver = TrackSolver::KltRotationBa;
        params.pano.canvas = CanvasMode::Medoid;
        let alone = render_frame(30, &source, &params, &mut PipelineScratch::default()).unwrap();
        let (frame, scratch, seen) = watched(&params, &source);
        assert_eq!((frame.width, frame.height), (alone.width, alone.height));
        assert!(frame.data == alone.data, "watching changed the result");

        for stage in [Stage::Tracking, Stage::Revisits, Stage::Optimizing, Stage::Panorama] {
            assert!(seen.iter().any(|p| p.stage == stage), "nothing to see of {stage:?}");
        }
        assert!(seen.iter().all(|p| p.clip == 60));
        let mut solved = None;
        for picture in &seen {
            match &picture.scene {
                Scene::Tracked { marks, .. } => {
                    assert!(marks.len() > 10);
                    assert!(marks.iter().filter(|m| m.used).count() * 10 > marks.len() * 8);
                    assert!(marks.iter().all(|m| m.trail.iter().all(|p| (0.0..=1.0).contains(&p.0) && (0.0..=1.0).contains(&p.1))));
                }
                Scene::Matched(matched) => {
                    assert_lined_up(&matched.pair);
                    assert!(matched.agree.0 >= 8 && matched.agree.0 <= matched.agree.1, "{:?}", matched.agree);
                    let used: Vec<_> = matched.joins.iter().filter(|join| join.used).collect();
                    assert!((4..=40).contains(&used.len()), "{} lines", used.len());
                    for join in used {
                        let (x, y) = matched.pair.place(join.earlier).unwrap();
                        assert!((x - join.later.0).hypot(y - join.later.1) < 0.02, "{join:?} ends at {x} {y}");
                    }
                }
                Scene::Solving(solving) => solved = Some(solving),
                Scene::Canvas { state: Painting::Landed { outline, .. }, .. } => {
                    assert!(outline.iter().all(|p| (-0.02..1.02).contains(&p.0) && (-0.02..1.02).contains(&p.1)), "{outline:?}");
                }
                _ => {}
            }
        }
        let solved = solved.unwrap();
        let close = solved.pair.as_ref().expect("a pair worth showing");
        assert!(close.gap.1 <= close.gap.0 + 0.1 && close.gap.1 < 1.0, "{:?}", close.gap);
        assert_lined_up(&close.pair);
        assert!(solved.now.iter().all(Option::is_some));
        let last = seen.last().unwrap();
        let Scene::Canvas { image, state: Painting::Done } = &last.scene else { panic!("ended on {last:?}") };
        assert_eq!(**image, scratch.shot.as_ref().unwrap().plate.as_ref().unwrap().1.picture());
    }

    #[test]
    fn the_affine_tracker_shows_frames_lining_up_in_both_directions() {
        let source = Pan::new(40);
        let mut params = GuiParams { panogif: true, ..GuiParams::default() };
        params.pano.solver = TrackSolver::AffineLk;
        // Rendering starts in the middle, so tracking goes back and then forward.
        let (_, _, seen) = watched(&params, &source);
        let pairs: Vec<_> = seen.iter().filter_map(|p| match &p.scene {
            Scene::Aligned(pair) => Some(pair),
            _ => None,
        }).collect();
        assert!(!pairs.is_empty());
        for pair in pairs {
            assert_eq!(pair.frames.1, pair.frames.0 + 1);
            assert_lined_up(pair);
        }
    }

    #[test]
    fn dirty_rect_cache_matches_fresh_full_renders_byte_for_byte() {
        let configs = [
            (false, true, LiveCompositeMode::FullBox, Diagnostic::None),
            (true, true, LiveCompositeMode::FullBox, Diagnostic::None),
            (false, false, LiveCompositeMode::FullBox, Diagnostic::None),
            (true, false, LiveCompositeMode::FullBox, Diagnostic::None),
            (false, true, LiveCompositeMode::FeatheredBox, Diagnostic::None),
            (true, true, LiveCompositeMode::SubjectCutout, Diagnostic::None),
            (false, true, LiveCompositeMode::FullBox, Diagnostic::Tracks),
        ];
        for (full_canvas, show_live, live, diagnostic) in configs {
            let mut params = GuiParams::default();
            params.pano.solver = TrackSolver::KltRotationBa;
            params.pano.canvas = CanvasMode::Medoid;
            params.pano.full_canvas = full_canvas;
            params.panogif_show_live = show_live;
            params.pano.live = live;
            params.pano.diagnostic = diagnostic;

            let mut cached = PipelineScratch::default();
            let mut reference = PipelineScratch::default();
            for frame_idx in 0..Walk.source_len() {
                let got = render_frame(frame_idx, &Walk, &params, &mut cached).unwrap();
                // Drop cached canvas buffer on reference to force a full redraw every frame.
                reference.canvas_cache = None;
                let want = render_frame(frame_idx, &Walk, &params, &mut reference).unwrap();
                assert_eq!(
                    (got.width, got.height),
                    (want.width, want.height),
                    "dims mismatch frame {frame_idx} ({full_canvas}, {show_live}, {live:?}, {diagnostic:?})"
                );
                assert!(
                    got.data == want.data,
                    "pixel mismatch frame {frame_idx} ({full_canvas}, {show_live}, {live:?}, {diagnostic:?})"
                );
            }
        }
    }

    /// Fails to see the old plate once the first frame of the next one is read.
    struct Watched {
        still: Still,
        old: std::cell::RefCell<std::sync::Weak<CleanPlate>>,
        alive: Cell<bool>,
    }

    impl FrameSource for Watched {
        fn source_len(&self) -> usize {
            self.still.source_len()
        }
        fn get_frame(&self, i: isize) -> Option<Arc<FrameBuffer>> {
            self.alive.set(self.old.borrow().upgrade().is_some());
            self.still.get_frame(i)
        }
        fn get_track_frame(&self, i: isize) -> Option<Arc<TrackFrame>> {
            self.still.get_track_frame(i)
        }
    }

    #[test]
    fn the_old_plate_is_gone_before_the_next_one_is_built() {
        let mut fb = FrameBuffer::new(160, 96);
        for (i, pixel) in fb.data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let l = (i as u32).wrapping_mul(2654435761).to_be_bytes()[0];
            *pixel = [l, l, l, 255];
        }
        let still = Still { frame: Arc::new(fb), reads: Cell::new(0), tracks: Cell::new(0) };
        let source = Watched { still, old: Default::default(), alive: Cell::new(false) };
        let mut params = GuiParams::default();
        params.pano.solver = TrackSolver::KltRotationBa;
        params.pano.canvas = CanvasMode::Medoid;
        let mut scratch = PipelineScratch::default();
        render_frame(0, &source, &params, &mut scratch).unwrap();
        *source.old.borrow_mut() = Arc::downgrade(&scratch.shot.as_ref().unwrap().plate.as_ref().unwrap().1);
        params.pano.canvas = CanvasMode::FirstWriter;
        render_frame(0, &source, &params, &mut scratch).unwrap();
        assert!(!source.alive.get());
    }

    #[test]
    fn dirty_rect_cache_handles_multi_frame_reveal_steps() {
        let mut params = GuiParams::default();
        params.pano.solver = TrackSolver::KltRotationBa;
        params.pano.canvas = CanvasMode::Medoid;
        params.pano.full_canvas = false;
        params.panogif_show_live = true;
        params.pano.live = LiveCompositeMode::FullBox;

        for step in [2usize, 3] {
            let mut cached = PipelineScratch::default();
            let mut reference = PipelineScratch::default();
            let mut prev_serial = 0u64;
            for frame_idx in (0..Walk.source_len()).step_by(step) {
                let got = super::super::pipeline::render_frame_ref(
                    frame_idx,
                    &Walk,
                    &params,
                    &mut cached,
                    None,
                )
                .unwrap();
                let serial = got.serial().unwrap();
                assert!(serial > prev_serial);
                if frame_idx > 0 {
                    assert!(
                        got.dirty().is_some(),
                        "expected incremental dirty rects at frame {frame_idx} (step {step})"
                    );
                } else {
                    assert!(got.dirty().is_none());
                }
                prev_serial = serial;

                reference.canvas_cache = None;
                let want = render_frame(frame_idx, &Walk, &params, &mut reference).unwrap();
                assert_eq!(got.data, want.data, "frame {frame_idx} step {step}");
            }
        }
    }
}
