//! Cached whole-shot tracking and rendering for Panogif.
use super::pipeline::{
    FrameBuffer, FrameSource, GuiParams, PanogifStats, PipelineScratch, SubjectCrop, TrackFrame,
};
use crate::math::Mat3;
use crate::panogif::{
    CanvasMode, CleanPlate, Diagnostic, LiveCompositeMode, LoopTrim, PlateFrame, ProjectedPlan,
    Projection, SubjectExtent, PANOGIF_BUDGET_CELLS,
};
use crate::ofx::OfxRectI;
use crate::params::MotionMode;
use crate::photometric::TransferFn;
use crate::progress::Stage;
use crate::solver::{self, CameraPath, TrackSolver};
use crate::tracking::TrackModel;
use std::ops::RangeInclusive;
use std::sync::Arc;

#[derive(PartialEq)]
struct SolveKey {
    size: (usize, usize),
    len: usize,
    solver: TrackSolver,
    affine: Option<(MotionMode, TrackModel, usize, usize)>,
}

#[derive(PartialEq)]
struct PlateKey {
    projection: Projection,
    canvas: CanvasMode,
    exposure: bool,
    mesh: bool,
    corrected: bool,
    polish: bool,
}

/// Room around the subject in which a cropped shot is compared. Fixed, so that
/// adjusting the crop does not repeat the search.
const LOOP_ROOM: f32 = 0.25;

#[derive(PartialEq)]
struct TrimKey {
    live: LiveCompositeMode,
    show_live: bool,
    crop: bool,
    range: (usize, usize),
}

pub(super) struct Shot {
    key: SolveKey,
    path: CameraPath,
    plate: Option<(PlateKey, CleanPlate)>,
    /// Where the subject goes on `plate`, once a crop has asked for it.
    subject: Option<Option<SubjectExtent>>,
    /// The loop last found on `plate`.
    trim: Option<(TrimKey, Option<LoopTrim>)>,
    unsupported: usize,
    anchor: usize,
    pub stats: Option<PanogifStats>,
}

pub(super) fn legacy(p: &GuiParams) -> bool {
    p.pano.solver == TrackSolver::AffineLk
        && !p.pano.polish
        && p.pano.canvas == CanvasMode::FirstWriter
        && !p.pano.full_canvas
        && !p.pano.crop_subject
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
        let lo = shot.stats.as_ref()?.run_lo as usize;
        let plate = &shot.plate.as_ref()?.1;
        let from = (*range.start()).max(lo) - lo;
        let to = (*range.end()).checked_sub(lo)?.min(plate.plan.frames.len() - 1);
        if from > to {
            return None;
        }
        // Without the live frame the output is one still picture.
        if !params.panogif_show_live {
            return Some(LoopTrim { first: from + lo, last: to + lo, seam: 0.0 });
        }
        let subject = shot.subject.flatten().filter(|_| params.pano.crop_subject);
        let key = TrimKey {
            live: params.pano.live,
            show_live: params.panogif_show_live,
            crop: subject.is_some(),
            range: (from, to),
        };
        if let Some((_, found)) = shot.trim.as_ref().filter(|t| t.0 == key) {
            self.progress.reuse(&[Stage::Looping]);
            return *found;
        }
        let area = subject.map_or_else(
            || OfxRectI { x1: 0, y1: 0, x2: plate.plan.w as i32, y2: plate.plan.h as i32 },
            |s| s.crop(LOOP_ROOM, (plate.plan.w, plate.plan.h)),
        );
        let progress = &self.progress;
        progress.enter(Stage::Looping);
        let found = plate
            .find_loop(
                shot.path.with_correction(params.pano.lens),
                area,
                params.pano.live,
                fps,
                from..=to,
                |n| {
                    progress.advance(Stage::Looping);
                    source.get_frame((n + lo) as isize)
                },
                cancelled,
            )
            .map(|t| LoopTrim { first: t.first + lo, last: t.last + lo, ..t });
        if cancelled() {
            return None;
        }
        shot.trim = Some((key, found));
        found
    }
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

pub(super) fn render(
    index: usize,
    source: &impl FrameSource,
    params: &GuiParams,
    scratch: &mut PipelineScratch,
    current: &FrameBuffer,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Option<FrameBuffer> {
    let size = (current.width as usize, current.height as usize);
    let mut opts = params.pano;
    if opts.solver == TrackSolver::AffineLk {
        opts.mesh = false;
        opts.projection = Projection::Planar;
    }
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
    let key = SolveKey {
        size,
        len,
        solver: opts.solver,
        affine,
    };
    if !scratch.shot.as_ref().is_some_and(|s| s.key == key) {
        scratch.shot = None;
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
            for i in 0..len {
                if cancelled() {
                    return None;
                }
                scratch.progress.set(Stage::Reading, i, len);
                frames.push(source.get_track_frame(i as isize).or_else(|| {
                    source
                        .get_frame(i as isize)
                        .map(|f| Arc::new(tracking_image(&f)))
                }));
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
            key,
            path,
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
    let path = shot.path.with_correction(opts.lens);
    let plate_key = PlateKey {
        projection: opts.projection,
        canvas: opts.canvas,
        exposure: params.panogif_exposure,
        mesh: opts.mesh,
        corrected: path.lens.is_some(),
        polish: opts.polish,
    };
    if !shot.plate.as_ref().is_some_and(|p| p.0 == plate_key) {
        shot.plate = None;
        shot.subject = None;
        shot.trim = None;
        let progress = &scratch.progress;
        progress.set(Stage::Panorama, 0, hi - lo + 1);
        let build_plan = if opts.mesh {
            ProjectedPlan::with_mesh_padding
        } else {
            ProjectedPlan::new
        };
        let mut plan = build_plan(path, current.rect(), opts.projection, PANOGIF_BUDGET_CELLS)?;
        shot.unsupported = plan.frames.iter().filter(|frame| frame.is_none()).count();
        shot.anchor = lo + path.to_anchor.iter().position(Option::is_some)?;
        plan.polish = opts.polish;
        if opts.mesh {
            plan.meshes = super::mesh::fit(path, size);
        }
        #[cfg(feature = "ml")]
        let mut matting = (opts.canvas == CanvasMode::Ml)
            .then(|| solver::ml::Matting::new(&super::options::models_dir()?))
            .flatten();
        let plate = CleanPlate::build_cancellable(
            plan,
            path,
            opts.canvas,
            params.panogif_exposure.then_some(TransferFn::Bt709),
            cancelled,
            |n| {
                if cancelled() {
                    return Err(());
                }
                progress.set(Stage::Panorama, n, hi - lo + 1);
                let Some(pixels) = source.get_frame((n + lo) as isize) else {
                    return Ok(None);
                };
                #[cfg(feature = "ml")]
                let matte = matting.as_mut().and_then(|m| m.mask(&pixels));
                #[cfg(not(feature = "ml"))]
                let matte = None;
                Ok(Some(PlateFrame { pixels, matte }))
            },
        )
        .ok()??;
        shot.plate = Some((plate_key, plate));
    }
    if cancelled() {
        return None;
    }
    scratch.progress.reuse(&[Stage::Panorama]);
    let plate = &shot.plate.as_ref()?.1;
    let plan = &plate.plan;
    if opts.crop_subject && shot.subject.is_none() {
        let progress = &scratch.progress;
        progress.enter(Stage::Subject);
        #[cfg(feature = "ml")]
        let mut matting = (opts.canvas != CanvasMode::Ml && super::options::ml_available(true))
            .then(|| solver::ml::Matting::new(&super::options::models_dir()?))
            .flatten();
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
        shot.subject = Some(subject);
    }
    scratch.progress.reuse(&[Stage::Subject]);
    scratch.progress.enter(Stage::Rendering);
    let (area, crop) = match shot.subject.flatten().filter(|_| opts.crop_subject) {
        Some(subject) => {
            let area = subject.crop(opts.crop_room, (plan.w, plan.h));
            let (w, h) = (area.width() as usize, area.height() as usize);
            (area, SubjectCrop::Cropped { w, h })
        }
        None => (
            OfxRectI { x1: 0, y1: 0, x2: plan.w as i32, y2: plan.h as i32 },
            if opts.crop_subject { SubjectCrop::NotFound } else { SubjectCrop::Off },
        ),
    };
    let mut dst = FrameBuffer::new(area.width() as u32, area.height() as u32);
    // The plate draws the part of the canvas that the destination covers.
    let mut writer = dst.writer();
    writer.bounds = area;
    let bg = match params.panogif_bg_mode {
        1 => [0.12, 0.12, 0.14, 1.0],
        2 => [0.; 4],
        _ => [0., 0., 0., 1.],
    };
    let n = index - lo;
    let revealed = if opts.full_canvas || opts.trim_loop { hi - lo } else { n };
    plate.render(
        &writer,
        n,
        revealed,
        (params.panogif_show_live
            || matches!(
                opts.diagnostic,
                Diagnostic::ForegroundMatte | Diagnostic::SeamDiff
            ))
        .then_some(&current.view()),
        path,
        opts.live,
        opts.diagnostic,
        bg,
        1.,
    );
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
        lens: path.lens.map(|lens| lens.corner_shift()),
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
    Some(dst)
}

#[cfg(test)]
mod tests {
    use super::super::options::PanoOptions;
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
        for pixel in fb.data.chunks_exact_mut(4) {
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
        let found = scratch.find_loop(&Walk, &params, 0..=7, 4.0, &|| false).unwrap();
        assert!(found.first < found.last && found.last <= 7, "{found:?}");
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
}
