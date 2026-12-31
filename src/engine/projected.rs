//! Cached whole-shot tracking and rendering for Panogif.
use super::pipeline::{
    FrameBuffer, FrameSource, GuiParams, PanogifStats, PipelineScratch, TrackFrame,
};
use crate::math::Mat3;
use crate::panogif::{
    CanvasMode, CleanPlate, Diagnostic, LiveCompositeMode, PlateFrame, ProjectedPlan, Projection,
    PANOGIF_BUDGET_CELLS,
};
use crate::params::MotionMode;
use crate::photometric::TransferFn;
use crate::progress::Stage;
use crate::solver::{self, CameraPath, TrackSolver};
use crate::tracking::TrackModel;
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
    polish: bool,
}

pub(super) struct Shot {
    key: SolveKey,
    path: CameraPath,
    plate: Option<(PlateKey, CleanPlate)>,
    unsupported: usize,
    anchor: usize,
    pub stats: Option<PanogifStats>,
}

pub(super) fn legacy(p: &GuiParams) -> bool {
    p.pano.solver == TrackSolver::AffineLk
        && !p.pano.polish
        && p.pano.canvas == CanvasMode::FirstWriter
        && !p.pano.full_canvas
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
            unsupported: 0,
            anchor: lo,
            stats: None,
        });
    }
    // The path is solved, whether just now or by an earlier render.
    scratch.progress.reuse(&[Stage::Reading, Stage::Tracking, Stage::Revisits, Stage::Optimizing]);
    let shot = scratch.shot.as_mut()?;
    let path = &shot.path;
    let plate_key = PlateKey {
        projection: opts.projection,
        canvas: opts.canvas,
        exposure: params.panogif_exposure,
        mesh: opts.mesh,
        polish: opts.polish,
    };
    if !shot.plate.as_ref().is_some_and(|p| p.0 == plate_key) {
        shot.plate = None;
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
    scratch.progress.enter(Stage::Rendering);
    let mut dst = FrameBuffer::new(plan.w as u32, plan.h as u32);
    let bg = match params.panogif_bg_mode {
        1 => [0.12, 0.12, 0.14, 1.0],
        2 => [0.; 4],
        _ => [0., 0., 0., 1.],
    };
    let n = index - lo;
    let revealed = if opts.full_canvas { hi - lo } else { n };
    plate.render(
        &dst.writer(),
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
}
