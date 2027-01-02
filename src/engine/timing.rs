use crate::params::MotionMode;
use crate::progress::{PhasePlan, Stage};
use crate::solver::TrackSolver;

use super::export::ExportFormat;
use super::pipeline::GuiParams;
use super::sequence::MediaSequence;
use super::video::{cached_frame_budget, VideoMetadata};
use crate::panogif::CanvasMode;

/// What decides how long a source takes, apart from what is in the picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Workload {
    pub frames: usize,
    /// Area of a frame, where 1280 × 720 is 1.
    pub pixels: f64,
    /// Every decoded frame fits in memory, so rendering reads none again.
    cached: bool,
    is_video: bool,
}

impl Workload {
    pub fn of(source: &MediaSequence) -> Self {
        Self {
            is_video: matches!(source, MediaSequence::Video(_)),
            ..Self::new(source.frame_count(), source.width(), source.height())
        }
    }

    /// Unpacking repeats frames to reach a steady rate, so a clip with a varying
    /// one becomes longer than its container says.
    pub fn of_video(video: &VideoMetadata) -> Self {
        let steady = (video.duration_secs * f64::from(video.fps)).round() as usize;
        Self::new(video.frame_count.max(steady), video.width, video.height)
    }

    fn new(frames: usize, width: u32, height: u32) -> Self {
        Self {
            frames,
            pixels: (f64::from(width) * f64::from(height) / 921_600.0).max(0.1),
            cached: frames <= cached_frame_budget(width, height),
            is_video: true,
        }
    }
}

/// A phase that costs `fixed` seconds, and `each` for every unit.
fn phase(stage: Stage, units: usize, fixed: f64, each: f64) -> PhasePlan {
    PhasePlan::new(stage, units, fixed / units.max(1) as f64 + each)
}

pub fn plan_seconds(phase: &PhasePlan) -> f64 {
    phase.total.max(1) as f64 * phase.seconds_per_unit
}

/// Seconds to unpack one frame.
pub fn unpack_seconds(pixels: f64) -> f64 {
    0.0008 + 0.0018 * pixels
}

/// Everything a batch does to one video, from unpacking to the finished file.
pub fn video_plan(params: &GuiParams, format: ExportFormat, work: &Workload) -> Vec<PhasePlan> {
    let mut plan = vec![phase(Stage::Decoding, work.frames, 0.35, unpack_seconds(work.pixels))];
    plan.extend(render_phases(params, work, 0, work.frames));
    plan.extend(export_phases(params, format, work, work.frames));
    plan
}

pub fn export_phases(params: &GuiParams, format: ExportFormat, work: &Workload, frames: usize) -> Vec<PhasePlan> {
    // A panorama is typically three times the size of the frames it is made of.
    let canvas = if params.panogif { 3.0 * work.pixels } else { work.pixels };
    // GIF and WebP frames are encoded side by side.
    let encoders = (std::thread::available_parallelism().map_or(1, usize::from) as f64 / 2.0).clamp(1.0, 8.0);
    let write = match format {
        ExportFormat::Mp4H264 => 0.0010,
        ExportFormat::Gif => 0.0003 + 0.006 / encoders,
        ExportFormat::Webp => 0.011 / encoders,
        ExportFormat::Mp4H265 => 0.0018,
        ExportFormat::Mp4Av1 => 0.0020,
        ExportFormat::MovProRes => 0.0013,
        ExportFormat::PngSequence => 0.0054,
        ExportFormat::JpegSequence | ExportFormat::TiffSequence => 0.0050,
    };
    let mut plan = vec![phase(Stage::Writing, frames, 0.0, write * canvas)];
    if format.is_video() {
        plan.push(match format {
            ExportFormat::Gif => phase(Stage::Finalizing, 0, 0.05 + 0.02 * canvas, 0.0),
            ExportFormat::Webp => phase(Stage::Finalizing, 0, 0.1 + 0.25 * canvas, 0.0),
            ExportFormat::Mp4Av1 => phase(Stage::Finalizing, 0, 0.20 + 0.09 * canvas, 0.0),
            _ => phase(Stage::Finalizing, 0, 0.15 + 0.07 * canvas, 0.0),
        });
    }
    plan
}

/// Seeds from the timing benchmark in `docs/progress-timing.md`. Tracking uses
/// a reduced image, while projection, rendering and export scale with pixels.
pub fn render_plan(
    params: &GuiParams,
    source: &MediaSequence,
    first_frame: usize,
    output_frames: usize,
) -> Vec<PhasePlan> {
    render_phases(params, &Workload::of(source), first_frame, output_frames)
}

fn render_phases(
    params: &GuiParams,
    work: &Workload,
    first_frame: usize,
    output_frames: usize,
) -> Vec<PhasePlan> {
    let source_frames = work.frames;
    let pixels = work.pixels;
    let mut plan = Vec::new();
    let mut render_seconds = 0.025;
    if params.panogif {
        let solver = params.pano.solver;
        let projected = !super::projected::legacy(params);
        if solver != TrackSolver::AffineLk {
            let (tracking, revisits, stride, optimizing) = match solver {
                TrackSolver::AdaptiveBa => (0.010, 0.080, 9, 0.005),
                TrackSolver::KltRotationBa => (0.006, 0.045, 11, 0.004),
                TrackSolver::DisKeyframeBa => (0.045, 0.270, 5, 0.005),
                TrackSolver::SiftRotationBa => (0.043, 0.050, 15, 0.0017),
                TrackSolver::SuperPointLightGlueBa => (0.006, 0.070, 9, 0.005),
                TrackSolver::AffineLk => unreachable!(),
            };
            let reading = if work.is_video { 0.0002 } else { 0.006 * pixels };
            // The models load after the last frame is read.
            let models = if matches!(solver, TrackSolver::SuperPointLightGlueBa | TrackSolver::AdaptiveBa)
                && super::options::ml_available(false)
            {
                0.45
            } else {
                0.0
            };
            plan.extend([
                phase(Stage::Reading, source_frames, models, reading),
                PhasePlan::new(Stage::Tracking, source_frames, tracking),
                PhasePlan::new(Stage::Revisits, source_frames.div_ceil(stride), revisits),
                PhasePlan::new(
                    Stage::Optimizing,
                    crate::solver::OPTIMIZATION_STEPS,
                    optimizing * source_frames as f64 / crate::solver::OPTIMIZATION_STEPS as f64,
                ),
            ]);
        } else {
            if params.motion_mode != MotionMode::Analytic {
                plan.push(PhasePlan::new(
                    Stage::Tracking,
                    source_frames.saturating_sub(1),
                    0.012,
                ));
            }
            if !projected && params.panogif_exposure {
                plan.push(PhasePlan::new(
                    Stage::Exposure,
                    source_frames.saturating_sub(1),
                    0.0018 * pixels,
                ));
            }
        }
        let background_frames = if projected {
            source_frames
        } else {
            first_frame + 1
        };
        let background_seconds = match params.pano.canvas {
            _ if !projected => 0.010 * pixels,
            CanvasMode::Ml => 0.0100 + 0.0074 * pixels,
            _ => 0.0015 + 0.0060 * pixels,
        };
        plan.push(PhasePlan::new(Stage::Panorama, background_frames, background_seconds));
        if projected && params.pano.follows_subject() {
            let samples = source_frames.min(crate::panogif::SUBJECT_SAMPLES);
            plan.push(PhasePlan::new(Stage::Subject, samples, 0.010 * pixels));
        }
        if params.pano.trim_loop {
            plan.push(PhasePlan::new(Stage::Looping, source_frames, 0.004 * pixels));
        }
        if projected {
            render_seconds = if work.cached { 0.0055 } else { 0.0125 };
        }
    }
    plan.push(PhasePlan::new(
        Stage::Rendering,
        output_frames,
        render_seconds * pixels,
    ));
    plan
}

pub fn megapixel_ratio(source: &MediaSequence) -> f64 {
    Workload::of(source).pixels
}

pub fn preview_compression_plan(params: &GuiParams, frames: usize) -> PhasePlan {
    let seconds = if params.panogif { 0.0025 } else { 0.005 };
    PhasePlan::new(Stage::Compressing, frames, seconds)
}
