use crate::params::MotionMode;
use crate::progress::{PhasePlan, Stage};
use crate::solver::TrackSolver;

use super::pipeline::GuiParams;
use super::sequence::MediaSequence;

/// Cold-run seeds from the release timing benchmark. The tracking solve uses
/// a reduced image, while projection, rendering and export scale with pixels.
pub fn render_plan(
    params: &GuiParams,
    source: &MediaSequence,
    first_frame: usize,
    output_frames: usize,
) -> Vec<PhasePlan> {
    let source_frames = source.frame_count();
    let pixels = megapixel_ratio(source);
    let mut plan = Vec::new();
    let mut render_seconds = 0.025;
    if params.panogif {
        let solver = params.pano.solver;
        let projected = !super::projected::legacy(params);
        if solver != TrackSolver::AffineLk {
            let (tracking, revisits, stride) = match solver {
                TrackSolver::KltRotationBa => (0.0045, 0.035, 8),
                TrackSolver::DisKeyframeBa => (0.030, 0.090, 5),
                TrackSolver::SiftRotationBa => (0.040, 0.004, 15),
                TrackSolver::SuperPointLightGlueBa => (0.080, 0.160, 8),
                TrackSolver::AffineLk => unreachable!(),
            };
            let reading = match source {
                MediaSequence::Video(_) => 0.0007,
                _ => 0.006 * pixels,
            };
            plan.extend([
                PhasePlan::new(Stage::Reading, source_frames, reading),
                PhasePlan::new(Stage::Tracking, source_frames, tracking),
                PhasePlan::new(Stage::Revisits, source_frames.div_ceil(stride), revisits),
                PhasePlan::new(
                    Stage::Optimizing,
                    crate::solver::OPTIMIZATION_STEPS,
                    0.0006 * source_frames as f64 / crate::solver::OPTIMIZATION_STEPS as f64,
                ),
            ]);
        } else {
            if params.motion_mode != MotionMode::Analytic {
                plan.push(PhasePlan::new(
                    Stage::Tracking,
                    source_frames.saturating_sub(1),
                    0.007,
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
        let background_seconds = if projected { 0.0015 } else { 0.010 };
        plan.push(PhasePlan::new(
            Stage::Panorama,
            background_frames,
            background_seconds * pixels,
        ));
        if projected && params.pano.crop_subject {
            let samples = source_frames.min(crate::panogif::SUBJECT_SAMPLES);
            plan.push(PhasePlan::new(Stage::Subject, samples, 0.010 * pixels));
        }
        if params.pano.trim_loop {
            plan.push(PhasePlan::new(Stage::Looping, source_frames, 0.004 * pixels));
        }
        if projected {
            render_seconds = 0.0025;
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
    (f64::from(source.width()) * f64::from(source.height()) / 921_600.0).max(0.1)
}

pub fn preview_compression_plan(params: &GuiParams, frames: usize) -> PhasePlan {
    let seconds = if params.panogif { 0.0025 } else { 0.005 };
    PhasePlan::new(Stage::Compressing, frames, seconds)
}
