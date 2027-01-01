//! Panogif options shared by preview, export and the command line.
use crate::panogif::{CanvasMode, Diagnostic, LiveCompositeMode, Projection};
use crate::solver::TrackSolver;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PanoOptions {
    pub solver: TrackSolver,
    pub projection: Projection,
    pub canvas: CanvasMode,
    /// Show the finished canvas on every frame instead of revealing it.
    pub full_canvas: bool,
    pub live: LiveCompositeMode,
    pub diagnostic: Diagnostic,
    pub mesh: bool,
    /// Correct lens distortion in shots that show it clearly.
    pub lens: bool,
    pub polish: bool,
    /// Show only the part of the canvas the subject passes through.
    pub crop_subject: bool,
    /// Space around the subject when cropping, as a multiple of its size.
    pub crop_room: f32,
    /// Cut the shot to the frames that loop best. The whole panorama shows
    /// throughout, or what a later frame revealed would vanish at the jump.
    pub trim_loop: bool,
}

impl Default for PanoOptions {
    fn default() -> Self {
        Self {
            solver: TrackSolver::AffineLk,
            projection: Projection::Auto,
            canvas: CanvasMode::FirstWriter,
            full_canvas: false,
            live: LiveCompositeMode::FullBox,
            diagnostic: Diagnostic::None,
            mesh: false,
            lens: true,
            polish: false,
            crop_subject: false,
            crop_room: 0.25,
            trim_loop: false,
        }
    }
}

impl PanoOptions {
    /// What the CLI and GUI start from: ML tracking and masking where they can
    /// run, or else KLT and the medoid. `default()` stays the same on every
    /// machine.
    pub fn recommended() -> Self {
        Self {
            solver: if ml_available(false) {
                TrackSolver::SuperPointLightGlueBa
            } else {
                TrackSolver::KltRotationBa
            },
            canvas: if ml_available(true) {
                CanvasMode::Ml
            } else {
                CanvasMode::Medoid
            },
            ..Self::default()
        }
    }
}

/// The user's choice of CPU cores for ML, or 0 for automatic.
static ML_CORES: AtomicUsize = AtomicUsize::new(0);

pub fn physical_cores() -> usize {
    num_cpus::get_physical().max(1)
}

/// Three quarters of the physical cores, from 2 to 12. Tuned on a 16-core,
/// 32-thread desktop, where exports slowed down with 8 or fewer threads.
pub fn default_ml_cores(physical: usize) -> usize {
    (physical * 3 / 4).clamp(2, 12).min(physical.max(1))
}

/// Sets how many CPU cores ML uses in work started from now on. `None` is
/// automatic. It has no effect on inference running on a GPU.
pub fn set_ml_cores(cores: Option<usize>) {
    ML_CORES.store(cores.unwrap_or(0), Ordering::Relaxed);
}

pub fn chosen_ml_cores() -> Option<usize> {
    Some(ML_CORES.load(Ordering::Relaxed)).filter(|&cores| cores > 0)
}

pub fn models_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("RESTFRAME_MODELS_DIR") {
        return Some(dir.into());
    }
    #[cfg(windows)]
    let base = std::env::var_os("LOCALAPPDATA").map(PathBuf::from)?;
    #[cfg(target_os = "macos")]
    let base = PathBuf::from(std::env::var_os("HOME")?).join("Library/Application Support");
    #[cfg(not(any(windows, target_os = "macos")))]
    let base = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| Some(PathBuf::from(std::env::var_os("HOME")?).join(".local/share")))?;
    Some(base.join("restframe/models"))
}

#[cfg(feature = "ml")]
use crate::solver::ml::runtime_ready;
#[cfg(not(feature = "ml"))]
fn runtime_ready() -> bool {
    false
}

/// Whether the models are installed and ONNX Runtime loads.
pub fn ml_available(matte: bool) -> bool {
    let installed = models_dir().is_some_and(|dir| {
        if matte {
            dir.join("modnet.onnx").is_file()
        } else {
            dir.join("superpoint.onnx").is_file() && dir.join("lightglue_sp.onnx").is_file()
        }
    });
    installed && runtime_ready()
}

pub type Choice<T> = (T, &'static str, &'static str);

pub const SOLVERS: &[Choice<TrackSolver>] = &[
    (TrackSolver::AffineLk, "affine-lk", "Affine LK (legacy)"),
    (TrackSolver::KltRotationBa, "klt-ba", "KLT + rotation BA"),
    (TrackSolver::DisKeyframeBa, "dis-ba", "DIS keyframes + BA"),
    (
        TrackSolver::SiftRotationBa,
        "sift-ba",
        "RootSIFT + rotation BA",
    ),
    (
        TrackSolver::SuperPointLightGlueBa,
        "ml-ba",
        "SuperPoint + LightGlue + BA",
    ),
];
pub const PROJECTIONS: &[Choice<Projection>] = &[
    (Projection::Auto, "auto", "Auto"),
    (Projection::Planar, "planar", "Planar"),
    (Projection::Cylindrical, "cylindrical", "Cylindrical"),
];
pub const CANVASES: &[Choice<CanvasMode>] = &[
    (CanvasMode::FirstWriter, "first-writer", "First view"),
    (CanvasMode::Medoid, "medoid", "Clean plate (medoid)"),
    (
        CanvasMode::MotionMasked,
        "motion-masked",
        "Clean plate (motion mask)",
    ),
    (CanvasMode::Ml, "ml", "Clean plate (ML mask)"),
];
pub const LIVE_MODES: &[Choice<LiveCompositeMode>] = &[
    (LiveCompositeMode::FullBox, "box", "Full box"),
    (
        LiveCompositeMode::FeatheredBox,
        "feathered",
        "Feathered box",
    ),
    (
        LiveCompositeMode::SubjectCutout,
        "subject",
        "Subject cutout",
    ),
    (
        LiveCompositeMode::SubjectPlusViewfinder,
        "viewfinder",
        "Subject + viewfinder",
    ),
];
pub const DIAGNOSTICS: &[Choice<Diagnostic>] = &[
    (Diagnostic::None, "none", "Off"),
    (Diagnostic::Tracks, "tracks", "Tracks"),
    (Diagnostic::ForegroundMatte, "matte", "Foreground matte"),
    (Diagnostic::SeamDiff, "seam", "Seam difference"),
];

#[test]
fn automatic_ml_cores_scale_with_the_machine() {
    let picks = [1, 2, 4, 8, 12, 16, 64].map(default_ml_cores);
    assert_eq!(picks, [1, 2, 3, 6, 9, 12, 12]);
}
