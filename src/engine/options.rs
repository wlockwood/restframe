//! Panogif options shared by preview, export and the command line.
use crate::ofx::OfxRectI;
use crate::panogif::{even_span, CanvasMode, Diagnostic, Layout360, LiveCompositeMode, Projection};
use crate::solver::TrackSolver;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

/// A part of the canvas chosen by hand, as fractions of its width and height.
/// That way it means the same part if another setting changes the canvas size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CropArea {
    x: (f64, f64),
    y: (f64, f64),
}

impl CropArea {
    /// Smallest side that can be chosen, in canvas pixels.
    pub const MIN_SIDE: i32 = 16;

    /// `None` if `area` is the whole canvas, which is no crop.
    pub fn new(area: OfxRectI, (w, h): (usize, usize)) -> Option<Self> {
        let whole = OfxRectI { x1: 0, y1: 0, x2: w as i32, y2: h as i32 };
        let area = area.intersect(&whole);
        if area == whole || area.is_empty() {
            return None;
        }
        let share = |lo: i32, hi: i32, limit: usize| (f64::from(lo) / limit as f64, f64::from(hi) / limit as f64);
        Some(Self { x: share(area.x1, area.x2, w), y: share(area.y1, area.y2, h) })
    }

    /// The same part in pixels. Its sides are even where the canvas allows, as
    /// video encoders require.
    pub fn on(&self, (w, h): (usize, usize)) -> OfxRectI {
        let side = |(lo, hi): (f64, f64), limit: usize| {
            let limit = limit as i32;
            let least = Self::MIN_SIDE.min(limit);
            let lo = ((lo * f64::from(limit)).round() as i32).clamp(0, limit - least);
            let hi = ((hi * f64::from(limit)).round() as i32).clamp(lo + least, limit);
            even_span(lo, hi, limit)
        };
        let ((x1, x2), (y1, y2)) = (side(self.x, w), side(self.y, h));
        OfxRectI { x1, y1, x2, y2 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PanoOptions {
    pub solver: TrackSolver,
    pub projection: Projection,
    pub layout_360: Layout360,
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
    /// Show only this part of the canvas. Takes the place of `crop_subject`.
    pub crop: Option<CropArea>,
    /// Cut the shot to the frames that loop best. The whole panorama shows
    /// throughout, or what a later frame revealed would vanish at the jump.
    pub trim_loop: bool,
}

impl Default for PanoOptions {
    fn default() -> Self {
        Self {
            solver: TrackSolver::AffineLk,
            projection: Projection::Auto,
            layout_360: Layout360::default(),
            canvas: CanvasMode::FirstWriter,
            full_canvas: false,
            live: LiveCompositeMode::FullBox,
            diagnostic: Diagnostic::None,
            mesh: false,
            lens: true,
            polish: false,
            crop_subject: false,
            crop_room: 0.25,
            crop: None,
            trim_loop: false,
        }
    }
}

impl PanoOptions {
    /// Whether the subject decides what is shown.
    pub fn follows_subject(&self) -> bool {
        self.crop_subject && self.crop.is_none()
    }

    /// What the CLI and GUI start from: ML tracking and masking where they can
    /// run, or else KLT and the medoid. `default()` stays the same on every
    /// machine.
    pub fn recommended() -> Self {
        Self {
            solver: TrackSolver::AdaptiveBa,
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

/// Models that came with the program: in `models` beside it, or one folder up,
/// where builds for several processors share them.
fn bundled_models(program: &std::path::Path) -> Option<PathBuf> {
    program.ancestors().skip(1).take(2).map(|dir| dir.join("models")).find(|dir| {
        ["modnet.onnx", "superpoint.onnx", "disk.onnx"].iter().any(|file| dir.join(file).is_file())
    })
}

pub fn models_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("RESTFRAME_MODELS_DIR") {
        return Some(dir.into());
    }
    if let Some(dir) = std::env::current_exe().ok().and_then(|program| bundled_models(&program)) {
        return Some(dir);
    }
    Some(data_dir()?.join("models"))
}

/// Where Restframe keeps what it downloads.
pub(crate) fn data_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    let base = std::env::var_os("LOCALAPPDATA").map(PathBuf::from)?;
    #[cfg(target_os = "macos")]
    let base = PathBuf::from(std::env::var_os("HOME")?).join("Library/Application Support");
    #[cfg(not(any(windows, target_os = "macos")))]
    let base = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| Some(PathBuf::from(std::env::var_os("HOME")?).join(".local/share")))?;
    Some(base.join("restframe"))
}

#[cfg(feature = "ml")]
use crate::solver::ml::runtime_ready;

#[cfg(feature = "ml")]
fn tracker_installed(dir: &std::path::Path) -> bool {
    crate::solver::ml::Detector::installed(dir).is_some()
}
#[cfg(not(feature = "ml"))]
fn tracker_installed(_: &std::path::Path) -> bool {
    false
}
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
            tracker_installed(&dir)
        }
    });
    installed && runtime_ready()
}

pub type Choice<T> = (T, &'static str, &'static str);

pub const SOLVERS: &[Choice<TrackSolver>] = &[
    (
        TrackSolver::AdaptiveBa,
        "adaptive-ba",
        "Adaptive (Auto + DIS) + BA",
    ),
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
        "AI matching (LightGlue) + BA",
    ),
];
pub const PROJECTIONS: &[Choice<Projection>] = &[
    (Projection::Auto, "auto", "Auto"),
    (Projection::Planar, "planar", "Planar"),
    (Projection::Cylindrical, "cylindrical", "Cylindrical"),
    (Projection::Stacked360, "stacked-360", "Stacked 360°"),
    (Projection::LittlePlanet, "little-planet", "Little Planet"),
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
fn a_crop_keeps_its_pixels_and_has_even_sides() {
    let area = |x1, y1, x2, y2| OfxRectI { x1, y1, x2, y2 };
    for canvas in [(1000, 700), (1237, 411), (8191, 333)] {
        for lo in 0..200 {
            let chosen = area(lo, lo + 1, lo + 100, lo + 59);
            assert_eq!(CropArea::new(chosen, canvas).unwrap().on(canvas), chosen, "{canvas:?}");
        }
    }
    let on = |x1, y1, x2, y2| CropArea::new(area(x1, y1, x2, y2), (401, 200)).unwrap().on((401, 200));
    assert_eq!(on(10, 10, 41, 60), area(10, 10, 42, 60));
    assert_eq!(on(380, 0, 401, 200), area(379, 0, 401, 200));
    // Never so small that there is nothing to see.
    assert_eq!(on(399, 198, 401, 200), area(385, 184, 401, 200));
    // Nor larger than the canvas, whose own sides may be odd.
    assert_eq!(on(0, 0, 401, 100), area(0, 0, 401, 100));
    assert_eq!(CropArea::new(area(0, 0, 401, 200), (401, 200)), None);
    assert_eq!(CropArea::new(area(-50, -50, 900, 900), (401, 200)), None);
    // Another canvas shows the same part.
    assert_eq!(CropArea::new(area(100, 50, 200, 150), (400, 200)).unwrap().on((800, 400)), area(200, 100, 400, 300));
}

#[test]
fn automatic_ml_cores_scale_with_the_machine() {
    let picks = [1, 2, 4, 8, 12, 16, 64].map(default_ml_cores);
    assert_eq!(picks, [1, 2, 3, 6, 9, 12, 12]);
}

#[test]
fn models_that_came_with_the_program_are_found() {
    let root = std::env::temp_dir().join(format!("restframe-bundle-{}", std::process::id()));
    let program = root.join("arm64/restframe-gui.exe");
    std::fs::create_dir_all(root.join("arm64")).unwrap();
    std::fs::create_dir_all(root.join("models")).unwrap();
    assert_eq!(bundled_models(&program), None);
    std::fs::write(root.join("models/modnet.onnx"), "").unwrap();
    assert_eq!(bundled_models(&program), Some(root.join("models")));
    std::fs::create_dir_all(root.join("arm64/models")).unwrap();
    std::fs::write(root.join("arm64/models/disk.onnx"), "").unwrap();
    assert_eq!(bundled_models(&program), Some(root.join("arm64/models")));
    std::fs::remove_dir_all(&root).unwrap();
}
