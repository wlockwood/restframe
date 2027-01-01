//! Parameter definitions and the per-render snapshot of their values.

use std::ffi::CStr;

use crate::ofx::{consts::*, host::param_define, OfxParamSetHandle, OfxStatus, OfxTime, Props};
use crate::ofx::types::OFX_STAT_OK;

// Parameter names. These double as script names, so keep them stable across
// versions — projects reference them by name.
pub const P_TRANSFORM_MODE: &CStr = c"transformMode";
pub const P_ROTATION: &CStr = c"rotation";
pub const P_SCALE: &CStr = c"scale";
pub const P_PAN_X: &CStr = c"panX";
pub const P_PAN_Y: &CStr = c"panY";
pub const P_CENTER_X: &CStr = c"centerX";
pub const P_CENTER_Y: &CStr = c"centerY";

pub const P_MOTION_MODE: &CStr = c"motionMode";
pub const P_TEMPORAL_WINDOW: &CStr = c"temporalWindow";
pub const P_USE_FUTURE: &CStr = c"useFuture";
pub const P_MATCH_EXPOSURE: &CStr = c"matchExposure";
pub const P_TRACK_MODEL: &CStr = c"trackModel";
pub const P_NEAREST_PRIORITY: &CStr = c"nearestPriority";
pub const P_TEMPORAL_DECAY: &CStr = c"temporalDecay";
pub const P_PANO_SPAN: &CStr = c"panoramaSpan";
pub const P_PANO_FIRST_WRITER: &CStr = c"panoramaFirstWriter";
pub const P_BORDER_SOURCE: &CStr = c"borderSource";

pub const P_FEATHER: &CStr = c"featherWidth";
pub const P_GHOST_THRESHOLD: &CStr = c"ghostThreshold";
pub const P_FALLBACK: &CStr = c"fallbackFill";
pub const P_DEBUG_VIEW: &CStr = c"debugView";

/// Frames either side that the panorama may reach. The ceiling is a scheduling
/// concern, not a memory one — `GetFramesNeeded` declares this whole range to
/// the host, and the panorama's own budget trims what actually gets folded in.
pub const MAX_PANO_SPAN: i32 = 480;

const G_GEOMETRY: &CStr = c"grpGeometry";
const G_TEMPORAL: &CStr = c"grpTemporal";
const G_BLEND: &CStr = c"grpBlend";
const PAGE_MAIN: &CStr = c"pageMain";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TransformMode {
    /// The plugin applies the rotation/pan itself. Holes are known analytically
    /// (the back-projected coordinate simply falls outside the source RoD), so
    /// no detection heuristic is involved.
    ApplyHere = 0,
    /// The incoming footage is already transformed and carries black/zero-alpha
    /// borders. Holes are detected from the image.
    PreTransformed = 1,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MotionMode {
    /// Trust the parameter curves alone. Exact when the user has keyed the full
    /// camera motion (e.g. a stabiliser exported its solve into these curves).
    Analytic = 0,
    /// Estimate the inter-frame warp with pyramidal Lucas-Kanade, seeded from
    /// identity.
    Estimated = 1,
    /// Seed the estimator from the analytic prediction, then refine. Best of
    /// both and the default.
    Hybrid = 2,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FallbackFill {
    /// Voronoi-extend the nearest native pixel across the residual hole.
    Extend = 0,
    /// Mirror the native content through the seam.
    Mirror = 1,
    /// Leave it transparent/black so a downstream node can deal with it.
    Transparent = 2,
    /// Smooth pull-push interpolation of the surrounding content. The
    /// default: unlike Extend and Mirror it has no direction, so a deep
    /// hole goes soft instead of growing radial streaks.
    Diffuse = 3,
}

impl FallbackFill {
    /// Needs to know which native pixel is nearest.
    pub fn copies_nearest(self) -> bool {
        matches!(self, FallbackFill::Extend | FallbackFill::Mirror)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum DebugView {
    Off = 0,
    /// Native = source, filled = green, unfilled = magenta.
    FillMask = 1,
    /// Heat map of how many temporal frames contributed.
    TemporalDepth = 2,
    /// Which source each border pixel came from: the streaming nearest-frame
    /// path, the panorama, or neither.
    BorderOrigin = 3,
}

/// Values read once per render action. Everything downstream reads this struct,
/// never the OFX suites, which keeps the parallel section free of host calls.
#[derive(Clone, Copy, Debug)]
pub struct ParamValues {
    pub transform_mode: TransformMode,
    /// Radians, counter-clockwise, at the render time.
    pub rotation: f64,
    pub scale: f64,
    /// Canonical-space translation at the render time.
    pub pan: (f64, f64),
    /// Rotation pivot as a 0..1 fraction of the RoD.
    pub center: (f64, f64),

    pub motion_mode: MotionMode,
    pub temporal_window: i32,
    pub use_future: bool,
    /// Measure each contributing frame's exposure against the frame being
    /// rendered and correct it before it lands in the border.
    pub match_exposure: bool,
    /// Photometric model the camera-path solve assumes.
    pub track_model: crate::tracking::TrackModel,
    pub temporal_decay: f32,
    /// Frames either side of the current one that the motion panorama may span.
    /// Zero disables the panorama and leaves only the streaming path.
    pub pano_span: i32,
    /// 0.0 = pure consensus average across all contributors, 1.0 = first-writer persistence.
    pub pano_first_writer: f32,
    /// How strongly the temporally nearest frame that saw a border pixel owns
    /// it. 1.0 hands it that frame outright; 0.0 averages the whole window.
    pub nearest_priority: f32,
    /// 0 = temporally nearest reconstruction, 1 = panorama consensus.
    pub border_source: f32,

    pub feather: f32,
    pub ghost_threshold: f32,
    pub fallback: FallbackFill,
    pub debug: DebugView,
}

#[derive(Clone, Copy, Debug)]
pub struct Geometry {
    pub rotation: f64,
    pub scale: f64,
    pub pan: (f64, f64),
    pub center: (f64, f64),
}

/// Cached parameter handles, fetched once at instance creation.
pub struct Handles {
    pub transform_mode: crate::ofx::Param,
    pub rotation: crate::ofx::Param,
    pub scale: crate::ofx::Param,
    pub pan_x: crate::ofx::Param,
    pub pan_y: crate::ofx::Param,
    pub center_x: crate::ofx::Param,
    pub center_y: crate::ofx::Param,
    pub motion_mode: crate::ofx::Param,
    pub temporal_window: crate::ofx::Param,
    pub use_future: crate::ofx::Param,
    pub match_exposure: crate::ofx::Param,
    pub track_model: crate::ofx::Param,
    pub temporal_decay: crate::ofx::Param,
    pub pano_span: crate::ofx::Param,
    pub pano_first_writer: crate::ofx::Param,
    pub nearest_priority: crate::ofx::Param,
    pub border_source: crate::ofx::Param,
    pub feather: crate::ofx::Param,
    pub ghost_threshold: crate::ofx::Param,
    pub fallback: crate::ofx::Param,
    pub debug_view: crate::ofx::Param,
}

impl Handles {
    pub fn fetch(set: OfxParamSetHandle) -> Option<Handles> {
        use crate::ofx::host::param_handle as ph;
        Some(Handles {
            transform_mode: ph(set, P_TRANSFORM_MODE)?,
            rotation: ph(set, P_ROTATION)?,
            scale: ph(set, P_SCALE)?,
            pan_x: ph(set, P_PAN_X)?,
            pan_y: ph(set, P_PAN_Y)?,
            center_x: ph(set, P_CENTER_X)?,
            center_y: ph(set, P_CENTER_Y)?,
            motion_mode: ph(set, P_MOTION_MODE)?,
            temporal_window: ph(set, P_TEMPORAL_WINDOW)?,
            use_future: ph(set, P_USE_FUTURE)?,
            match_exposure: ph(set, P_MATCH_EXPOSURE)?,
            track_model: ph(set, P_TRACK_MODEL)?,
            temporal_decay: ph(set, P_TEMPORAL_DECAY)?,
            pano_span: ph(set, P_PANO_SPAN)?,
            pano_first_writer: ph(set, P_PANO_FIRST_WRITER)?,
            nearest_priority: ph(set, P_NEAREST_PRIORITY)?,
            border_source: ph(set, P_BORDER_SOURCE)?,
            feather: ph(set, P_FEATHER)?,
            ghost_threshold: ph(set, P_GHOST_THRESHOLD)?,
            fallback: ph(set, P_FALLBACK)?,
            debug_view: ph(set, P_DEBUG_VIEW)?,
        })
    }

    /// The transform is time-varying, so the temporal pass re-reads the
    /// animated curves at `t - k`. This helper returns just the geometry.
    pub fn geometry_at(&self, time: OfxTime) -> Geometry {
        Geometry {
            rotation: self.rotation.get_double(time).to_radians(),
            scale: {
                let s = self.scale.get_double(time);
                if s.abs() < 1e-6 {
                    1.0
                } else {
                    s
                }
            },
            pan: (
                self.pan_x.get_double(time),
                self.pan_y.get_double(time),
            ),
            center: (
                self.center_x.get_double(time),
                self.center_y.get_double(time),
            ),
        }
    }

    pub fn snapshot(&self, time: OfxTime) -> ParamValues {
        ParamValues {
            transform_mode: match self.transform_mode.get_int(time) {
                1 => TransformMode::PreTransformed,
                _ => TransformMode::ApplyHere,
            },
            rotation: self.rotation.get_double(time).to_radians(),
            scale: {
                let s = self.scale.get_double(time);
                if s.abs() < 1e-6 {
                    1.0
                } else {
                    s
                }
            },
            pan: (self.pan_x.get_double(time), self.pan_y.get_double(time)),
            center: (
                self.center_x.get_double(time),
                self.center_y.get_double(time),
            ),
            motion_mode: match self.motion_mode.get_int(time) {
                0 => MotionMode::Analytic,
                1 => MotionMode::Estimated,
                _ => MotionMode::Hybrid,
            },
            temporal_window: self.temporal_window.get_int(time).clamp(0, 30),
            use_future: self.use_future.get_bool(time),
            match_exposure: self.match_exposure.get_bool(time),
            track_model: crate::tracking::TrackModel::from_index(self.track_model.get_int(time)),
            temporal_decay: (self.temporal_decay.get_double(time) as f32).clamp(0.05, 1.0),
            pano_span: self.pano_span.get_int(time).clamp(0, MAX_PANO_SPAN),
            pano_first_writer: (self.pano_first_writer.get_double(time) as f32).clamp(0.0, 1.0),
            nearest_priority: (self.nearest_priority.get_double(time) as f32).clamp(0.0, 1.0),
            border_source: (self.border_source.get_double(time) as f32).clamp(0.0, 1.0),
            feather: (self.feather.get_double(time) as f32).max(0.0),
            ghost_threshold: (self.ghost_threshold.get_double(time) as f32).clamp(0.0, 1.0),
            fallback: match self.fallback.get_int(time) {
                1 => FallbackFill::Mirror,
                2 => FallbackFill::Transparent,
                0 => FallbackFill::Extend,
                _ => FallbackFill::Diffuse,
            },
            debug: match self.debug_view.get_int(time) {
                1 => DebugView::FillMask,
                2 => DebugView::TemporalDepth,
                3 => DebugView::BorderOrigin,
                _ => DebugView::Off,
            },
        }
    }
}

// ---------------------------------------------------------------------------
// Describe
// ---------------------------------------------------------------------------

fn group(set: OfxParamSetHandle, name: &CStr, label: &CStr) -> Option<Props> {
    let p = param_define(set, PARAM_TYPE_GROUP, name)?;
    p.set_string(PROP_LABEL, 0, label);
    Some(p)
}

fn common(p: &Props, label: &CStr, hint: &CStr, parent: &CStr) {
    p.set_string(PROP_LABEL, 0, label);
    p.set_string(PARAM_PROP_HINT, 0, hint);
    p.set_string(PARAM_PROP_PARENT, 0, parent);
}

/// Declare every user control. Called from `kOfxImageEffectActionDescribeInContext`.
pub fn describe(set: OfxParamSetHandle) -> OfxStatus {
    group(set, G_GEOMETRY, c"Geometry");
    group(set, G_TEMPORAL, c"Temporal Reconstruction");
    group(set, G_BLEND, c"Blending");

    if let Some(p) = param_define(set, PARAM_TYPE_CHOICE, P_TRANSFORM_MODE) {
        common(
            &p,
            c"Input",
            c"Apply Rotation Here: the plugin performs the rotation and knows the uncovered region exactly. \
              Pre-Transformed: the incoming footage is already rotated/stabilised and its borders are detected.",
            G_GEOMETRY,
        );
        p.set_string(PARAM_PROP_CHOICE_OPTION, 0, c"Apply Rotation Here");
        p.set_string(PARAM_PROP_CHOICE_OPTION, 1, c"Pre-Transformed (detect borders)");
        p.set_int(PARAM_PROP_DEFAULT, 0, 0);
        p.set_int(PARAM_PROP_ANIMATES, 0, 0);
    }

    if let Some(p) = param_define(set, PARAM_TYPE_DOUBLE, P_ROTATION) {
        common(&p, c"Rotation", c"Rotation applied to the source, in degrees. Animatable.", G_GEOMETRY);
        p.set_string(PARAM_PROP_DOUBLE_TYPE, 0, PARAM_DOUBLE_TYPE_ANGLE);
        p.set_double(PARAM_PROP_DEFAULT, 0, 0.0);
        p.set_double(PARAM_PROP_MIN, 0, -360.0);
        p.set_double(PARAM_PROP_MAX, 0, 360.0);
        p.set_double(PARAM_PROP_DISPLAY_MIN, 0, -45.0);
        p.set_double(PARAM_PROP_DISPLAY_MAX, 0, 45.0);
    }

    if let Some(p) = param_define(set, PARAM_TYPE_DOUBLE, P_SCALE) {
        common(&p, c"Scale", c"Uniform scale about the pivot. Leave at 1.0 — the whole point is not having to zoom in.", G_GEOMETRY);
        p.set_string(PARAM_PROP_DOUBLE_TYPE, 0, PARAM_DOUBLE_TYPE_SCALE);
        p.set_double(PARAM_PROP_DEFAULT, 0, 1.0);
        p.set_double(PARAM_PROP_MIN, 0, 0.1);
        p.set_double(PARAM_PROP_MAX, 0, 10.0);
        p.set_double(PARAM_PROP_DISPLAY_MIN, 0, 0.5);
        p.set_double(PARAM_PROP_DISPLAY_MAX, 0, 2.0);
    }

    for (name, label, hint) in [
        (P_PAN_X, c"Pan X", c"Horizontal translation in canonical (project) units. Animate to feed a stabilisation curve."),
        (P_PAN_Y, c"Pan Y", c"Vertical translation in canonical (project) units. Animate to feed a stabilisation curve."),
    ] {
        if let Some(p) = param_define(set, PARAM_TYPE_DOUBLE, name) {
            common(&p, label, hint, G_GEOMETRY);
            p.set_double(PARAM_PROP_DEFAULT, 0, 0.0);
            p.set_double(PARAM_PROP_MIN, 0, -10000.0);
            p.set_double(PARAM_PROP_MAX, 0, 10000.0);
            p.set_double(PARAM_PROP_DISPLAY_MIN, 0, -500.0);
            p.set_double(PARAM_PROP_DISPLAY_MAX, 0, 500.0);
        }
    }

    for (name, label) in [(P_CENTER_X, c"Pivot X"), (P_CENTER_Y, c"Pivot Y")] {
        if let Some(p) = param_define(set, PARAM_TYPE_DOUBLE, name) {
            common(&p, label, c"Rotation pivot as a fraction of the frame (0.5 = centre).", G_GEOMETRY);
            p.set_double(PARAM_PROP_DEFAULT, 0, 0.5);
            p.set_double(PARAM_PROP_MIN, 0, -2.0);
            p.set_double(PARAM_PROP_MAX, 0, 3.0);
            p.set_double(PARAM_PROP_DISPLAY_MIN, 0, 0.0);
            p.set_double(PARAM_PROP_DISPLAY_MAX, 0, 1.0);
        }
    }

    if let Some(p) = param_define(set, PARAM_TYPE_CHOICE, P_MOTION_MODE) {
        common(
            &p,
            c"Alignment",
            c"How historical frames are registered to the current one. Hybrid seeds the \
              Lucas-Kanade estimator with the analytic prediction and refines it — use this unless \
              you have an exact camera solve on the curves.",
            G_TEMPORAL,
        );
        p.set_string(PARAM_PROP_CHOICE_OPTION, 0, c"Analytic (parameter curves)");
        p.set_string(PARAM_PROP_CHOICE_OPTION, 1, c"Estimated (Lucas-Kanade)");
        p.set_string(PARAM_PROP_CHOICE_OPTION, 2, c"Hybrid (analytic seed + refine)");
        p.set_int(PARAM_PROP_DEFAULT, 0, MotionMode::Hybrid as i32);
        p.set_int(PARAM_PROP_ANIMATES, 0, 0);
    }

    if let Some(p) = param_define(set, PARAM_TYPE_INTEGER, P_TEMPORAL_WINDOW) {
        common(
            &p,
            c"Temporal Search",
            c"How many neighbouring frames may be consulted to fill the border. Each frame costs \
              one clip fetch and one alignment; raise it only until the corners fill.",
            G_TEMPORAL,
        );
        p.set_int(PARAM_PROP_DEFAULT, 0, 8);
        p.set_int(PARAM_PROP_MIN, 0, 0);
        p.set_int(PARAM_PROP_MAX, 0, 30);
        p.set_int(PARAM_PROP_DISPLAY_MIN, 0, 1);
        p.set_int(PARAM_PROP_DISPLAY_MAX, 0, 30);
    }

    if let Some(p) = param_define(set, PARAM_TYPE_BOOLEAN, P_USE_FUTURE) {
        common(
            &p,
            c"Use Future Frames",
            c"Also search forward in time (T+1, T+2, ...). Doubles the fetches but fills borders \
              that only ever get revealed later. Forces a non-sequential render.",
            G_TEMPORAL,
        );
        p.set_int(PARAM_PROP_DEFAULT, 0, 1);
    }

    if let Some(p) = param_define(set, PARAM_TYPE_DOUBLE, P_NEAREST_PRIORITY) {
        common(
            &p,
            c"Nearest Frame Priority",
            c"Who owns a border pixel when several frames saw it. At 1.0 the temporally \
              nearest frame that actually saw it owns it outright, which keeps the border made \
              of real pixels from one moment rather than a blend of several. At 0.0 the whole \
              search window is averaged, which is softer and quieter on noisy footage but \
              smears anything that moved or changed exposure between frames.\n\
              A frame that only grazes a pixel with the edge of its own rectangle never owns it \
              while a frame that saw it properly is still available, whatever this is set to.",
            G_TEMPORAL,
        );
        // Measured against ground truth on handheld night footage, quality rises
        // monotonically to 1.0 on both a steady pan and a whip pan. The argument
        // for blending some averaging back in was noise reduction; it did not
        // survive the measurement, so the default is the nearest frame outright.
        p.set_double(PARAM_PROP_DEFAULT, 0, 1.0);
        p.set_double(PARAM_PROP_MIN, 0, 0.0);
        p.set_double(PARAM_PROP_MAX, 0, 1.0);
    }

    if let Some(p) = param_define(set, PARAM_TYPE_CHOICE, P_TRACK_MODEL) {
        common(
            &p,
            c"Tracking Model",
            c"What the motion solver assumes about brightness. Lucas-Kanade expects a pixel to \
              keep its value between frames, and auto-exposure breaks that across the whole \
              frame at once, so the solve chases the light instead of the scene.\n\
              Local Contrast rewrites the tracking signal as local contrast, removing any gain \
              that is constant over a small window - including light falling on one side of the \
              scene only.\n\
              Gain + Bias keeps the texture and fits a brightness change inside the solve \
              instead; better on clean flat footage, but it cannot describe a change that \
              varies across the frame.\n\
              Static Prior leaves brightness alone and instead lets the panorama's consensus \
              decide which pixels get a vote, so moving objects do not steer the camera path.\n\
              Auto measures all of them on this footage and commits to whichever is best \
              supported.",
            G_TEMPORAL,
        );
        p.set_string(PARAM_PROP_CHOICE_OPTION, 0, c"Raw luma");
        p.set_string(PARAM_PROP_CHOICE_OPTION, 1, c"Local contrast");
        p.set_string(PARAM_PROP_CHOICE_OPTION, 2, c"Gain + bias");
        p.set_string(PARAM_PROP_CHOICE_OPTION, 3, c"Static prior (panorama)");
        p.set_string(PARAM_PROP_CHOICE_OPTION, 4, c"Auto");
        p.set_int(PARAM_PROP_DEFAULT, 0, crate::tracking::TrackModel::Auto as i32);
        p.set_int(PARAM_PROP_ANIMATES, 0, 0);
    }

    if let Some(p) = param_define(set, PARAM_TYPE_BOOLEAN, P_MATCH_EXPOSURE) {
        common(
            &p,
            c"Match Exposure",
            c"Measure how each borrowed frame was exposed relative to this one, over the region \
              they share, and correct it before it fills the border. Auto-exposure and \
              auto-white-balance drift otherwise leave the border a different brightness and \
              colour from the frame it surrounds, which feathering the seam cannot fix. Also \
              makes ghost rejection meaningful, since that gate compares luma and cannot \
              otherwise tell an exposure change from a moving object.",
            G_TEMPORAL,
        );
        p.set_int(PARAM_PROP_DEFAULT, 0, 1);
    }

    if let Some(p) = param_define(set, PARAM_TYPE_DOUBLE, P_TEMPORAL_DECAY) {
        common(
            &p,
            c"Recency Weight",
            c"Per-frame weight falloff. 1.0 averages all contributors equally (smoother, more \
              prone to smear); 0.7 strongly favours the temporally nearest frame.",
            G_TEMPORAL,
        );
        p.set_double(PARAM_PROP_DEFAULT, 0, 0.82);
        p.set_double(PARAM_PROP_MIN, 0, 0.05);
        p.set_double(PARAM_PROP_MAX, 0, 1.0);
    }

    if let Some(p) = param_define(set, PARAM_TYPE_INTEGER, P_PANO_SPAN) {
        common(
            &p,
            c"Panorama Span",
            c"Frames either side of the current one that are composited into a single stationary \
              background canvas. This is what fills a border no nearby frame ever covered: the \
              camera path is chained frame to frame, so reach is limited by the shot, not by the \
              estimator. Costs one pass over the range the first time a run is rendered, then \
              nothing. Set to 0 to use only the Temporal Search path.",
            G_TEMPORAL,
        );
        p.set_int(PARAM_PROP_DEFAULT, 0, 48);
        p.set_int(PARAM_PROP_MIN, 0, 0);
        p.set_int(PARAM_PROP_MAX, 0, MAX_PANO_SPAN);
        p.set_int(PARAM_PROP_DISPLAY_MIN, 0, 0);
        p.set_int(PARAM_PROP_DISPLAY_MAX, 0, 240);
        p.set_int(PARAM_PROP_ANIMATES, 0, 0);
    }

    if let Some(p) = param_define(set, PARAM_TYPE_DOUBLE, P_PANO_FIRST_WRITER) {
        common(
            &p,
            c"Panorama First-Writer Weight",
            c"How much weight is given to the first frame that covers a panorama cell versus subsequent consensus. \
              0.0 = pure consensus average of all contributors; 1.0 = first writer wins completely (earliest/closest frame keeps the pixel).",
            G_TEMPORAL,
        );
        p.set_double(PARAM_PROP_DEFAULT, 0, 0.0);
        p.set_double(PARAM_PROP_MIN, 0, 0.0);
        p.set_double(PARAM_PROP_MAX, 0, 1.0);
        p.set_double(PARAM_PROP_INCREMENT, 0, 0.01);
    }

    if let Some(p) = param_define(set, PARAM_TYPE_DOUBLE, P_BORDER_SOURCE) {
        common(
            &p,
            c"Border Source",
            c"Where border pixels come from. 0 = the temporally nearest frame that passes the \
              ghost gate: sharper and better matched in exposure, but a subject caught mid-transit \
              can freeze into the border. 1 = the panorama consensus: transient subjects are voted \
              out and the border shows stable scenery, at some cost in sharpness. Locked-off pans \
              want the high end; handheld action wants the low.",
            G_TEMPORAL,
        );
        p.set_double(PARAM_PROP_DEFAULT, 0, 0.6);
        p.set_double(PARAM_PROP_MIN, 0, 0.0);
        p.set_double(PARAM_PROP_MAX, 0, 1.0);
        p.set_double(PARAM_PROP_INCREMENT, 0, 0.01);
    }

    if let Some(p) = param_define(set, PARAM_TYPE_DOUBLE, P_GHOST_THRESHOLD) {
        common(
            &p,
            c"Ghosting Rejection",
            c"Maximum luma deviation, 0..1, a historical sample may have from the established \
              consensus before it is discarded as a moving foreground object. Lower = stricter \
              (fewer ghosts, more unfilled pixels).",
            G_TEMPORAL,
        );
        p.set_double(PARAM_PROP_DEFAULT, 0, 0.12);
        p.set_double(PARAM_PROP_MIN, 0, 0.0);
        p.set_double(PARAM_PROP_MAX, 0, 1.0);
        p.set_double(PARAM_PROP_INCREMENT, 0, 0.01);
    }

    if let Some(p) = param_define(set, PARAM_TYPE_DOUBLE, P_FEATHER) {
        common(
            &p,
            c"Seam Feather",
            c"Width in pixels over which each contributing frame fades out towards its edge, so \
              that one runs into the next without a visible seam.",
            G_BLEND,
        );
        p.set_double(PARAM_PROP_DEFAULT, 0, 12.0);
        p.set_double(PARAM_PROP_MIN, 0, 0.0);
        p.set_double(PARAM_PROP_MAX, 0, 512.0);
        p.set_double(PARAM_PROP_DISPLAY_MIN, 0, 0.0);
        p.set_double(PARAM_PROP_DISPLAY_MAX, 0, 64.0);
    }

    if let Some(p) = param_define(set, PARAM_TYPE_CHOICE, P_FALLBACK) {
        common(
            &p,
            c"Residual Fill",
            c"What to do with pixels no historical frame could cover. Diffuse interpolates the \
              surrounding content smoothly; Extend and Mirror copy the nearest covered pixel \
              outward, which turns a deep hole into radial streaks.",
            G_BLEND,
        );
        p.set_string(PARAM_PROP_CHOICE_OPTION, 0, c"Extend nearest pixel (streaks)");
        p.set_string(PARAM_PROP_CHOICE_OPTION, 1, c"Mirror across seam");
        p.set_string(PARAM_PROP_CHOICE_OPTION, 2, c"Leave transparent");
        p.set_string(PARAM_PROP_CHOICE_OPTION, 3, c"Diffuse surrounding content");
        p.set_int(PARAM_PROP_DEFAULT, 0, FallbackFill::Diffuse as i32);
        p.set_int(PARAM_PROP_ANIMATES, 0, 0);
    }

    if let Some(p) = param_define(set, PARAM_TYPE_CHOICE, P_DEBUG_VIEW) {
        common(
            &p,
            c"Diagnostic View",
            c"Off for delivery. Fill Mask paints reconstructed pixels green and unrecoverable ones \
              magenta; Temporal Depth heat-maps how many frames contributed (blue = none, red = \
              many); Border Origin shows which path supplied each border pixel — cyan for the \
              nearest-frame search, amber for the panorama, magenta for neither.",
            G_BLEND,
        );
        p.set_string(PARAM_PROP_CHOICE_OPTION, 0, c"Off");
        p.set_string(PARAM_PROP_CHOICE_OPTION, 1, c"Fill Mask");
        p.set_string(PARAM_PROP_CHOICE_OPTION, 2, c"Temporal Depth");
        p.set_string(PARAM_PROP_CHOICE_OPTION, 3, c"Border Origin");
        p.set_int(PARAM_PROP_DEFAULT, 0, 0);
        p.set_int(PARAM_PROP_ANIMATES, 0, 0);
    }

    // Page layout. Hosts that ignore pages (Resolve lays parameters out itself)
    // simply skip this.
    if let Some(page) = param_define(set, PARAM_TYPE_PAGE, PAGE_MAIN) {
        page.set_string(PROP_LABEL, 0, c"Temporal Border Fill");
        for (i, n) in [
            P_TRANSFORM_MODE,
            P_ROTATION,
            P_SCALE,
            P_PAN_X,
            P_PAN_Y,
            P_CENTER_X,
            P_CENTER_Y,
            P_MOTION_MODE,
            P_TEMPORAL_WINDOW,
            P_USE_FUTURE,
            P_TRACK_MODEL,
            P_MATCH_EXPOSURE,
            P_TEMPORAL_DECAY,
            P_NEAREST_PRIORITY,
            P_PANO_SPAN,
            P_PANO_FIRST_WRITER,
            P_BORDER_SOURCE,
            P_GHOST_THRESHOLD,
            P_FEATHER,
            P_FALLBACK,
            P_DEBUG_VIEW,
        ]
        .into_iter()
        .enumerate()
        {
            page.set_string(PARAM_PROP_PAGE_CHILD, i as i32, n);
        }
    }

    OFX_STAT_OK
}
