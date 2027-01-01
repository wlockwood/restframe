//! Per-instance state: cached handles and the render scratch arena.
//!
//! ## Zero-allocation steady state
//!
//! Every buffer the render loop touches lives in [`Scratch`] and is only ever
//! *grown*. After the first frame at a given resolution the entire pipeline —
//! coverage mask, hole list, accumulators, distance field, both motion pyramids
//! — runs without a single heap allocation. That matters more than it sounds:
//! a 4K render otherwise churns ~200 MB per frame through the allocator, and
//! rayon workers contending on `malloc` shows up as a hard ceiling on scaling.

use std::sync::atomic::AtomicBool;
use std::sync::Mutex;

use crate::clip::{Clip, PixelDepth};
use crate::motion::Pyramid;
use crate::panorama::Panorama;
use crate::ofx::OfxRectI;
use crate::params::{Handles, TransformMode};
use crate::stitch::Accum;
use crate::trajectory::Trajectory;

pub struct Scratch {
    /// `NATIVE` / `HOLE` per render-window pixel.
    pub mask: Vec<u8>,
    /// Raw "looks empty" flags, before border-connectivity filtering.
    pub candidate: Vec<u8>,
    /// Vector distance field: offset to the nearest native pixel.
    pub off: Vec<[i16; 2]>,
    /// Compacted, ascending list of hole indices.
    pub holes: Vec<u32>,
    /// Parallel to `holes`.
    pub accum: Vec<Accum>,
    /// `holes` slice boundaries per scanline, length `h + 1`.
    pub row_start: Vec<u32>,
    /// Flood-fill worklist.
    pub stack: Vec<u32>,
    /// Set by `resolve` for pixels no source could cover; consumed by the
    /// diffusion fill.
    pub residual: Vec<u8>,
    /// Reusable pyramid buffers for the diffusion fill.
    pub diffuse: crate::infill::DiffuseScratch,

    /// Luma pyramid of the current frame, with steepest-descent images and the
    /// precomputed Hessian.
    pub template: Pyramid,
    /// Luma pyramid of whichever historical frame is being aligned.
    pub probe: Pyramid,
    /// Rolling template for the consecutive-link walk: the frame one step nearer
    /// the reference than whichever `probe` currently holds.
    pub roll: Pyramid,
    /// Distance transform pre-allocated scratch.
    pub dt: crate::stitch::DtScratch,
}

impl Scratch {
    pub fn new() -> Scratch {
        Scratch {
            mask: Vec::new(),
            candidate: Vec::new(),
            off: Vec::new(),
            holes: Vec::new(),
            accum: Vec::new(),
            row_start: Vec::new(),
            stack: Vec::new(),
            residual: Vec::new(),
            diffuse: crate::infill::DiffuseScratch::default(),
            template: Pyramid::new(),
            probe: Pyramid::new(),
            roll: Pyramid::new(),
            dt: crate::stitch::DtScratch::default(),
        }
    }

    /// Size the full-frame buffers. `Vec::resize` keeps the existing allocation
    /// when the length shrinks and reallocates only on growth.
    pub fn ensure_frame(&mut self, w: usize, h: usize) {
        let n = w * h;
        self.mask.resize(n, 0);
        self.candidate.resize(n, 0);
        self.off.resize(n, [0, 0]);
        self.row_start.resize(h + 1, 0);
        self.dt.ensure(w, h);
    }

    /// Size the hole-indexed buffers and reset the accumulators.
    pub fn ensure_holes(&mut self, n: usize) {
        if self.accum.len() < n {
            self.accum.resize(n, Accum::EMPTY);
        }
        self.accum[..n].fill(Accum::EMPTY);
    }
}

impl Default for Scratch {
    fn default() -> Self {
        Scratch::new()
    }
}

/// How the host delivers the source frames.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Footage {
    pub bounds: OfxRectI,
    pub depth: PixelDepth,
    pub scale: (f64, f64),
}

/// The settings that go into the cells of a panorama.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PanoSettings {
    pub span: i32,
    pub first_writer: f32,
    pub ghost_threshold: f32,
    pub feather: f32,
    pub match_exposure: bool,
    pub transform_mode: TransformMode,
}

/// State that outlives a single render because it describes the *footage*, not
/// the frame being produced.
///
/// A consecutive-frame alignment is the same matrix whoever asks for it, and a
/// panorama covering a run of frames answers every frame in that run. Both are
/// therefore solved once and kept. Without this the panorama would be rebuilt
/// per output frame, which is the difference between one pass over a shot and
/// one pass per frame of it.
pub struct Cache {
    pub trajectory: Trajectory,
    pub panorama: Panorama,
    /// Candidate comparison while the tracking model is set to `Auto`.
    pub auto_track: crate::tracking::AutoSelect,
    /// Which model the cached links were actually solved under. Links from
    /// different models are not interchangeable, so a change discards them.
    pub track_effective: Option<crate::tracking::TrackModel>,
    /// What the trajectory and the panorama were measured on.
    pub footage: Option<Footage>,
    /// What the panorama was built with.
    pub pano_settings: Option<PanoSettings>,
}

impl Cache {
    pub fn new() -> Cache {
        Cache {
            trajectory: Trajectory::default(),
            panorama: Panorama::new(),
            auto_track: crate::tracking::AutoSelect::new(),
            track_effective: None,
            footage: None,
            pano_settings: None,
        }
    }

    /// Start over, for footage that may be different altogether.
    pub fn forget(&mut self) {
        self.invalidate();
        self.auto_track.reset();
    }

    /// Drop everything derived from the footage. Called when the geometry the
    /// panorama was built under no longer applies.
    pub fn invalidate(&mut self) {
        self.trajectory.clear();
        self.panorama = Panorama::new();
    }
}

impl Default for Cache {
    fn default() -> Self {
        Cache::new()
    }
}

/// Instance data, owned by us and handed to the host as an opaque pointer in
/// `kOfxPropInstanceData`.
pub struct Instance {
    pub source: Clip,
    pub output: Clip,
    pub params: Handles,
    /// The plugin advertises `kOfxImageEffectRenderInstanceSafe`, so the host
    /// serialises render calls per instance. The mutex documents and enforces
    /// that rather than trusting it — a host bug here would otherwise be a data
    /// race, not a stall.
    pub scratch: Mutex<Scratch>,
    /// Always locked *after* `scratch`. Only `render` takes both, and always in
    /// that order, so the pair cannot deadlock.
    pub cache: Mutex<Cache>,
    /// Set when the host says the footage is different now, while a render is
    /// running. The next one acts on it, so that the host never has to wait.
    pub source_changed: AtomicBool,
}

impl Instance {
    pub fn new(source: Clip, output: Clip, params: Handles) -> Instance {
        Instance {
            source,
            output,
            params,
            scratch: Mutex::new(Scratch::new()),
            cache: Mutex::new(Cache::new()),
            source_changed: AtomicBool::new(false),
        }
    }
}
