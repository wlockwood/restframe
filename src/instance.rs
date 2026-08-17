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

use std::sync::Mutex;

use crate::clip::Clip;
use crate::motion::Pyramid;
use crate::params::Handles;
use crate::stitch::Accum;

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
    /// Parallel to `holes`: seam-adjacent native luma, or NaN.
    pub prior: Vec<f32>,
    /// `holes` slice boundaries per scanline, length `h + 1`.
    pub row_start: Vec<u32>,
    /// Flood-fill worklist.
    pub stack: Vec<u32>,

    /// Luma pyramid of the current frame, with steepest-descent images and the
    /// precomputed Hessian.
    pub template: Pyramid,
    /// Luma pyramid of whichever historical frame is being aligned.
    pub probe: Pyramid,
}

impl Scratch {
    pub fn new() -> Scratch {
        Scratch {
            mask: Vec::new(),
            candidate: Vec::new(),
            off: Vec::new(),
            holes: Vec::new(),
            accum: Vec::new(),
            prior: Vec::new(),
            row_start: Vec::new(),
            stack: Vec::new(),
            template: Pyramid::new(),
            probe: Pyramid::new(),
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
    }

    /// Size the hole-indexed buffers and reset the accumulators.
    pub fn ensure_holes(&mut self, n: usize) {
        if self.accum.len() < n {
            self.accum.resize(n, Accum::EMPTY);
        }
        if self.prior.len() < n {
            self.prior.resize(n, f32::NAN);
        }
        self.accum[..n].fill(Accum::EMPTY);
    }
}

impl Default for Scratch {
    fn default() -> Self {
        Scratch::new()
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
}

impl Instance {
    pub fn new(source: Clip, output: Clip, params: Handles) -> Instance {
        Instance {
            source,
            output,
            params,
            scratch: Mutex::new(Scratch::new()),
        }
    }
}
