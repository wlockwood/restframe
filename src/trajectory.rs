//! The camera path: consecutive-frame alignments, cached across renders.
//!
//! ## Why the links are consecutive
//!
//! Aligning frame `T` directly against `T-k` fails for any `k` large enough to
//! matter. The estimator's capture range is set by its coarsest pyramid level:
//! at `ALIGN_BASE_WIDTH = 480` over a 1920-wide frame the decimation is 4, the
//! coarsest of 4 levels is 60px wide, so one coarse pixel is 32 source pixels —
//! and a Lucas-Kanade step captures at most a pixel or two per level. Measured
//! on a synthetic 35 px/frame pan, a direct identity-seeded solve is exact at
//! `k = 1, 2` and wrong by 190–400 px from `k = 3` onward.
//!
//! It is wrong *confidently*: the inlier ratio stays between 0.89 and 0.98
//! across that whole range, so a gate on inliers alone cannot tell the two apart
//! and the bad warp gets used. That is why [`Chain::agrees_with`] exists — the
//! only cheap signal that actually separates a good refinement from a wandering
//! one is whether it lands near the prediction.
//!
//! Consecutive frames are always inside the capture range. Composing the links
//! reaches `k = 12` at 0.01 px on the same test, which is what makes filling a
//! 300 px-deep corner possible at all.
//!
//! ## Why it is cached
//!
//! A link is a property of the *footage*, not of the output frame being
//! rendered, so `W(n -> n+1)` is the same matrix no matter who asks. Rendering a
//! 200-frame shot recomputes each link ~`2k` times without a cache. The host is
//! free to render frames out of order and on several threads, so this is a
//! keyed, bounded store rather than a `last_frame` field.

use std::collections::HashMap;

use crate::math::{v2, Mat3};
use crate::ofx::{OfxRectI, OfxTime};

/// Frames are indexed by rounded time. The plugin declares
/// `kOfxImageClipPropContinuousSamples = 0` on its output, so integer times are
/// the only ones it is ever asked to produce.
pub type FrameIx = i64;

#[inline]
pub fn frame_index(t: OfxTime) -> FrameIx {
    t.round() as FrameIx
}

/// One consecutive-frame alignment: `W(n -> n+1)`, mapping source-pixel
/// coordinates of frame `n` into those of frame `n + 1`.
#[derive(Clone, Copy, Debug)]
pub struct Link {
    pub warp: Mat3,
    /// `0..1`. How much the estimator is trusted for this pair.
    pub confidence: f32,
}

impl Link {
    /// A link we could not solve. Identity is the least-wrong guess, but the
    /// zero confidence marks the chain through it as unusable.
    pub const UNKNOWN: Link = Link {
        warp: Mat3::IDENTITY,
        confidence: 0.0,
    };
}

/// A composed path between two frames.
#[derive(Clone, Copy, Debug)]
pub struct Chain {
    /// `W(from -> to)` in source pixel space.
    pub warp: Mat3,
    /// Product of the confidences along the path. Falls off with length, which
    /// is the honest thing: 20 chained links really are less certain than one.
    pub confidence: f32,
    /// How many links were composed.
    pub hops: u32,
}

impl Chain {
    pub const IDENTITY: Chain = Chain {
        warp: Mat3::IDENTITY,
        confidence: 1.0,
        hops: 0,
    };

    /// Largest corner displacement, in pixels, between this warp and `other`
    /// over `rect`.
    ///
    /// This is the gate the inlier ratio cannot provide. A refinement that has
    /// wandered into a different local minimum lands hundreds of pixels from the
    /// chained prediction while still fitting its own neighbourhood well, so
    /// "how far did it move from where we expected" is the discriminator.
    pub fn disagreement(&self, other: &Mat3, rect: OfxRectI) -> f64 {
        let corners = [
            v2(rect.x1 as f64, rect.y1 as f64),
            v2(rect.x2 as f64, rect.y1 as f64),
            v2(rect.x1 as f64, rect.y2 as f64),
            v2(rect.x2 as f64, rect.y2 as f64),
        ];
        let mut worst = 0.0f64;
        for c in corners {
            let a = self.warp.transform_point(c);
            let b = other.transform_point(c);
            let d = ((a.x - b.x).powi(2) + (a.y - b.y).powi(2)).sqrt();
            if d > worst {
                worst = d;
            }
        }
        worst
    }

    /// True when `refined` is close enough to this prediction to be believed.
    ///
    /// The tolerance grows with the length of the chain because accumulated
    /// drift is real: a 20-hop prediction genuinely is less precise than a
    /// 2-hop one, and holding it to the same tolerance would reject good
    /// refinements exactly where they are most valuable.
    pub fn agrees_with(&self, refined: &Mat3, rect: OfxRectI, base_tol: f64) -> bool {
        let tol = base_tol + base_tol * 0.5 * self.hops as f64;
        self.disagreement(refined, rect) <= tol
    }
}

/// Bounded cache of consecutive-frame links.
///
/// Keyed by the *lower* frame index: `links[n]` is `W(n -> n+1)`.
pub struct Trajectory {
    links: HashMap<FrameIx, Link>,
    /// Evicting the entry furthest from the frame being rendered keeps the
    /// working set around the playhead, which is where a scrub or a sequential
    /// render actually asks.
    capacity: usize,
}

impl Trajectory {
    pub fn new(capacity: usize) -> Trajectory {
        Trajectory {
            links: HashMap::new(),
            capacity: capacity.max(64),
        }
    }

    pub fn len(&self) -> usize {
        self.links.len()
    }

    pub fn is_empty(&self) -> bool {
        self.links.is_empty()
    }

    pub fn clear(&mut self) {
        self.links.clear();
    }

    /// Make room for every link of a clip. Work that walks the whole shot would
    /// otherwise evict and re-solve the tail of a long one on every frame.
    pub fn ensure_capacity(&mut self, links: usize) {
        self.capacity = self.capacity.max(links);
    }

    pub fn get(&self, n: FrameIx) -> Option<Link> {
        self.links.get(&n).copied()
    }

    /// Whether this pair has been *attempted*, solved or not.
    ///
    /// Distinct from [`Trajectory::usable`] on purpose: a pair we tried and
    /// could not solve is still knowledge, and re-walking it every render is
    /// exactly the cost the cache exists to avoid.
    pub fn has(&self, n: FrameIx) -> bool {
        self.links.contains_key(&n)
    }

    /// Whether this pair produced a link that may be composed.
    ///
    /// A cut, a flash or a whip pan records [`Link::UNKNOWN`], whose identity
    /// warp is a placeholder and not a measurement. Composing through one would
    /// quietly claim the camera did not move across the cut.
    pub fn usable(&self, n: FrameIx) -> bool {
        self.links.get(&n).is_some_and(|l| l.confidence > 0.0)
    }

    /// Record `W(n -> n+1)`. Overwrites any previous solve for that pair.
    pub fn insert(&mut self, n: FrameIx, link: Link, near: FrameIx) {
        if self.links.len() >= self.capacity && !self.links.contains_key(&n) {
            self.evict_furthest_from(near);
        }
        self.links.insert(n, link);
    }

    fn evict_furthest_from(&mut self, near: FrameIx) {
        let victim = self
            .links
            .keys()
            .copied()
            .max_by_key(|k| (k - near).abs());
        if let Some(v) = victim {
            self.links.remove(&v);
        }
    }

    /// Compose `W(from -> to)` from cached links.
    ///
    /// Returns `None` if any link on the path is missing, so the caller can go
    /// and solve it rather than silently using a shorter, wrong chain.
    pub fn chain(&self, from: FrameIx, to: FrameIx) -> Option<Chain> {
        if from == to {
            return Some(Chain::IDENTITY);
        }
        let mut warp = Mat3::IDENTITY;
        let mut confidence = 1.0f32;
        let mut hops = 0u32;

        if to > from {
            // W(n -> n+2) = W(n+1 -> n+2) . W(n -> n+1): leftmost applies last.
            for n in from..to {
                let l = self.links.get(&n).filter(|l| l.confidence > 0.0)?;
                warp = l.warp * warp;
                confidence *= l.confidence;
                hops += 1;
            }
        } else {
            // Walking back down the same links, inverted.
            for n in (to..from).rev() {
                let l = self.links.get(&n).filter(|l| l.confidence > 0.0)?;
                warp = l.warp.inverse() * warp;
                confidence *= l.confidence;
                hops += 1;
            }
        }

        Some(Chain {
            warp,
            confidence,
            hops,
        })
    }

    /// The contiguous span of frames reachable from `origin` in both
    /// directions, as `(lo, hi)` inclusive.
    ///
    /// Stops at an unsolved link, so a cut inside the requested span truncates
    /// the panorama instead of compositing across it.
    pub fn reach(&self, origin: FrameIx) -> (FrameIx, FrameIx) {
        let mut lo = origin;
        while self.usable(lo - 1) {
            lo -= 1;
        }
        let mut hi = origin;
        while self.usable(hi) {
            hi += 1;
        }
        (lo, hi)
    }
}

impl Default for Trajectory {
    fn default() -> Self {
        Trajectory::new(8192)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A failed solve bounds the run it sits in, and nothing else.
    ///
    /// The link walkers stop at a break because a rolling template cannot step
    /// past one, which says nothing about the pairs beyond it. A caller that
    /// marks the whole remaining range `UNKNOWN` on one failure makes every
    /// frame past it permanently unreachable — no panorama, no temporal fill,
    /// and a progressive-panorama canvas the size of a single frame. Callers
    /// must mark only the pair that actually failed.
    #[test]
    fn one_dead_link_only_bounds_its_own_run() {
        let mut t = Trajectory::new(1024);
        for n in 0..20 {
            t.insert(
                n,
                Link {
                    warp: Mat3::IDENTITY,
                    confidence: 0.9,
                },
                0,
            );
        }
        t.insert(9, Link::UNKNOWN, 0);

        // Either side of the break is a full run in its own right.
        assert_eq!(t.reach(3), (0, 9));
        assert_eq!(t.reach(15), (10, 20));
        // And the break really does separate them.
        assert!(t.chain(3, 15).is_none());
    }

    fn rect() -> OfxRectI {
        OfxRectI {
            x1: 0,
            y1: 0,
            x2: 1920,
            y2: 1080,
        }
    }

    fn shift(dx: f64, dy: f64) -> Link {
        Link {
            warp: Mat3::translation(dx, dy),
            confidence: 1.0,
        }
    }

    #[test]
    fn growing_the_capacity_keeps_every_link_of_a_long_clip() {
        let mut t = Trajectory::new(64);
        t.ensure_capacity(200);
        for n in 0..200 {
            t.insert(n, shift(1.0, 0.0), 0);
        }
        assert_eq!(t.reach(0), (0, 200));
    }

    #[test]
    fn chain_composes_forward_and_backward() {
        let mut t = Trajectory::new(64);
        for n in 0..10 {
            t.insert(n, shift(10.0, -4.0), 0);
        }

        // Forward over 7 links.
        let f = t.chain(0, 7).unwrap();
        let p = f.warp.transform_point(v2(100.0, 100.0));
        assert!((p.x - 170.0).abs() < 1e-9 && (p.y - 72.0).abs() < 1e-9, "{p:?}");
        assert_eq!(f.hops, 7);

        // Backward is the exact inverse of forward.
        let b = t.chain(7, 0).unwrap();
        let q = b.warp.transform_point(p);
        assert!((q.x - 100.0).abs() < 1e-9 && (q.y - 100.0).abs() < 1e-9, "{q:?}");
        assert_eq!(b.hops, 7);
    }

    #[test]
    fn chain_reports_a_gap_rather_than_skipping_it() {
        let mut t = Trajectory::new(64);
        for n in 0..10 {
            if n != 4 {
                t.insert(n, shift(10.0, 0.0), 0);
            }
        }
        assert!(t.chain(0, 4).is_some(), "path below the gap is intact");
        assert!(
            t.chain(0, 7).is_none(),
            "a chain across a missing link must fail, not silently shorten"
        );
    }

    #[test]
    fn confidence_decays_along_the_path() {
        let mut t = Trajectory::new(64);
        for n in 0..10 {
            t.insert(
                n,
                Link {
                    warp: Mat3::translation(5.0, 0.0),
                    confidence: 0.9,
                },
                0,
            );
        }
        let short = t.chain(0, 1).unwrap();
        let long = t.chain(0, 9).unwrap();
        assert!((short.confidence - 0.9).abs() < 1e-6);
        assert!(long.confidence < short.confidence);
        assert!((long.confidence - 0.9f32.powi(9)).abs() < 1e-6);
    }

    #[test]
    fn disagreement_separates_a_good_refine_from_a_wandering_one() {
        let mut t = Trajectory::new(64);
        for n in 0..10 {
            t.insert(n, shift(35.0, 0.0), 0);
        }
        // Prediction for T -> T+8 is +280px.
        let c = t.chain(0, 8).unwrap();

        // A refinement that lands 1.5px off is a legitimate correction.
        let good = Mat3::translation(281.5, 0.0);
        assert!(c.disagreement(&good, rect()) < 2.0);
        assert!(c.agrees_with(&good, rect(), 6.0));

        // The measured failure mode: ~190px off, but with a high inlier ratio.
        let wandered = Mat3::translation(88.0, 0.0);
        assert!(c.disagreement(&wandered, rect()) > 180.0);
        assert!(
            !c.agrees_with(&wandered, rect(), 6.0),
            "the gate must reject a solve that landed in another minimum"
        );
    }

    #[test]
    fn eviction_keeps_the_frames_nearest_the_playhead() {
        let mut t = Trajectory::new(64);
        // Capacity is clamped to a 64 minimum; overfill it around frame 1000.
        for n in 0..200 {
            t.insert(n, shift(1.0, 0.0), 1000);
        }
        assert!(t.len() <= 64);
        // Whatever survived must be the high indices, which are nearest 1000.
        assert!(t.has(199), "the link closest to the playhead must survive");
        assert!(!t.has(0), "the furthest link must have been evicted");
    }

    #[test]
    fn an_unsolved_link_blocks_the_chain_and_bounds_the_reach() {
        let mut t = Trajectory::new(64);
        for n in 0..10 {
            t.insert(n, shift(10.0, 0.0), 5);
        }
        // Frame 6 -> 7 is a cut.
        t.insert(6, Link::UNKNOWN, 5);

        assert!(t.has(6), "the pair was attempted, so it must not be re-walked");
        assert!(!t.usable(6), "but it carries no measurement");
        assert!(
            t.chain(0, 9).is_none(),
            "composing across a cut would claim the camera did not move"
        );
        assert!(t.chain(0, 6).is_some(), "up to the cut is still fine");
        assert_eq!(t.reach(3), (0, 6), "reach must stop at the cut");
    }

    #[test]
    fn reach_finds_the_contiguous_span() {
        let mut t = Trajectory::new(256);
        for n in 20..30 {
            t.insert(n, shift(1.0, 0.0), 25);
        }
        // links 20..29 connect frames 20..30.
        assert_eq!(t.reach(25), (20, 30));
    }

    #[test]
    fn sliding_window_incremental_inserts() {
        let mut t = Trajectory::new(256);
        // Initial frame 0 with span [-48, 48]
        for n in -48..48 {
            t.insert(n, shift(2.0, 1.0), 0);
        }
        assert_eq!(t.len(), 96);
        assert!((-48..48).all(|n| t.usable(n)));

        // Sliding window moves to frame 1: range [-47, 49]
        // Only link 48 needs to be inserted
        assert!(!t.has(48));
        t.insert(48, shift(2.0, 1.0), 1);
        assert!((-47..49).all(|n| t.usable(n)));
        assert_eq!(t.len(), 97);
    }
}
