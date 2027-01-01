//! The motion panorama: one composited background canvas for a run of frames.
//!
//! ## What it is
//!
//! Every frame in a contiguous run is inverse-transformed by the camera path
//! (see [`crate::trajectory`]) and folded into a single canvas anchored to one
//! *reference frame*'s source-pixel space. What comes out is the "un-panned"
//! scene: a stationary background wider and taller than any individual frame.
//!
//! Border fill then stops being a search. A canvas pixel that frame `T` never
//! covered is one transform away from a panorama cell that many other frames
//! did cover:
//!
//! ```text
//!   canvas --M(T)^-1--> source(T) --W(T -> ref)--> ref --offset--> panorama
//! ```
//!
//! ## Why it is worth the memory
//!
//! The streaming path has to fetch, align and reject per output frame, and its
//! reach is whatever the search window allows. The panorama pays that cost once
//! for the whole run and then answers any frame's border in a single bilinear
//! tap — including from footage hundreds of frames away, which no per-frame
//! window would reach.
//!
//! ## Bounding it
//!
//! Cells are 32 bytes and a long pan is unbounded, so the *frame range* is
//! trimmed to fit a cell budget rather than the resolution being reduced. A
//! border fill is read at 1:1 against the delivery format and a downscaled
//! panorama would be visibly soft exactly where the eye goes; dropping the
//! furthest frames instead costs reach, which degrades gracefully.

use rayon::prelude::*;

use crate::image::{Component, ImageView, Rgba};
use crate::math::{v2, Mat3};
use crate::ofx::OfxRectI;
use crate::photometric::Correction;
use crate::stitch::Accum;
use crate::trajectory::{FrameIx, Trajectory};
use crate::warp::is_empty_pixel;

/// 32 bytes per cell, so this is a 2 GB ceiling on the panorama itself.
/// Deliberately a constant rather than a parameter: it is a machine property,
/// not a look, and a user who lowers it gets a worse image with no way to see
/// why.
pub const DEFAULT_BUDGET_CELLS: usize = 64 << 20;

/// How the panorama is laid out over reference-frame source space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PanoPlan {
    /// Frame whose source-pixel space the panorama is anchored to.
    pub reference: FrameIx,
    /// Inclusive range of frames folded in.
    pub lo: FrameIx,
    pub hi: FrameIx,
    /// The Panorama Span this layout was built for.
    ///
    /// Recorded so a change to the control forces a rebuild. Comparing the
    /// realised `lo..hi` instead would not work: a plan trimmed by the budget or
    /// by the clip ends is narrower than requested through no fault of the
    /// user's, and would either never widen or rebuild on every frame.
    pub span: i32,
    /// Panorama cell (0, 0) sits at this point in reference coordinates.
    pub origin: (f64, f64),
    pub w: usize,
    pub h: usize,
}

impl PanoPlan {
    /// Reference source coordinates -> panorama cell coordinates.
    #[inline]
    pub fn from_reference(&self) -> Mat3 {
        Mat3::translation(-self.origin.0, -self.origin.1)
    }

    /// Panorama cell coordinates -> reference source coordinates.
    #[inline]
    pub fn to_reference(&self) -> Mat3 {
        Mat3::translation(self.origin.0, self.origin.1)
    }

    pub fn cells(&self) -> usize {
        self.w * self.h
    }
}

/// Grow `bb` to contain the four corners of `rect` mapped through `m`.
fn extend_bounds(bb: &mut (f64, f64, f64, f64), m: &Mat3, rect: OfxRectI) {
    for c in [
        v2(rect.x1 as f64, rect.y1 as f64),
        v2(rect.x2 as f64, rect.y1 as f64),
        v2(rect.x1 as f64, rect.y2 as f64),
        v2(rect.x2 as f64, rect.y2 as f64),
    ] {
        let p = m.transform_point(c);
        bb.0 = bb.0.min(p.x);
        bb.1 = bb.1.min(p.y);
        bb.2 = bb.2.max(p.x);
        bb.3 = bb.3.max(p.y);
    }
}

/// Choose a panorama layout covering as much of `[lo, hi]` as fits `budget`.
///
/// Frames are admitted outward from `reference`, so trimming always drops the
/// temporally furthest footage first — the part least likely to still match the
/// current frame's exposure and content anyway.
///
/// Returns `None` when even the reference frame alone will not fit, which means
/// the budget is smaller than one frame and the caller should stay on the
/// streaming path.
#[allow(clippy::too_many_arguments)]
pub fn plan(
    traj: &Trajectory,
    reference: FrameIx,
    lo: FrameIx,
    hi: FrameIx,
    frame_rect: OfxRectI,
    budget: usize,
    span: i32,
) -> Option<PanoPlan> {
    let mut bb = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    extend_bounds(&mut bb, &Mat3::IDENTITY, frame_rect);

    let fits = |bb: (f64, f64, f64, f64)| -> Option<(usize, usize)> {
        let w = (bb.2.ceil() - bb.0.floor()) as i64;
        let h = (bb.3.ceil() - bb.1.floor()) as i64;
        if w <= 0 || h <= 0 {
            return None;
        }
        let (w, h) = (w as usize, h as usize);
        (w.checked_mul(h)? <= budget).then_some((w, h))
    };

    let (mut w, mut h) = fits(bb)?;
    let (mut used_lo, mut used_hi) = (reference, reference);

    // Widen outward one frame at a time, alternating direction, and stop at the
    // first frame that would breach the budget.
    let mut want_lo = reference;
    let mut want_hi = reference;
    loop {
        let can_lo = want_lo > lo;
        let can_hi = want_hi < hi;
        if !can_lo && !can_hi {
            break;
        }
        // Alternate so the run stays centred on the reference.
        let take_lo = can_lo && (!can_hi || (reference - want_lo) <= (want_hi - reference));
        let cand = if take_lo { want_lo - 1 } else { want_hi + 1 };

        let Some(c) = traj.chain(cand, reference) else {
            // The path to this frame is not solved, so nothing beyond it is
            // reachable in this direction either.
            if take_lo {
                want_lo = lo;
            } else {
                want_hi = hi;
            }
            if want_lo == lo && want_hi == hi {
                break;
            }
            continue;
        };

        let mut trial = bb;
        extend_bounds(&mut trial, &c.warp, frame_rect);
        match fits(trial) {
            Some((tw, th)) => {
                bb = trial;
                w = tw;
                h = th;
                if take_lo {
                    want_lo = cand;
                    used_lo = cand;
                } else {
                    want_hi = cand;
                    used_hi = cand;
                }
            }
            None => break,
        }
    }

    Some(PanoPlan {
        reference,
        lo: used_lo,
        hi: used_hi,
        span,
        origin: (bb.0.floor(), bb.1.floor()),
        w,
        h,
    })
}

/// A built panorama and the plan it was built from.
pub struct Panorama {
    pub plan: Option<PanoPlan>,
    cells: Vec<Accum>,
    /// Frames already folded in, so a re-render of the same run is free.
    built: Vec<FrameIx>,
    /// The first-writer preference weight this panorama was accumulated with.
    pub first_writer: f32,
    /// Every frame of the plan has been offered. The caller sets this, because
    /// some frames may turn out to be unreadable.
    pub complete: bool,
}

impl Panorama {
    pub fn new() -> Panorama {
        Panorama {
            plan: None,
            cells: Vec::new(),
            built: Vec::new(),
            first_writer: 0.0,
            complete: false,
        }
    }

    pub fn is_valid(&self) -> bool {
        self.plan.is_some() && !self.cells.is_empty()
    }

    /// Frames folded in so far.
    pub fn contributors(&self) -> usize {
        self.built.len()
    }

    pub fn has_frame(&self, n: FrameIx) -> bool {
        self.built.contains(&n)
    }

    /// Adopt `plan`, reallocating and clearing only if the layout changed.
    ///
    /// Returns `true` when the buffer was reset, i.e. the caller must re-fold
    /// every frame.
    pub fn reset_to(&mut self, plan: PanoPlan) -> bool {
        if self.plan == Some(plan) && self.cells.len() == plan.cells() {
            return false;
        }
        self.cells.clear();
        self.cells.resize(plan.cells(), Accum::EMPTY);
        self.built.clear();
        self.complete = false;
        self.plan = Some(plan);
        true
    }

    pub fn clear(&mut self) {
        self.cells.iter_mut().for_each(|c| *c = Accum::EMPTY);
        self.built.clear();
        self.complete = false;
    }

    /// The color of one cell, or `None` if no frame covered it.
    pub fn cell(&self, x: usize, y: usize) -> Option<Rgba> {
        let cell = self.cells.get(y * self.plan?.w + x)?;
        cell.is_filled().then(|| cell.resolved())
    }

    /// The order frames should be folded in: outward from the reference.
    ///
    /// This matters. [`Accum::offer`] anchors its consensus on the *first*
    /// accepted sample, so whichever frame lands first decides what counts as
    /// background for that cell. Going outward from the reference means the
    /// anchor comes from the frame temporally closest to it — the one whose
    /// exposure and content best match what the border needs to blend into —
    /// instead of whichever end of the run happened to be iterated first.
    pub fn fold_order(&self) -> Vec<FrameIx> {
        let Some(p) = self.plan else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity((p.hi - p.lo + 1).max(0) as usize);
        if p.reference >= p.lo && p.reference <= p.hi {
            out.push(p.reference);
        }
        let mut d = 1;
        loop {
            let lo = p.reference - d;
            let hi = p.reference + d;
            let mut pushed = false;
            if lo >= p.lo {
                out.push(lo);
                pushed = true;
            }
            if hi <= p.hi {
                out.push(hi);
                pushed = true;
            }
            if !pushed {
                break;
            }
            d += 1;
        }
        out
    }

    /// Fold one source frame into the panorama.
    ///
    /// `to_reference` is `W(n -> reference)`, and `photo` is the matching
    /// exposure correction into the reference frame — a consensus assembled from
    /// frames metered differently is a consensus of the wrong thing.
    ///
    /// Returns the number of cells that accepted a sample.
    ///
    /// `first_writer` controls the weighting between first-writer persistence (1.0)
    /// and pure consensus averaging (0.0).
    #[allow(clippy::too_many_arguments)]
    pub fn fold<C: Component>(
        &mut self,
        n: FrameIx,
        src: &ImageView<'_, C>,
        to_reference: Mat3,
        weight: f32,
        feather: f32,
        ghost_threshold: f32,
        reject_empty: bool,
        empty_eps: f32,
        first_writer: f32,
        photo: &Correction,
    ) -> usize {
        let Some(plan) = self.plan else { return 0 };
        if self.built.contains(&n) {
            return 0;
        }
        self.first_writer = first_writer;

        // Destination-driven: for each panorama cell, back-project into this
        // frame and sample. Same reasoning as every other kernel here — no
        // scatter races, so it parallelises over rows for free.
        let cell_to_src = to_reference.inverse() * plan.to_reference();
        let src_to_cell = plan.from_reference() * to_reference;
        let w = plan.w;

        let corners = [
            v2(src.bounds.x1 as f64, src.bounds.y1 as f64),
            v2(src.bounds.x2 as f64, src.bounds.y1 as f64),
            v2(src.bounds.x1 as f64, src.bounds.y2 as f64),
            v2(src.bounds.x2 as f64, src.bounds.y2 as f64),
        ];
        let mut min_x = f64::MAX;
        let mut min_y = f64::MAX;
        let mut max_x = f64::MIN;
        let mut max_y = f64::MIN;
        for c in corners {
            let p = src_to_cell.transform_point(c);
            min_x = min_x.min(p.x);
            min_y = min_y.min(p.y);
            max_x = max_x.max(p.x);
            max_y = max_y.max(p.y);
        }

        // Add 1-pixel margin for bilinear filtering and rounding
        let min_row = ((min_y - 1.0).floor() as isize).clamp(0, plan.h as isize) as usize;
        let max_row = ((max_y + 1.0).ceil() as isize).clamp(0, plan.h as isize) as usize;
        let min_col = ((min_x - 1.0).floor() as isize).clamp(0, plan.w as isize) as usize;
        let max_col = ((max_x + 1.0).ceil() as isize).clamp(0, plan.w as isize) as usize;

        if min_row >= max_row || min_col >= max_col {
            self.built.push(n);
            return 0;
        }

        let photo_lut = photo.bake_lut();
        let affine = cell_to_src.is_affine();
        let (m00, m01, m02) = (cell_to_src.m[0][0], cell_to_src.m[0][1], cell_to_src.m[0][2]);
        let (m10, m11, m12) = (cell_to_src.m[1][0], cell_to_src.m[1][1], cell_to_src.m[1][2]);
        let span_w = max_col - min_col;
        let lo_x = src.bounds.x1 as f64 + 0.5;
        let hi_x = src.bounds.x2 as f64 - 0.5;
        let lo_y = src.bounds.y1 as f64 + 0.5;
        let hi_y = src.bounds.y2 as f64 - 0.5;

        let accepted: usize = self
            .cells[min_row * w..max_row * w]
            .par_chunks_mut(w)
            .enumerate()
            .map(|(r_offset, cells)| {
                let row = min_row + r_offset;
                let cy = row as f64 + 0.5;
                let (c_lo, c_hi) = if affine {
                    let x0 = m00 * (min_col as f64 + 0.5) + m01 * cy + m02;
                    let y0 = m10 * (min_col as f64 + 0.5) + m11 * cy + m12;
                    let (mut t_min, mut t_max) = (0.0f64, span_w.saturating_sub(1) as f64);
                    let mut clip = |p0: f64, dp: f64, min_b: f64, max_b: f64| -> bool {
                        if dp > 0.0 {
                            t_min = t_min.max((min_b - p0) / dp);
                            t_max = t_max.min((max_b - p0) / dp);
                        } else if dp < 0.0 {
                            t_min = t_min.max((max_b - p0) / dp);
                            t_max = t_max.min((min_b - p0) / dp);
                        } else if p0 < min_b || p0 > max_b {
                            return false;
                        }
                        t_min <= t_max
                    };
                    if clip(x0, m00, lo_x - 1.0, hi_x + 1.0)
                        && clip(y0, m10, lo_y - 1.0, hi_y + 1.0)
                    {
                        let a = (t_min.floor().max(0.0) as usize).min(span_w);
                        let b = ((t_max.ceil() + 1.0).max(0.0) as usize).min(span_w);
                        (min_col + a, min_col + b)
                    } else {
                        return 0usize;
                    }
                } else {
                    (min_col, max_col)
                };
                if c_lo >= c_hi {
                    return 0usize;
                }

                let mut px = m00 * (c_lo as f64 + 0.5) + m01 * cy + m02;
                let mut py = m10 * (c_lo as f64 + 0.5) + m11 * cy + m12;
                let mut hits = 0usize;
                for (col_offset, cell) in cells[c_lo..c_hi].iter_mut().enumerate() {
                    let (sx, sy) = if affine {
                        (px, py)
                    } else {
                        let p = cell_to_src.transform_point(v2((c_lo + col_offset) as f64 + 0.5, cy));
                        (p.x, p.y)
                    };
                    px += m00;
                    py += m10;
                    if !src.contains_footprint(sx, sy, 0.0) {
                        continue;
                    }
                    let edge_w = crate::stitch::seam_blend(src.edge_distance(sx, sy), feather);
                    if edge_w <= 0.0 {
                        continue;
                    }
                    let color = src.sample_bilinear(sx, sy);
                    // Tested as stored, for the same reason as accumulate_frame.
                    if reject_empty && is_empty_pixel(&color, empty_eps) {
                        continue;
                    }
                    let color = if photo_lut.is_noop() {
                        color
                    } else {
                        photo_lut.apply(&color)
                    };
                    if cell.offer_weighted(&color, edge_w * weight, ghost_threshold, first_writer) {
                        hits += 1;
                    }
                }
                hits
            })
            .sum();

        self.built.push(n);
        accepted
    }

    /// Sample the composited background at panorama cell coordinates.
    ///
    /// Returns `None` for cells no frame ever covered, so the caller can fall
    /// through to the residual fill rather than blending toward black.
    #[inline]
    pub fn sample(&self, px: f64, py: f64) -> Option<Rgba> {
        let plan = self.plan?;
        let (w, h) = (plan.w, plan.h);
        let fx = px - 0.5;
        let fy = py - 0.5;
        let x0 = fx.floor();
        let y0 = fy.floor();
        if x0 < -1.0 || y0 < -1.0 || x0 > w as f64 || y0 > h as f64 {
            return None;
        }
        let u = (fx - x0) as f32;
        let v = (fy - y0) as f32;
        let xa = (x0 as isize).clamp(0, w as isize - 1) as usize;
        let xb = (x0 as isize + 1).clamp(0, w as isize - 1) as usize;
        let ya = (y0 as isize).clamp(0, h as isize - 1) as usize;
        let yb = (y0 as isize + 1).clamp(0, h as isize - 1) as usize;

        let c00 = &self.cells[ya * w + xa];
        let c10 = &self.cells[ya * w + xb];
        let c01 = &self.cells[yb * w + xa];
        let c11 = &self.cells[yb * w + xb];

        // Weighting by coverage as well as by position keeps the edge of the
        // panorama from fading toward black: an uncovered neighbour contributes
        // nothing instead of contributing zero.
        let mut acc = [0.0f32; 4];
        let mut wsum = 0.0f32;
        for (c, bw) in [
            (c00, (1.0 - u) * (1.0 - v)),
            (c10, u * (1.0 - v)),
            (c01, (1.0 - u) * v),
            (c11, u * v),
        ] {
            if !c.is_filled() || bw <= 0.0 {
                continue;
            }
            let col = c.resolved();
            for k in 0..4 {
                acc[k] += col[k] * bw;
            }
            wsum += bw;
        }
        if wsum <= 0.0 {
            return None;
        }
        let inv = 1.0 / wsum;
        Some([acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv])
    }

    /// How many frames agreed on this cell — drives the diagnostic view.
    #[inline]
    pub fn layers_at(&self, px: f64, py: f64) -> u32 {
        let Some(plan) = self.plan else { return 0 };
        let x = px.floor();
        let y = py.floor();
        if x < 0.0 || y < 0.0 || x >= plan.w as f64 || y >= plan.h as f64 {
            return 0;
        }
        self.cells[y as usize * plan.w + x as usize].layers
    }

    /// Full chain from canvas pixels to panorama cells for the frame at `t`.
    ///
    /// `canvas_to_src` is `M(T)^-1`; `to_reference` is `W(T -> reference)`.
    pub fn canvas_to_cells(&self, canvas_to_src: Mat3, to_reference: Mat3) -> Option<Mat3> {
        let plan = self.plan?;
        Some(plan.from_reference() * to_reference * canvas_to_src)
    }

    /// Bytes currently held, for the diagnostics.
    pub fn footprint_bytes(&self) -> usize {
        self.cells.len() * std::mem::size_of::<Accum>()
    }
}

impl Default for Panorama {
    fn default() -> Self {
        Panorama::new()
    }
}

/// Blend the streaming (temporally nearest) fill against the panorama
/// (consensus background).
///
/// `mix` is the user's Border Source: 0 keeps the nearest-frame reconstruction,
/// 1 takes the composited background, and the middle cross-fades. Either side
/// may be absent, in which case the other is used outright — a missing
/// contribution must never darken the result.
#[inline]
pub fn blend_sources(nearest: Option<Rgba>, consensus: Option<Rgba>, mix: f32) -> Option<Rgba> {
    match (nearest, consensus) {
        (Some(n), Some(c)) => Some(crate::image::lerp_rgba(&n, &c, mix.clamp(0.0, 1.0))),
        (Some(n), None) => Some(n),
        (None, Some(c)) => Some(c),
        (None, None) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trajectory::Link;

    fn rect(w: i32, h: i32) -> OfxRectI {
        OfxRectI {
            x1: 0,
            y1: 0,
            x2: w,
            y2: h,
        }
    }

    fn straight_pan(n: i64, dx: f64) -> Trajectory {
        let mut t = Trajectory::new(4096);
        for i in -n..n {
            t.insert(
                i,
                Link {
                    warp: Mat3::translation(dx, 0.0),
                    confidence: 1.0,
                },
                0,
            );
        }
        t
    }

    #[test]
    fn plan_covers_the_swept_extent() {
        let t = straight_pan(50, 35.0);
        let p = plan(&t, 0, -10, 10, rect(1920, 1080), DEFAULT_BUDGET_CELLS, 10).unwrap();
        // 10 frames each way at 35px = 350px of travel on each side.
        assert_eq!(p.lo, -10);
        assert_eq!(p.hi, 10);
        assert!(
            p.w >= 1920 + 700 - 1 && p.w <= 1920 + 700 + 2,
            "width {} should span the frame plus the sweep",
            p.w
        );
        assert_eq!(p.h, 1080, "a horizontal pan must not grow the height");
    }

    #[test]
    fn plan_trims_the_range_to_fit_the_budget() {
        let t = straight_pan(2000, 35.0);
        // Room for the frame plus only a little sweep.
        let budget = 2600 * 1080;
        let p = plan(&t, 0, -1000, 1000, rect(1920, 1080), budget, 1000).unwrap();
        assert!(p.cells() <= budget, "plan breached the budget: {}", p.cells());
        assert!(p.lo > -1000 && p.hi < 1000, "range should have been trimmed");
        // Trimming is symmetric about the reference.
        assert!(
            (p.reference - p.lo - (p.hi - p.reference)).abs() <= 1,
            "trim should stay centred: {p:?}"
        );
    }

    #[test]
    fn plan_refuses_when_a_single_frame_will_not_fit() {
        let t = straight_pan(10, 35.0);
        assert!(plan(&t, 0, -5, 5, rect(1920, 1080), 1000, 5).is_none());
    }

    #[test]
    fn fold_order_walks_outward_from_the_reference() {
        let mut p = Panorama::new();
        p.reset_to(PanoPlan {
            reference: 100,
            lo: 98,
            hi: 102,
            span: 8,
            origin: (0.0, 0.0),
            w: 4,
            h: 4,
        });
        assert_eq!(p.fold_order(), vec![100, 99, 101, 98, 102]);
    }

    #[test]
    fn fold_order_handles_an_off_centre_range() {
        let mut p = Panorama::new();
        p.reset_to(PanoPlan {
            reference: 10,
            lo: 9,
            hi: 14,
            span: 8,
            origin: (0.0, 0.0),
            w: 4,
            h: 4,
        });
        assert_eq!(p.fold_order(), vec![10, 9, 11, 12, 13, 14]);
    }

    #[test]
    fn reset_is_a_no_op_for_an_unchanged_plan() {
        let plan = PanoPlan {
            reference: 0,
            lo: -1,
            hi: 1,
            span: 8,
            origin: (0.0, 0.0),
            w: 8,
            h: 8,
        };
        let mut p = Panorama::new();
        assert!(p.reset_to(plan), "first adoption must allocate");
        p.built.push(0);
        assert!(!p.reset_to(plan), "an identical plan must not clear the buffer");
        assert_eq!(p.contributors(), 1, "folded frames must survive");
    }

    #[test]
    fn sample_reports_uncovered_cells_rather_than_black() {
        let plan = PanoPlan {
            reference: 0,
            lo: 0,
            hi: 0,
            span: 8,
            origin: (0.0, 0.0),
            w: 4,
            h: 4,
        };
        let mut p = Panorama::new();
        p.reset_to(plan);
        assert!(p.sample(1.5, 1.5).is_none(), "nothing folded in yet");

        // Fill one cell and check it reads back, and that its uncovered
        // neighbours do not drag it toward black.
        // Cell (1, 1) of a 4-wide grid.
        p.cells[5].offer(&[0.4, 0.6, 0.8, 1.0], 1.0, 1.0);
        let got = p.sample(1.5, 1.5).unwrap();
        assert!((got[0] - 0.4).abs() < 1e-6 && (got[2] - 0.8).abs() < 1e-6, "{got:?}");
        let edge = p.sample(2.0, 1.5).unwrap();
        assert!(
            (edge[0] - 0.4).abs() < 1e-6,
            "a half-covered tap must use the covered neighbour, not average in a hole: {edge:?}"
        );
    }

    #[test]
    fn blend_prefers_whichever_source_exists() {
        let n = [1.0, 0.0, 0.0, 1.0];
        let c = [0.0, 0.0, 1.0, 1.0];
        assert_eq!(blend_sources(Some(n), None, 1.0).unwrap()[0], 1.0);
        assert_eq!(blend_sources(None, Some(c), 0.0).unwrap()[2], 1.0);
        assert!(blend_sources(None, None, 0.5).is_none());
        let mid = blend_sources(Some(n), Some(c), 0.5).unwrap();
        assert!((mid[0] - 0.5).abs() < 1e-6 && (mid[2] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn first_writer_preference_controls_overlap_weighting() {
        let plan = PanoPlan {
            reference: 0,
            lo: 0,
            hi: 1,
            span: 1,
            origin: (0.0, 0.0),
            w: 10,
            h: 10,
        };

        let data0 = vec![0.2f32; 10 * 10 * 4];
        let data1 = vec![0.8f32; 10 * 10 * 4];
        let view0 = unsafe { ImageView::new(data0.as_ptr(), (10 * 4 * 4) as isize, rect(10, 10)).unwrap() };
        let view1 = unsafe { ImageView::new(data1.as_ptr(), (10 * 4 * 4) as isize, rect(10, 10)).unwrap() };

        // Test 1: first_writer = 0.0 (pure consensus) -> (0.2 + 0.8) / 2 = 0.5
        let mut p_consensus = Panorama::new();
        p_consensus.reset_to(plan);
        p_consensus.fold(0, &view0, Mat3::IDENTITY, 1.0, 0.0, 1.0, false, 0.0, 0.0, &Correction::NONE);
        p_consensus.fold(1, &view1, Mat3::IDENTITY, 1.0, 0.0, 1.0, false, 0.0, 0.0, &Correction::NONE);
        let sample = p_consensus.sample(5.5, 5.5).unwrap();
        assert!((sample[0] - 0.5).abs() < 1e-5, "consensus sample should be 0.5, got {}", sample[0]);

        // Test 2: first_writer = 1.0 (pure first-writer) -> 0.2
        let mut p_first = Panorama::new();
        p_first.reset_to(plan);
        p_first.fold(0, &view0, Mat3::IDENTITY, 1.0, 0.0, 1.0, false, 0.0, 1.0, &Correction::NONE);
        p_first.fold(1, &view1, Mat3::IDENTITY, 1.0, 0.0, 1.0, false, 0.0, 1.0, &Correction::NONE);
        let sample = p_first.sample(5.5, 5.5).unwrap();
        assert!((sample[0] - 0.2).abs() < 1e-5, "first-writer sample should be 0.2, got {}", sample[0]);

        // Test 3: first_writer = 0.5 -> (0.2 * 1.0 + 0.8 * 0.5) / 1.5 = 0.6 / 1.5 = 0.4
        let mut p_half = Panorama::new();
        p_half.reset_to(plan);
        p_half.fold(0, &view0, Mat3::IDENTITY, 1.0, 0.0, 1.0, false, 0.0, 0.5, &Correction::NONE);
        p_half.fold(1, &view1, Mat3::IDENTITY, 1.0, 0.0, 1.0, false, 0.0, 0.5, &Correction::NONE);
        let sample = p_half.sample(5.5, 5.5).unwrap();
        assert!((sample[0] - 0.4).abs() < 1e-5, "half first-writer sample should be 0.4, got {}", sample[0]);
    }
}
