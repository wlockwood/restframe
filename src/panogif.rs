//! Progressive panorama ("panogif"): the shot un-panned, built up as it plays.
//!
//! ## What it is
//!
//! Every frame is inverse-transformed by the camera path into one canvas
//! anchored to a single *anchor frame*, and the live frame is composited on top
//! of that canvas at its tracked position. The output is in canvas space, so the
//! camera motion is gone: the scene stands still and the video window drifts
//! across the accumulated background.
//!
//! ## Earliest frame wins
//!
//! Unlike [`crate::panorama`], which averages every contributor into a consensus
//! background, this canvas is *first-writer-wins*: a cell keeps the pixels of
//! the earliest frame that ever saw it, and later frames only paint where
//! nothing has been painted yet. That is what produces the characteristic look —
//! the canvas is a record of the shot's first pass over each part of the scene,
//! with each frame's rectangle visible where it extended the known world.
//!
//! It also makes the whole thing incremental. Cells remember *which* frame
//! claimed them, so:
//!
//! * advancing a frame folds exactly one new frame ([`PanoGif::fold_under`]);
//! * scrubbing backwards is a single pass that drops every cell claimed after
//!   the target ([`PanoGif::rewind_to`]) — exact, and with no frame decoding.
//!
//! ## One exposure for the whole output
//!
//! A canvas assembled from frames shot minutes and several stops apart is a
//! patchwork of exposures, and the live frame sitting on top is a rectangle of
//! yet another one. Both the fold and the composite therefore take a
//! [`Correction`], and the caller passes the chain into the *anchor* frame's
//! exposure — so every pixel of the output, canvas and live alike, is in one
//! photometric space. Nothing flickers as auto-exposure hunts, and the live
//! frame sits in the canvas instead of on it.
//!
//! ## Bounding it
//!
//! The canvas has to cover the whole run before the first frame is rendered,
//! otherwise the output would change size as the shot pans and no video encoder
//! would take it. A run that overflows the cell budget is *scaled down* rather
//! than trimmed: dropping the end of the clip would silently deliver something
//! other than "the whole video", while a slightly softer canvas still shows it.

use rayon::prelude::*;

use crate::image::{store_rgba, Component, ImageView, Rgba, RowWriter};
use crate::math::{v2, Mat3};
use crate::ofx::OfxRectI;
use crate::photometric::Correction;
use crate::trajectory::{FrameIx, Trajectory};

/// 20 bytes per cell, so this is a 2 GB ceiling on the canvas itself.
pub const PANOGIF_BUDGET_CELLS: usize = (2 << 30) / 20;

/// Single-axis safety cap so extreme 1D pans never create unallocatable or
/// un-exportable ribbons even when total cell count fits the budget.
pub const MAX_CANVAS_DIM: usize = 32768;

/// Sentinel for a cell no frame has claimed.
pub const NO_WRITER: u32 = u32::MAX;

/// How the canvas is laid out over anchor-frame source space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PanoGifPlan {
    /// Frame whose source-pixel space the canvas is anchored to.
    pub anchor: FrameIx,
    /// Inclusive range of frames this canvas is sized for.
    pub lo: FrameIx,
    pub hi: FrameIx,
    /// Canvas cell (0, 0) sits at this point in anchor coordinates.
    pub origin: (f64, f64),
    /// Canvas pixels per anchor pixel. `1.0` unless the run overflowed the
    /// budget and the canvas had to be scaled down to fit.
    pub scale: f64,
    pub w: usize,
    pub h: usize,
}

impl PanoGifPlan {
    /// Anchor-frame source coordinates -> canvas cell coordinates.
    #[inline]
    pub fn from_anchor(&self) -> Mat3 {
        Mat3::scale(self.scale, self.scale) * Mat3::translation(-self.origin.0, -self.origin.1)
    }

    /// Canvas cell coordinates -> anchor-frame source coordinates.
    #[inline]
    pub fn to_anchor(&self) -> Mat3 {
        Mat3::translation(self.origin.0, self.origin.1) * Mat3::scale(1.0 / self.scale, 1.0 / self.scale)
    }

    #[inline]
    pub fn cells(&self) -> usize {
        self.w * self.h
    }

    #[inline]
    pub fn rect(&self) -> OfxRectI {
        OfxRectI {
            x1: 0,
            y1: 0,
            x2: self.w as i32,
            y2: self.h as i32,
        }
    }

    /// Slot a frame index occupies in the writer table.
    #[inline]
    fn slot(&self, n: FrameIx) -> Option<u32> {
        if n < self.lo || n > self.hi {
            return None;
        }
        u32::try_from(n - self.lo).ok()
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

/// Size a canvas covering every frame in `lo..=hi` that the trajectory can reach.
///
/// Frames the camera path cannot reach from `anchor` are skipped rather than
/// aborting the plan: a tracking break part-way through a clip should cost the
/// footage past the break, not the whole effect. Callers that care where the
/// break is should bound `lo`/`hi` with [`Trajectory::reach`] first.
///
/// Returns `None` when not one frame is reachable, or when the run degenerates.
pub fn plan_all(
    traj: &Trajectory,
    anchor: FrameIx,
    lo: FrameIx,
    hi: FrameIx,
    frame_rect: OfxRectI,
    budget: usize,
) -> Option<PanoGifPlan> {
    if hi < lo || frame_rect.is_empty() || budget == 0 {
        return None;
    }

    let mut bb = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    let mut reached = 0usize;
    for n in lo..=hi {
        let Some(c) = traj.chain(n, anchor) else {
            continue;
        };
        extend_bounds(&mut bb, &c.warp, frame_rect);
        reached += 1;
    }
    if reached == 0 {
        return None;
    }

    let raw_w = bb.2 - bb.0;
    let raw_h = bb.3 - bb.1;
    if !(raw_w.is_finite() && raw_h.is_finite()) || raw_w <= 0.0 || raw_h <= 0.0 {
        return None;
    }

    // Scale to fit both total cell budget and single-axis cap rather than
    // dropping frames — see the module note. Compute via sqrt so huge
    // dimensions cannot overflow `raw_w * raw_h` to infinity.
    let dims = |s: f64| -> (usize, usize) {
        (
            (raw_w * s).ceil().max(1.0) as usize,
            (raw_h * s).ceil().max(1.0) as usize,
        )
    };

    let area = raw_w * raw_h;
    let mut scale = if area.is_finite() {
        if area > budget as f64 {
            (budget as f64 / area).sqrt()
        } else {
            1.0
        }
    } else {
        ((budget as f64).sqrt() / (raw_w.sqrt() * raw_h.sqrt())).min(1.0)
    };

    let max_dim = MAX_CANVAS_DIM as f64;
    if raw_w * scale > max_dim {
        scale = scale.min(max_dim / raw_w);
    }
    if raw_h * scale > max_dim {
        scale = scale.min(max_dim / raw_h);
    }
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }

    let (mut w, mut h) = dims(scale);

    // Rounding each axis up can push the product back over the budget or axis
    // cap, so converge on the real answer instead of trusting the closed form.
    let mut tries = 0;
    while w > MAX_CANVAS_DIM || h > MAX_CANVAS_DIM || w.saturating_mul(h) > budget {
        if tries >= 32 || scale <= f64::EPSILON {
            return None;
        }
        let area_factor = if w.saturating_mul(h) > budget {
            (budget as f64 / (w as f64 * h as f64)).sqrt()
        } else {
            1.0
        };
        let dim_factor = (max_dim / w.max(h) as f64).min(1.0);
        scale *= area_factor.min(dim_factor).min(0.999);
        if !scale.is_finite() || scale <= 0.0 {
            return None;
        }
        let next = dims(scale);
        w = next.0;
        h = next.1;
        tries += 1;
    }
    if w == 0 || h == 0 {
        return None;
    }

    Some(PanoGifPlan {
        anchor,
        lo,
        hi,
        origin: (bb.0, bb.1),
        scale,
        w,
        h,
    })
}

/// The progressive canvas.
pub struct PanoGif {
    pub plan: Option<PanoGifPlan>,
    color: Vec<Rgba>,
    /// Which frame claimed each cell, as a slot index, or [`NO_WRITER`].
    writer: Vec<u32>,
    /// Number of cells currently claimed, kept in sync for O(1) `coverage()`.
    claimed_cells: usize,
    /// Highest frame folded in so far.
    through: Option<FrameIx>,
}

impl Default for PanoGif {
    fn default() -> Self {
        Self::new()
    }
}

impl PanoGif {
    pub fn new() -> PanoGif {
        PanoGif {
            plan: None,
            color: Vec::new(),
            writer: Vec::new(),
            claimed_cells: 0,
            through: None,
        }
    }

    pub fn is_valid(&self) -> bool {
        self.plan.is_some() && !self.writer.is_empty()
    }

    /// A small copy of the canvas, transparent where nothing has been seen.
    #[cfg(feature = "cli")]
    pub(crate) fn picture(&self) -> Option<crate::viewer::Color> {
        let plan = self.plan?;
        Some(crate::viewer::Color::sample(plan.w, plan.h, |x, y| {
            let k = y * plan.w + x;
            if self.writer[k] == NO_WRITER { [0; 4] } else { self.color[k].map(u8::from_f32) }
        }))
    }

    /// Highest frame folded in, or `None` when the canvas is empty.
    pub fn through(&self) -> Option<FrameIx> {
        self.through
    }

    /// Fraction of cells that have been claimed. O(1).
    #[inline]
    pub fn coverage(&self) -> f64 {
        if self.writer.is_empty() {
            return 0.0;
        }
        self.claimed_cells as f64 / self.writer.len() as f64
    }

    /// Adopt `plan`, reallocating and clearing only if the layout changed.
    ///
    /// Returns `true` when the canvas was reset, i.e. the caller must re-fold.
    pub fn reset_to(&mut self, plan: PanoGifPlan) -> bool {
        if self.plan == Some(plan) && self.writer.len() == plan.cells() {
            return false;
        }
        self.color.clear();
        self.color.resize(plan.cells(), [0.0; 4]);
        self.writer.clear();
        self.writer.resize(plan.cells(), NO_WRITER);
        self.claimed_cells = 0;
        self.through = None;
        self.plan = Some(plan);
        true
    }

    pub fn clear(&mut self) {
        self.color.iter_mut().for_each(|c| *c = [0.0; 4]);
        self.writer.iter_mut().for_each(|w| *w = NO_WRITER);
        self.claimed_cells = 0;
        self.through = None;
    }

    /// Fold one frame in *underneath* everything already painted.
    ///
    /// `to_anchor` is `W(n -> anchor)`. Only cells no earlier frame claimed are
    /// written, so folding in ascending frame order gives earliest-wins. Returns
    /// the number of cells this frame claimed.
    ///
    /// `inset` is how far inside the source rectangle a sample must sit; half a
    /// pixel or more keeps the clamped edge of the bilinear footprint from
    /// smearing the frame's own border across the canvas.
    ///
    /// `photo` puts this frame into the anchor's exposure on the way in, so the
    /// canvas is photometrically consistent no matter how far auto-exposure
    /// drifted over the run. Pass [`Correction::NONE`] to store frames as shot.
    pub fn fold_under<C: Component>(
        &mut self,
        n: FrameIx,
        src: &ImageView<'_, C>,
        to_anchor: Mat3,
        inset: f64,
        photo: &Correction,
    ) -> usize {
        let Some(plan) = self.plan else { return 0 };
        let Some(slot) = plan.slot(n) else { return 0 };

        let from_anchor = plan.from_anchor();
        let src_to_cell = from_anchor * to_anchor;
        let cell_to_src = src_to_cell.inverse();
        let w = plan.w;

        // Only touch the rows this frame can reach.
        let mut bb = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
        extend_bounds(&mut bb, &src_to_cell, src.bounds);
        let min_row = ((bb.1 - 1.0).floor() as isize).clamp(0, plan.h as isize) as usize;
        let max_row = ((bb.3 + 1.0).ceil() as isize).clamp(0, plan.h as isize) as usize;
        let min_col = ((bb.0 - 1.0).floor() as isize).clamp(0, plan.w as isize) as usize;
        let max_col = ((bb.2 + 1.0).ceil() as isize).clamp(0, plan.w as isize) as usize;

        if min_row >= max_row || min_col >= max_col {
            self.through = Some(self.through.map_or(n, |t| t.max(n)));
            return 0;
        }

        let photo_lut = photo.bake_lut();
        let affine = cell_to_src.is_affine();
        let (m00, m01, m02) = (cell_to_src.m[0][0], cell_to_src.m[0][1], cell_to_src.m[0][2]);
        let (m10, m11, m12) = (cell_to_src.m[1][0], cell_to_src.m[1][1], cell_to_src.m[1][2]);

        let claimed: usize = self.color[min_row * w..max_row * w]
            .par_chunks_mut(w)
            .zip(self.writer[min_row * w..max_row * w].par_chunks_mut(w))
            .enumerate()
            .map(|(r_offset, (colors, writers))| {
                let row = min_row + r_offset;
                let cy = row as f64 + 0.5;
                let mut px = m00 * (min_col as f64 + 0.5) + m01 * cy + m02;
                let mut py = m10 * (min_col as f64 + 0.5) + m11 * cy + m12;
                let mut hits = 0usize;
                for (col_offset, (cell, mark)) in colors[min_col..max_col]
                    .iter_mut()
                    .zip(writers[min_col..max_col].iter_mut())
                    .enumerate()
                {
                    let (sx, sy) = if affine {
                        (px, py)
                    } else {
                        let col = min_col + col_offset;
                        let p = cell_to_src.transform_point(v2(col as f64 + 0.5, cy));
                        (p.x, p.y)
                    };
                    px += m00;
                    py += m10;
                    if *mark != NO_WRITER {
                        continue;
                    }
                    if !src.contains_footprint(sx, sy, inset) {
                        continue;
                    }
                    let c = src.sample_bilinear(sx, sy);
                    *cell = if photo_lut.is_noop() {
                        c
                    } else {
                        photo_lut.apply(&c)
                    };
                    *mark = slot;
                    hits += 1;
                }
                hits
            })
            .sum();

        self.claimed_cells += claimed;
        self.through = Some(self.through.map_or(n, |t| t.max(n)));
        claimed
    }

    /// Drop every cell claimed by a frame later than `n`.
    ///
    /// Exact, because a cell records which frame claimed it: after this the
    /// canvas holds precisely what folding `lo..=n` in order would have
    /// produced. Scrubbing backwards costs one pass and no frame decoding.
    pub fn rewind_to(&mut self, n: FrameIx) {
        let Some(plan) = self.plan else { return };
        match self.through {
            None => return,
            Some(t) if t <= n => return,
            Some(_) => {}
        }

        if n < plan.lo {
            self.clear();
            return;
        }
        let keep = plan.slot(n).unwrap_or(u32::MAX - 1);

        let cleared: usize = self
            .color
            .par_iter_mut()
            .zip(self.writer.par_iter_mut())
            .map(|(c, w)| {
                if *w != NO_WRITER && *w > keep {
                    *w = NO_WRITER;
                    *c = [0.0; 4];
                    1usize
                } else {
                    0usize
                }
            })
            .sum();
        self.claimed_cells = self.claimed_cells.saturating_sub(cleared);
        self.through = Some(n);
    }

    /// Colour of a canvas cell, or `None` if nothing has claimed it.
    #[inline]
    pub fn cell(&self, col: usize, row: usize) -> Option<Rgba> {
        let plan = self.plan?;
        if col >= plan.w || row >= plan.h {
            return None;
        }
        let i = row * plan.w + col;
        (self.writer[i] != NO_WRITER).then(|| self.color[i])
    }

    /// Which frame claimed a cell, for age/debug views.
    #[inline]
    pub fn writer_at(&self, col: usize, row: usize) -> Option<FrameIx> {
        let plan = self.plan?;
        if col >= plan.w || row >= plan.h {
            return None;
        }
        let m = self.writer[row * plan.w + col];
        (m != NO_WRITER).then(|| plan.lo + m as FrameIx)
    }
}

/// The live frame drawn over the canvas.
pub struct LiveFrame<'a, C: Component> {
    pub view: &'a ImageView<'a, C>,
    /// Canvas cell coordinates -> live frame source pixels.
    pub canvas_to_src: Mat3,
    /// Into the anchor's exposure, so the live rectangle matches the canvas it
    /// sits in rather than announcing itself as a brighter or darker patch.
    pub photo: Correction,
}

/// Composite the canvas and the live frame into `dst`.
///
/// `dst` is written in canvas space — one output pixel per cell — which is what
/// removes the camera motion: the scene is fixed and the live frame's rectangle
/// moves through it.
/// `win` is in canvas cell coordinates: output pixel `(x, y)` is cell `(x, y)`.
/// Pass [`PanoGifPlan::rect`] to render the whole canvas.
pub fn render<C: Component>(
    dst: &RowWriter<C>,
    win: OfxRectI,
    canvas: &PanoGif,
    live: Option<LiveFrame<'_, C>>,
    background: Rgba,
) {
    if win.is_empty() {
        return;
    }
    let Some(plan) = canvas.plan else { return };
    let w = win.width() as usize;
    let h = win.height() as usize;

    let live_lut = live.as_ref().map(|l| l.photo.bake_lut());
    let live_affine = live.as_ref().is_some_and(|l| l.canvas_to_src.is_affine());

    (0..h).into_par_iter().for_each(|row| {
        let y = win.y1 + row as i32;
        // SAFETY: `row` is unique to this rayon task, so this is the only live
        // borrow of scanline `y`.
        let out = unsafe { dst.row(y, win.x1, win.x2) };
        let cy = y as f64 + 0.5;
        let in_y = y >= 0 && (y as usize) < plan.h;
        let row_base = if in_y { (y as usize) * plan.w } else { 0 };

        let (mut px, mut py, m00, m10) = if let Some(l) = &live {
            let m = &l.canvas_to_src.m;
            let x_start = win.x1 as f64 + 0.5;
            (
                m[0][0] * x_start + m[0][1] * cy + m[0][2],
                m[1][0] * x_start + m[1][1] * cy + m[1][2],
                m[0][0],
                m[1][0],
            )
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };

        for col in 0..w {
            let x = win.x1 + col as i32;

            // Direct cell lookup helper
            let canvas_bg = if in_y && x >= 0 && (x as usize) < plan.w {
                let i = row_base + (x as usize);
                if canvas.writer[i] != NO_WRITER {
                    canvas.color[i]
                } else {
                    background
                }
            } else {
                background
            };

            // The live frame is on top wherever it reaches.
            if let Some(l) = &live {
                let (sx, sy) = if live_affine {
                    (px, py)
                } else {
                    let p = l.canvas_to_src.transform_point(v2(x as f64 + 0.5, cy));
                    (p.x, p.y)
                };
                px += m00;
                py += m10;
                if l.view.contains_footprint(sx, sy, 0.0) {
                    let c = l.view.sample_bilinear(sx, sy);
                    let c = match &live_lut {
                        Some(lut) if !lut.is_noop() => lut.apply(&c),
                        _ => c,
                    };
                    if c[3] >= 1.0 {
                        store_rgba(out, col, &c);
                    } else {
                        let blended = crate::image::lerp_rgba(&canvas_bg, &c, c[3]);
                        store_rgba(out, col, &blended);
                    }
                    continue;
                }
            }

            store_rgba(out, col, &canvas_bg);
        }
    });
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

    /// A pan of `dx` pixels per frame, as consecutive links.
    fn panning_traj(frames: i64, dx: f64) -> Trajectory {
        let mut t = Trajectory::new(1024);
        for n in 0..frames {
            t.insert(
                n,
                Link {
                    warp: Mat3::translation(dx, 0.0),
                    confidence: 1.0,
                },
                0,
            );
        }
        t
    }

    fn solid(w: usize, h: usize, v: f32) -> Vec<f32> {
        vec![v; w * h * 4]
    }

    fn view(data: &[f32], w: usize, h: usize) -> ImageView<'_, f32> {
        unsafe { ImageView::new(data.as_ptr(), (w * 4 * 4) as isize, rect(w as i32, h as i32)) }
            .unwrap()
    }

    #[test]
    fn plan_covers_the_whole_pan() {
        let t = panning_traj(10, 5.0);
        let p = plan_all(&t, 0, 0, 10, rect(100, 50), PANOGIF_BUDGET_CELLS).unwrap();
        // 10 frames at 5px each widens the canvas by 50px; height is unchanged.
        assert_eq!(p.w, 150);
        assert_eq!(p.h, 50);
        assert_eq!(p.scale, 1.0);
    }

    #[test]
    fn oversized_run_scales_down_instead_of_dropping_frames() {
        let t = panning_traj(400, 40.0);
        let budget = 1 << 16;
        let p = plan_all(&t, 0, 0, 400, rect(200, 200), budget).unwrap();
        assert!(p.cells() <= budget);
        assert!(p.scale < 1.0);
        // The whole run is still represented.
        assert_eq!(p.lo, 0);
        assert_eq!(p.hi, 400);
    }

    #[test]
    fn earliest_frame_keeps_the_overlap() {
        let t = panning_traj(4, 10.0);
        let plan = plan_all(&t, 0, 0, 3, rect(40, 20), PANOGIF_BUDGET_CELLS).unwrap();
        let mut g = PanoGif::new();
        g.reset_to(plan);

        // The pan runs left in anchor space, so the canvas is 70 wide and frame
        // 0 lands at cells 30..70 while frame 3 lands at cells 0..40.
        assert_eq!(plan.w, 70);

        // Frame 0 is dark, every later frame is bright. Folding in order must
        // leave frame 0's pixels untouched where the frames overlap.
        for n in 0..=3i64 {
            let v = if n == 0 { 0.25 } else { 0.75 };
            let data = solid(40, 20, v);
            let chain = t.chain(n, 0).unwrap();
            g.fold_under(n, &view(&data, 40, 20), chain.warp, 0.5, &Correction::NONE);
        }

        // Cell 35 is inside frame 0 and inside frames 1 and 2: frame 0 wins.
        assert_eq!(g.cell(35, 10).unwrap()[0], 0.25);
        assert_eq!(g.writer_at(35, 10), Some(0));
        // Cell 5 is past frame 0's reach, so a later frame supplied it.
        assert_eq!(g.cell(5, 10).unwrap()[0], 0.75);
        assert_eq!(g.through(), Some(3));
    }

    #[test]
    fn rewind_matches_a_fresh_fold() {
        let t = panning_traj(6, 8.0);
        let plan = plan_all(&t, 0, 0, 5, rect(30, 16), PANOGIF_BUDGET_CELLS).unwrap();

        let mut incremental = PanoGif::new();
        incremental.reset_to(plan);
        let mut fresh = PanoGif::new();
        fresh.reset_to(plan);

        let datas: Vec<Vec<f32>> = (0..=5).map(|n| solid(30, 16, 0.1 * n as f32 + 0.1)).collect();

        // Run the incremental canvas all the way out, then rewind to 2.
        for n in 0..=5i64 {
            let c = t.chain(n, 0).unwrap();
            incremental.fold_under(n, &view(&datas[n as usize], 30, 16), c.warp, 0.5, &Correction::NONE);
        }
        incremental.rewind_to(2);

        // Build the same state from scratch.
        for n in 0..=2i64 {
            let c = t.chain(n, 0).unwrap();
            fresh.fold_under(n, &view(&datas[n as usize], 30, 16), c.warp, 0.5, &Correction::NONE);
        }

        assert_eq!(incremental.through(), fresh.through());
        for row in 0..plan.h {
            for col in 0..plan.w {
                assert_eq!(
                    incremental.cell(col, row),
                    fresh.cell(col, row),
                    "cell ({col}, {row}) diverged after rewind"
                );
            }
        }
    }

    #[test]
    fn folding_applies_the_exposure_correction() {
        use crate::photometric::{PhotoChain, TransferFn};

        let t = panning_traj(2, 4.0);
        let plan = plan_all(&t, 0, 0, 1, rect(24, 12), PANOGIF_BUDGET_CELLS).unwrap();
        let mut g = PanoGif::new();
        g.reset_to(plan);

        // Halve the light on the way in.
        let half = Correction::new(
            PhotoChain {
                gain: [0.5; 3],
                confidence: 1.0,
                min_confidence: 1.0,
                hops: 1,
            },
            TransferFn::Linear,
        );
        let data = solid(24, 12, 0.6);
        let c = t.chain(0, 0).unwrap();
        g.fold_under(0, &view(&data, 24, 12), c.warp, 0.5, &half);

        let got = g.cell(10, 6).unwrap();
        assert!((got[0] - 0.3).abs() < 1e-5, "stored {} want 0.3", got[0]);
        // Alpha is coverage, not light.
        assert!((got[3] - 0.6).abs() < 1e-5);
    }

    #[test]
    fn rewind_below_the_run_clears_everything() {
        let t = panning_traj(3, 6.0);
        let plan = plan_all(&t, 0, 0, 2, rect(20, 10), PANOGIF_BUDGET_CELLS).unwrap();
        let mut g = PanoGif::new();
        g.reset_to(plan);
        let data = solid(20, 10, 0.5);
        for n in 0..=2i64 {
            let c = t.chain(n, 0).unwrap();
            g.fold_under(n, &view(&data, 20, 10), c.warp, 0.5, &Correction::NONE);
        }
        assert!(g.coverage() > 0.0);
        g.rewind_to(-1);
        assert_eq!(g.coverage(), 0.0);
        assert_eq!(g.through(), None);
    }

    #[test]
    fn tracking_break_does_not_sink_the_plan() {
        let mut t = panning_traj(10, 5.0);
        // Frame 4 -> 5 is unsolved: nothing past it is reachable from 0.
        t.insert(4, Link::UNKNOWN, 0);
        let p = plan_all(&t, 0, 0, 10, rect(100, 50), PANOGIF_BUDGET_CELLS).unwrap();
        // Only frames 0..=4 contributed, so the canvas is 100 + 4*5 wide.
        assert_eq!(p.w, 120);
    }

    #[test]
    fn render_blends_semi_transparent_live_frame() {
        let plan = PanoGifPlan {
            anchor: 0,
            lo: 0,
            hi: 0,
            origin: (0.0, 0.0),
            scale: 1.0,
            w: 10,
            h: 10,
        };
        let mut g = PanoGif::new();
        g.reset_to(plan);
        // Fold an opaque black frame into canvas
        let bg_data = vec![0.0f32; 10 * 10 * 4];
        g.fold_under(0, &view(&bg_data, 10, 10), Mat3::IDENTITY, 0.0, &Correction::NONE);

        // Render with semi-transparent live frame (white with 0.5 alpha)
        let live_data = [1.0, 1.0, 1.0, 0.5].repeat(10 * 10);
        let live_view = view(&live_data, 10, 10);
        let live = LiveFrame {
            view: &live_view,
            canvas_to_src: Mat3::IDENTITY,
            photo: Correction::NONE,
        };

        let mut dst_data = vec![0.0f32; 10 * 10 * 4];
        let writer = unsafe { RowWriter::new(dst_data.as_mut_ptr(), (10 * 4 * 4) as isize, rect(10, 10)).unwrap() };
        render(&writer, plan.rect(), &g, Some(live), [0.0, 0.0, 0.0, 1.0]);

        // Blended value: 0.0 * (1 - 0.5) + 1.0 * 0.5 = 0.5
        assert!((dst_data[0] - 0.5).abs() < 1e-5, "expected 0.5, got {}", dst_data[0]);

        // Empty window check does not crash or write anything
        render(&writer, rect(0, 0), &g, None, [0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn extreme_pan_bounds_do_not_overflow_or_exceed_axis_cap() {
        let mut t = Trajectory::new(16);
        t.insert(
            0,
            Link {
                warp: Mat3::translation(1e160, 1e160),
                confidence: 1.0,
            },
            0,
        );
        if let Some(p) = plan_all(&t, 0, 0, 1, rect(100, 100), PANOGIF_BUDGET_CELLS) {
            assert!(p.scale.is_finite() && p.scale > 0.0);
            assert!(p.w > 0 && p.w <= MAX_CANVAS_DIM);
            assert!(p.h > 0 && p.h <= MAX_CANVAS_DIM);
            assert!(p.cells() <= PANOGIF_BUDGET_CELLS);
        }

        // Huge 1D ribbon fits cell budget without scaling, so axis cap must engage.
        let mut t1d = Trajectory::new(16);
        t1d.insert(
            0,
            Link {
                warp: Mat3::translation(200_000.0, 0.0),
                confidence: 1.0,
            },
            0,
        );
        let p = plan_all(&t1d, 0, 0, 1, rect(100, 10), PANOGIF_BUDGET_CELLS).unwrap();
        assert!(p.scale.is_finite() && p.scale > 0.0 && p.scale < 1.0);
        assert!(p.w <= MAX_CANVAS_DIM && p.h <= MAX_CANVAS_DIM);
        assert!(p.cells() <= PANOGIF_BUDGET_CELLS);
    }

    #[test]
    fn incremental_coverage_matches_exact_count() {
        let t = panning_traj(5, 6.0);
        let plan = plan_all(&t, 0, 0, 4, rect(20, 10), PANOGIF_BUDGET_CELLS).unwrap();
        let mut g = PanoGif::new();
        g.reset_to(plan);
        let exact = |pg: &PanoGif| -> f64 {
            pg.writer.iter().filter(|&&w| w != NO_WRITER).count() as f64 / pg.writer.len() as f64
        };
        assert_eq!(g.coverage(), 0.0);

        let data = solid(20, 10, 0.5);
        for n in 0..=4i64 {
            let c = t.chain(n, 0).unwrap();
            g.fold_under(n, &view(&data, 20, 10), c.warp, 0.5, &Correction::NONE);
            assert!((g.coverage() - exact(&g)).abs() < 1e-12);
        }
        g.rewind_to(2);
        assert!((g.coverage() - exact(&g)).abs() < 1e-12);
        g.rewind_to(0);
        assert!((g.coverage() - exact(&g)).abs() < 1e-12);
        g.clear();
        assert_eq!(g.coverage(), 0.0);
    }
}

#[cfg(feature = "cli")]
mod clean;
#[cfg(feature = "cli")]
mod looping;
#[cfg(feature = "cli")]
mod projection;
#[cfg(feature = "cli")]
mod scraps;
#[cfg(feature = "cli")]
mod subject;
#[cfg(feature = "cli")]
pub(crate) use clean::PlateStep;
#[cfg(feature = "cli")]
pub use clean::{CanvasMode, CleanPlate, Diagnostic, ForegroundMask, LiveCompositeMode, PlateFrame};
#[cfg(feature = "cli")]
pub use looping::LoopTrim;
#[cfg(feature = "cli")]
pub use projection::{FrameRects, Layout360, ProjectedPlan, Projection, StackLayout, StructureGuide};
#[cfg(feature = "cli")]
pub(crate) use subject::even_span;
#[cfg(feature = "cli")]
pub use subject::{SubjectExtent, SUBJECT_SAMPLES};
