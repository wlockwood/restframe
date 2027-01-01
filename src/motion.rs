//! Motion estimation: analytic model + pyramidal inverse-compositional
//! Lucas-Kanade.
//!
//! ## What is being estimated
//!
//! For a historical frame at `T-k` we need one matrix: the map from *source
//! pixel coordinates of frame T* to *source pixel coordinates of frame T-k*.
//! Call it `W`. Composed with the canvas back-projection `M(T)^-1` it gives the
//! full canvas -> historical-source chain used by the warper:
//!
//! ```text
//!   canvas --M(T)^-1--> source(T) --W--> source(T-k)
//! ```
//!
//! The analytic model derives `W = M(T-k)^-1 * M(T)` straight from the animated
//! parameter curves. That is exact when the curves describe the entire camera
//! motion (a stabiliser's solve baked onto the keyframes) and merely a good
//! *seed* otherwise — a pure horizon-levelling rotation says nothing about the
//! pan/tilt/parallax that actually moved the scene.
//!
//! The estimator closes that gap. It is a textbook Baker-Matthews
//! inverse-compositional affine alignment: the 6x6 Hessian is built once per
//! pyramid level from the template's steepest-descent images and reused across
//! iterations, so each iteration costs one warp + one 6-vector accumulation.
//!
//! On its own it is reliable only between neighbouring frames. Distant ones are
//! reached by chaining those solves (see [`crate::trajectory`]), and the chain
//! then seeds a direct solve that refines it.

use rayon::prelude::*;

use crate::image::{Component, ImageView};
use crate::math::{solve6, v2, Mat3};
use crate::ofx::OfxRectI;

/// Residuals above this (in 0..1 luma) are treated as outliers — moving cars,
/// occlusions, blown highlights — and contribute nothing.
const OUTLIER_REJECT: f32 = 0.25;
/// Remaining residuals are clipped, which turns the quadratic cost into a
/// Huber-like one. The Hessian stays the unweighted precomputed matrix, so the
/// step is slightly under-relaxed; that costs an iteration or two and buys a
/// large robustness win over re-forming `H` every iteration.
const RESIDUAL_CLIP: f32 = 0.06;

const MAX_ITERS: usize = 14;
/// Below this many pixels a level is too small to constrain 6 parameters.
const MIN_LEVEL_DIM: usize = 24;
/// Rayon has ~10us of fan-out cost; below this a level reduces faster serially.
const PARALLEL_THRESHOLD: usize = 1 << 15;

pub struct Level {
    pub w: usize,
    pub h: usize,
    pub img: Vec<f32>,
    /// Per-pixel confidence that this pixel belongs to the static scene. Empty
    /// means "all ones", which is the ordinary case and costs nothing.
    pub weight: Vec<f32>,
    // Template-only, filled by `prepare_template`.
    pub sd: Vec<[f32; 6]>,
    pub hess: [[f64; 6]; 6],
}

impl Level {
    fn new() -> Level {
        Level {
            w: 0,
            h: 0,
            img: Vec::new(),
            weight: Vec::new(),
            sd: Vec::new(),
            hess: [[0.0; 6]; 6],
        }
    }

    #[cfg(test)]
    #[inline]
    fn sample(&self, x: f64, y: f64) -> f32 {
        let fx = x - 0.5;
        let fy = y - 0.5;
        let x0 = fx.floor();
        let y0 = fy.floor();
        let u = (fx - x0) as f32;
        let v = (fy - y0) as f32;
        let xi = (x0 as isize).clamp(0, self.w as isize - 1) as usize;
        let yi = (y0 as isize).clamp(0, self.h as isize - 1) as usize;
        let xj = (x0 as isize + 1).clamp(0, self.w as isize - 1) as usize;
        let yj = (y0 as isize + 1).clamp(0, self.h as isize - 1) as usize;
        let r0 = yi * self.w;
        let r1 = yj * self.w;
        let a = self.img[r0 + xi];
        let b = self.img[r0 + xj];
        let c = self.img[r1 + xi];
        let d = self.img[r1 + xj];
        let top = a + (b - a) * u;
        let bot = c + (d - c) * u;
        top + (bot - top) * v
    }

    /// Unclamped bilinear sample for coordinates already validated by [`Level::inside`].
    #[inline]
    fn sample_interior(&self, x: f64, y: f64) -> f32 {
        let fx = x - 0.5;
        let fy = y - 0.5;
        let x0 = fx.floor();
        let y0 = fy.floor();
        let u = (fx - x0) as f32;
        let v = (fy - y0) as f32;
        let xi = x0 as usize;
        let yi = y0 as usize;
        let r0 = yi * self.w;
        let r1 = r0 + self.w;
        let a = self.img[r0 + xi];
        let b = self.img[r0 + xi + 1];
        let c = self.img[r1 + xi];
        let d = self.img[r1 + xi + 1];
        let top = a + (b - a) * u;
        let bot = c + (d - c) * u;
        top + (bot - top) * v
    }

    #[inline]
    fn inside(&self, x: f64, y: f64) -> bool {
        x >= 1.0 && y >= 1.0 && x <= self.w as f64 - 1.0 && y <= self.h as f64 - 1.0
    }
}

/// A luma image pyramid over one source frame.
///
/// Buffers are retained between renders (`Scratch` owns the pyramids) and only
/// ever grown, so a steady-state render allocates nothing here.
/// Full-resolution pixels per level-0 pixel, for a `width` x `height` frame whose
/// longer edge is aligned at `target`.
///
/// Measured on the longer edge so a portrait frame is solved at the same
/// resolution as the same frame on its side. Measured on width, a 720x1280 clip
/// was not decimated at all and cost four times its landscape twin per solve.
///
/// Public because the frame extractor uses it to size a tracking copy: rendering
/// at exactly this resolution means level 0 is the image, so the camera path is
/// solved on identical pixels to before while the decode shrinks.
pub fn align_decimation(width: usize, height: usize, target: usize) -> usize {
    let long_edge = width.max(height);
    let mut decim = 1usize;
    while target > 0 && long_edge / (decim * 2) >= target {
        decim *= 2;
    }
    decim
}

pub struct Pyramid {
    pub levels: Vec<Level>,
    /// Full-resolution source pixels per level-0 pixel (a power of two).
    decim: f64,
    /// Level-0 origin in full-resolution source pixel coordinates.
    origin: (f64, f64),
}

impl Pyramid {
    pub fn new() -> Pyramid {
        Pyramid {
            levels: Vec::new(),
            decim: 1.0,
            origin: (0.0, 0.0),
        }
    }

    /// Map level-`l` continuous coordinates to full-resolution source pixels.
    fn to_full(&self, l: usize) -> Mat3 {
        let s = self.decim * (1usize << l) as f64;
        Mat3::translation(self.origin.0, self.origin.1) * Mat3::scale(s, s)
    }

    pub fn depth(&self) -> usize {
        self.levels.len()
    }

    /// Decimate `rect` of `view` into a luma pyramid.
    ///
    /// `target` sets the level-0 resolution along the longer edge; the
    /// decimation factor is rounded to a power of two so every reduction is an
    /// exact box filter. See [`align_decimation`].
    pub fn build<C: Component>(
        &mut self,
        view: &ImageView<'_, C>,
        rect: OfxRectI,
        target: usize,
        max_levels: usize,
    ) -> bool {
        let rw = rect.width() as usize;
        let rh = rect.height() as usize;
        if rw < 8 || rh < 8 {
            self.levels.clear();
            return false;
        }

        let decim = align_decimation(rw, rh, target);
        self.decim = decim as f64;
        self.origin = (rect.x1 as f64, rect.y1 as f64);

        let w0 = rw / decim;
        let h0 = rh / decim;

        // How many levels can we actually afford?
        let mut n = 1;
        while n < max_levels && (w0 >> n) >= MIN_LEVEL_DIM && (h0 >> n) >= MIN_LEVEL_DIM {
            n += 1;
        }
        if self.levels.len() < n {
            self.levels.resize_with(n, Level::new);
        }
        self.levels.truncate(n);

        // --- Level 0: decimate the source to luma.
        //
        // A full `decim x decim` box average would read every source pixel of
        // every historical frame — with a 30-frame window that alone dominates
        // the render. Four taps spread across the block give enough
        // anti-aliasing for gradient-based alignment at a fixed cost per output
        // pixel, independent of `decim`.
        {
            let l0 = &mut self.levels[0];
            l0.w = w0;
            l0.h = h0;
            l0.img.clear();
            l0.img.resize(w0 * h0, 0.0);
            let step = (decim / 2).max(1);
            let taps = if decim >= 2 { 2 } else { 1 };
            let inv = 1.0 / (taps * taps) as f32;
            let x1 = rect.x1;
            let y1 = rect.y1;
            l0.img
                .par_chunks_mut(w0)
                .enumerate()
                .for_each(|(jy, row)| {
                    for (jx, o) in row.iter_mut().enumerate() {
                        let mut acc = 0.0f32;
                        for ty in 0..taps {
                            let sy = y1 + (jy * decim + ty * step) as i32;
                            for tx in 0..taps {
                                let sx = x1 + (jx * decim + tx * step) as i32;
                                acc += crate::math::luma(&view.pixel(sx, sy));
                            }
                        }
                        *o = acc * inv;
                    }
                });
        }

        // --- Remaining levels: 2x2 box reduction.
        self.build_coarser_levels(n);
        true
    }

    /// Build a luma pyramid directly from a 1-channel 8-bit greyscale slice,
    /// avoiding RGBA replication and per-pixel `luma()` dot products.
    pub fn build_luma8(
        &mut self,
        luma: &[u8],
        rw: usize,
        rh: usize,
        target_width: usize,
        max_levels: usize,
    ) -> bool {
        if rw < 8 || rh < 8 || luma.len() < rw * rh {
            self.levels.clear();
            return false;
        }

        let decim = align_decimation(rw, rh, target_width);
        self.decim = decim as f64;
        self.origin = (0.0, 0.0);

        let w0 = rw / decim;
        let h0 = rh / decim;

        let mut n = 1;
        while n < max_levels && (w0 >> n) >= MIN_LEVEL_DIM && (h0 >> n) >= MIN_LEVEL_DIM {
            n += 1;
        }
        if self.levels.len() < n {
            self.levels.resize_with(n, Level::new);
        }
        self.levels.truncate(n);

        {
            let l0 = &mut self.levels[0];
            l0.w = w0;
            l0.h = h0;
            l0.img.clear();
            l0.img.resize(w0 * h0, 0.0);
            if decim == 1 {
                const INV255: f32 = 1.0 / 255.0;
                l0.img
                    .par_iter_mut()
                    .zip(luma[..w0 * h0].par_iter())
                    .for_each(|(o, &g)| {
                        *o = g as f32 * INV255;
                    });
            } else {
                let step = (decim / 2).max(1);
                let inv = 0.25 / 255.0;
                l0.img
                    .par_chunks_mut(w0)
                    .enumerate()
                    .for_each(|(jy, row)| {
                        let y0 = jy * decim;
                        let r0 = y0 * rw;
                        let r1 = (y0 + step) * rw;
                        for (jx, o) in row.iter_mut().enumerate() {
                            let x0 = jx * decim;
                            let x1 = x0 + step;
                            let sum = luma[r0 + x0] as u32
                                + luma[r0 + x1] as u32
                                + luma[r1 + x0] as u32
                                + luma[r1 + x1] as u32;
                            *o = sum as f32 * inv;
                        }
                    });
            }
        }

        self.build_coarser_levels(n);
        true
    }

    fn build_coarser_levels(&mut self, n: usize) {
        for l in 1..n {
            let (prev, cur) = self.levels.split_at_mut(l);
            let src = &prev[l - 1];
            let dst = &mut cur[0];
            dst.w = src.w / 2;
            dst.h = src.h / 2;
            dst.img.clear();
            dst.img.resize(dst.w * dst.h, 0.0);
            let sw = src.w;
            let simg = &src.img;
            dst.img
                .par_chunks_mut(dst.w)
                .enumerate()
                .for_each(|(jy, row)| {
                    let r0 = (jy * 2) * sw;
                    let r1 = r0 + sw;
                    for (jx, o) in row.iter_mut().enumerate() {
                        let c = jx * 2;
                        *o = 0.25
                            * (simg[r0 + c] + simg[r0 + c + 1] + simg[r1 + c] + simg[r1 + c + 1]);
                    }
                });
        }
    }

    /// Replace every level with its local contrast, in place.
    ///
    /// Lucas-Kanade assumes a pixel keeps its value between frames. A camera
    /// with auto-exposure breaks that assumption across the whole frame at once
    /// — measured on fireworks, mean level moves 12-16x in a single frame — and
    /// the solve then chases the brightness change instead of the scene.
    ///
    /// Subtracting a local mean and dividing by a local deviation removes any
    /// gain and offset that is constant over the window, which includes a
    /// *spatially varying* one: a burst that lights half the scene is still
    /// locally uniform. That is the difference from normalising the frame as a
    /// whole, which cannot describe light falling on one side only.
    ///
    /// Call before [`Pyramid::prepare_template`]; the steepest-descent images
    /// and the Hessian are derived from `img` and must see the final signal.
    pub fn normalize_local(&mut self, radius: usize) {
        for lvl in self.levels.iter_mut() {
            local_contrast(&mut lvl.img, lvl.w, lvl.h, radius.max(1));
        }
    }

    /// Attach per-pixel static-scene confidence, given at level 0.
    ///
    /// Pixels a moving object occupies should not vote on where the camera
    /// went. Coarser levels get the box-averaged weight, so a region masked out
    /// at full resolution stays down-weighted all the way up the pyramid.
    pub fn set_weight(&mut self, level0: &[f32]) {
        if self.levels.is_empty() {
            return;
        }
        let (w0, h0) = (self.levels[0].w, self.levels[0].h);
        if level0.len() != w0 * h0 {
            return;
        }
        self.levels[0].weight.clear();
        self.levels[0].weight.extend_from_slice(level0);

        for l in 1..self.levels.len() {
            let (prev, cur) = self.levels.split_at_mut(l);
            let src = &prev[l - 1];
            let dst = &mut cur[0];
            let sw = src.w;
            dst.weight.clear();
            dst.weight.resize(dst.w * dst.h, 1.0);
            let sweight = &src.weight;
            dst.weight
                .par_chunks_mut(dst.w)
                .enumerate()
                .for_each(|(jy, row)| {
                    let r0 = (jy * 2) * sw;
                    let r1 = r0 + sw;
                    for (jx, o) in row.iter_mut().enumerate() {
                        let c = jx * 2;
                        *o = 0.25
                            * (sweight[r0 + c]
                                + sweight[r0 + c + 1]
                                + sweight[r1 + c]
                                + sweight[r1 + c + 1]);
                    }
                });
        }
    }

    pub fn clear_weight(&mut self) {
        for lvl in self.levels.iter_mut() {
            lvl.weight.clear();
        }
    }

    /// Precompute steepest-descent images and the 6x6 Gauss-Newton Hessian for
    /// every level. Only a template needs this, but the input
    /// is one too when the solve is checked the other way round.
    // Indexed loops over the fixed 6x6 Hessian; the triangular access pattern is
    // the point.
    #[allow(clippy::needless_range_loop)]
    pub fn prepare_template(&mut self) {
        for lvl in self.levels.iter_mut() {
            let (w, h) = (lvl.w, lvl.h);
            lvl.sd.clear();
            lvl.sd.resize(w * h, [0.0; 6]);

            // Central differences with replicated borders, fused with the
            // Jacobian evaluation: sd = [gx*x, gy*x, gx*y, gy*y, gx, gy].
            let img = &lvl.img;
            lvl.sd.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
                let ym = y.saturating_sub(1) * w;
                let yp = (y + 1).min(h - 1) * w;
                let y0 = y * w;
                let fy = y as f32 + 0.5;
                for (x, s) in row.iter_mut().enumerate() {
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(w - 1);
                    let gx = 0.5 * (img[y0 + xp] - img[y0 + xm]);
                    let gy = 0.5 * (img[yp + x] - img[ym + x]);
                    let fx = x as f32 + 0.5;
                    *s = [gx * fx, gy * fx, gx * fy, gy * fy, gx, gy];
                }
            });

            // H = sum(sd * sd^T), upper triangle only. Accumulated in f64: the
            // finest level contributes ~10^5 terms and f32 loses the tail.
            // The Hessian carries the same per-pixel weights the residual does,
            // or the step would be scaled for pixels that no longer contribute.
            let wgt = &lvl.weight;
            let mut hess = lvl
                .sd
                .par_chunks(4096)
                .enumerate()
                .map(|(ci, chunk)| {
                    let mut h = [[0.0f64; 6]; 6];
                    let base = ci * 4096;
                    for (k, s) in chunk.iter().enumerate() {
                        let w = if wgt.is_empty() { 1.0 } else { wgt[base + k] as f64 };
                        if w <= 0.0 {
                            continue;
                        }
                        for i in 0..6 {
                            let si = s[i] as f64;
                            if si == 0.0 {
                                continue;
                            }
                            for j in i..6 {
                                h[i][j] += w * si * s[j] as f64;
                            }
                        }
                    }
                    h
                })
                .reduce(
                    || [[0.0f64; 6]; 6],
                    |mut a, b| {
                        for i in 0..6 {
                            for j in i..6 {
                                a[i][j] += b[i][j];
                            }
                        }
                        a
                    },
                );
            // Mirror the upper triangle. Indexing both [i][j] and [j][i] is the
            // point, so this stays an index loop.
            #[allow(clippy::needless_range_loop)]
            for i in 0..6 {
                for j in 0..i {
                    hess[i][j] = hess[j][i];
                }
            }
            lvl.hess = hess;
        }
    }
}

impl Default for Pyramid {
    fn default() -> Self {
        Pyramid::new()
    }
}

/// Outcome of one alignment, so the caller can down-weight or drop a frame the
/// estimator could not lock onto.
#[derive(Clone, Copy, Debug)]
pub struct Alignment {
    /// Template(T) source pixels -> input(T-k) source pixels.
    pub warp: Mat3,
    /// Fraction of template pixels that were inliers on the finest level.
    pub inlier_ratio: f32,
    /// RMS residual over the inliers, in luma units.
    pub rms: f32,
    pub converged: bool,
}

/// Pyramidal inverse-compositional affine Lucas-Kanade.
///
/// `seed` is the initial guess in full-resolution source coordinates — pass the
/// analytic prediction for the Hybrid mode, or `Mat3::IDENTITY` for pure
/// estimation.
/// Which photometric model the solve should assume.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AlignOpts {
    /// Fit a gain and offset between template and input each iteration and take
    /// them out of the residual.
    pub gain_bias: bool,
}

/// Pyramidal inverse-compositional affine Lucas-Kanade, with defaults.
pub fn estimate_affine(template: &Pyramid, input: &Pyramid, seed: Mat3) -> Alignment {
    estimate_affine_with(template, input, seed, AlignOpts::default())
}

pub fn estimate_affine_with(
    template: &Pyramid,
    input: &Pyramid,
    seed: Mat3,
    opts: AlignOpts,
) -> Alignment {
    let mut warp = seed;
    let mut inlier_ratio = 0.0f32;
    let mut rms = 0.0f32;
    let mut converged = false;

    let depth = template.depth().min(input.depth());
    if depth == 0 {
        return Alignment {
            warp,
            inlier_ratio,
            rms,
            converged,
        };
    }

    for l in (0..depth).rev() {
        let t = &template.levels[l];
        let i = &input.levels[l];
        if t.sd.is_empty() {
            continue;
        }

        let t_to_full = template.to_full(l);
        let full_to_i = input.to_full(l).inverse();
        // Project the full-resolution estimate into this level's coordinates.
        let mut wl = full_to_i * warp * t_to_full;

        converged = false;
        for _ in 0..MAX_ITERS {
            let gb = if opts.gain_bias {
                estimate_gain_bias(t, i, &wl)
            } else {
                (1.0, 0.0)
            };
            let (b, count, sse) = accumulate(t, i, &wl, gb);
            let total = (t.w * t.h) as f32;
            inlier_ratio = count as f32 / total.max(1.0);
            rms = if count > 0 {
                (sse / count as f32).sqrt()
            } else {
                f32::INFINITY
            };

            // Fewer than 5% inliers means the frames do not overlap in any
            // meaningful way; keep whatever we had and stop.
            if count < 64 || inlier_ratio < 0.05 {
                break;
            }

            let mut a = t.hess;
            let mut dp = b;
            if !solve6(&mut a, &mut dp) {
                break;
            }

            // With a gain in the model the residual derivative picks up the same
            // factor, so the normal equations scale as `alpha^2 * H` against
            // `alpha * b`. The precomputed Hessian is the unscaled one; undo the
            // difference here rather than re-forming it every iteration.
            if opts.gain_bias && gb.0.abs() > 1e-3 {
                let inv = 1.0 / gb.0 as f64;
                for v in dp.iter_mut() {
                    *v *= inv;
                }
            }

            // Inverse-compositional update: W <- W . dW^-1
            wl = wl * Mat3::from_lk_params(&dp).inverse();

            let lin = dp[0].abs() + dp[1].abs() + dp[2].abs() + dp[3].abs();
            let trans = dp[4].abs() + dp[5].abs();
            if lin < 1e-5 && trans < 5e-3 {
                converged = true;
                break;
            }
            if !wl.m.iter().flatten().all(|v| v.is_finite()) {
                wl = full_to_i * warp * t_to_full;
                break;
            }
        }

        // Back to full-resolution coordinates for the next (finer) level.
        warp = input.to_full(l) * wl * t_to_full.inverse();
    }

    Alignment {
        warp,
        inlier_ratio,
        rms,
        converged,
    }
}

/// One Gauss-Newton right-hand-side accumulation.
///
/// Returns `(b, inlier_count, sum_of_squared_error)`.
/// Separable box blur via a parallel row prefix pass and a row-major
/// vertical sliding-window pass (no per-column heap allocations or serial transpose).
fn box_blur(src: &[f32], w: usize, h: usize, r: usize, tmp: &mut Vec<f32>, out: &mut Vec<f32>) {
    tmp.clear();
    tmp.resize(w * h, 0.0);
    out.clear();
    out.resize(w * h, 0.0);
    if w == 0 || h == 0 {
        return;
    }

    // Horizontal pass: O(1) running window per pixel, zero allocations per row.
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let src_row = &src[y * w..(y + 1) * w];
        let mut sum = 0.0f64;
        let init_end = (r + 1).min(w);
        for &v in &src_row[..init_end] {
            sum += v as f64;
        }
        let mut count = init_end;
        for x in 0..w {
            if x > 0 {
                let add_x = x + r;
                if add_x < w {
                    sum += src_row[add_x] as f64;
                    count += 1;
                }
                if x > r {
                    sum -= src_row[x - r - 1] as f64;
                    count -= 1;
                }
            }
            row[x] = (sum / count as f64) as f32;
        }
    });

    // Vertical pass: row-major sliding window over `tmp` (cache-friendly).
    // Parallelised in horizontal row bands when the image is tall enough.
    const BAND_ROWS: usize = 64;
    if h >= BAND_ROWS * 2 {
        out.par_chunks_mut(BAND_ROWS * w)
            .enumerate()
            .for_each(|(band_idx, band_out)| {
                let y_start = band_idx * BAND_ROWS;
                let band_h = band_out.len() / w;
                let mut col_sum = vec![0.0f64; w];
                let init_lo = y_start.saturating_sub(r);
                let init_hi = (y_start + r + 1).min(h);
                for yy in init_lo..init_hi {
                    let t_row = &tmp[yy * w..(yy + 1) * w];
                    for x in 0..w {
                        col_sum[x] += t_row[x] as f64;
                    }
                }
                let mut count = init_hi - init_lo;
                for local_y in 0..band_h {
                    let y = y_start + local_y;
                    if local_y > 0 {
                        let add_y = y + r;
                        if add_y < h {
                            let t_row = &tmp[add_y * w..(add_y + 1) * w];
                            for x in 0..w {
                                col_sum[x] += t_row[x] as f64;
                            }
                            count += 1;
                        }
                        if y > r {
                            let sub_y = y - r - 1;
                            let t_row = &tmp[sub_y * w..(sub_y + 1) * w];
                            for x in 0..w {
                                col_sum[x] -= t_row[x] as f64;
                            }
                            count -= 1;
                        }
                    }
                    let inv = 1.0 / count as f64;
                    let dst_row = &mut band_out[local_y * w..(local_y + 1) * w];
                    for x in 0..w {
                        dst_row[x] = (col_sum[x] * inv) as f32;
                    }
                }
            });
    } else {
        let mut col_sum = vec![0.0f64; w];
        let init_hi = (r + 1).min(h);
        for yy in 0..init_hi {
            let t_row = &tmp[yy * w..(yy + 1) * w];
            for x in 0..w {
                col_sum[x] += t_row[x] as f64;
            }
        }
        let mut count = init_hi;
        for y in 0..h {
            if y > 0 {
                let add_y = y + r;
                if add_y < h {
                    let t_row = &tmp[add_y * w..(add_y + 1) * w];
                    for x in 0..w {
                        col_sum[x] += t_row[x] as f64;
                    }
                    count += 1;
                }
                if y > r {
                    let sub_y = y - r - 1;
                    let t_row = &tmp[sub_y * w..(sub_y + 1) * w];
                    for x in 0..w {
                        col_sum[x] -= t_row[x] as f64;
                    }
                    count -= 1;
                }
            }
            let inv = 1.0 / count as f64;
            let dst_row = &mut out[y * w..(y + 1) * w];
            for x in 0..w {
                dst_row[x] = (col_sum[x] * inv) as f32;
            }
        }
    }
}

/// Local mean removal and deviation normalisation, in place.
///
/// The deviation floor matters more than it looks: this footage is mostly dark
/// and noisy, and dividing a flat region by its own tiny deviation would turn
/// sensor noise into the strongest "structure" in the frame.
fn local_contrast(img: &mut [f32], w: usize, h: usize, radius: usize) {
    if w == 0 || h == 0 || img.len() != w * h {
        return;
    }
    const SD_FLOOR: f32 = 2e-3;

    let sq: Vec<f32> = img.iter().map(|v| v * v).collect();
    let (mut t1, mut mean) = (Vec::new(), Vec::new());
    let (mut t2, mut mean_sq) = (Vec::new(), Vec::new());
    box_blur(img, w, h, radius, &mut t1, &mut mean);
    box_blur(&sq, w, h, radius, &mut t2, &mut mean_sq);

    img.par_iter_mut()
        .zip(mean.par_iter())
        .zip(mean_sq.par_iter())
        .for_each(|((v, m), m2)| {
            let var = (m2 - m * m).max(0.0);
            let sd = var.sqrt().max(SD_FLOOR);
            // Three deviations spans most of the local range; the clamp keeps a
            // lone specular hit from saturating the whole window.
            *v = (0.5 + 0.35 * ((*v - m) / (3.0 * sd))).clamp(0.0, 1.0);
        });
}

/// Least-squares gain and offset taking the template into the input, over the
/// pixels the current warp puts in correspondence.
///
/// This is the explicit form of what [`local_contrast`] does implicitly: rather
/// than removing the photometric difference from the signal, measure it and
/// divide it out of the residual. It keeps the original texture, so it does not
/// trade away contrast in genuinely flat regions.
fn estimate_gain_bias(t: &Level, i: &Level, wl: &Mat3) -> (f32, f32) {
    let stride = if t.w >= 32 && t.h >= 32 { 2usize } else { 1usize };
    let affine = wl.is_affine();
    let (m00, m01, m02) = (wl.m[0][0], wl.m[0][1], wl.m[0][2]);
    let (m10, m11, m12) = (wl.m[1][0], wl.m[1][1], wl.m[1][2]);
    let dx_step = m00 * stride as f64;
    let dy_step = m10 * stride as f64;
    let has_weights = !t.weight.is_empty();

    let row = |y: usize| -> (f64, f64, f64, f64, f64) {
        let (mut n, mut st, mut ss, mut stt, mut sts) = (0.0f64, 0.0, 0.0, 0.0, 0.0);
        let fy = y as f64 + 0.5;
        let base = y * t.w;
        let mut px = m00 * 0.5 + m01 * fy + m02;
        let mut py = m10 * 0.5 + m11 * fy + m12;
        let mut x = 0usize;
        while x < t.w {
            let (sx, sy) = if affine {
                (px, py)
            } else {
                let p = wl.transform_point(v2(x as f64 + 0.5, fy));
                (p.x, p.y)
            };
            px += dx_step;
            py += dy_step;
            if i.inside(sx, sy) && (!has_weights || t.weight[base + x] > 0.0) {
                let tv = t.img[base + x] as f64;
                let sv = i.sample_interior(sx, sy) as f64;
                n += 1.0;
                st += tv;
                ss += sv;
                stt += tv * tv;
                sts += tv * sv;
            }
            x += stride;
        }
        (n, st, ss, stt, sts)
    };
    let combine = |a: (f64, f64, f64, f64, f64), b: (f64, f64, f64, f64, f64)| {
        (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3, a.4 + b.4)
    };
    let n_rows = t.h.div_ceil(stride);
    let (n, st, ss, stt, sts) = if (t.w / stride) * n_rows >= PARALLEL_THRESHOLD {
        (0..n_rows)
            .into_par_iter()
            .map(|ry| row(ry * stride))
            .reduce(|| (0.0, 0.0, 0.0, 0.0, 0.0), combine)
    } else {
        (0..n_rows)
            .map(|ry| row(ry * stride))
            .fold((0.0, 0.0, 0.0, 0.0, 0.0), combine)
    };

    if n < 64.0 {
        return (1.0, 0.0);
    }
    let den = n * stt - st * st;
    if den.abs() < 1e-9 {
        return (1.0, 0.0);
    }
    let alpha = (n * sts - st * ss) / den;
    // A non-positive or wild gain means the fit found no real relationship;
    // unit gain is the safe answer rather than a contrast inversion.
    if !(0.05..=20.0).contains(&alpha) || !alpha.is_finite() {
        return (1.0, 0.0);
    }
    let beta = (ss - alpha * st) / n;
    if !beta.is_finite() {
        return (1.0, 0.0);
    }
    (alpha as f32, beta as f32)
}

fn accumulate(t: &Level, i: &Level, wl: &Mat3, gb: (f32, f32)) -> ([f64; 6], usize, f32) {
    let (alpha, beta) = gb;
    let affine = wl.is_affine();
    let (m00, m01, m02) = (wl.m[0][0], wl.m[0][1], wl.m[0][2]);
    let (m10, m11, m12) = (wl.m[1][0], wl.m[1][1], wl.m[1][2]);
    let has_weights = !t.weight.is_empty();

    let row_kernel = |y: usize| -> ([f64; 6], usize, f32) {
        let mut b = [0.0f64; 6];
        let mut n = 0usize;
        let mut sse = 0.0f32;
        let fy = y as f64 + 0.5;
        let base = y * t.w;
        let mut px = m00 * 0.5 + m01 * fy + m02;
        let mut py = m10 * 0.5 + m11 * fy + m12;

        if !has_weights {
            for x in 0..t.w {
                let (sx, sy) = if affine {
                    (px, py)
                } else {
                    let p = wl.transform_point(v2(x as f64 + 0.5, fy));
                    (p.x, p.y)
                };
                px += m00;
                py += m10;
                if !i.inside(sx, sy) {
                    continue;
                }
                let samp = i.sample_interior(sx, sy);
                let t_val = t.img[base + x];
                if samp <= 0.004 && t_val <= 0.004 {
                    continue;
                }
                let err = samp - (alpha * t_val + beta);
                if err.abs() > OUTLIER_REJECT {
                    continue;
                }
                sse += err * err;
                n += 1;
                let e = err.clamp(-RESIDUAL_CLIP, RESIDUAL_CLIP) as f64;
                let sd = &t.sd[base + x];
                for k in 0..6 {
                    b[k] += sd[k] as f64 * e;
                }
            }
        } else {
            for x in 0..t.w {
                let (sx, sy) = if affine {
                    (px, py)
                } else {
                    let p = wl.transform_point(v2(x as f64 + 0.5, fy));
                    (p.x, p.y)
                };
                px += m00;
                py += m10;
                if !i.inside(sx, sy) {
                    continue;
                }
                let wgt = t.weight[base + x];
                if wgt <= 0.0 {
                    continue;
                }
                let samp = i.sample_interior(sx, sy);
                let t_val = t.img[base + x];
                if samp <= 0.004 && t_val <= 0.004 {
                    continue;
                }
                let err = samp - (alpha * t_val + beta);
                if err.abs() > OUTLIER_REJECT {
                    continue;
                }
                sse += wgt * err * err;
                n += 1;
                let e = (err.clamp(-RESIDUAL_CLIP, RESIDUAL_CLIP) * wgt) as f64;
                let sd = &t.sd[base + x];
                for k in 0..6 {
                    b[k] += sd[k] as f64 * e;
                }
            }
        }
        (b, n, sse)
    };

    let combine = |mut a: ([f64; 6], usize, f32), c: ([f64; 6], usize, f32)| {
        for k in 0..6 {
            a.0[k] += c.0[k];
        }
        a.1 += c.1;
        a.2 += c.2;
        a
    };

    if t.w * t.h >= PARALLEL_THRESHOLD {
        (0..t.h)
            .into_par_iter()
            .map(row_kernel)
            .reduce(|| ([0.0f64; 6], 0usize, 0.0f32), combine)
    } else {
        (0..t.h).map(row_kernel).fold(([0.0f64; 6], 0usize, 0.0f32), combine)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimation_ignores_orientation() {
        // Landscape is what it always was.
        assert_eq!(align_decimation(1280, 720, 480), 2);
        assert_eq!(align_decimation(1920, 1080, 480), 4);
        assert_eq!(align_decimation(3840, 2160, 480), 8);
        // Portrait matches its landscape twin.
        for (w, h) in [(1280, 720), (1920, 1080), (3840, 2160)] {
            assert_eq!(align_decimation(h, w, 480), align_decimation(w, h, 480));
        }
        // An extracted tracking copy must not be decimated a second time.
        assert_eq!(align_decimation(360, 640, 480), 1);
        assert_eq!(align_decimation(270, 480, 480), 1);
        assert_eq!(align_decimation(720, 1280, 0), 1);
    }

    #[test]
    fn level_sample_clamps_bounds() {
        let mut level = Level::new();
        level.w = 2;
        level.h = 2;
        // 2x2 image:
        // [10.0, 20.0]
        // [30.0, 40.0]
        level.img = vec![10.0, 20.0, 30.0, 40.0];

        // Sample at top-left pixel centre (0.5, 0.5)
        assert!((level.sample(0.5, 0.5) - 10.0).abs() < 1e-6);
        // Sample at top-right pixel centre (1.5, 0.5)
        assert!((level.sample(1.5, 0.5) - 20.0).abs() < 1e-6);
        // Sample negative coordinates: must clamp to top-left pixel value (10.0)
        assert!((level.sample(-5.0, -5.0) - 10.0).abs() < 1e-6);
        assert!((level.sample(-0.5, 0.5) - 10.0).abs() < 1e-6);
        // Sample beyond right/bottom: must clamp to bottom-right pixel value (40.0)
        assert!((level.sample(10.0, 10.0) - 40.0).abs() < 1e-6);
    }

    #[test]
    fn box_blur_matches_naive() {
        let (w, h, r) = (45usize, 150usize, 3usize);
        let src: Vec<f32> = (0..w * h).map(|i| ((i * 37) % 101) as f32 / 100.0).collect();
        let (mut tmp, mut got) = (Vec::new(), Vec::new());
        box_blur(&src, w, h, r, &mut tmp, &mut got);

        for y in 0..h {
            for x in 0..w {
                let mut sum = 0.0f64;
                let mut cnt = 0usize;
                for yy in y.saturating_sub(r)..=(y + r).min(h - 1) {
                    for xx in x.saturating_sub(r)..=(x + r).min(w - 1) {
                        sum += src[yy * w + xx] as f64;
                        cnt += 1;
                    }
                }
                let want = (sum / cnt as f64) as f32;
                assert!(
                    (got[y * w + x] - want).abs() < 1e-5,
                    "mismatch at ({x},{y}): got {} want {want}",
                    got[y * w + x]
                );
            }
        }
    }

    #[test]
    fn build_luma8_matches_rgba_build() {
        let (w, h) = (96usize, 64usize);
        let luma: Vec<u8> = (0..w * h).map(|i| ((i * 53) % 256) as u8).collect();
        let mut rgba = vec![0u8; w * h * 4];
        for (i, &g) in luma.iter().enumerate() {
            rgba[i * 4] = g;
            rgba[i * 4 + 1] = g;
            rgba[i * 4 + 2] = g;
            rgba[i * 4 + 3] = 255;
        }
        let rect = OfxRectI { x1: 0, y1: 0, x2: w as i32, y2: h as i32 };
        let view = unsafe { ImageView::<u8>::new(rgba.as_ptr(), (w * 4) as isize, rect) }.unwrap();

        let mut p1 = Pyramid::new();
        let mut p2 = Pyramid::new();
        assert!(p1.build(&view, rect, 48, 3));
        assert!(p2.build_luma8(&luma, w, h, 48, 3));
        assert_eq!(p1.depth(), p2.depth());
        for l in 0..p1.depth() {
            assert_eq!(p1.levels[l].w, p2.levels[l].w);
            assert_eq!(p1.levels[l].h, p2.levels[l].h);
            for (a, b) in p1.levels[l].img.iter().zip(p2.levels[l].img.iter()) {
                assert!((a - b).abs() < 1e-5, "level {l}: {a} vs {b}");
            }
        }
    }
}
