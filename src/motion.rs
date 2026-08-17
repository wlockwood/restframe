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
//! Estimation runs directly between `T` and `T-k` (not chained through the
//! intermediate frames). Direct alignment avoids compounding drift over a
//! 30-frame window, and the coarse pyramid level handles the larger baseline.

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
            sd: Vec::new(),
            hess: [[0.0; 6]; 6],
        }
    }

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

    #[inline]
    fn inside(&self, x: f64, y: f64) -> bool {
        x >= 1.0 && y >= 1.0 && x <= self.w as f64 - 1.0 && y <= self.h as f64 - 1.0
    }
}

/// A luma image pyramid over one source frame.
///
/// Buffers are retained between renders (`Scratch` owns the pyramids) and only
/// ever grown, so a steady-state render allocates nothing here.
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
    /// `target_width` sets the level-0 resolution; the decimation factor is
    /// rounded to a power of two so every reduction is an exact box filter.
    pub fn build<C: Component>(
        &mut self,
        view: &ImageView<'_, C>,
        rect: OfxRectI,
        target_width: usize,
        max_levels: usize,
    ) -> bool {
        let rw = rect.width() as usize;
        let rh = rect.height() as usize;
        if rw < 8 || rh < 8 {
            self.levels.clear();
            return false;
        }

        let mut decim = 1usize;
        while rw / (decim * 2) >= target_width {
            decim *= 2;
        }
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
        true
    }

    /// Precompute steepest-descent images and the 6x6 Gauss-Newton Hessian for
    /// every level. Only the template (frame `T`) needs this.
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
            let mut hess = lvl
                .sd
                .par_chunks(4096)
                .map(|chunk| {
                    let mut h = [[0.0f64; 6]; 6];
                    for s in chunk {
                        for i in 0..6 {
                            let si = s[i] as f64;
                            if si == 0.0 {
                                continue;
                            }
                            for j in i..6 {
                                h[i][j] += si * s[j] as f64;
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
pub fn estimate_affine(template: &Pyramid, input: &Pyramid, seed: Mat3) -> Alignment {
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
            let (b, count, sse) = accumulate(t, i, &wl);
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
fn accumulate(t: &Level, i: &Level, wl: &Mat3) -> ([f64; 6], usize, f32) {
    let row_kernel = |y: usize| -> ([f64; 6], usize, f32) {
        let mut b = [0.0f64; 6];
        let mut n = 0usize;
        let mut sse = 0.0f32;
        let fy = y as f64 + 0.5;
        let base = y * t.w;
        for x in 0..t.w {
            let p = wl.transform_point(v2(x as f64 + 0.5, fy));
            if !i.inside(p.x, p.y) {
                continue;
            }
            let samp = i.sample(p.x, p.y);
            let t_val = t.img[base + x];
            if samp <= 0.004 && t_val <= 0.004 {
                continue;
            }
            let err = samp - t_val;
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
}
