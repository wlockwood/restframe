//! Residual fill by pull-push diffusion.
//!
//! ## Why not extend the nearest pixel
//!
//! The obvious way to fill a pixel no frame could cover is to copy the nearest
//! one that is covered. It is cheap and it is what the Extend and Mirror options
//! do, but every hole pixel along a ray from the boundary resolves to the *same*
//! source pixel, so the result is a fan of radial streaks — the deeper the hole,
//! the longer the streaks. It reads as smeared plastic, and no amount of
//! feathering the seam changes that, because the streaks are the fill itself and
//! not the join.
//!
//! ## What this does instead
//!
//! A pull-push pyramid (Gortler et al.'s scattered-data interpolation, the same
//! machinery as the classic "pull-push" gap fill). Colour and coverage are
//! averaged *up* a pyramid until the gap is small relative to the level, then
//! interpolated back *down*, each level keeping whatever it already knew and
//! taking the rest from the level above:
//!
//! ```text
//!   pull:  coarse = weighted mean of four children, coverage saturating at 1
//!   push:  fine   = fine * w + bilinear(coarse) * (1 - w)
//! ```
//!
//! What comes out is the smooth harmonic-ish interpolation of the surrounding
//! content — a soft continuation of colour and gradient with no direction to it.
//! It is not detail, and it does not pretend to be; it is the honest answer to
//! "nothing observed this, but here is what the neighbourhood implies". Large
//! holes go soft rather than streaky, which is the failure mode the eye forgives.
//!
//! Linear time in the pixel count, three multiplies per pixel per level, and no
//! iteration count to tune.

use rayon::prelude::*;

use crate::image::{store_rgba, Component, Rgba, RowWriter, COMPS};
use crate::ofx::OfxRectI;

/// One pyramid level: colour premultiplied by coverage, plus the coverage.
struct Level {
    color: Vec<Rgba>,
    weight: Vec<f32>,
    w: usize,
    h: usize,
}

/// Reusable heap buffers for the pull-push diffusion fill so steady-state
/// renders allocate nothing.
#[derive(Default)]
pub struct DiffuseScratch {
    color: Vec<Rgba>,
    known: Vec<u8>,
    levels: Vec<Level>,
}

/// Fill every pixel where `known[i] == 0`, using the pixels where it is nonzero.
///
/// `color` is read and written in place; known pixels are left exactly as they
/// were. Returns `false` when nothing is known and there is therefore nothing to
/// interpolate from, in which case `color` is untouched.
pub fn diffuse_fill(color: &mut [Rgba], known: &[u8], w: usize, h: usize) -> bool {
    let mut levels = Vec::new();
    diffuse_fill_with_scratch(color, known, w, h, &mut levels)
}

fn diffuse_fill_with_scratch(
    color: &mut [Rgba],
    known: &[u8],
    w: usize,
    h: usize,
    levels: &mut Vec<Level>,
) -> bool {
    debug_assert_eq!(color.len(), w * h);
    debug_assert_eq!(known.len(), w * h);
    if w == 0 || h == 0 {
        return false;
    }
    if !known.par_iter().any(|&k| k != 0) {
        return false;
    }
    if known.par_iter().all(|&k| k != 0) {
        return true;
    }

    // Level 0 carries the known pixels at full coverage.
    if levels.is_empty() {
        levels.push(Level {
            color: Vec::new(),
            weight: Vec::new(),
            w: 0,
            h: 0,
        });
    }
    {
        let base = &mut levels[0];
        base.w = w;
        base.h = h;
        base.color.clear();
        base.color.resize(w * h, [0.0; 4]);
        base.weight.clear();
        base.weight.resize(w * h, 0.0);
        base.color
            .par_iter_mut()
            .zip(base.weight.par_iter_mut())
            .zip(color.par_iter().zip(known.par_iter()))
            .for_each(|((dc, dw), (sc, &k))| {
                // A float clip may hold a NaN or an infinity, and one of those
                // would spread through every level into the whole hole.
                if k != 0 && sc.iter().all(|c| c.is_finite()) {
                    *dc = *sc;
                    *dw = 1.0;
                } else {
                    *dc = [0.0; 4];
                    *dw = 0.0;
                }
            });
    }

    // ---- pull ----------------------------------------------------------
    let mut depth = 1usize;
    loop {
        let (fw, fh) = (levels[depth - 1].w, levels[depth - 1].h);
        if fw <= 1 && fh <= 1 {
            break;
        }
        let cw = fw.div_ceil(2).max(1);
        let ch = fh.div_ceil(2).max(1);
        if levels.len() <= depth {
            levels.push(Level {
                color: Vec::new(),
                weight: Vec::new(),
                w: 0,
                h: 0,
            });
        }

        let (lower, upper) = levels.split_at_mut(depth);
        let fine = &lower[depth - 1];
        let coarse = &mut upper[0];
        coarse.w = cw;
        coarse.h = ch;
        coarse.color.clear();
        coarse.color.resize(cw * ch, [0.0; 4]);
        coarse.weight.clear();
        coarse.weight.resize(cw * ch, 0.0);

        coarse
            .color
            .par_chunks_mut(cw)
            .zip(coarse.weight.par_chunks_mut(cw))
            .enumerate()
            .for_each(|(cy, (rc, rw))| {
                for cx in 0..cw {
                    let mut acc = [0.0f32; 4];
                    let mut wsum = 0.0f32;
                    for dy in 0..2 {
                        let fy = cy * 2 + dy;
                        if fy >= fine.h {
                            continue;
                        }
                        for dx in 0..2 {
                            let fx = cx * 2 + dx;
                            if fx >= fine.w {
                                continue;
                            }
                            let i = fy * fine.w + fx;
                            let fw = fine.weight[i];
                            if fw <= 0.0 {
                                continue;
                            }
                            for (a, c) in acc.iter_mut().zip(fine.color[i].iter()) {
                                *a += c * fw;
                            }
                            wsum += fw;
                        }
                    }
                    if wsum > 0.0 {
                        let inv = 1.0 / wsum;
                        for k in 0..4 {
                            rc[cx][k] = acc[k] * inv;
                        }
                    }
                    // Coverage saturates: four fully-known children are no more
                    // certain than one, they just mean this cell is solid.
                    rw[cx] = (wsum / 4.0).min(1.0);
                }
            });

        depth += 1;
    }

    // ---- push ----------------------------------------------------------
    for l in (0..depth - 1).rev() {
        let (lower, upper) = levels.split_at_mut(l + 1);
        let fine = &mut lower[l];
        let coarse = &upper[0];

        let fw = fine.w;
        let (cw, chh) = (coarse.w, coarse.h);

        fine.color
            .par_chunks_mut(fw)
            .zip(fine.weight.par_chunks_mut(fw))
            .enumerate()
            .for_each(|(y, (rc, rw))| {
                for x in 0..fw {
                    if rw[x] >= 1.0 {
                        continue;
                    }
                    // Bilinear tap into the coarse level, in its pixel centres.
                    let gx = (x as f32 - 0.5) * 0.5;
                    let gy = (y as f32 - 0.5) * 0.5;
                    let x0 = gx.floor();
                    let y0 = gy.floor();
                    let tx = gx - x0;
                    let ty = gy - y0;
                    let xi = x0 as isize;
                    let yi = y0 as isize;

                    let mut acc = [0.0f32; 4];
                    let mut wacc = 0.0f32;
                    for (dy, wy) in [(0isize, 1.0 - ty), (1, ty)] {
                        for (dx, wx) in [(0isize, 1.0 - tx), (1, tx)] {
                            let sx = (xi + dx).clamp(0, cw as isize - 1) as usize;
                            let sy = (yi + dy).clamp(0, chh as isize - 1) as usize;
                            let i = sy * cw + sx;
                            let cwt = coarse.weight[i] * wx * wy;
                            if cwt <= 0.0 {
                                continue;
                            }
                            for (a, c) in acc.iter_mut().zip(coarse.color[i].iter()) {
                                *a += c * cwt;
                            }
                            wacc += cwt;
                        }
                    }
                    if wacc <= 0.0 {
                        continue;
                    }
                    let inv = 1.0 / wacc;
                    let have = rw[x];
                    for k in 0..4 {
                        // Keep what this level knew; take the remainder from above.
                        rc[x][k] = rc[x][k] * have + acc[k] * inv * (1.0 - have);
                    }
                    // Bilinear weights sum to 1 where the coarse level is
                    // solid, so `wacc` is already the fraction resolved here.
                    rw[x] = have + (1.0 - have) * wacc.min(1.0);
                }
            });
    }

    // ---- write back, leaving known pixels untouched ---------------------
    let filled = &levels[0];
    color
        .par_iter_mut()
        .zip(known.par_iter())
        .zip(filled.color.par_iter())
        .zip(filled.weight.par_iter())
        .for_each(|(((dst, &k), src), &wgt)| {
            if k == 0 && wgt > 0.0 {
                *dst = *src;
            }
        });

    true
}

/// Diffuse the pixels `residual` marks, in place, in a destination image,
/// reusing `scratch` across frames.
///
/// The known pixels are everything else already written there — native footage
/// and successful reconstruction alike — so the fill continues whatever the
/// frame actually contains rather than only the boundary ring.
///
/// Returns `false` when there is nothing marked, or nothing to interpolate from.
pub fn diffuse_into_with_scratch<C: Component>(
    dst: &RowWriter<C>,
    win: OfxRectI,
    residual: &[u8],
    scratch: &mut DiffuseScratch,
) -> bool {
    let w = win.width() as usize;
    let h = win.height() as usize;
    if w == 0 || h == 0 || residual.is_empty() || !residual.par_iter().any(|&r| r != 0) {
        return false;
    }

    let n = w * h;
    scratch.color.clear();
    scratch.color.resize(n, [0.0; 4]);
    scratch.known.clear();
    scratch.known.resize(n, 0);

    // Read the frame back out. Each row index is visited once, so the row
    // borrows are disjoint.
    scratch
        .color
        .par_chunks_mut(w)
        .zip(scratch.known.par_chunks_mut(w))
        .enumerate()
        .for_each(|(row, (out, known_row))| {
            let y = win.y1 + row as i32;
            let res_row = &residual[row * w..(row + 1) * w];
            // SAFETY: `row` is unique to this task.
            let src = unsafe { dst.row(y, win.x1, win.x2) };
            for (col, (px, k)) in out.iter_mut().zip(known_row.iter_mut()).enumerate() {
                let o = col * COMPS;
                *px = [
                    src[o].to_f32(),
                    src[o + 1].to_f32(),
                    src[o + 2].to_f32(),
                    src[o + 3].to_f32(),
                ];
                *k = u8::from(res_row[col] == 0);
            }
        });

    if !diffuse_fill_with_scratch(&mut scratch.color, &scratch.known, w, h, &mut scratch.levels) {
        return false;
    }

    scratch.color.par_chunks(w).enumerate().for_each(|(row, src)| {
        let y = win.y1 + row as i32;
        let res_row = &residual[row * w..(row + 1) * w];
        // SAFETY: as above.
        let out = unsafe { dst.row(y, win.x1, win.x2) };
        for (col, px) in src.iter().enumerate() {
            if res_row[col] != 0 {
                store_rgba(out, col, px);
            }
        }
    });

    true
}

/// Convenience wrapper for callers without a persistent [`DiffuseScratch`].
pub fn diffuse_into<C: Component>(
    dst: &RowWriter<C>,
    win: OfxRectI,
    residual: &[u8],
    scratch: &mut Vec<Rgba>,
) -> bool {
    let mut ds = DiffuseScratch {
        color: std::mem::take(scratch),
        known: Vec::new(),
        levels: Vec::new(),
    };
    let ok = diffuse_into_with_scratch(dst, win, residual, &mut ds);
    *scratch = ds.color;
    ok
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(w: usize, h: usize, f: impl Fn(usize, usize) -> Rgba) -> Vec<Rgba> {
        (0..w * h).map(|i| f(i % w, i / w)).collect()
    }

    #[test]
    fn nothing_known_is_a_no_op() {
        let mut c = grid(8, 8, |_, _| [0.5, 0.5, 0.5, 1.0]);
        let known = vec![0u8; 64];
        assert!(!diffuse_fill(&mut c, &known, 8, 8));
        assert_eq!(c[0], [0.5, 0.5, 0.5, 1.0]);
    }

    #[test]
    fn known_pixels_are_never_altered() {
        let w = 32;
        let h = 32;
        let mut c = grid(w, h, |x, y| [x as f32 / 31.0, y as f32 / 31.0, 0.25, 1.0]);
        let original = c.clone();
        // Punch a hole in the middle.
        let mut known = vec![1u8; w * h];
        for y in 12..20 {
            for x in 12..20 {
                known[y * w + x] = 0;
            }
        }
        assert!(diffuse_fill(&mut c, &known, w, h));
        for i in 0..w * h {
            if known[i] != 0 {
                assert_eq!(c[i], original[i], "known pixel {i} was modified");
            }
        }
    }

    #[test]
    fn one_broken_pixel_does_not_spread() {
        let (w, h) = (64, 32);
        let mut c = grid(w, h, |x, _| if x < 32 { [0.5, 0.5, 0.5, 1.0] } else { [0.0; 4] });
        let known: Vec<u8> = (0..w * h).map(|i| u8::from(i % w < 32)).collect();
        c[10 * w + 31] = [f32::NAN, f32::INFINITY, 0.5, 1.0];
        assert!(diffuse_fill(&mut c, &known, w, h));
        for (i, p) in c.iter().enumerate().filter(|(i, _)| i % w >= 32) {
            assert!((p[0] - 0.5).abs() < 0.01 && (p[1] - 0.5).abs() < 0.01, "pixel {i} became {p:?}");
        }
    }

    #[test]
    fn a_hole_in_a_gradient_is_filled_smoothly() {
        let w = 64;
        let h = 64;
        // A pure horizontal ramp: the interpolation has an obvious right answer.
        let mut c = grid(w, h, |x, _| {
            let v = x as f32 / (w - 1) as f32;
            [v, v, v, 1.0]
        });
        let mut known = vec![1u8; w * h];
        for y in 24..40 {
            for x in 24..40 {
                known[y * w + x] = 0;
                c[y * w + x] = [0.0; 4];
            }
        }
        assert!(diffuse_fill(&mut c, &known, w, h));

        for y in 24..40 {
            for x in 24..40 {
                let want = x as f32 / (w - 1) as f32;
                let got = c[y * w + x][0];
                assert!(
                    (got - want).abs() < 0.08,
                    "({x},{y}) filled {got}, ramp says {want}"
                );
            }
        }
    }

    /// The point of the whole module: the fill must not have a direction.
    ///
    /// Extending the nearest pixel into a hole whose surroundings are symmetric
    /// produces a visible seam where the two sides meet. A diffusion does not.
    #[test]
    fn a_symmetric_hole_gets_a_symmetric_fill() {
        let w = 64;
        let h = 64;
        let mut c = grid(w, h, |_, y| {
            // Symmetric about the horizontal centre line.
            let d = (y as f32 - 31.5).abs() / 31.5;
            [d, d, d, 1.0]
        });
        let mut known = vec![1u8; w * h];
        for y in 20..44 {
            for x in 20..44 {
                known[y * w + x] = 0;
                c[y * w + x] = [0.0; 4];
            }
        }
        assert!(diffuse_fill(&mut c, &known, w, h));

        for y in 20..32 {
            for x in 20..44 {
                let mirror = 63 - y;
                let a = c[y * w + x][0];
                let b = c[mirror * w + x][0];
                assert!(
                    (a - b).abs() < 0.02,
                    "({x},{y}) {a} vs mirrored {b}: fill has a direction"
                );
            }
        }
    }

    #[test]
    fn a_border_ring_is_filled_from_the_inside() {
        // The shape the plugin actually produces: known content in the middle,
        // an uncovered ring all the way round.
        let w = 48;
        let h = 48;
        let mut c = grid(w, h, |_, _| [0.0; 4]);
        let mut known = vec![0u8; w * h];
        for y in 10..38 {
            for x in 10..38 {
                known[y * w + x] = 1;
                c[y * w + x] = [0.4, 0.6, 0.8, 1.0];
            }
        }
        assert!(diffuse_fill(&mut c, &known, w, h));

        // Every corner — the deepest part of the ring — got something, and it
        // is the colour of the content rather than black.
        for (x, y) in [(0usize, 0usize), (47, 0), (0, 47), (47, 47)] {
            let p = c[y * w + x];
            assert!(p[0] > 0.3 && p[1] > 0.5 && p[2] > 0.7, "corner ({x},{y}) = {p:?}");
        }
    }
}
