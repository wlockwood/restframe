//! Inverse-warp kernels.
//!
//! Every kernel here is generic over the pixel component type and gets
//! monomorphised once per supported depth, so the 8-bit path never pays for the
//! float path's conversions and vice versa.
//!
//! All of them are *inverse* (destination-driven) warps: for each output pixel
//! we back-project through `canvas_to_src` and sample. That guarantees complete
//! coverage of the destination with no scatter/gather races, which is what makes
//! the whole thing trivially parallel over scanlines.

use rayon::prelude::*;

use crate::image::{store_rgba, Component, ImageView, RowWriter, Rgba};
use crate::math::{v2, Mat3};
use crate::ofx::OfxRectI;
use crate::panorama::{blend_sources, Panorama};
use crate::params::{DebugView, FallbackFill};
use crate::photometric::Correction;
use crate::stitch::{
    depth_heat, seam_blend, Accum, DEBUG_FILLED,
    DEBUG_ORIGIN_BOTH, DEBUG_ORIGIN_NEAREST, DEBUG_ORIGIN_PANORAMA, DEBUG_UNFILLED, HOLE, NATIVE,
};

/// A pixel is "empty" if it is transparent or (for opaque-black borders) has no
/// energy in any channel. Used both to detect pre-transformed borders and to
/// avoid dragging one historical frame's own border into the fill.
#[inline(always)]
pub fn is_empty_pixel(p: &Rgba, eps: f32) -> bool {
    p[3] <= eps || (p[0].max(p[1]).max(p[2]) <= eps)
}

/// Canvas pixel index -> canvas centre coordinate.
#[inline(always)]
fn canvas_centre(win: &OfxRectI, w: usize, i: usize) -> (f64, f64) {
    let y = i / w;
    let x = i - y * w;
    (
        (win.x1 + x as i32) as f64 + 0.5,
        (win.y1 + y as i32) as f64 + 0.5,
    )
}

// ---------------------------------------------------------------------------
// Pass 1 — coverage
// ---------------------------------------------------------------------------

/// Intersect the affine line `p(col) = (x0 + col * dx, y0 + col * dy)` with the
/// 4 half-spaces of `contains_footprint(px, py, 0.0)`, returning a half-open
/// column range `[lo, hi)` clipped to `[0, w]`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn clip_affine_row(
    x0: f64,
    y0: f64,
    dx: f64,
    dy: f64,
    lo_x: f64,
    hi_x: f64,
    lo_y: f64,
    hi_y: f64,
    w: usize,
) -> (usize, usize) {
    let mut t_min = 0.0f64;
    let mut t_max = (w.saturating_sub(1)) as f64;
    if w == 0 {
        return (0, 0);
    }

    let clip_axis = |p0: f64, dp: f64, min_b: f64, max_b: f64, t_min: &mut f64, t_max: &mut f64| -> bool {
        if dp > 0.0 {
            *t_min = t_min.max((min_b - p0) / dp);
            *t_max = t_max.min((max_b - p0) / dp);
        } else if dp < 0.0 {
            *t_min = t_min.max((max_b - p0) / dp);
            *t_max = t_max.min((min_b - p0) / dp);
        } else if p0 < min_b || p0 > max_b {
            return false;
        }
        *t_min <= *t_max
    };

    if !clip_axis(x0, dx, lo_x, hi_x, &mut t_min, &mut t_max)
        || !clip_axis(y0, dy, lo_y, hi_y, &mut t_min, &mut t_max)
    {
        return (0, 0);
    }

    let lo = (t_min.ceil().max(0.0) as usize).min(w);
    let hi = ((t_max.floor() + 1.0).max(0.0) as usize).min(w);
    if lo >= hi {
        (0, 0)
    } else {
        (lo, hi)
    }
}

/// Analytic coverage: `mask[i] = NATIVE` iff the back-projected coordinate has a
/// complete bilinear footprint inside the source buffer.
///
/// Returns the number of holes.
pub fn mark_coverage<C: Component>(
    src: &ImageView<'_, C>,
    canvas_to_src: Mat3,
    win: OfxRectI,
    mask: &mut [u8],
) -> usize {
    let w = win.width() as usize;
    let affine = canvas_to_src.is_affine();
    let (m00, m01, m02) = (canvas_to_src.m[0][0], canvas_to_src.m[0][1], canvas_to_src.m[0][2]);
    let (m10, m11, m12) = (canvas_to_src.m[1][0], canvas_to_src.m[1][1], canvas_to_src.m[1][2]);
    let lo_x = src.bounds.x1 as f64 + 0.5;
    let hi_x = src.bounds.x2 as f64 - 0.5;
    let lo_y = src.bounds.y1 as f64 + 0.5;
    let hi_y = src.bounds.y2 as f64 - 0.5;
    let x_start = win.x1 as f64 + 0.5;

    mask.par_chunks_mut(w)
        .enumerate()
        .map(|(row, out)| {
            let cy = (win.y1 + row as i32) as f64 + 0.5;
            if affine {
                let x0 = m00 * x_start + m01 * cy + m02;
                let y0 = m10 * x_start + m11 * cy + m12;
                let (mut lo, mut hi) = clip_affine_row(x0, y0, m00, m10, lo_x, hi_x, lo_y, hi_y, w);

                // Verify/adjust boundary pixels against `contains_footprint` for
                // bit-exact agreement with `transform_point` despite rounding.
                let inside = |col: usize| -> bool {
                    let cx = (win.x1 + col as i32) as f64 + 0.5;
                    src.contains_footprint(m00 * cx + m01 * cy + m02, m10 * cx + m11 * cy + m12, 0.0)
                };
                if lo < hi {
                    while lo > 0 && inside(lo - 1) {
                        lo -= 1;
                    }
                    while lo < hi && !inside(lo) {
                        lo += 1;
                    }
                    while hi > lo && !inside(hi - 1) {
                        hi -= 1;
                    }
                    while hi < w && inside(hi) {
                        hi += 1;
                    }
                } else {
                    // Check if a 1-pixel sliver slipped through due to rounding.
                    let approx = (t_clamp_mid(x0, y0, m00, m10, lo_x, hi_x, lo_y, hi_y, w)).min(w.saturating_sub(1));
                    if w > 0 && inside(approx) {
                        lo = approx;
                        hi = approx + 1;
                        while lo > 0 && inside(lo - 1) {
                            lo -= 1;
                        }
                        while hi < w && inside(hi) {
                            hi += 1;
                        }
                    }
                }

                if lo >= hi {
                    out.fill(HOLE);
                    return w;
                }
                out[..lo].fill(HOLE);
                out[lo..hi].fill(NATIVE);
                out[hi..].fill(HOLE);
                w - (hi - lo)
            } else {
                let mut holes = 0usize;
                for (col, m) in out.iter_mut().enumerate() {
                    let p = canvas_to_src.transform_point(v2((win.x1 + col as i32) as f64 + 0.5, cy));
                    if src.contains_footprint(p.x, p.y, 0.0) {
                        *m = NATIVE;
                    } else {
                        *m = HOLE;
                        holes += 1;
                    }
                }
                holes
            }
        })
        .sum()
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn t_clamp_mid(
    x0: f64,
    y0: f64,
    dx: f64,
    dy: f64,
    lo_x: f64,
    hi_x: f64,
    lo_y: f64,
    hi_y: f64,
    w: usize,
) -> usize {
    let mid_x = 0.5 * (lo_x + hi_x);
    let mid_y = 0.5 * (lo_y + hi_y);
    let denom = dx * dx + dy * dy;
    if denom <= 0.0 {
        return 0;
    }
    let t = ((mid_x - x0) * dx + (mid_y - y0) * dy) / denom;
    (t.round().clamp(0.0, w.saturating_sub(1) as f64)) as usize
}

/// Image-based coverage for already-transformed footage: flag pixels that look
/// empty. The caller runs [`crate::stitch::flood_border_holes`] on the result so
/// only border-connected emptiness becomes a hole.
pub fn detect_empty<C: Component>(
    src: &ImageView<'_, C>,
    win: OfxRectI,
    candidate: &mut [u8],
    eps: f32,
) {
    let w = win.width() as usize;
    candidate
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(row, out)| {
            let y = win.y1 + row as i32;
            for (col, c) in out.iter_mut().enumerate() {
                let x = win.x1 + col as i32;
                *c = if !src.contains_footprint(x as f64 + 0.5, y as f64 + 0.5, -0.5) {
                    1
                } else {
                    let p = src.pixel(x, y);
                    is_empty_pixel(&p, eps) as u8
                };
            }
        });
}

// ---------------------------------------------------------------------------
// Temporal accumulation
// ---------------------------------------------------------------------------

/// Fold one historical frame into the accumulator.
///
/// `canvas_to_src` is the full chain `W(T->T-k) * M(T)^-1`, so a single 3x3
/// multiply per pixel covers user rotation, pan, and estimated inter-frame
/// motion at once.
///
/// `photo` puts the borrowed pixel into the *current* frame's exposure before it
/// is offered. Without it a historical frame contributes light metered under
/// different conditions, which shows up as a border that is the wrong
/// brightness; it also wrecks the ghost gate, which compares luma against an
/// anchor and cannot tell an exposure change from a moving object.
///
/// `first_writer` is how strongly the temporally nearest frame that saw a pixel
/// owns it: 1 gives that frame outright, 0 falls back to averaging the window.
/// See [`Accum::offer_nearest`].
///
/// `frame_weight` is the recency weight. It scales this frame's vote and has no
/// say in ownership, which is decided by the edge falloff alone.
///
/// Returns how many holes became *strongly* owned, which is what lets the driver
/// stop fetching: a hole held only by a frame grazing it with its own edge is
/// not yet covered in the sense that matters, and a later frame may still own it
/// properly.
#[allow(clippy::too_many_arguments)]
pub fn accumulate_frame<C: Component>(
    src: &ImageView<'_, C>,
    canvas_to_src: Mat3,
    win: OfxRectI,
    holes: &[u32],
    accum: &mut [Accum],
    feather: f32,
    frame_weight: f32,
    ghost_threshold: f32,
    reject_empty_source: bool,
    empty_eps: f32,
    photo: &Correction,
    first_writer: f32,
) -> usize {
    let w = win.width() as usize;
    let photo_lut = photo.bake_lut();
    let affine = canvas_to_src.is_affine();
    let (m00, m01, m02) = (canvas_to_src.m[0][0], canvas_to_src.m[0][1], canvas_to_src.m[0][2]);
    let (m10, m11, m12) = (canvas_to_src.m[1][0], canvas_to_src.m[1][1], canvas_to_src.m[1][2]);

    holes
        .par_iter()
        .zip(accum.par_iter_mut())
        .map(|(&idx, acc)| {
            let (cx, cy) = canvas_centre(&win, w, idx as usize);
            let (sx, sy) = if affine {
                (m00 * cx + m01 * cy + m02, m10 * cx + m11 * cy + m12)
            } else {
                let p = canvas_to_src.transform_point(v2(cx, cy));
                (p.x, p.y)
            };
            if !src.contains_footprint(sx, sy, 0.0) {
                return 0usize;
            }
            // Analytic falloff against this frame's own rectangle: no distance
            // transform required, and it makes the boundary of each contributor
            // fade out instead of ending in a hard edge.
            let edge_w = seam_blend(src.edge_distance(sx, sy), feather);
            if edge_w <= 0.0 {
                return 0;
            }
            let color = src.sample_bilinear(sx, sy);
            // Emptiness is a property of the source buffer, so it is tested on
            // the pixel as stored: a gain would lift a black border off zero and
            // smuggle it into the fill.
            if reject_empty_source && is_empty_pixel(&color, empty_eps) {
                return 0;
            }
            let color = if photo_lut.is_noop() {
                color
            } else {
                photo_lut.apply(&color)
            };
            acc.offer_nearest(&color, edge_w, frame_weight, ghost_threshold, first_writer) as usize
        })
        .sum()
}

// ---------------------------------------------------------------------------
// Resolve / blit
// ---------------------------------------------------------------------------

/// The panorama and the transform that takes canvas pixels to its cells.
#[derive(Clone, Copy)]
pub struct PanoSource<'a> {
    pub pano: &'a Panorama,
    /// `plan.from_reference() * W(T -> ref) * M(T)^-1`.
    pub canvas_to_cells: Mat3,
}

pub struct ResolveParams<'a> {
    pub fallback: FallbackFill,
    pub debug: DebugView,
    pub max_layers: u32,
    /// Present once a panorama has been built for this run.
    pub pano: Option<PanoSource<'a>>,
    /// 0 = temporally nearest reconstruction, 1 = panorama consensus.
    pub border_source: f32,
}

/// Single write pass over the destination.
///
/// Native and reconstructed pixels are produced in the same scanline loop:
/// `row_start` slices the (ascending) hole list per row so the accumulator is
/// read as a linear stream, and the destination row is touched exactly once.
///
/// `off` is read only if the fallback [copies the nearest pixel](FallbackFill::copies_nearest).
///
/// `residual` is set to 1 for every pixel no source could cover, which is what
/// [`crate::infill::diffuse_into`] then interpolates. It is an output only.
#[allow(clippy::too_many_arguments)]
pub fn resolve<C: Component>(
    dst: &RowWriter<C>,
    src: &ImageView<'_, C>,
    canvas_to_src: Mat3,
    win: OfxRectI,
    mask: &[u8],
    off: &[[i16; 2]],
    holes: &[u32],
    accum: &[Accum],
    row_start: &[u32],
    p: &ResolveParams,
    residual: &mut Vec<u8>,
) {
    let w = win.width() as usize;
    let h = win.height() as usize;

    let is_identity = canvas_to_src.is_affine()
        && (canvas_to_src.m[0][0] - 1.0).abs() < 1e-9
        && canvas_to_src.m[0][1].abs() < 1e-9
        && canvas_to_src.m[0][2].abs() < 1e-9
        && canvas_to_src.m[1][0].abs() < 1e-9
        && (canvas_to_src.m[1][1] - 1.0).abs() < 1e-9
        && canvas_to_src.m[1][2].abs() < 1e-9;
    let affine = canvas_to_src.is_affine();
    let (m00, m01, m02) = (canvas_to_src.m[0][0], canvas_to_src.m[0][1], canvas_to_src.m[0][2]);
    let (m10, m11, m12) = (canvas_to_src.m[1][0], canvas_to_src.m[1][1], canvas_to_src.m[1][2]);
    let debug_off = p.debug == DebugView::Off;
    let want_depth = p.debug == DebugView::TemporalDepth;
    let need_residual = p.fallback == FallbackFill::Diffuse && debug_off;
    let nothing_native = holes.len() == w * h;

    // Sample the current frame at a canvas offset, for the Extend and Mirror
    // fallbacks.
    let native_at = |cx: f64, cy: f64| -> Rgba {
        if is_identity {
            let x = (cx - 0.5) as i32;
            let y = (cy - 0.5) as i32;
            if x >= src.bounds.x1 && x < src.bounds.x2 && y >= src.bounds.y1 && y < src.bounds.y2 {
                src.pixel(x, y)
            } else {
                src.sample_bilinear(cx, cy)
            }
        } else if affine {
            src.sample_bilinear(m00 * cx + m01 * cy + m02, m10 * cx + m11 * cy + m12)
        } else {
            let s = canvas_to_src.transform_point(v2(cx, cy));
            src.sample_bilinear(s.x, s.y)
        }
    };

    if need_residual {
        residual.clear();
        residual.resize(w * h, 0);
    } else {
        residual.clear();
    }

    let process_row = |row: usize, mut res: Option<&mut [u8]>| {
        let y = win.y1 + row as i32;
        // SAFETY: `row` is unique to this rayon task, so this is the only live
        // borrow of scanline `y`.
        let out = unsafe { dst.row(y, win.x1, win.x2) };
        let mut cursor = row_start[row] as usize;
        let end = row_start[row + 1] as usize;

        // Fast path for 100% native rows with identity transform (PreTransformed mode)
        if is_identity && cursor == end && debug_off {
            let src_row = unsafe { src.row(y, win.x1, win.x2) };
            out.copy_from_slice(src_row);
            return;
        }

        let cy = y as f64 + 0.5;
        let x_start = win.x1 as f64 + 0.5;
        let mut sx = m00 * x_start + m01 * cy + m02;
        let mut sy = m10 * x_start + m11 * cy + m12;

        // `col` indexes the destination, the mask, the residual mask and the
        // hole cursor at once, so it is the loop variable rather than an
        // iterator over any one of them.
        #[allow(clippy::needless_range_loop)]
        for col in 0..w {
            let i = row * w + col;
            let cx = x_start + col as f64;

            if mask[i] == NATIVE {
                if is_identity {
                    let x = win.x1 + col as i32;
                    let mut c = src.pixel(x, y);
                    if !debug_off {
                        c[3] = 1.0;
                    }
                    store_rgba(out, col, &c);
                } else if affine {
                    let mut c = src.sample_bilinear(sx, sy);
                    if !debug_off {
                        c[3] = 1.0;
                    }
                    store_rgba(out, col, &c);
                } else {
                    let mut c = native_at(cx, cy);
                    if !debug_off {
                        c[3] = 1.0;
                    }
                    store_rgba(out, col, &c);
                }
                sx += m00;
                sy += m10;
                continue;
            }

            debug_assert!(cursor < end && holes[cursor] as usize == i);
            let a = if cursor < end {
                let a = &accum[cursor];
                cursor += 1;
                a
            } else {
                &Accum::EMPTY
            };

            // Two independent reconstructions of this pixel. The streaming path
            // knows what was here a few frames ago; the panorama knows what is
            // usually here. `border_source` decides which the user wants, and
            // either may be absent.
            let nearest = a.is_filled().then(|| a.resolved());
            let need_pano_sample = p.border_source > 0.0 || nearest.is_none() || !debug_off;
            let (consensus, pano_layers) = match &p.pano {
                Some(ps) if need_pano_sample || want_depth => {
                    let c = ps.canvas_to_cells.transform_point(v2(cx, cy));
                    let cons = if need_pano_sample {
                        ps.pano.sample(c.x, c.y)
                    } else {
                        None
                    };
                    let layers = if want_depth {
                        ps.pano.layers_at(c.x, c.y)
                    } else {
                        0
                    };
                    (cons, layers)
                }
                _ => (None, 0),
            };
            let merged = blend_sources(nearest, consensus, p.border_source);

            let color = if let Some(fill) = merged {
                fill
            } else if nothing_native {
                // No native pixel exists anywhere in the render window, so there
                // is nothing to extend, mirror or diffuse from.
                if let Some(r) = res.as_deref_mut() {
                    r[col] = 0;
                }
                [0.0, 0.0, 0.0, 0.0]
            } else {
                let o = if p.fallback.copies_nearest() { off[i] } else { [0, 0] };
                match p.fallback {
                    FallbackFill::Diffuse => {
                        // Left for the diffusion pass; transparent is only a
                        // placeholder, never what gets delivered.
                        if let Some(r) = res.as_deref_mut() {
                            r[col] = 1;
                        }
                        [0.0, 0.0, 0.0, 0.0]
                    }
                    FallbackFill::Transparent => [0.0, 0.0, 0.0, 0.0],
                    FallbackFill::Extend => native_at(cx + o[0] as f64, cy + o[1] as f64),
                    FallbackFill::Mirror => {
                        // Reflect through the nearest native pixel. If the
                        // reflection lands in another hole, fall back to extend.
                        let mx = col as i32 + 2 * o[0] as i32;
                        let my = row as i32 + 2 * o[1] as i32;
                        let inside = mx >= 0 && my >= 0 && (mx as usize) < w && (my as usize) < h;
                        if inside && mask[my as usize * w + mx as usize] == NATIVE {
                            native_at(cx + 2.0 * o[0] as f64, cy + 2.0 * o[1] as f64)
                        } else {
                            native_at(cx + o[0] as f64, cy + o[1] as f64)
                        }
                    }
                }
            };

            let color = match p.debug {
                DebugView::Off => color,
                DebugView::FillMask => {
                    if merged.is_some() {
                        DEBUG_FILLED
                    } else {
                        DEBUG_UNFILLED
                    }
                }
                // Whichever path saw this pixel more times is the honest depth:
                // a pixel the panorama covered 40 times is not "blue" just
                // because the streaming window never reached it.
                DebugView::TemporalDepth => depth_heat(a.layers.max(pano_layers), p.max_layers),
                DebugView::BorderOrigin => match (nearest.is_some(), consensus.is_some()) {
                    (true, true) => DEBUG_ORIGIN_BOTH,
                    (true, false) => DEBUG_ORIGIN_NEAREST,
                    (false, true) => DEBUG_ORIGIN_PANORAMA,
                    (false, false) => DEBUG_UNFILLED,
                },
            };
            store_rgba(out, col, &color);
            sx += m00;
            sy += m10;
        }
    };

    if need_residual {
        residual
            .par_chunks_mut(w)
            .enumerate()
            .for_each(|(row, res)| process_row(row, Some(res)));
    } else {
        (0..h).into_par_iter().for_each(|row| process_row(row, None));
    }
}

/// Prefix table so [`resolve`] can find the holes belonging to each scanline
/// without a per-pixel lookup table. `row_start[row] .. row_start[row + 1]` is
/// the slice of `holes` (and therefore of `accum`) on that row.
pub fn build_row_index(holes: &[u32], w: usize, h: usize, row_start: &mut Vec<u32>) {
    row_start.clear();
    row_start.resize(h + 1, 0);
    for &idx in holes {
        row_start[(idx as usize / w) + 1] += 1;
    }
    for r in 0..h {
        row_start[r + 1] += row_start[r];
    }
}
