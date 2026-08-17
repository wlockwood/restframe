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

use crate::image::{lerp_rgba, store_rgba, Component, ImageView, RowWriter, Rgba};
use crate::math::{v2, Mat3};
use crate::ofx::OfxRectI;
use crate::params::{DebugView, FallbackFill};
use crate::stitch::{
    depth_heat, is_unreachable, seam_blend, seam_distance, Accum, DEBUG_FILLED, DEBUG_UNFILLED,
    HOLE, NATIVE,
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
    mask.par_chunks_mut(w)
        .enumerate()
        .map(|(row, out)| {
            let cy = (win.y1 + row as i32) as f64 + 0.5;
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
        })
        .sum()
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
/// Returns how many holes went from empty to filled, which lets the driver stop
/// fetching frames as soon as the border is covered.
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
) -> usize {
    let w = win.width() as usize;
    holes
        .par_iter()
        .zip(accum.par_iter_mut())
        .map(|(&idx, acc)| {
            let (cx, cy) = canvas_centre(&win, w, idx as usize);
            let p = canvas_to_src.transform_point(v2(cx, cy));
            if !src.contains_footprint(p.x, p.y, 0.0) {
                return 0usize;
            }
            // Analytic falloff against this frame's own rectangle: no distance
            // transform required, and it makes the boundary of each contributor
            // fade out instead of ending in a hard edge.
            let edge_w = seam_blend(src.edge_distance(p.x, p.y), feather);
            if edge_w <= 0.0 {
                return 0;
            }
            let color = src.sample_bilinear(p.x, p.y);
            if reject_empty_source && is_empty_pixel(&color, empty_eps) {
                return 0;
            }
            let was_empty = !acc.is_filled();
            let accepted = acc.offer(&color, edge_w * frame_weight, ghost_threshold);
            (accepted && was_empty) as usize
        })
        .sum()
}

// ---------------------------------------------------------------------------
// Resolve / blit
// ---------------------------------------------------------------------------

pub struct ResolveParams {
    pub feather: f32,
    pub fallback: FallbackFill,
    pub debug: DebugView,
    pub max_layers: u32,
}

/// Single write pass over the destination.
///
/// Native and reconstructed pixels are produced in the same scanline loop:
/// `row_start` slices the (ascending) hole list per row so the accumulator is
/// read as a linear stream, and the destination row is touched exactly once.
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

    // Sample the current frame at a canvas offset — used for the seam
    // cross-fade, the Extend fallback and the Mirror fallback.
    let native_at = |cx: f64, cy: f64| -> Rgba {
        if is_identity {
            let x = (cx - 0.5) as i32;
            let y = (cy - 0.5) as i32;
            if x >= src.bounds.x1 && x < src.bounds.x2 && y >= src.bounds.y1 && y < src.bounds.y2 {
                src.pixel(x, y)
            } else {
                src.sample_bilinear(cx, cy)
            }
        } else {
            let s = canvas_to_src.transform_point(v2(cx, cy));
            src.sample_bilinear(s.x, s.y)
        }
    };

    (0..h).into_par_iter().for_each(|row| {
        let y = win.y1 + row as i32;
        // SAFETY: `row` is unique to this rayon task, so this is the only live
        // borrow of scanline `y`.
        let out = unsafe { dst.row(y, win.x1, win.x2) };
        let mut cursor = row_start[row] as usize;
        let end = row_start[row + 1] as usize;

        // Fast path for 100% native rows with identity transform (PreTransformed mode)
        if is_identity && cursor == end && p.debug == DebugView::Off {
            let src_row = unsafe { src.row(y, win.x1, win.x2) };
            out.copy_from_slice(src_row);
            return;
        }

        let cy = y as f64 + 0.5;

        for col in 0..w {
            let i = row * w + col;
            let cx = (win.x1 + col as i32) as f64 + 0.5;

            if mask[i] == NATIVE {
                if is_identity && p.debug == DebugView::Off {
                    let x = win.x1 + col as i32;
                    let c = src.pixel(x, y);
                    store_rgba(out, col, &c);
                } else {
                    let mut c = native_at(cx, cy);
                    if p.debug != DebugView::Off {
                        c[3] = 1.0;
                    }
                    store_rgba(out, col, &c);
                }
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

            let o = off[i];
            let d = seam_distance(o);

            let color = if a.is_filled() {
                let fill = a.resolved();
                // Cross-fade into the native footage across `feather` pixels so
                // the reconstruction never meets the original at a hard edge.
                let t = seam_blend(d, p.feather);
                if t >= 1.0 {
                    fill
                } else {
                    let edge = native_at(cx + o[0] as f64, cy + o[1] as f64);
                    lerp_rgba(&edge, &fill, t)
                }
            } else if is_unreachable(o) {
                // No native pixel exists anywhere in the render window, so there
                // is nothing to extend or mirror from.
                [0.0, 0.0, 0.0, 0.0]
            } else {
                match p.fallback {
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
                    if a.is_filled() {
                        DEBUG_FILLED
                    } else {
                        DEBUG_UNFILLED
                    }
                }
                DebugView::TemporalDepth => depth_heat(a.layers, p.max_layers),
            };
            store_rgba(out, col, &color);
        }
    });
}

/// Prefix table so [`resolve`] can find the holes belonging to each scanline
/// without a per-pixel lookup table. `row_start[row] .. row_start[row + 1]` is
/// the slice of `holes` (and therefore of `accum`) on that row.
pub fn build_row_index(holes: &[u32], _w: usize, h: usize, row_start: &mut Vec<u32>) {
    row_start.clear();
    row_start.resize(h + 1, 0);
    for &idx in holes {
        row_start[(idx as usize / _w) + 1] += 1;
    }
    for r in 0..h {
        row_start[r + 1] += row_start[r];
    }
}
