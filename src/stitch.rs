//! Temporal accumulation, ghosting rejection, seam geometry.
//!
//! This module is deliberately free of OFX and of pixel-format generics: it
//! operates on the render-window index space and on `[f32; 4]` colours, which
//! makes the interesting logic unit-testable without a host.

use crate::image::Rgba;
use crate::math::{luma, smoothstep};

pub const HOLE: u8 = 0;
pub const NATIVE: u8 = 1;

/// Distance-transform sentinel for "no native pixel reached yet". Large enough
/// to lose every comparison, small enough that `d2` stays inside `i32`.
const DT_INF: i16 = 16000;

/// Per-hole-pixel accumulator.
///
/// 32 bytes, so two fit in a cache line and the whole array is a linear stream
/// over the *compacted* hole list rather than the full frame — for a typical
/// 5-degree levelling the hole set is ~8% of the frame.
#[derive(Clone, Copy)]
pub struct Accum {
    pub sum: Rgba,
    pub weight: f32,
    /// Luma of the consensus this pixel has settled on. `NaN` until the first
    /// sample is accepted.
    pub anchor: f32,
    pub layers: u32,
    _pad: u32,
}

impl Accum {
    pub const EMPTY: Accum = Accum {
        sum: [0.0; 4],
        weight: 0.0,
        anchor: f32::NAN,
        layers: 0,
        _pad: 0,
    };

    #[inline]
    pub fn is_filled(&self) -> bool {
        self.weight > 0.0
    }

    #[inline]
    pub fn resolved(&self) -> Rgba {
        if self.weight <= 0.0 {
            return [0.0; 4];
        }
        let inv = 1.0 / self.weight;
        [
            self.sum[0] * inv,
            self.sum[1] * inv,
            self.sum[2] * inv,
            self.sum[3] * inv,
        ]
    }

    /// Offer one historical sample.
    ///
    /// Ghost rejection has two gates:
    ///
    /// 1. **Spatial prior** — for the first accepted sample, and only for holes
    ///    close enough to the seam that `prior` is meaningful, the candidate
    ///    must agree with the native pixel just inside the boundary. This is
    ///    what stops a moving foreground object from becoming the anchor.
    /// 2. **Temporal consensus** — every later sample must agree with the
    ///    anchor. Disagreement means something moved through that part of the
    ///    background between `T-k` and the anchor frame.
    ///
    /// Returns `true` if the sample was accepted.
    #[inline]
    pub fn offer(
        &mut self,
        color: &Rgba,
        weight: f32,
        ghost_threshold: f32,
        prior: f32,
    ) -> bool {
        if weight <= 0.0 {
            return false;
        }
        let l = luma(color);
        if self.anchor.is_nan() {
            // `prior` is NaN when the pixel is too deep inside the hole for the
            // native content to say anything useful; the comparison is then
            // false and the gate opens, which is what we want.
            if (l - prior).abs() > ghost_threshold {
                return false;
            }
            self.anchor = l;
        } else if (l - self.anchor).abs() > ghost_threshold {
            return false;
        }
        for (s, c) in self.sum.iter_mut().zip(color.iter()) {
            *s += c * weight;
        }
        self.weight += weight;
        self.layers += 1;
        true
    }
}

/// Danielsson-style two-pass vector distance transform.
///
/// `off[i]` is the integer offset **from** pixel `i` **to** the nearest
/// `NATIVE` pixel; `(0, 0)` on native pixels themselves. Storing the vector
/// rather than the scalar distance costs one extra `i16` per pixel and buys
/// three things at once: the seam feather weight, the "nearest native colour"
/// used as both ghost-rejection prior and residual fill, and the mirror
/// reflection point (`p + 2 * off`).
///
/// Two sequential sweeps, O(n) with a tiny constant. It is not parallelised:
/// the propagation is inherently order-dependent and at ~4 ns/pixel it is
/// noise next to the warp passes.
pub fn distance_transform(mask: &[u8], w: usize, h: usize, off: &mut [[i16; 2]]) {
    debug_assert_eq!(mask.len(), w * h);
    debug_assert_eq!(off.len(), w * h);

    for i in 0..w * h {
        off[i] = if mask[i] == NATIVE {
            [0, 0]
        } else {
            [DT_INF, DT_INF]
        };
    }

    #[inline(always)]
    fn d2(v: [i16; 2]) -> i32 {
        let x = v[0] as i32;
        let y = v[1] as i32;
        x * x + y * y
    }

    #[inline(always)]
    fn relax(off: &mut [[i16; 2]], i: usize, from: usize, dx: i16, dy: i16) {
        let n = off[from];
        if n[0] == DT_INF && n[1] == DT_INF {
            return;
        }
        let cand = [n[0] + dx, n[1] + dy];
        if d2(cand) < d2(off[i]) {
            off[i] = cand;
        }
    }

    // Forward sweep: top-to-bottom, left-to-right.
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let i = row + x;
            if off[i] == [0, 0] {
                continue;
            }
            if y > 0 {
                relax(off, i, i - w, 0, -1);
                if x > 0 {
                    relax(off, i, i - w - 1, -1, -1);
                }
                if x + 1 < w {
                    relax(off, i, i - w + 1, 1, -1);
                }
            }
            if x > 0 {
                relax(off, i, i - 1, -1, 0);
            }
        }
    }

    // Backward sweep: bottom-to-top, right-to-left.
    for y in (0..h).rev() {
        let row = y * w;
        for x in (0..w).rev() {
            let i = row + x;
            if off[i] == [0, 0] {
                continue;
            }
            if y + 1 < h {
                relax(off, i, i + w, 0, 1);
                if x + 1 < w {
                    relax(off, i, i + w + 1, 1, 1);
                }
                if x > 0 {
                    relax(off, i, i + w - 1, -1, 1);
                }
            }
            if x + 1 < w {
                relax(off, i, i + 1, 1, 0);
            }
        }
    }
}

#[inline]
pub fn seam_distance(o: [i16; 2]) -> f32 {
    let x = o[0] as f32;
    let y = o[1] as f32;
    (x * x + y * y).sqrt()
}

/// Cross-fade weight for reconstructed content: 0 hard against the native
/// boundary, 1 once we are `feather` pixels away from it.
#[inline]
pub fn seam_blend(distance: f32, feather: f32) -> f32 {
    if feather <= 0.0 {
        1.0
    } else {
        smoothstep(0.0, feather, distance)
    }
}

/// Compact the mask into a list of hole indices.
///
/// Reuses `holes`' allocation; the render loop never grows it after the first
/// frame at a given resolution.
pub fn build_hole_list(mask: &[u8], holes: &mut Vec<u32>) {
    holes.clear();
    for (i, m) in mask.iter().enumerate() {
        if *m == HOLE {
            holes.push(i as u32);
        }
    }
}

/// Keep only "empty" pixels that are connected to the frame border.
///
/// Pre-transformed footage is identified as a hole by zero alpha or near-black
/// luma, but that test alone punches holes in genuinely dark objects in the
/// middle of the shot. A 4-connected flood from the render-window edge restricts
/// the mask to the actual uncovered boundary region.
///
/// `candidate[i] != 0` marks a pixel that *looks* empty; on return `mask[i]` is
/// `HOLE` only for candidates reachable from the border.
pub fn flood_border_holes(
    candidate: &[u8],
    w: usize,
    h: usize,
    mask: &mut [u8],
    stack: &mut Vec<u32>,
) {
    mask.fill(NATIVE);
    stack.clear();
    if w == 0 || h == 0 {
        return;
    }

    let push = |i: usize, mask: &mut [u8], stack: &mut Vec<u32>| {
        if candidate[i] != 0 && mask[i] == NATIVE {
            mask[i] = HOLE;
            stack.push(i as u32);
        }
    };

    for x in 0..w {
        push(x, mask, stack);
        push((h - 1) * w + x, mask, stack);
    }
    for y in 0..h {
        push(y * w, mask, stack);
        push(y * w + w - 1, mask, stack);
    }

    while let Some(i) = stack.pop() {
        let i = i as usize;
        let x = i % w;
        let y = i / w;
        if x > 0 {
            push(i - 1, mask, stack);
        }
        if x + 1 < w {
            push(i + 1, mask, stack);
        }
        if y > 0 {
            push(i - w, mask, stack);
        }
        if y + 1 < h {
            push(i + w, mask, stack);
        }
    }
}

/// Debug palettes.
pub const DEBUG_FILLED: Rgba = [0.05, 0.85, 0.2, 1.0];
pub const DEBUG_UNFILLED: Rgba = [0.95, 0.05, 0.75, 1.0];

/// Blue -> cyan -> yellow -> red as the contributor count rises.
pub fn depth_heat(layers: u32, max_layers: u32) -> Rgba {
    let t = (layers as f32 / max_layers.max(1) as f32).clamp(0.0, 1.0);
    let r = smoothstep(0.4, 0.9, t);
    let g = smoothstep(0.0, 0.45, t) * (1.0 - smoothstep(0.75, 1.0, t));
    let b = 1.0 - smoothstep(0.0, 0.55, t);
    [r, g, b, 1.0]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dt_finds_nearest() {
        // 5x5, single native pixel at (2, 2).
        let w = 5;
        let h = 5;
        let mut mask = vec![HOLE; w * h];
        mask[2 * w + 2] = NATIVE;
        let mut off = vec![[0i16; 2]; w * h];
        distance_transform(&mask, w, h, &mut off);
        assert_eq!(off[2 * w + 2], [0, 0]);
        assert_eq!(off[0], [2, 2]);
        assert_eq!(off[4], [-2, 2]);
        assert_eq!(off[4 * w + 4], [-2, -2]);
        assert!((seam_distance(off[0]) - 8.0f32.sqrt()).abs() < 1e-5);
    }

    #[test]
    fn flood_spares_interior_darkness() {
        let (w, h) = (7, 7);
        let mut cand = vec![0u8; w * h];
        // A dark object in the middle, not touching the border.
        cand[3 * w + 3] = 1;
        // A genuine border notch.
        cand[0] = 1;
        cand[1] = 1;
        let mut mask = vec![NATIVE; w * h];
        let mut stack = Vec::new();
        flood_border_holes(&cand, w, h, &mut mask, &mut stack);
        assert_eq!(mask[3 * w + 3], NATIVE, "interior darkness must survive");
        assert_eq!(mask[0], HOLE);
        assert_eq!(mask[1], HOLE);
    }

    #[test]
    fn ghost_gate_rejects_outlier_then_accepts_consensus() {
        let mut a = Accum::EMPTY;
        // Anchor on a mid-grey background, prior agrees.
        assert!(a.offer(&[0.5, 0.5, 0.5, 1.0], 1.0, 0.1, 0.5));
        // A bright moving object passing through: rejected.
        assert!(!a.offer(&[0.95, 0.95, 0.95, 1.0], 1.0, 0.1, f32::NAN));
        // Background again: accepted.
        assert!(a.offer(&[0.52, 0.52, 0.52, 1.0], 1.0, 0.1, f32::NAN));
        assert_eq!(a.layers, 2);
        assert!((a.resolved()[0] - 0.51).abs() < 1e-6);
    }

    #[test]
    fn spatial_prior_blocks_bad_anchor() {
        let mut a = Accum::EMPTY;
        // Native pixel just inside the seam is dark; a bright candidate must not
        // be allowed to become the anchor.
        assert!(!a.offer(&[0.9, 0.9, 0.9, 1.0], 1.0, 0.1, 0.1));
        assert!(a.anchor.is_nan());
    }
}
