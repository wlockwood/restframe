//! Temporal accumulation, ghosting rejection, seam geometry.
//!
//! This module is deliberately free of OFX and of pixel-format generics: it
//! operates on the render-window index space and on `[f32; 4]` colours, which
//! makes the interesting logic unit-testable without a host.

use rayon::prelude::*;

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
    /// Bit 0: the pixel is owned by a sample that sat well inside its
    /// contributing frame rather than grazing its edge. Packed into what used to
    /// be padding, so `Accum` is still 32 bytes and two still fit a cache line.
    flags: u32,
}

/// The owner of this pixel saw it with room to spare, not at the very edge of
/// its own frame.
const OWNED_STRONGLY: u32 = 1;

impl Accum {
    pub const EMPTY: Accum = Accum {
        sum: [0.0; 4],
        weight: 0.0,
        anchor: f32::NAN,
        layers: 0,
        flags: 0,
    };

    #[inline]
    pub fn is_filled(&self) -> bool {
        self.weight > 0.0 && self.weight.is_finite()
    }

    #[inline]
    pub fn resolved(&self) -> Rgba {
        if self.weight <= 0.0 || !self.weight.is_finite() {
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

    /// Offer one historical sample with first-writer preference weighting.
    ///
    /// `first_writer` in `0.0..=1.0`:
    /// - `0.0`: pure consensus average across all historical samples that pass the ghost gate.
    /// - `1.0`: first writer wins completely (subsequent samples are checked against the ghost gate but contribute 0 weight).
    /// - intermediate values scale down the weight of subsequent contributors by `(1.0 - first_writer)`.
    ///
    /// Returns `true` if the sample was accepted.
    #[inline]
    pub fn offer_weighted(
        &mut self,
        color: &Rgba,
        weight: f32,
        ghost_threshold: f32,
        first_writer: f32,
    ) -> bool {
        if weight <= 0.0 || !weight.is_finite() || !color.iter().all(|c| c.is_finite()) {
            return false;
        }
        let l = luma(color);
        if !l.is_finite() {
            return false;
        }
        if self.anchor.is_nan() {
            self.anchor = l;
        } else if (l - self.anchor).abs() > ghost_threshold {
            return false;
        }
        let effective_weight = if self.layers > 0 {
            weight * (1.0 - first_writer.clamp(0.0, 1.0))
        } else {
            weight
        };
        if effective_weight > 0.0 {
            for (s, c) in self.sum.iter_mut().zip(color.iter()) {
                *s += c * effective_weight;
            }
            self.weight += effective_weight;
        }
        self.layers += 1;
        true
    }

    /// True when the frame that owns this pixel saw it with margin to spare.
    #[inline]
    pub fn owned_strongly(&self) -> bool {
        self.flags & OWNED_STRONGLY != 0
    }

    /// Offer a sample under the nearest-frame-wins rule.
    ///
    /// This is the border fill's accumulation rule. The driver walks the
    /// temporal window outward from the frame being rendered, so the first
    /// sample to reach a pixel is the one from the temporally nearest frame that
    /// actually saw it — and that frame's pixels are what the border should be
    /// made of. Later frames soften it by `1 - first_writer` rather than being
    /// averaged in as equals: at `first_writer = 1` the nearest frame wins
    /// outright, at `0` this degrades to the old flat average.
    ///
    /// Why not simply take the first sample and stop: a contributor that only
    /// grazes a pixel with the very edge of its own rectangle is a poor owner of
    /// it — the sample is half-clamped and carries that frame's border with it.
    /// So ownership has two tiers. A sample landing at least `feather` inside
    /// its frame (`edge_w` saturated at 1) claims strongly; a grazing one claims
    /// weakly and can still be taken over by a confident sample from a frame
    /// further away. That is what stops the fill being assembled out of frame
    /// edges, and it is why this is one pass rather than two.
    ///
    /// `edge_w` and `recency` are separate because they answer different
    /// questions. Ownership is about how well the contributor *saw* the pixel,
    /// which is `edge_w` alone; `recency` only scales how much the sample counts
    /// in an average. Folding the two together makes every frame of a decayed
    /// window look like a grazing one, so nothing is ever strongly owned.
    ///
    /// Returns `true` when the pixel became strongly owned as a result, which is
    /// what the driver counts to decide it has fetched enough frames.
    #[inline]
    pub fn offer_nearest(
        &mut self,
        color: &Rgba,
        edge_w: f32,
        recency: f32,
        ghost_threshold: f32,
        first_writer: f32,
    ) -> bool {
        let weight = edge_w * recency;
        if edge_w <= 0.0
            || weight <= 0.0
            || !weight.is_finite()
            || !color.iter().all(|c| c.is_finite())
        {
            return false;
        }
        let l = luma(color);
        if !l.is_finite() {
            return false;
        }

        let strong = edge_w >= 1.0;
        let unowned = self.layers == 0;
        let upgrade = !unowned && strong && !self.owned_strongly();

        if unowned || upgrade {
            // Take ownership outright. The anchor is re-seated on the new owner:
            // the consensus this pixel is judged against should be the frame the
            // pixel is actually made of.
            self.sum = [
                color[0] * weight,
                color[1] * weight,
                color[2] * weight,
                color[3] * weight,
            ];
            self.weight = weight;
            self.anchor = l;
            self.layers = 1;
            self.flags = if strong { OWNED_STRONGLY } else { 0 };
            return strong;
        }

        // Everything after the owner is a refinement, and has to agree with it.
        if (l - self.anchor).abs() > ghost_threshold {
            return false;
        }
        let w = weight * (1.0 - first_writer.clamp(0.0, 1.0));
        if w > 0.0 {
            for (sm, c) in self.sum.iter_mut().zip(color.iter()) {
                *sm += c * w;
            }
            self.weight += w;
        }
        self.layers += 1;
        false
    }

    /// Offer one historical sample.
    ///
    /// The temporal consensus gate establishes an anchor from the first
    /// accepted historical sample and verifies that subsequent historical frames
    /// agree with that anchor within `ghost_threshold`. This rejects dynamic
    /// moving objects (e.g. cars or people passing through) while allowing
    /// uncovered background content to populate the border.
    ///
    /// Returns `true` if the sample was accepted.
    #[inline]
    pub fn offer(
        &mut self,
        color: &Rgba,
        weight: f32,
        ghost_threshold: f32,
    ) -> bool {
        self.offer_weighted(color, weight, ghost_threshold, 0.0)
    }
}

/// Exact 2-pass separable squared Euclidean Distance Transform (Felzenszwalb & Huttenlocher)
/// with 2D site offset vector recovery.
///
/// `off[i]` is the integer offset `[dx, dy]` **from** pixel `i` **to** the nearest
/// `NATIVE` pixel; `[0, 0]` on native pixels themselves.
///
/// Fully parallelized across Rayon worker threads in both column and row sweeps.
///
/// Returns `false` when the mask contains no `NATIVE` pixel at all.
/// Pre-allocated scratch buffers for distance transform to avoid heap allocations in the render loop.
#[derive(Default)]
pub struct DtScratch {
    pub col_sites: Vec<i16>,
    pub col_dist_sq: Vec<i32>,
    pub v: Vec<u32>,
    pub z: Vec<f32>,
    pub last_y: Vec<i32>,
    pub next_y: Vec<i32>,
}

impl DtScratch {
    pub fn ensure(&mut self, w: usize, h: usize) {
        let n = w * h;
        if self.col_sites.len() < n {
            self.col_sites.resize(n, -1);
        }
        if self.col_dist_sq.len() < n {
            self.col_dist_sq.resize(n, i32::MAX);
        }
        let v_len = (w + 1) * h;
        if self.v.len() < v_len {
            self.v.resize(v_len, 0);
        }
        let z_len = (w + 2) * h;
        if self.z.len() < z_len {
            self.z.resize(z_len, 0.0);
        }
        if self.last_y.len() < w {
            self.last_y.resize(w, -1);
        }
        if self.next_y.len() < w {
            self.next_y.resize(w, -1);
        }
    }
}

/// Convenience wrapper that allocates temporary scratch.
#[must_use]
pub fn distance_transform(mask: &[u8], w: usize, h: usize, off: &mut [[i16; 2]]) -> bool {
    let mut scratch = DtScratch::default();
    scratch.ensure(w, h);
    distance_transform_with_scratch(mask, w, h, off, &mut scratch)
}

/// Exact 2-pass separable squared Euclidean Distance Transform (Felzenszwalb & Huttenlocher)
/// with 2D site offset vector recovery.
///
/// `off[i]` is the integer offset `[dx, dy]` **from** pixel `i` **to** the nearest
/// `NATIVE` pixel; `[0, 0]` on native pixels themselves.
///
/// Fully parallelized across Rayon worker threads in both column and row sweeps.
///
/// Returns `false` when the mask contains no `NATIVE` pixel at all.
#[must_use]
pub fn distance_transform_with_scratch(
    mask: &[u8],
    w: usize,
    h: usize,
    off: &mut [[i16; 2]],
    scratch: &mut DtScratch,
) -> bool {
    debug_assert_eq!(mask.len(), w * h);
    debug_assert_eq!(off.len(), w * h);

    if w == 0 || h == 0 {
        return false;
    }

    let mut any_native = false;
    for &m in mask {
        if m == NATIVE {
            any_native = true;
            break;
        }
    }
    if !any_native {
        off.fill([DT_INF, DT_INF]);
        return false;
    }

    scratch.ensure(w, h);
    let col_sites = &mut scratch.col_sites[..w * h];
    let col_dist_sq = &mut scratch.col_dist_sq[..w * h];
    let v_scratch = &mut scratch.v[..(w + 1) * h];
    let z_scratch = &mut scratch.z[..(w + 2) * h];

    // Pass 1: parallel vertical sweeps in cache-friendly 64-column strips.
    const STRIP_W: usize = 64;
    let num_strips = w.div_ceil(STRIP_W);
    let col_sites_addr = col_sites.as_mut_ptr() as usize;
    let col_dist_addr = col_dist_sq.as_mut_ptr() as usize;
    (0..num_strips).into_par_iter().for_each(|strip| {
        let x0 = strip * STRIP_W;
        let sw = (w - x0).min(STRIP_W);
        let mut last_y = [-1i32; STRIP_W];
        let mut next_y = [-1i32; STRIP_W];
        let cs_ptr = col_sites_addr as *mut i16;
        let cd_ptr = col_dist_addr as *mut i32;

        for y in 0..h {
            let row_base = y * w + x0;
            let row_mask = &mask[row_base..row_base + sw];
            // SAFETY: each strip owns disjoint columns `[x0, x0 + sw)` in every row.
            let row_sites = unsafe { std::slice::from_raw_parts_mut(cs_ptr.add(row_base), sw) };
            for x in 0..sw {
                if row_mask[x] == NATIVE {
                    last_y[x] = y as i32;
                }
                row_sites[x] = last_y[x] as i16;
            }
        }

        for y in (0..h).rev() {
            let row_base = y * w + x0;
            let row_mask = &mask[row_base..row_base + sw];
            // SAFETY: disjoint column strip, as above.
            let row_sites = unsafe { std::slice::from_raw_parts_mut(cs_ptr.add(row_base), sw) };
            let row_dist = unsafe { std::slice::from_raw_parts_mut(cd_ptr.add(row_base), sw) };
            for x in 0..sw {
                if row_mask[x] == NATIVE {
                    next_y[x] = y as i32;
                }
                let prev_y = row_sites[x] as i32;
                let n_y = next_y[x];
                let best = match (prev_y >= 0, n_y >= 0) {
                    (true, true) => {
                        let d_prev = y as i32 - prev_y;
                        let d_next = n_y - y as i32;
                        if d_prev <= d_next {
                            prev_y
                        } else {
                            n_y
                        }
                    }
                    (true, false) => prev_y,
                    (false, true) => n_y,
                    (false, false) => -1,
                };
                row_sites[x] = best as i16;
                if best >= 0 {
                    let dy = y as i32 - best;
                    row_dist[x] = dy * dy;
                } else {
                    row_dist[x] = i32::MAX;
                }
            }
        }
    });

    // Pass 2: Felzenszwalb-Huttenlocher 1D parabolic envelope along rows in parallel.
    off.par_chunks_mut(w)
        .zip(v_scratch.par_chunks_mut(w + 1))
        .zip(z_scratch.par_chunks_mut(w + 2))
        .enumerate()
        .for_each(|(y, ((row_off, v), z))| {
            let row_offset = y * w;
            let g = &col_dist_sq[row_offset..row_offset + w];

            let mut first = None;
            for (x, &val) in g.iter().enumerate() {
                if val != i32::MAX {
                    first = Some(x);
                    break;
                }
            }
            let Some(first_x) = first else {
                row_off.fill([DT_INF, DT_INF]);
                return;
            };

            let mut k = 0usize;
            v[0] = first_x as u32;
            z[0] = f32::NEG_INFINITY;
            z[1] = f32::INFINITY;

            for q in (first_x + 1)..w {
                if g[q] == i32::MAX {
                    continue;
                }
                let g_q = g[q] as f32;
                let q_f = q as f32;
                loop {
                    let vk = v[k] as usize;
                    let g_vk = g[vk] as f32;
                    let vk_f = vk as f32;
                    let s = ((q_f * q_f + g_q) - (vk_f * vk_f + g_vk)) / (2.0 * (q_f - vk_f));
                    if s <= z[k] && k > 0 {
                        k -= 1;
                        continue;
                    }
                    k += 1;
                    v[k] = q as u32;
                    z[k] = s;
                    z[k + 1] = f32::INFINITY;
                    break;
                }
            }

            let mut j = 0usize;
            for (x, out_off) in row_off.iter_mut().enumerate() {
                let x_f = x as f32;
                while z[j + 1] < x_f {
                    j += 1;
                }
                let best_x = v[j] as usize;
                let best_y = col_sites[row_offset + best_x];
                if best_y >= 0 {
                    let dx = (best_x as i32 - x as i32) as i16;
                    let dy = (best_y as i32 - y as i32) as i16;
                    *out_off = [dx, dy];
                } else {
                    *out_off = [DT_INF, DT_INF];
                }
            }
        });

    true
}

/// `true` when the distance transform never reached this pixel, i.e. the offset
/// is the sentinel and not a real displacement.
#[inline]
pub fn is_unreachable(o: [i16; 2]) -> bool {
    o[0] == DT_INF && o[1] == DT_INF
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

/// Compact the mask into a list of hole indices in parallel.
///
/// Reuses `holes`' allocation; the render loop never grows it after the first
/// frame at a given resolution.
pub fn build_hole_list(mask: &[u8], holes: &mut Vec<u32>) {
    holes.clear();
    if mask.len() < 16384 {
        for (i, &m) in mask.iter().enumerate() {
            if m == HOLE {
                holes.push(i as u32);
            }
        }
        return;
    }
    let chunk_size = 65536;
    let local_holes: Vec<Vec<u32>> = mask
        .par_chunks(chunk_size)
        .enumerate()
        .map(|(chunk_idx, chunk)| {
            let base = (chunk_idx * chunk_size) as u32;
            let mut list = Vec::new();
            for (i, &m) in chunk.iter().enumerate() {
                if m == HOLE {
                    list.push(base + i as u32);
                }
            }
            list
        })
        .collect();
    let total: usize = local_holes.iter().map(|v| v.len()).sum();
    holes.reserve(total);
    for v in local_holes {
        holes.extend_from_slice(&v);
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

/// Reject a border detection that covers implausibly much of the frame.
pub fn reject_implausible_detection(mask: &mut [u8], max_hole_fraction: f64) -> bool {
    let total = mask.len();
    if total == 0 {
        return false;
    }
    let holes = mask.iter().filter(|m| **m == HOLE).count();
    if holes as f64 <= max_hole_fraction * total as f64 {
        return false;
    }
    mask.fill(NATIVE);
    true
}

/// Debug palettes.
pub const DEBUG_FILLED: Rgba = [0.05, 0.85, 0.2, 1.0];
pub const DEBUG_UNFILLED: Rgba = [0.95, 0.05, 0.75, 1.0];

/// `BorderOrigin` palette: which path supplied this border pixel.
pub const DEBUG_ORIGIN_NEAREST: Rgba = [0.10, 0.80, 0.95, 1.0];
pub const DEBUG_ORIGIN_PANORAMA: Rgba = [1.00, 0.62, 0.10, 1.0];
pub const DEBUG_ORIGIN_BOTH: Rgba = [0.55, 0.85, 0.35, 1.0];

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

    fn rgba(v: f32) -> Rgba {
        [v, v, v, 1.0]
    }

    /// The whole point: the border is made of the nearest frame's actual pixels.
    #[test]
    fn the_nearest_frame_that_saw_it_owns_it() {
        let mut a = Accum::EMPTY;
        // Nearest frame, seen with room to spare.
        assert!(a.offer_nearest(&rgba(0.8), 1.0, 1.0, 1.0, 1.0));
        assert!(a.owned_strongly());
        // Two further frames, both disagreeing. At full priority they cannot
        // move it.
        a.offer_nearest(&rgba(0.2), 1.0, 1.0, 1.0, 1.0);
        a.offer_nearest(&rgba(0.2), 1.0, 1.0, 1.0, 1.0);
        assert!((a.resolved()[0] - 0.8).abs() < 1e-6);
        assert_eq!(a.layers, 3);
    }

    #[test]
    fn zero_priority_is_the_old_flat_average() {
        let mut a = Accum::EMPTY;
        a.offer_nearest(&rgba(0.8), 1.0, 1.0, 1.0, 0.0);
        a.offer_nearest(&rgba(0.4), 1.0, 1.0, 1.0, 0.0);
        assert!((a.resolved()[0] - 0.6).abs() < 1e-6);
    }

    #[test]
    fn priority_between_the_two_leans_on_the_owner() {
        let mut a = Accum::EMPTY;
        a.offer_nearest(&rgba(1.0), 1.0, 1.0, 1.0, 0.75);
        a.offer_nearest(&rgba(0.0), 1.0, 1.0, 1.0, 0.75);
        // Owner keeps weight 1, the later frame contributes 0.25.
        assert!((a.resolved()[0] - 0.8).abs() < 1e-6);
    }

    /// A frame that only grazes a pixel with the edge of its own rectangle is a
    /// poor owner: it must yield to a frame that saw the pixel properly, even
    /// though that frame is further away in time.
    #[test]
    fn a_confident_sample_takes_over_from_a_grazing_one() {
        let mut a = Accum::EMPTY;
        // Nearest frame, but the sample sits right at its border.
        assert!(!a.offer_nearest(&rgba(0.2), 0.1, 1.0, 1.0, 1.0));
        assert!(!a.owned_strongly());
        // A further frame saw it well inside: it takes ownership outright.
        assert!(a.offer_nearest(&rgba(0.9), 1.0, 1.0, 1.0, 1.0));
        assert!(a.owned_strongly());
        assert!((a.resolved()[0] - 0.9).abs() < 1e-6);
    }

    #[test]
    fn a_strong_owner_is_never_displaced() {
        let mut a = Accum::EMPTY;
        assert!(a.offer_nearest(&rgba(0.9), 1.0, 1.0, 1.0, 1.0));
        // Another equally confident sample arrives later; ownership stands.
        assert!(!a.offer_nearest(&rgba(0.1), 1.0, 1.0, 1.0, 1.0));
        assert!((a.resolved()[0] - 0.9).abs() < 1e-6);
    }

    /// The taking-over sample re-seats the anchor, because the consensus a pixel
    /// is judged against should be the frame the pixel is actually made of.
    #[test]
    fn takeover_reseats_the_ghost_anchor() {
        let mut a = Accum::EMPTY;
        a.offer_nearest(&rgba(0.2), 0.1, 1.0, 0.05, 1.0); // weak owner, anchor 0.2
        a.offer_nearest(&rgba(0.9), 1.0, 1.0, 0.05, 1.0); // takes over, anchor 0.9
        assert_eq!(a.layers, 1);

        // Agrees with the new owner: accepted as a refinement.
        a.offer_nearest(&rgba(0.88), 1.0, 1.0, 0.05, 0.0);
        assert_eq!(a.layers, 2);

        // Agrees only with the anchor the displaced owner had: refused.
        a.offer_nearest(&rgba(0.21), 1.0, 1.0, 0.05, 0.0);
        assert_eq!(a.layers, 2);
        assert!(a.resolved()[0] > 0.85);
    }

    #[test]
    fn a_refinement_that_disagrees_is_still_refused() {
        let mut a = Accum::EMPTY;
        a.offer_nearest(&rgba(0.5), 1.0, 1.0, 0.05, 0.5);
        // Far outside the ghost threshold: a moving object, not this background.
        assert!(!a.offer_nearest(&rgba(0.95), 1.0, 1.0, 0.05, 0.5));
        assert_eq!(a.layers, 1);
        assert!((a.resolved()[0] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn only_strong_ownership_counts_as_covered() {
        // What the driver counts to decide it has fetched enough frames: a hole
        // held only by a grazing sample is not yet covered.
        let mut a = Accum::EMPTY;
        assert!(!a.offer_nearest(&rgba(0.5), 0.3, 1.0, 1.0, 1.0));
        assert!(a.is_filled());
        assert!(!a.owned_strongly());
    }

    /// Recency scales a sample's vote. It must not decide whether the frame saw
    /// the pixel well, or any decay below 1 makes strong ownership unreachable.
    #[test]
    fn recency_does_not_weaken_ownership() {
        let mut a = Accum::EMPTY;
        // The nearest frame only grazes the pixel...
        assert!(!a.offer_nearest(&rgba(0.2), 0.1, 0.85, 1.0, 1.0));
        // ...so an older frame that saw it properly takes over, decay and all.
        assert!(a.offer_nearest(&rgba(0.9), 1.0, 0.2, 1.0, 1.0));
        assert!(a.owned_strongly());
        assert!((a.resolved()[0] - 0.9).abs() < 1e-6);
    }

    #[test]
    fn recency_still_weights_the_average() {
        let mut a = Accum::EMPTY;
        a.offer_nearest(&rgba(1.0), 1.0, 1.0, 1.0, 0.0);
        a.offer_nearest(&rgba(0.0), 1.0, 0.25, 1.0, 0.0);
        assert!((a.resolved()[0] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn nonsense_samples_are_ignored() {
        let mut a = Accum::EMPTY;
        assert!(!a.offer_nearest(&rgba(0.5), 0.0, 1.0, 1.0, 1.0));
        assert!(!a.offer_nearest(&rgba(f32::NAN), 1.0, 1.0, 1.0, 1.0));
        assert!(!a.offer_nearest(&rgba(0.5), f32::INFINITY, 1.0, 1.0, 1.0));
        assert_eq!(a.layers, 0);
        assert!(!a.is_filled());
    }

    use super::*;

    #[test]
    fn dt_finds_nearest() {
        // 5x5, single native pixel at (2, 2).
        let w = 5;
        let h = 5;
        let mut mask = vec![HOLE; w * h];
        mask[2 * w + 2] = NATIVE;
        let mut off = vec![[0i16; 2]; w * h];
        assert!(distance_transform(&mask, w, h, &mut off));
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
        // Anchor on a mid-grey background.
        assert!(a.offer(&[0.5, 0.5, 0.5, 1.0], 1.0, 0.1));
        // A bright moving object passing through: rejected.
        assert!(!a.offer(&[0.95, 0.95, 0.95, 1.0], 1.0, 0.1));
        // Background again: accepted.
        assert!(a.offer(&[0.52, 0.52, 0.52, 1.0], 1.0, 0.1));
        assert_eq!(a.layers, 2);
        assert!((a.resolved()[0] - 0.51).abs() < 1e-6);
    }

    #[test]
    fn dt_reports_when_there_is_no_seed() {
        let (w, h) = (8, 8);
        let mask = vec![HOLE; w * h];
        let mut off = vec![[0i16; 2]; w * h];
        assert!(
            !distance_transform(&mask, w, h, &mut off),
            "an all-hole mask has no seed to measure from"
        );
        assert!(off.iter().all(|o| is_unreachable(*o)));

        // One seed is enough to make every offset meaningful again.
        let mut mask = vec![HOLE; w * h];
        mask[0] = NATIVE;
        assert!(distance_transform(&mask, w, h, &mut off));
        assert!(off.iter().all(|o| !is_unreachable(*o)));
    }

    #[test]
    fn implausible_detection_is_rejected() {
        // A fade-to-black frame: everything reads as empty.
        let mut mask = vec![HOLE; 100];
        assert!(reject_implausible_detection(&mut mask, 0.90));
        assert!(mask.iter().all(|m| *m == NATIVE), "must pass the frame through");

        // A 45-degree dutch uncovers ~17%: well inside the plausible range, and
        // must be left alone.
        let mut mask = vec![NATIVE; 100];
        mask[..17].fill(HOLE);
        assert!(!reject_implausible_detection(&mut mask, 0.90));
        assert_eq!(mask.iter().filter(|m| **m == HOLE).count(), 17);
    }

    #[test]
    fn offer_rejects_nan_and_infinite_values() {
        let mut a = Accum::EMPTY;
        assert!(!a.offer(&[f32::NAN, 0.5, 0.5, 1.0], 1.0, 0.1));
        assert!(!a.offer(&[0.5, f32::INFINITY, 0.5, 1.0], 1.0, 0.1));
        assert!(!a.offer(&[0.5, 0.5, 0.5, 1.0], f32::NAN, 0.1));
        assert!(!a.offer(&[0.5, 0.5, 0.5, 1.0], -1.0, 0.1));
        assert!(!a.is_filled());
        assert_eq!(a.resolved(), [0.0; 4]);
    }

    #[test]
    fn offer_weighted_first_writer_preference() {
        // Pure consensus (first_writer = 0.0): equal weighting
        let mut a0 = Accum::EMPTY;
        a0.offer_weighted(&[0.2, 0.2, 0.2, 1.0], 1.0, 1.0, 0.0);
        a0.offer_weighted(&[0.8, 0.8, 0.8, 1.0], 1.0, 1.0, 0.0);
        assert_eq!(a0.layers, 2);
        assert!((a0.resolved()[0] - 0.5).abs() < 1e-6);

        // Pure first-writer (first_writer = 1.0): second contributor ignored
        let mut a1 = Accum::EMPTY;
        a1.offer_weighted(&[0.2, 0.2, 0.2, 1.0], 1.0, 1.0, 1.0);
        a1.offer_weighted(&[0.8, 0.8, 0.8, 1.0], 1.0, 1.0, 1.0);
        assert_eq!(a1.layers, 2);
        assert!((a1.resolved()[0] - 0.2).abs() < 1e-6);

        // 50% preference (first_writer = 0.5): second contributor has half weight
        // (0.2 * 1.0 + 0.8 * 0.5) / 1.5 = 0.6 / 1.5 = 0.4
        let mut a_half = Accum::EMPTY;
        a_half.offer_weighted(&[0.2, 0.2, 0.2, 1.0], 1.0, 1.0, 0.5);
        a_half.offer_weighted(&[0.8, 0.8, 0.8, 1.0], 1.0, 1.0, 0.5);
        assert_eq!(a_half.layers, 2);
        assert!((a_half.resolved()[0] - 0.4).abs() < 1e-6);
    }

    #[test]
    fn dt_scratch_handles_portrait_to_landscape_same_area() {
        let mut scratch = DtScratch::default();
        let mut mask_p = vec![HOLE; 100 * 200];
        mask_p[50] = NATIVE;
        let mut off_p = vec![[0i16; 2]; 100 * 200];
        assert!(distance_transform_with_scratch(&mask_p, 100, 200, &mut off_p, &mut scratch));

        // Same area (20_000), wider width (200 > 100): must grow `last_y`, `next_y`, `v`, `z`.
        let mut mask_l = vec![HOLE; 200 * 100];
        mask_l[100] = NATIVE;
        let mut off_l = vec![[0i16; 2]; 200 * 100];
        assert!(distance_transform_with_scratch(&mask_l, 200, 100, &mut off_l, &mut scratch));
    }
}
