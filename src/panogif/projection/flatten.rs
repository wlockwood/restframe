//! Fit once in world azimuth. Neither the passage of time nor a change of
//! seam, row or mirror direction should change a landmark's elevation.
use super::{v2, Layout360, Lens, OfxRectI, StructureGuide, Warp, EDGE_STEPS, TAU};

const N: usize = 360;
const STEP: f64 = TAU / N as f64;
type Placed = Option<(Warp, [f64; 4])>;

#[derive(Clone, Debug, Default)]
pub(super) struct Profile {
    shift: Vec<f64>,
    trim: Option<(f64, f64)>,
}

impl Profile {
    pub(super) fn at(&self, angle: f64) -> f64 {
        if self.shift.is_empty() {
            return 0.0;
        }
        let x = angle.rem_euclid(TAU) / STEP;
        let i = x as usize % N;
        self.shift[i] + x.fract() * (self.shift[(i + 1) % N] - self.shift[i])
    }

    pub(super) fn ray(&self, angle: f64) -> (f64, f64, f64) {
        let (s, c) = angle.sin_cos();
        (s, c, self.at(angle))
    }

    pub(super) fn fit(
        frames: &mut [Placed],
        bounds: OfxRectI,
        lens: Option<Lens>,
        focal: f64,
        layout: Layout360,
        guide: Option<&StructureGuide>,
    ) -> Self {
        if layout.straighten_pct == 0 && layout.trim_edges_pct == 0 {
            return Self::default();
        }
        // Sample the actual curved outlines. A box around each view would
        // overstate coverage at tilted edges. Give equal weight to directions,
        // even if the camera pauses or makes several passes over one of them.
        let mut top = [f64::INFINITY; N];
        let mut bottom = [f64::NEG_INFINITY; N];
        let (l, t, r, b) = (
            bounds.x1 as f64,
            bounds.y1 as f64,
            bounds.x2 as f64,
            bounds.y2 as f64,
        );
        let corners = [(l, t), (r, t), (r, b), (l, b)];
        for &(warp, _) in frames.iter().flatten() {
            for edge in 0..4 {
                let (x, y) = corners[edge];
                let (nx, ny) = corners[(edge + 1) % 4];
                let sample = |k: usize| {
                    let u = k as f64 / EDGE_STEPS as f64;
                    let p = v2(x + u * (nx - x), y + u * (ny - y));
                    let p = lens.map_or(p, |lens| lens.straighten(p));
                    warp.forward(p.x, p.y)
                };
                let mut a = sample(0);
                for k in 1..=EDGE_STEPS {
                    let b = sample(k);
                    let (lo, hi) = if a.x <= b.x { (a, b) } else { (b, a) };
                    let first = (lo.x / (focal * STEP)).ceil() as i32;
                    let last = (hi.x / (focal * STEP)).floor() as i32;
                    if hi.x > lo.x {
                        for j in first..=last {
                            let i = j.rem_euclid(N as i32) as usize;
                            let u = (j as f64 * STEP * focal - lo.x) / (hi.x - lo.x);
                            let y = lo.y + u * (hi.y - lo.y);
                            top[i] = top[i].min(y);
                            bottom[i] = bottom[i].max(y);
                        }
                    }
                    a = b;
                }
            }
        }
        let covered = |i: usize| top[i] < bottom[i];
        if (0..N).filter(|&i| covered(i)).count() < N * 9 / 10 {
            return Self::default();
        }
        let mut profile = Self::default();
        if layout.straighten_pct > 0 {
            // Smooth across the wrap. Do not chase short bumps from individual
            // frames. A vertical translation preserves verticals and local area.
            let mut shifts = vec![0.0; N];
            for (i, shift) in shifts.iter_mut().enumerate() {
                let mut weight = 0.0;
                for d in -45_i32..=45 {
                    let j = (i as i32 + d).rem_euclid(N as i32) as usize;
                    if covered(j) {
                        let w = (-0.5 * (d as f64 / 15.0).powi(2)).exp();
                        *shift += w * (top[j] + bottom[j]) * 0.5;
                        weight += w;
                    }
                }
                *shift /= weight;
            }
            let mean = shifts.iter().sum::<f64>() / N as f64;
            let slope = (0..N)
                .map(|i| (shifts[i] - shifts[(i + 1) % N]).abs() / (STEP * focal))
                .fold(0.0, f64::max);
            // At full strength even the steepest transition moves at most
            // 10 pixels vertically per 100 horizontal pixels.
            let gain = (0.10 / slope).min(1.0);
            for value in &mut shifts {
                *value = (*value - mean) * gain;
            }
            if let Some(guide) = guide.filter(|_| layout.structure_aware) {
                guide.refine(&mut shifts, focal);
            }
            let strength = f64::from(layout.straighten_pct.min(100)) / 100.0;
            for value in &mut shifts {
                *value *= strength;
            }
            profile.shift = shifts;
            for (_, bb) in frames.iter_mut().flatten() {
                // Bound the entire footprint, including mesh padding. The
                // piecewise linear function has extrema only at knots or ends.
                let (lo, hi) = (bb[0] / focal, bb[2] / focal);
                let a = profile.at(lo);
                let b = profile.at(hi);
                let (mut min, mut max) = (a.min(b), a.max(b));
                for j in (lo / STEP).ceil() as i32..=(hi / STEP).floor() as i32 {
                    let v = profile.shift[j.rem_euclid(N as i32) as usize];
                    min = min.min(v);
                    max = max.max(v);
                }
                bb[1] -= max;
                bb[3] -= min;
            }
        }
        if layout.trim_edges_pct > 0 {
            let mut tops = Vec::new();
            let mut bottoms = Vec::new();
            for i in (0..N).filter(|&i| covered(i)) {
                let shift = profile.at(i as f64 * STEP);
                tops.push(top[i] - shift);
                bottoms.push(bottom[i] - shift);
            }
            tops.sort_by(f64::total_cmp);
            bottoms.sort_by(f64::total_cmp);
            let tail = tops.len() / 20;
            profile.trim = Some((tops[tops.len() - 1 - tail], bottoms[tail]));
        }
        profile
    }

    pub(super) fn crop(&self, top: f64, bottom: f64, limit: u8) -> (f64, f64) {
        let Some((a, b)) = self.trim else {
            return (top, bottom);
        };
        let (above, below) = ((a - top).max(0.0), (bottom - b).max(0.0));
        let budget = (bottom - top) * f64::from(limit.min(50)) / 100.0;
        let ratio = (budget / (above + below).max(1e-9)).min(1.0);
        (top + ratio * above, bottom - ratio * below)
    }
}
