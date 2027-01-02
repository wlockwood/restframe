//! Use overlapping rectilinear views for measurement only. Rendering keeps
//! cylindrical horizontal spacing and a single periodic vertical correction.
use super::{mul_ray, nearest_angle, v2, CameraPath, Mat3, OfxRectI, TAU};
use crate::engine::pipeline::TrackFrame;
use crate::panogif::ForegroundMask;

const VIEWS: usize = 16; // 45 degrees wide, half a view between centers
const HALF_WIDTH: f64 = std::f64::consts::SQRT_2 - 1.0; // tan(22.5 degrees)
const BIN: f64 = 0.003;
const ROWS: usize = 480;
const COLS: usize = 64;
const MIN_COLS: u32 = 14;

#[derive(Clone, Copy, Debug)]
struct Line {
    frame: usize,
    heading: f64,
    slope: f64,
    intercept: f64,
    left: f64,
    right: f64,
    rising: bool,
}

/// Compact evidence for a single solved camera path, independent of the
/// final seam and row layout. Coordinates are relative to the leveled camera.
#[derive(Clone, Debug, Default)]
pub struct StructureGuide {
    views: [Vec<Line>; VIEWS],
}

impl StructureGuide {
    /// Sample strong edges in one tracking image. Look for nearly horizontal
    /// lines in tangent space, where perspective still maps lines to lines.
    pub fn observe(
        &mut self,
        path: &CameraPath,
        bounds: OfxRectI,
        index: usize,
        image: &TrackFrame,
        matte: Option<&ForegroundMask>,
    ) {
        let Some(Some(r)) = path.rotations.get(index) else {
            return;
        };
        let Some(zoom) = path.zoom.get(index) else {
            return;
        };
        let f = path.focal * zoom;
        let (w, h) = (image.width as usize, image.height as usize);
        if w < 48
            || h < 24
            || w.checked_mul(h) != Some(image.luma.len())
            || !f.is_finite()
            || f <= 0.0
        {
            return;
        }
        let rot = path.level.unwrap_or(Mat3::IDENTITY) * *r;
        let heading = rot.m[0][2].atan2(rot.m[2][2]);
        let (sw, sh) = (bounds.width() as f64, bounds.height() as f64);
        let mut points: [Vec<(f64, f64, bool)>; VIEWS] = std::array::from_fn(|_| Vec::new());
        let pixels = &image.luma;
        // Do not interpret letterboxing as a roof. The derivative samples
        // two rows on either side of each candidate.
        let active = |row: &[u8]| row.iter().filter(|&&p| p > 24).count() > w / 20;
        let mut rows = pixels.chunks_exact(w);
        let Some(top) = rows.clone().position(active) else {
            return;
        };
        let bottom = rows.rposition(active).unwrap_or(top);
        if bottom < top + 4 {
            return;
        }
        let motion;
        let matte = if matte.is_some() {
            matte
        } else {
            motion = path
                .inliers
                .get(index)
                .zip(path.outliers.get(index))
                .and_then(|(good, bad)| ForegroundMask::motion(bounds, good, bad));
            motion.as_ref()
        };
        for x in (2..w - 2).step_by((w / 128).max(1)) {
            for y in top + 2..=bottom - 2 {
                let k = y * w + x;
                let diff = |a: usize, b: usize| pixels[a] as i32 - pixels[b] as i32;
                let dy = diff(k + w, k - w);
                if dy.abs() < 46
                    || dy.abs() < 2 * diff(k + 1, k - 1).abs()
                    || dy.abs() <= diff(k, k - 2 * w).abs()
                    || dy.abs() < diff(k + 2 * w, k).abs()
                {
                    continue;
                }
                let p = v2(
                    bounds.x1 as f64 + (x as f64 + 0.5) * sw / w as f64,
                    bounds.y1 as f64 + (y as f64 + 0.5) * sh / h as f64,
                );
                if matte.is_some_and(|m| m.at(p, bounds) > 0.3) {
                    continue;
                }
                let p = path.lens.map_or(p, |l| l.straighten(p));
                let [a, b, c] = mul_ray(
                    rot,
                    p.x - bounds.x1 as f64 - sw / 2.,
                    p.y - bounds.y1 as f64 - sh / 2.,
                    f,
                );
                let az = a.atan2(c).rem_euclid(TAU) * VIEWS as f64 / TAU;
                let j = az.floor() as usize;
                for view in [j, j + 1] {
                    let (s, z) = (view as f64 * TAU / VIEWS as f64).sin_cos();
                    let depth = s * a + z * c;
                    if depth > 0. && b.abs() < 0.58 * depth {
                        points[view % VIEWS].push(((z * a - s * c) / depth, b / depth, dy > 0));
                    }
                }
            }
        }
        for (lines, samples) in self.views.iter_mut().zip(points) {
            if samples.len() < MIN_COLS as usize {
                continue;
            }
            let mut candidates = Vec::new();
            // Hough bins store horizontal occupancy. Texture at one spot
            // cannot outvote a continuous edge spanning many columns.
            for m in -24..=24 {
                let slope = m as f64 * 0.01;
                let mut bins = [[0u64; ROWS]; 2];
                for &(x, y, rising) in &samples {
                    let row = ((y - slope * x) / BIN).round() as i32 + ROWS as i32 / 2;
                    let col = ((x / HALF_WIDTH + 1.) * 0.5 * COLS as f64) as usize;
                    if (0..ROWS as i32).contains(&row) && col < COLS {
                        bins[rising as usize][row as usize] |= 1u64 << col;
                    }
                }
                for (sign, votes) in bins.iter().enumerate() {
                    for (row, &mask) in votes.iter().enumerate() {
                        if mask.count_ones() < MIN_COLS {
                            continue;
                        }
                        let mut runs = mask | ((mask << 1) & (mask >> 1));
                        while runs != 0 {
                            let start = runs.trailing_zeros();
                            let len = (runs >> start).trailing_ones();
                            let bits = (u64::MAX >> (64 - len)) << start;
                            runs &= !bits;
                            let count = (bits & mask).count_ones();
                            if count < MIN_COLS || count * 8 < len * 7 {
                                continue;
                            }
                            let col = |i: u32| (i as f64 * 2. / COLS as f64 - 1.) * HALF_WIDTH;
                            candidates.push((
                                count,
                                Line {
                                    frame: index,
                                    heading,
                                    slope,
                                    intercept: (row as f64 - ROWS as f64 / 2.) * BIN,
                                    left: col(start),
                                    right: col(start + len),
                                    rising: sign == 1,
                                },
                            ));
                        }
                    }
                }
            }
            candidates.sort_by_key(|c| std::cmp::Reverse(c.0));
            let first = lines.len();
            for (_, line) in candidates {
                if lines[first..].iter().any(|l| l.agrees(line)) {
                    continue;
                }
                lines.push(line);
                if lines.len() - first >= 6 {
                    break;
                }
            }
        }
    }

    fn arcs(&self) -> Vec<ArcLine> {
        let mut arcs = Vec::new();
        for (j, lines) in self.views.iter().enumerate() {
            for &line in lines {
                // Require confirmation in two other frames, with a change in
                // camera direction. A paused camera is not independent evidence.
                let mut views = vec![line];
                for &l in lines {
                    if !line.agrees(l)
                        || views.iter().any(|v| {
                            v.frame == l.frame
                                || (v.heading - l.heading).cos() > 1_f64.to_radians().cos()
                        })
                    {
                        continue;
                    }
                    views.push(l);
                    if views.len() >= 3
                        && views
                            .iter()
                            .any(|v| (v.heading - line.heading).cos() < 3_f64.to_radians().cos())
                    {
                        arcs.push(ArcLine::from_view(line, j as f64 * TAU / VIEWS as f64));
                        break;
                    }
                }
            }
        }
        ArcLine::merge(arcs)
    }

    pub(super) fn refine(&self, shift: &mut [f64], focal: f64) {
        let n = shift.len();
        let step = TAU / n as f64;
        let mut target = vec![0.; n];
        let mut weights = vec![0.; n];
        let mut strongest = vec![0.0_f64; n];
        for arc in self.arcs() {
            // Subtract one chord across the whole line, including when it
            // spans multiple tangent views or crosses the panorama seam.
            let slope = (arc.height(arc.hi) - arc.height(arc.lo)) / arc.span();
            // A single column cannot follow lines at different heights
            // exactly. Favor near-level structures over steep ground edges
            // when they disagree. The coefficient norm is the tangent of
            // the line plane's tilt, independent of its heading.
            let tilt = arc.a.hypot(arc.b);
            let w = (arc.span() / 0.4).clamp(0.25, 2.0) / (1.0 + (tilt / 0.10).powi(4));
            for k in (arc.lo / step).ceil() as i32..(arc.hi / step).floor() as i32 {
                let i = k.rem_euclid(n as i32) as usize;
                let t = k as f64 * step;
                target[i] += w * ((arc.height(t + step) - arc.height(t)) / step - slope);
                weights[i] += w;
                strongest[i] = strongest[i].max(w);
            }
        }
        if weights.iter().all(|&w| w == 0.) {
            return;
        }
        let mut slopes = Vec::with_capacity(n);
        for i in 0..n {
            let base = (shift[(i + 1) % n] - shift[i]) / (step * focal);
            // A lone confirmed line still gets the same correction at any tilt.
            let prior = 0.08 * strongest[i].max(1e-9);
            slopes.push((base * prior + target[i]) / (prior + weights[i]));
        }
        // Smooth transitions on the circle and enforce zero net displacement
        // before integrating. Limit shear without changing horizontal speed.
        for _ in 0..6 {
            let prev = slopes.clone();
            for i in 0..n {
                slopes[i] = (prev[(i + n - 1) % n] + 2. * prev[i] + prev[(i + 1) % n]) * 0.25;
            }
        }
        let mean = slopes.iter().sum::<f64>() / n as f64;
        let max = slopes.iter().map(|s| (s - mean).abs()).fold(0.1, f64::max);
        let mut sum = 0.;
        for (value, s) in shift.iter_mut().zip(slopes) {
            *value = sum;
            sum += (s - mean) * step * focal * (0.1 / max);
        }
        let center = shift.iter().sum::<f64>() / n as f64;
        for y in shift {
            *y -= center;
        }
    }
}

// A tangent line v = b + m*u traces b*cos(t)+m*sin(t) on the cylinder.
// Rotate the coefficients into the same world basis for every view.
#[derive(Clone, Copy, Debug)]
struct ArcLine {
    lo: f64,
    hi: f64,
    a: f64,
    b: f64,
    rising: bool,
}
impl ArcLine {
    fn merge(mut remaining: Vec<Self>) -> Vec<Self> {
        // Start with the longest view. Keep its world coefficients fixed so
        // duplicate frames cannot increase its weight. A shorter observation
        // can bridge two others, so revisit skips after the span grows.
        remaining.sort_by(|a, b| a.span().total_cmp(&b.span()));
        let mut merged = Vec::new();
        while let Some(mut line) = remaining.pop() {
            loop {
                let span = line.span();
                remaining.retain(|other| !line.extend(*other));
                if line.span() <= span {
                    break;
                }
            }
            merged.push(line);
        }
        merged
    }
    fn from_view(line: Line, center: f64) -> Self {
        let (s, c) = center.sin_cos();
        Self {
            lo: center + line.left.atan(),
            hi: center + line.right.atan(),
            a: line.intercept * c - line.slope * s,
            b: line.intercept * s + line.slope * c,
            rising: line.rising,
        }
    }
    fn height(self, t: f64) -> f64 {
        self.a * t.cos() + self.b * t.sin()
    }
    fn span(self) -> f64 {
        self.hi - self.lo
    }
    fn extend(&mut self, other: Self) -> bool {
        let lo = nearest_angle(other.lo, self.lo);
        let hi = lo + other.span();
        if self.rising != other.rising
            || self.hi.min(hi) - self.lo.max(lo) < 0.04
            || (self.a - other.a).hypot(self.b - other.b) > 0.025
            || [lo, hi]
                .into_iter()
                .any(|t| (self.height(t) - other.height(t)).abs() > 0.008)
        {
            return false;
        }
        self.lo = self.lo.min(lo);
        self.hi = self.hi.max(hi);
        true
    }
}

impl Line {
    fn agrees(self, other: Self) -> bool {
        let lo = self.left.max(other.left);
        let hi = self.right.min(other.right);
        let gap =
            |x: f64| (self.intercept - other.intercept + (self.slope - other.slope) * x).abs();
        self.rising == other.rising && hi - lo > 0.09 && gap(lo).max(gap(hi)) < 0.006
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn detect(center: f64, paused: bool, letterbox: bool, masked: bool) -> StructureGuide {
        let bounds = OfxRectI {
            x1: 0,
            y1: 0,
            x2: 480,
            y2: 270,
        };
        let mut path = CameraPath::from_affine(vec![Some(Mat3::IDENTITY); 21], (480, 270));
        let mut guide = StructureGuide::default();
        let mask = ForegroundMask::new(4, 4, vec![1.; 16]).unwrap();
        for i in 0..21 {
            let yaw = if paused {
                0.
            } else {
                (i as f64 - 10.) * 2.5_f64.to_radians()
            };
            let (s, c) = (center + yaw).sin_cos();
            path.rotations[i] = Some(Mat3 {
                m: [[c, 0., s], [0., 1., 0.], [-s, 0., c]],
            });
            let mut image = TrackFrame {
                width: 480,
                height: 270,
                luma: vec![96; 480 * 270],
                scale: 1.,
            };
            for x in 0..480 {
                let u = (x as f64 + 0.5 - 240.) / path.focal;
                // A single straight horizontal edge in a world plane, seen
                // from different headings. It spans several tangent views.
                let line = 135. + path.focal * 0.18 * (yaw.cos() - u * yaw.sin());
                for y in 0..270 {
                    if letterbox {
                        if y < 40 || y >= 230 {
                            image.luma[y * 480 + x] = 0;
                        }
                    } else if (u.atan() + yaw).abs() <= 30_f64.to_radians() && y as f64 + 0.5 > line
                    {
                        image.luma[y * 480 + x] = 210;
                    }
                }
            }
            guide.observe(&path, bounds, i, &image, masked.then_some(&mask));
        }
        guide
    }

    #[test]
    fn long_roof_uses_one_chord_across_views_and_wrap() {
        for deg in [0_f64, 11., -73.] {
            let center = deg.to_radians();
            let guide = detect(center, false, false, false);
            let mut shift = vec![0.; 360];
            guide.refine(&mut shift, 1000.);
            let height = |d: i32| {
                180. * (d as f64).to_radians().cos()
                    - shift[(deg as i32 + d).rem_euclid(360) as usize]
            };
            let residual =
                |d| height(d) - height(-30) - (height(30) - height(-30)) * (d + 30) as f64 / 60.;
            let bow = (-30..=30).map(|d| residual(d).abs()).fold(0., f64::max);
            let rms = ((-30..=30).map(|d| residual(d).powi(2)).sum::<f64>() / 61.).sqrt();
            assert!(
                bow < 7. && rms < 5.,
                "center {deg}, max error {bow}, RMS {rms}, {:?}",
                guide.arcs()
            );
            for i in 0..360 {
                assert!((shift[i] - shift[(i + 1) % 360]).abs() <= 100. * TAU / 360. + 1e-9);
            }
        }
    }

    #[test]
    fn short_bridge_joins_longer_sections_across_zero_once() {
        let segment = |lo: f64, hi: f64| ArcLine {
            lo: lo.to_radians(),
            hi: hi.to_radians(),
            a: 0.16,
            b: 0.02,
            rising: true,
        };
        let (a, b, c) = (segment(325., 355.), segment(5., 35.), segment(-10., 10.));
        for input in [vec![a, b, c], vec![c, b, a, a, b], vec![b, c, a]] {
            let merged = ArcLine::merge(input);
            assert_eq!(merged.len(), 1);
            assert!((merged[0].span().to_degrees() - 70.).abs() < 1e-6);
        }
    }

    #[test]
    fn paused_frames_masks_and_letterboxing_do_not_change_the_fallback() {
        for guide in [
            detect(0., true, false, false),
            detect(0., false, true, false),
            detect(0., false, false, true),
        ] {
            let mut curve: Vec<_> = (0..360).map(|i| (i as f64).to_radians().sin()).collect();
            let before = curve.clone();
            guide.refine(&mut curve, 1000.);
            assert_eq!(curve, before);
        }
    }
}
