//! DoG keypoints and rotation/scale-normalized RootSIFT descriptors.

use std::cell::OnceCell;
use std::f32::consts::TAU;

use rayon::prelude::*;

use crate::engine::pipeline::TrackFrame;
use crate::motion::Pyramid;

use super::patch::build;
use super::Match;

const INTERVALS: usize = 3;
const SIGMA: f32 = 1.6;
const CONTRAST: f32 = 0.009;
const LIMIT: usize = 768;
const MAX_PER_CELL: usize = 32;

pub(super) struct Feature {
    center: [f64; 2],
    descriptor: [f32; 128],
}

struct Keypoint {
    x: f32,
    y: f32,
    scale: usize,
    sigma: f32,
    strength: f32,
}

struct Octave {
    width: usize,
    height: usize,
    gaussians: Vec<Vec<f32>>,
    dogs: Vec<Vec<f32>>,
    gradients: [OnceCell<Vec<[f32; 2]>>; INTERVALS],
}

pub(super) fn extract(frame: &TrackFrame) -> Vec<Feature> {
    let mut pyramid = Pyramid::new();
    build(&mut pyramid, frame, 1);
    let Some(level) = pyramid.levels.first() else {
        return Vec::new();
    };
    let mean = level.img.iter().sum::<f32>() / level.img.len() as f32;
    if mean < 0.24 {
        pyramid.normalize_local(12);
    }
    let level = &pyramid.levels[0];
    let (mut width, mut height) = (level.w, level.h);
    let mut image = gaussian(&level.img, width, height, (SIGMA * SIGMA - 0.25).sqrt());
    let mut selected = Vec::new();

    for octave_index in 0..3 {
        if width.min(height) < 24 {
            break;
        }
        let octave = Octave::new(image, width, height);
        let scale = (1 << octave_index) as f64;
        let mut keypoints = octave.keypoints();
        keypoints.sort_unstable_by(|a, b| b.strength.total_cmp(&a.strength));

        let mut counts = [0; 48];
        for key in keypoints {
            let cell =
                (key.x as usize * 8 / width).min(7) + 8 * (key.y as usize * 6 / height).min(5);
            if counts[cell] >= MAX_PER_CELL / 2 {
                continue;
            }
            let orientations = octave.orientations(&key);
            if orientations.is_empty() {
                continue;
            }
            let center = [key.x as f64 * scale, key.y as f64 * scale];
            for theta in orientations {
                if let Some(descriptor) = octave.descriptor(&key, theta) {
                    selected.push((key.strength, cell, Feature { center, descriptor }));
                }
            }
            counts[cell] += 1;
        }

        let next = &octave.gaussians[INTERVALS];
        image = (0..height / 2)
            .flat_map(|y| (0..width / 2).map(move |x| next[2 * y * width + 2 * x]))
            .collect();
        width /= 2;
        height /= 2;
    }

    selected.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let mut counts = [0; 48];
    selected
        .into_iter()
        .filter_map(|(_, cell, feature)| {
            counts[cell] += 1;
            (counts[cell] <= MAX_PER_CELL).then_some(feature)
        })
        .take(LIMIT)
        .collect()
}

impl Octave {
    fn new(image: Vec<f32>, width: usize, height: usize) -> Self {
        let mut gaussians = vec![image];
        let mut dogs = Vec::with_capacity(INTERVALS + 2);
        let k = 2.0f32.powf(1.0 / INTERVALS as f32);
        for step in 1..=INTERVALS + 2 {
            let previous = &gaussians[step - 1];
            let additional_sigma = SIGMA * k.powi(step as i32 - 1) * (k * k - 1.0).sqrt();
            let next = gaussian(previous, width, height, additional_sigma);
            dogs.push(next.iter().zip(previous).map(|(b, a)| b - a).collect());
            gaussians.push(next);
        }
        Self {
            width,
            height,
            gaussians,
            dogs,
            gradients: std::array::from_fn(|_| OnceCell::new()),
        }
    }

    fn keypoints(&self) -> Vec<Keypoint> {
        let mut found = Vec::new();
        let stride = self.width;
        for s in 1..=INTERVALS {
            for y in 4..self.height - 4 {
                for x in 4..self.width - 4 {
                    let i = y * stride + x;
                    let v = self.dogs[s][i];
                    if v.abs() < CONTRAST * 0.65 {
                        continue;
                    }
                    let sign = v.signum();
                    let mut extremum = true;
                    'neighborhood: for (ds, dog) in (s - 1..).zip(&self.dogs[s - 1..=s + 1]) {
                        for row in [i - stride, i, i + stride] {
                            for (j, &near) in (row - 1..).zip(&dog[row - 1..=row + 1]) {
                                if (i != j || s != ds) && sign * (v - near) <= 0.0 {
                                    extremum = false;
                                    break 'neighborhood;
                                }
                            }
                        }
                    }
                    if extremum {
                        if let Some(keypoint) = self.refine(x, y, s) {
                            found.push(keypoint);
                        }
                    }
                }
            }
        }
        found
    }

    fn refine(&self, mut x: usize, mut y: usize, mut s: usize) -> Option<Keypoint> {
        let w = self.width;
        for _ in 0..5 {
            let at = |ds: isize, dy: isize, dx: isize| {
                self.dogs[s.wrapping_add_signed(ds)]
                    [y.wrapping_add_signed(dy) * w + x.wrapping_add_signed(dx)]
            };
            let v = at(0, 0, 0);
            let gradient = [
                (at(0, 0, 1) - at(0, 0, -1)) * 0.5,
                (at(0, 1, 0) - at(0, -1, 0)) * 0.5,
                (at(1, 0, 0) - at(-1, 0, 0)) * 0.5,
            ];
            let xx = at(0, 0, 1) + at(0, 0, -1) - 2.0 * v;
            let yy = at(0, 1, 0) + at(0, -1, 0) - 2.0 * v;
            let ss = at(1, 0, 0) + at(-1, 0, 0) - 2.0 * v;
            let xy = (at(0, 1, 1) + at(0, -1, -1) - at(0, 1, -1) - at(0, -1, 1)) * 0.25;
            let xs = (at(1, 0, 1) + at(-1, 0, -1) - at(1, 0, -1) - at(-1, 0, 1)) * 0.25;
            let ys = (at(1, 1, 0) + at(-1, -1, 0) - at(1, -1, 0) - at(-1, 1, 0)) * 0.25;
            let cofactor = [
                [yy * ss - ys * ys, xs * ys - xy * ss, xy * ys - xs * yy],
                [xs * ys - xy * ss, xx * ss - xs * xs, xy * xs - xx * ys],
                [xy * ys - xs * yy, xy * xs - xx * ys, xx * yy - xy * xy],
            ];
            let determinant = xx * cofactor[0][0] + xy * cofactor[0][1] + xs * cofactor[0][2];
            if determinant.abs() < 1e-12 {
                return None;
            }
            let [dx, dy, ds] = cofactor.map(|row| {
                -row.iter().zip(gradient).map(|(c, g)| c * g).sum::<f32>() / determinant
            });
            if dx.abs().max(dy.abs()).max(ds.abs()) < 0.5 {
                let strength =
                    (v + 0.5 * (gradient[0] * dx + gradient[1] * dy + gradient[2] * ds)).abs();
                let spatial_determinant = cofactor[2][2];
                if strength < CONTRAST
                    || spatial_determinant <= 0.0
                    || (xx + yy).powi(2) >= 12.1 * spatial_determinant
                {
                    return None;
                }
                return Some(Keypoint {
                    x: x as f32 + dx,
                    y: y as f32 + dy,
                    scale: s,
                    sigma: SIGMA * 2.0f32.powf((s as f32 + ds) / INTERVALS as f32),
                    strength,
                });
            }
            if dx.abs().max(dy.abs()).max(ds.abs()) > 1.5 {
                return None;
            }
            x = x.wrapping_add_signed(dx.round() as isize);
            y = y.wrapping_add_signed(dy.round() as isize);
            s = s.wrapping_add_signed(ds.round() as isize);
            if x < 3
                || x >= self.width - 3
                || y < 3
                || y >= self.height - 3
                || !(1..=INTERVALS).contains(&s)
            {
                return None;
            }
        }
        None
    }

    fn visit_gradients(
        &self,
        key: &Keypoint,
        radius: f32,
        mut visitor: impl FnMut(f32, f32, f32, f32),
    ) {
        let gradients = self.gradients[key.scale - 1].get_or_init(|| {
            let mut gradients = vec![[0.0; 2]; self.width * self.height];
            let image = &self.gaussians[key.scale];
            for y in 1..self.height - 1 {
                for x in 1..self.width - 1 {
                    let i = y * self.width + x;
                    let gx = image[i + 1] - image[i - 1];
                    let gy = image[i + self.width] - image[i - self.width];
                    gradients[i] = [gx.hypot(gy), gy.atan2(gx)];
                }
            }
            gradients
        });
        let left = ((key.x - radius).ceil() as i32).max(1) as usize;
        let top = ((key.y - radius).ceil() as i32).max(1) as usize;
        let right = ((key.x + radius).floor() as usize).min(self.width - 2);
        let bottom = ((key.y + radius).floor() as usize).min(self.height - 2);
        for y in top..=bottom {
            let dy = y as f32 - key.y;
            for x in left..=right {
                let dx = x as f32 - key.x;
                let i = y * self.width + x;
                let [magnitude, theta] = gradients[i];
                visitor(dx, dy, magnitude, theta);
            }
        }
    }

    fn orientations(&self, key: &Keypoint) -> Vec<f32> {
        const BINS: usize = 36;
        let mut histogram = [0.0; BINS];
        let sigma = 1.5 * key.sigma;
        let radius = 3.0 * sigma;
        self.visit_gradients(key, radius, |dx, dy, magnitude, theta| {
            let r2 = dx * dx + dy * dy;
            if r2 > radius * radius {
                return;
            }
            let angle = theta.rem_euclid(TAU) * (BINS as f32 / TAU);
            let weight = magnitude * (-0.5 * r2 / sigma.powi(2)).exp();
            let index = angle.floor() as usize;
            let fraction = angle.fract();
            histogram[index % BINS] += weight * (1.0 - fraction);
            histogram[(index + 1) % BINS] += weight * fraction;
        });
        for _ in 0..3 {
            let raw = histogram;
            for (i, v) in histogram.iter_mut().enumerate() {
                *v = (raw[(i + BINS - 1) % BINS] + 2.0 * raw[i] + raw[(i + 1) % BINS]) * 0.25;
            }
        }
        let peak = histogram.iter().copied().fold(0.0, f32::max);
        let mut angles = Vec::new();
        for i in 0..BINS {
            let a = histogram[(i + BINS - 1) % BINS];
            let b = histogram[i];
            let c = histogram[(i + 1) % BINS];
            if b >= 0.8 * peak && b > a && b > c {
                let offset = 0.5 * (a - c) / (a - 2.0 * b + c);
                angles.push(((i as f32 + offset) * TAU / BINS as f32, b));
            }
        }
        angles.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        angles.into_iter().take(2).map(|(theta, _)| theta).collect()
    }

    fn descriptor(&self, key: &Keypoint, theta: f32) -> Option<[f32; 128]> {
        let width = 3.0 * key.sigma;
        let radius = 2.5 * std::f32::consts::SQRT_2 * width;
        let (sin, cos) = theta.sin_cos();
        let mut bins = [0.0; 128];
        self.visit_gradients(key, radius, |dx, dy, magnitude, gradient_angle| {
            let u = (cos * dx + sin * dy) / width;
            let v = (-sin * dx + cos * dy) / width;
            let cx = u + 1.5;
            let cy = v + 1.5;
            if !(-1.0..4.0).contains(&cx) || !(-1.0..4.0).contains(&cy) {
                return;
            }
            let direction = (gradient_angle - theta).rem_euclid(TAU) * (8.0 / TAU);
            let x = cx.floor() as isize;
            let y = cy.floor() as isize;
            let a = direction.floor() as usize;
            let magnitude = magnitude * (-(u * u + v * v) / 8.0).exp();
            let spatial_x = [1.0 - (cx - x as f32), cx - x as f32];
            let spatial_y = [1.0 - (cy - y as f32), cy - y as f32];
            for (j, wy) in spatial_y.into_iter().enumerate() {
                for (i, wx) in spatial_x.into_iter().enumerate() {
                    let col = x + i as isize;
                    let row = y + j as isize;
                    if (0..4).contains(&col) && (0..4).contains(&row) {
                        let index = (row * 4 + col) as usize * 8;
                        let weight = magnitude * wy * wx;
                        bins[index + a % 8] += weight * (1.0 - direction.fract());
                        bins[index + (a + 1) % 8] += weight * direction.fract();
                    }
                }
            }
        });
        let limit = 0.2 * bins.iter().map(|x| x * x).sum::<f32>().sqrt();
        let mut total = 0.0;
        for v in &mut bins {
            *v = v.min(limit);
            total += *v;
        }
        if total <= f32::EPSILON {
            return None;
        }
        for v in &mut bins {
            *v = (*v / total).sqrt();
        }
        Some(bins)
    }
}

fn gaussian(source: &[f32], width: usize, height: usize, sigma: f32) -> Vec<f32> {
    let radius = (3.0 * sigma).ceil() as usize;
    let mut kernel: Vec<_> = (0..=radius * 2)
        .map(|i| (-0.5 * ((i as f32 - radius as f32) / sigma).powi(2)).exp())
        .collect();
    let sum: f32 = kernel.iter().sum();
    kernel.iter_mut().for_each(|v| *v /= sum);

    let mut scratch = vec![0.0; width * height];
    for (src, dst) in source
        .chunks_exact(width)
        .zip(scratch.chunks_exact_mut(width))
    {
        for (x, value) in dst.iter_mut().enumerate() {
            *value = if x >= radius && x + radius < width {
                kernel
                    .iter()
                    .zip(&src[x - radius..x + radius + 1])
                    .map(|(a, b)| a * b)
                    .sum()
            } else {
                kernel
                    .iter()
                    .enumerate()
                    .map(|(i, &weight)| weight * src[(x + i).saturating_sub(radius).min(width - 1)])
                    .sum()
            };
        }
    }
    let mut output = vec![0.0; width * height];
    for (y, output) in output.chunks_exact_mut(width).enumerate() {
        for (i, &weight) in kernel.iter().enumerate() {
            let offset = (y + i).saturating_sub(radius).min(height - 1) * width;
            for (out, &src) in output.iter_mut().zip(&scratch[offset..offset + width]) {
                *out += src * weight;
            }
        }
    }
    output
}

#[derive(Clone, Copy)]
struct Nearest {
    index: usize,
    distance: f32,
    second: f32,
}

impl Nearest {
    const EMPTY: Self = Self {
        index: usize::MAX,
        distance: f32::INFINITY,
        second: f32::INFINITY,
    };

    fn consider(&mut self, index: usize, distance: f32) {
        if distance < self.distance {
            self.second = self.distance;
            self.distance = distance;
            self.index = index;
        } else if distance < self.second {
            self.second = distance;
        }
    }

    fn ratio(self) -> f32 {
        if self.second.is_finite() && self.second > f32::EPSILON {
            self.distance / self.second
        } else {
            1.0
        }
    }
}

fn nearest(left: &[Feature], right: &[Feature]) -> (Vec<Nearest>, Vec<Nearest>) {
    const BLOCK: usize = 32;
    let blocks: Vec<_> = left
        .par_chunks(BLOCK)
        .enumerate()
        .map(|(block, chunk)| {
            let mut forward = vec![Nearest::EMPTY; chunk.len()];
            let mut backward = vec![Nearest::EMPTY; right.len()];
            for (i, a) in chunk.iter().enumerate() {
                for (j, b) in right.iter().enumerate() {
                    let distance = a
                        .descriptor
                        .iter()
                        .zip(&b.descriptor)
                        .map(|(x, y)| (x - y).powi(2))
                        .sum();
                    forward[i].consider(j, distance);
                    backward[j].consider(block * BLOCK + i, distance);
                }
            }
            (forward, backward)
        })
        .collect();

    let mut forward = Vec::with_capacity(left.len());
    let mut backward = vec![Nearest::EMPTY; right.len()];
    for (block_forward, block_backward) in blocks {
        forward.extend(block_forward);
        for (global, local) in backward.iter_mut().zip(block_backward) {
            global.consider(local.index, local.distance);
        }
    }
    (forward, backward)
}

pub(super) fn matches(a: &[Feature], b: &[Feature]) -> Vec<Match> {
    if a.len() < 2 || b.len() < 2 {
        return Vec::new();
    }
    let (forward, backward) = nearest(a, b);
    let mut matches: Vec<_> = forward
        .iter()
        .enumerate()
        .filter_map(|(i, candidate)| {
            let j = candidate.index;
            let ratio = candidate.ratio();
            if ratio >= 0.78f32.powi(2) || j >= backward.len() || backward[j].index != i {
                return None;
            }
            let ([x, y], [u, v]) = (a[i].center, b[j].center);
            Some((x, y, u, v, 1.0 - 0.5 * ratio.sqrt()))
        })
        .collect();
    matches.sort_unstable_by(|a, b| b.4.total_cmp(&a.4));
    let mut positions = std::collections::HashSet::new();
    // Secondary orientations at the same keypoint must not give one landmark
    // multiple votes during geometric fitting.
    matches.retain(|&(x, y, _, _, _)| positions.insert((x.to_bits(), y.to_bits())));
    positions.clear();
    matches.retain(|&(_, _, x, y, _)| positions.insert((x.to_bits(), y.to_bits())));
    matches
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rootsift_matches_a_large_gap_with_exposure_change() {
        let a = super::super::patch::test_frame(0.0, 0.0, 1.0, 0.0);
        let b = super::super::patch::test_frame(21.25, -14.75, 0.58, 0.22);
        let a = extract(&a);
        let b = extract(&b);
        let matches = matches(&a, &b);
        let good = matches
            .iter()
            .filter(|&&(x, y, u, v, _)| (u - x - 21.25).hypot(v - y + 14.75) < 0.5)
            .count();
        assert!(
            good > 18 && good * 4 > matches.len() * 3,
            "{good} of {} matches",
            matches.len()
        );
    }

    #[test]
    fn rootsift_keeps_orientation_and_scale_under_rotation() {
        let a = super::super::patch::test_frame(0.0, 0.0, 1.0, 0.0);
        let (sin, cos) = 0.30f32.sin_cos();
        let warp = |x: f32, y: f32| {
            let dx = x - 96.0;
            let dy = y - 72.0;
            (
                96.0 + (cos * dx - sin * dy) / 1.15,
                72.0 + (sin * dx + cos * dy) / 1.15,
            )
        };
        let b = super::super::patch::warped_test_frame(warp, 0.71, 0.08);
        let matches = matches(&extract(&a), &extract(&b));
        let good = matches
            .iter()
            .filter(|&&(x, y, u, v, _)| {
                let (source_x, source_y) = warp(u as f32, v as f32);
                (x - source_x as f64).hypot(y - source_y as f64) < 0.8
            })
            .count();
        assert!(
            good > 14 && good * 4 > matches.len() * 3,
            "{good} of {} matches",
            matches.len()
        );
    }
}
