//! Dense Inverse Search (DIS) with overlapping, exposure-normalized patches.

use crate::engine::pipeline::TrackFrame;
use crate::motion::{Level, Pyramid};

use super::patch::{build, distance_sq, texture, Point, Template};
use super::Match;

const SIDE: usize = 8;
const STRIDE: usize = 4;
const FIRST_CENTER: usize = SIDE / 2 + 1;

struct Flow {
    width: usize,
    height: usize,
    // The third component is the total support, zero in unobserved regions.
    pixels: Vec<[f32; 3]>,
}

impl Flow {
    fn sample(&self, [x, y]: Point) -> Option<Point> {
        let x = x - 0.5;
        let y = y - 0.5;
        if !(x >= 0.0 && y >= 0.0 && x < (self.width - 1) as f32 && y < (self.height - 1) as f32) {
            return None;
        }
        let ix = x as usize;
        let iy = y as usize;
        let u = x - ix as f32;
        let v = y - iy as f32;
        let i = iy * self.width + ix;
        let indices = [i, i + 1, i + self.width, i + self.width + 1];
        let weights = [(1.0 - u) * (1.0 - v), u * (1.0 - v), (1.0 - u) * v, u * v];
        let mut result = [0.0; 2];
        let mut weight = 0.0;
        for (&i, &w) in indices.iter().zip(&weights) {
            let [dx, dy, support] = self.pixels[i];
            if support > 0.0 {
                result[0] += w * dx;
                result[1] += w * dy;
                weight += w;
            }
        }
        (weight > 0.01).then(|| [result[0] / weight, result[1] / weight])
    }
}

#[derive(Clone, Copy)]
struct Estimate {
    shift: Point,
    quality: f32,
}

fn inverse_search(from: &Level, to: &Level, coarser: Option<&Flow>) -> Flow {
    let (width, height) = (from.w, from.h);
    let cols = width
        .saturating_sub(FIRST_CENTER + SIDE / 2 + 2)
        .div_ceil(STRIDE);
    let rows = height
        .saturating_sub(FIRST_CENTER + SIDE / 2 + 2)
        .div_ceil(STRIDE);
    let mut estimates: Vec<Option<Estimate>> = vec![None; cols * rows];

    for reverse in [false, true] {
        for i in 0..estimates.len() {
            let i = if reverse { estimates.len() - i - 1 } else { i };
            if reverse && estimates[i].is_some_and(|estimate| estimate.quality > 0.94) {
                continue;
            }
            let (x, y) = (i % cols, i / cols);
            let center = [
                (FIRST_CENTER + x * STRIDE) as f32,
                (FIRST_CENTER + y * STRIDE) as f32,
            ];
            let Some(template) = Template::new(from, center, SIDE) else {
                continue;
            };
            let motion = coarser
                .and_then(|flow| flow.sample([center[0] * 0.5, center[1] * 0.5]))
                .map_or([0.0; 2], |[x, y]| [2.0 * x, 2.0 * y]);
            let mut seed = center;
            let mut seed_quality = f32::NEG_INFINITY;
            let mut consider = |shift: Point| {
                let candidate = [center[0] + shift[0], center[1] + shift[1]];
                if let Some(quality) = template.correlation(to, candidate) {
                    if quality > seed_quality {
                        seed = candidate;
                        seed_quality = quality;
                    }
                }
            };

            consider(motion);
            if motion != [0.0; 2] {
                consider([0.0; 2]);
            }
            let neighbors = if reverse {
                [
                    (x + 1 < cols).then_some(i + 1),
                    (y + 1 < rows).then_some(i + cols),
                ]
            } else {
                [(x > 0).then(|| i - 1), (y > 0).then(|| i - cols)]
            };
            for neighbor in neighbors.into_iter().flatten() {
                if let Some(estimate) = estimates[neighbor] {
                    consider(estimate.shift);
                }
            }
            if let Some(estimate) = estimates[i] {
                consider(estimate.shift);
            }
            if !reverse && coarser.is_none() {
                // A fixed small search lattice supplies a wider capture range on
                // the coarsest level before subpixel inverse-compositional refinement.
                for dy in [-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0] {
                    for dx in [-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0] {
                        if dx != 0.0 || dy != 0.0 {
                            consider([dx, dy]);
                        }
                    }
                }
            }
            if let Some((target, quality)) = template.align(to, seed, if reverse { 5 } else { 8 }) {
                if quality >= 0.55 && estimates[i].map_or(true, |prev| quality > prev.quality) {
                    estimates[i] = Some(Estimate {
                        shift: [target[0] - center[0], target[1] - center[1]],
                        quality: quality.min(1.0),
                    });
                }
            }
        }
    }

    let mut pixels = vec![[0.0; 3]; width * height];
    let taper = [0.25, 0.5, 0.75, 1.0, 1.0, 0.75, 0.5, 0.25];
    for (i, estimate) in estimates.into_iter().enumerate() {
        let Some(estimate) = estimate else {
            continue;
        };
        let x = FIRST_CENTER + (i % cols) * STRIDE - SIDE / 2;
        let y = FIRST_CENTER + (i / cols) * STRIDE - SIDE / 2;
        let confidence = estimate.quality.powi(4);
        for (dy, &wy) in taper.iter().enumerate() {
            for (dx, &wx) in taper.iter().enumerate() {
                let p = &mut pixels[(y + dy) * width + x + dx];
                let weight = confidence * wx * wy;
                p[0] += weight * estimate.shift[0];
                p[1] += weight * estimate.shift[1];
                p[2] += weight;
            }
        }
    }
    for [x, y, weight] in &mut pixels {
        if *weight > 0.0 {
            *x /= *weight;
            *y /= *weight;
        }
    }
    Flow {
        width,
        height,
        pixels,
    }
}

fn dense_flow(from: &Pyramid, to: &Pyramid) -> Option<Flow> {
    let mut flow = None;
    for (a, b) in from.levels.iter().zip(&to.levels).rev() {
        flow = Some(inverse_search(a, b, flow.as_ref()));
    }
    flow
}

pub(super) fn matches(a: &TrackFrame, b: &TrackFrame) -> Vec<Match> {
    let mut from = Pyramid::new();
    let mut to = Pyramid::new();
    // Use the same spatial scale for the two directions even on portrait clips.
    build(&mut from, a, 5);
    build(&mut to, b, 5);
    let (Some(a), Some(b)) = (from.levels.first(), to.levels.first()) else {
        return Vec::new();
    };

    let (forward, backward) = rayon::join(|| dense_flow(&from, &to), || dense_flow(&to, &from));
    let (Some(forward), Some(backward)) = (forward, backward) else {
        return Vec::new();
    };
    let texture = texture(a);
    let min_extent = a.w.min(a.h);
    let step = (min_extent / 32).max(4);
    let max_cycle = (0.007 * min_extent as f32).max(1.5);
    let mut values: Vec<_> = texture.iter().copied().filter(|&v| v > 0.0).collect();
    let percentile = values.len() * 9 / 10;
    let floor = if values.is_empty() {
        1e-5
    } else {
        (*values.select_nth_unstable_by(percentile, f32::total_cmp).1 * 0.02).max(1e-5)
    };
    let mut result = Vec::new();
    for y in (step..a.h.saturating_sub(step)).step_by(step) {
        for x in (step..a.w.saturating_sub(step)).step_by(step) {
            if texture[y * a.w + x] < floor {
                continue;
            }
            let p = [x as f32 + 0.5, y as f32 + 0.5];
            let Some(shift) = forward.sample(p) else {
                continue;
            };
            let q = [p[0] + shift[0], p[1] + shift[1]];
            let Some(back) = backward.sample(q) else {
                continue;
            };
            let cycle = distance_sq(p, [q[0] + back[0], q[1] + back[1]]).sqrt();
            if cycle > max_cycle {
                continue;
            }

            // Refit at the sampled position to remove the small spatial bias
            // of mixing nearby patches across a gradient in the motion field.
            let Some((q, quality)) =
                Template::new(a, p, SIDE).and_then(|template| template.align(b, q, 4))
            else {
                continue;
            };
            let Some(back) = backward.sample(q) else {
                continue;
            };
            let cycle = distance_sq(p, [q[0] + back[0], q[1] + back[1]]).sqrt();
            if quality >= 0.70 && cycle <= max_cycle {
                result.push((
                    f64::from(p[0] - 0.5),
                    f64::from(p[1] - 0.5),
                    f64::from(q[0] - 0.5),
                    f64::from(q[1] - 0.5),
                    quality.min(1.0) / (1.0 + 0.25 * cycle),
                ));
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovers_exposure_shift_at_a_skip() {
        let a = super::super::patch::test_frame(0.0, 0.0, 1.0, 0.0);
        let b = super::super::patch::test_frame(14.3, -8.7, 0.63, 0.15);
        let found = matches(&a, &b);
        let mut errors: Vec<_> = found
            .iter()
            .map(|&(x, y, u, v, _)| (u - x - 14.3).hypot(v - y + 8.7))
            .collect();
        errors.sort_by(f64::total_cmp);
        assert!(errors.len() > 300, "{} matches", errors.len());
        assert!(
            errors[errors.len() / 2] < 0.2,
            "median error {}",
            errors[errors.len() / 2]
        );
    }

    #[test]
    fn recovers_projective_yaw() {
        let a = super::super::patch::test_frame(0.0, 0.0, 1.0, 0.0);
        let (sin, cos) = 0.075f32.sin_cos();
        let warp = |x: f32, y: f32| {
            let nx = (x - 96.0) / 130.0;
            let z = cos - sin * nx;
            (96.0 + 130.0 * (cos * nx + sin) / z, 72.0 + (y - 72.0) / z)
        };
        let b = super::super::patch::warped_test_frame(warp, 0.71, 0.08);
        let found = matches(&a, &b);
        let mut errors: Vec<_> = found
            .iter()
            .map(|&(x, y, u, v, _)| {
                let (source_x, source_y) = warp(u as f32, v as f32);
                (x - source_x as f64).hypot(y - source_y as f64)
            })
            .collect();
        errors.sort_by(f64::total_cmp);
        assert!(errors.len() > 300, "{} matches", errors.len());
        assert!(
            errors[errors.len() / 2] < 0.2,
            "median error {}",
            errors[errors.len() / 2]
        );
    }
}
