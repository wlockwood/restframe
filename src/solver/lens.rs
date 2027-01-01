//! Radial lens distortion, measured from the shot itself.
//!
//! A panning camera sees the same background point at several places in the
//! frame. Distortion is fixed to the frame, so one number has to explain the
//! mismatch in every pair of frames. [`estimate`] returns that number only if
//! it also predicts parts of the shot that it was not fitted to.
use rayon::prelude::*;

use super::geometry::{intrinsics, project, rotate, solve};
use super::{ransac, Graph, Match};
use crate::math::{v2, Mat3, Vec2};

/// Fitzgibbon's division model, `ideal = seen / (1 + k * |seen|^2)`, about the
/// center of the frame. Both directions have a closed form, which rendering
/// needs for every pixel. Negative `k` is barrel distortion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lens {
    k: f64,
    center: Vec2,
    scale: f64,
}

/// From where the lens put a point to where a perfect lens would have.
fn straighten(k: f64, x: f64, y: f64) -> (f64, f64) {
    let s = (1.0 + k * (x * x + y * y)).recip();
    (x * s, y * s)
}

/// The inverse of [`straighten`]. NaN where the lens cannot see.
fn bend(k: f64, x: f64, y: f64) -> (f64, f64) {
    let s = 2.0 / (1.0 + (1.0 - 4.0 * k * (x * x + y * y)).sqrt());
    (x * s, y * s)
}

impl Lens {
    /// `k` is relative to the long side of a frame of this size.
    pub fn new(k: f64, size: (usize, usize)) -> Self {
        let (w, h) = (size.0 as f64, size.1 as f64);
        Self { k, center: v2(w * 0.5, h * 0.5), scale: w.max(h) }
    }

    fn map(self, p: Vec2, f: fn(f64, f64, f64) -> (f64, f64)) -> Vec2 {
        let (x, y) = f(self.k, (p.x - self.center.x) / self.scale, (p.y - self.center.y) / self.scale);
        v2(x * self.scale + self.center.x, y * self.scale + self.center.y)
    }

    /// Source pixel to corrected position.
    #[inline]
    pub fn straighten(self, p: Vec2) -> Vec2 {
        self.map(p, straighten)
    }

    /// Corrected position to source pixel. NaN where the lens cannot see.
    #[inline]
    pub fn bend(self, p: Vec2) -> Vec2 {
        self.map(p, bend)
    }

    /// How far the correction moves a corner of the frame, as a fraction of its
    /// distance from the center. Positive is outward, which undoes a barrel.
    pub fn corner_shift(self) -> f64 {
        corner_shift(self.k, (2.0 * self.center.x / self.scale, 2.0 * self.center.y / self.scale))
    }

    pub(super) fn straighten_match(self, (x, y, u, v, weight): Match) -> Match {
        let ((x, y), (u, v)) = (straighten(self.k, x, y), straighten(self.k, u, v));
        (x, y, u, v, weight)
    }

    pub(super) fn bend_normalized(self, x: f64, y: f64) -> (f64, f64) {
        bend(self.k, x, y)
    }
}

fn corner_shift(k: f64, extent: (f64, f64)) -> f64 {
    (1.0 + k * (extent.0.powi(2) + extent.1.powi(2)) * 0.25).recip() - 1.0
}

/// Parts the shot is divided into, by time.
const BLOCKS: usize = 6;
const MIN_LINKS: usize = 2 * BLOCKS;
const MAX_LINKS: usize = 360;
const MAX_POINTS: usize = 160;
/// Frame pairs that moved less than this fraction of the long side say little
/// about the lens and would only dilute the comparison.
const MIN_MOTION: f64 = 0.03;
/// Below this, correcting is not worth a second solve.
const MIN_CORNER_SHIFT: f64 = 0.002;
const MAX_CORNER_SHIFT: f64 = 1.2;
/// How many standard errors the distortion has to stand clear of zero.
const MIN_SIGNIFICANCE: f64 = 4.0;
/// How much of the error on unseen matches has to go away.
const MIN_GAIN: f64 = 0.04;
const MIN_GAIN_ON_PLANE: f64 = 0.02;
/// The longest focal length the camera path can have. Beyond it, turning and
/// sliding look alike.
const MAX_FOCAL: f64 = 4.0;
/// Matches the lens and rotations must explain, relative to a homography per
/// pair. A zoom or a walking camera falls short.
const MIN_EXPLAINED: f64 = 0.85;
const ITERATIONS: usize = 24;
const EPS: f64 = 1e-6;

struct Pair {
    points: Vec<Match>,
    homography: Mat3,
    /// Fraction of all matches that `homography` explains.
    consistent: f64,
    rotation: Mat3,
}

#[derive(Clone, Copy, Debug)]
struct Shared {
    /// Log of the focal length.
    focal: f64,
    k: f64,
}

#[derive(Clone, Copy)]
struct Pose {
    h: Mat3,
    inv: Mat3,
    k: f64,
}

impl Pose {
    fn new(rotation: Mat3, shared: Shared) -> Self {
        Self::flat(intrinsics(rotation, shared.focal.exp()), shared.k)
    }

    fn flat(h: Mat3, k: f64) -> Self {
        Self { h, inv: h.inverse(), k }
    }

    /// Both ways, in the frame as seen, so shrinking the picture gains nothing.
    fn residual(&self, (x, y, u, v, _): Match) -> Option<[f64; 4]> {
        let (a, b) = (straighten(self.k, x, y), straighten(self.k, u, v));
        let to = project(self.h, a.0, a.1)?;
        let from = project(self.inv, b.0, b.1)?;
        let (to, from) = (bend(self.k, to.x, to.y), bend(self.k, from.x, from.y));
        let r = [to.0 - u, to.1 - v, from.0 - x, from.1 - y];
        r.iter().all(|r| r.is_finite()).then_some(r)
    }
}

fn weight(p: Match, count: usize) -> f64 {
    f64::from(p.4) / count as f64
}

/// Cauchy loss: a subject moving on its own counts for little however far off.
fn cost(pair: &Pair, rotation: Mat3, shared: Shared, cutoff: f64) -> f64 {
    let pose = Pose::new(rotation, shared);
    let c2 = cutoff * cutoff;
    pair.points.iter().map(|&p| {
        let e2 = pose.residual(p).map_or(1.0, |r| r.iter().map(|r| r * r).sum());
        weight(p, pair.points.len()) * 0.5 * c2 * (e2 / c2).ln_1p()
    }).sum()
}

/// Normal equations over rotation, log focal length and distortion.
fn linearize(pair: &Pair, rotation: Mat3, shared: Shared, cutoff: f64) -> ([[f64; 5]; 5], [f64; 5]) {
    let base = Pose::new(rotation, shared);
    let moved: [Pose; 5] = std::array::from_fn(|i| match i {
        3 => Pose::new(rotation, Shared { focal: shared.focal + EPS, ..shared }),
        4 => Pose::new(rotation, Shared { k: shared.k + EPS, ..shared }),
        _ => {
            let mut w = [0.0; 3];
            w[i] = EPS;
            Pose::new(rotate(w) * rotation, shared)
        }
    });
    let (mut a, mut b) = ([[0.0; 5]; 5], [0.0; 5]);
    for &p in &pair.points {
        let Some(r) = base.residual(p) else { continue };
        let e2: f64 = r.iter().map(|r| r * r).sum();
        let w = weight(p, pair.points.len()) / (1.0 + e2 / (cutoff * cutoff));
        let jac: [[f64; 4]; 5] = moved.map(|pose| {
            pose.residual(p).map_or([0.0; 4], |m| std::array::from_fn(|i| (m[i] - r[i]) / EPS))
        });
        for i in 0..5 {
            b[i] -= w * (0..4).map(|n| jac[i][n] * r[n]).sum::<f64>();
            for j in 0..5 {
                a[i][j] += w * (0..4).map(|n| jac[i][n] * jac[j][n]).sum::<f64>();
            }
        }
    }
    (a, b)
}

/// A pair's normal equations with its rotation eliminated.
struct Reduced {
    a: [[f64; 2]; 2],
    b: [f64; 2],
    /// Rotation step for no change, and per unit of each shared parameter.
    back: [[f64; 3]; 3],
}

fn reduce(mut a: [[f64; 5]; 5], b: [f64; 5], damping: f64) -> Option<Reduced> {
    for (i, row) in a.iter_mut().enumerate() {
        row[i] += damping * row[i].max(1e-9);
    }
    let block: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| a[i][j]));
    let column = |j: usize| [a[0][j], a[1][j], a[2][j]];
    let back = [solve(block, [b[0], b[1], b[2]])?, solve(block, column(3))?, solve(block, column(4))?];
    let through = |i: usize, v: [f64; 3]| (0..3).map(|n| a[i][n] * v[n]).sum::<f64>();
    Some(Reduced {
        a: std::array::from_fn(|i| std::array::from_fn(|j| a[i + 3][j + 3] - through(i + 3, back[j + 1]))),
        b: std::array::from_fn(|i| b[i + 3] - through(i + 3, back[0])),
        back,
    })
}

#[derive(Clone)]
struct Fit {
    shared: Shared,
    rotations: Vec<Mat3>,
}

impl Fit {
    fn part(&self, keep: impl Fn(usize) -> bool) -> Self {
        let rotations = self.rotations.iter().enumerate();
        Self { shared: self.shared, rotations: rotations.filter(|(i, _)| keep(*i)).map(|(_, r)| *r).collect() }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Free {
    Rotations,
    Focal,
    All,
}

/// Each pair keeps a rotation of its own. Tying them into one path would add
/// information, but also let an error in one part of the shot reach the rest.
fn fit(pairs: &[&Pair], start: &Fit, free: Free, cutoff: f64) -> Fit {
    let Fit { mut shared, mut rotations } = start.clone();
    let costs = |rotations: &[Mat3], shared| -> Vec<f64> {
        pairs.par_iter().zip(rotations).map(|(p, &r)| cost(p, r, shared, cutoff)).collect()
    };
    let mut current = costs(&rotations, shared);
    let mut damping = 1e-4;
    for _ in 0..ITERATIONS {
        let systems: Vec<_> = pairs.par_iter().zip(&rotations).map(|(p, &r)| {
            let (a, b) = linearize(p, r, shared, cutoff);
            reduce(a, b, damping)
        }).collect();
        let (mut a, mut b) = ([[0.0; 2]; 2], [0.0; 2]);
        for s in systems.iter().flatten() {
            for i in 0..2 {
                b[i] += s.b[i];
                for j in 0..2 {
                    a[i][j] += s.a[i][j];
                }
            }
        }
        let step = match free {
            Free::Rotations => [0.0; 2],
            Free::Focal => [b[0] / a[0][0].max(1e-12), 0.0],
            Free::All => solve(a, b).unwrap_or([0.0; 2]),
        };
        let trial = Shared {
            focal: (shared.focal + step[0].clamp(-0.3, 0.3)).clamp(0.3f64.ln(), 100f64.ln()),
            k: (shared.k + step[1].clamp(-0.3, 0.3)).clamp(-2.5, 1.0),
        };
        let taken = [trial.focal - shared.focal, trial.k - shared.k];
        let turned: Vec<_> = systems.iter().zip(&rotations).map(|(s, &r)| match s {
            Some(s) => rotate(std::array::from_fn(|i| {
                s.back[0][i] - s.back[1][i] * taken[0] - s.back[2][i] * taken[1]
            })) * r,
            None => r,
        }).collect();
        let next = costs(&turned, trial);
        let (old, new) = (current.iter().sum::<f64>(), next.iter().sum::<f64>());
        if new <= old {
            (rotations, shared, current) = (turned, trial, next);
            damping = (damping * 0.3).max(1e-9);
            if old - new < old * 1e-7 {
                break;
            }
        } else {
            damping *= 10.0;
            if damping > 1e3 {
                break;
            }
        }
    }
    Fit { shared, rotations }
}

/// Error of each match, in tracking thresholds.
fn errors(pair: &Pair, pose: Pose, threshold: f64) -> impl Iterator<Item = f64> + '_ {
    pair.points.iter().map(move |&p| {
        pose.residual(p).map_or(f64::INFINITY, |r| (r.iter().map(|r| r * r).sum::<f64>() * 0.5).sqrt() / threshold)
    })
}

/// What the shot says about its lens, before deciding whether to believe it.
#[derive(Clone, Copy, Debug)]
struct Evidence {
    k: f64,
    /// Standard error of `k`, from leaving out one block at a time.
    error: f64,
    /// Fraction of the error on left-out blocks that the lens removes.
    gain: f64,
    /// The same against a homography fitted to each left-out pair. That follows
    /// a slide past a flat wall or a zoom, which rotations mistake for a lens.
    gain_on_plane: f64,
    /// Blocks left out where the lens beat both.
    agreeing: usize,
    explained: f64,
    focal: f64,
    corner_shift: f64,
}

impl Evidence {
    fn convincing(&self) -> bool {
        self.k.abs() >= MIN_SIGNIFICANCE * self.error
            && self.gain >= MIN_GAIN
            && self.gain_on_plane >= MIN_GAIN_ON_PLANE
            && self.focal <= MAX_FOCAL
            && self.agreeing + 1 >= BLOCKS
            && self.explained >= MIN_EXPLAINED
            && (MIN_CORNER_SHIFT..=MAX_CORNER_SHIFT).contains(&self.corner_shift.abs())
    }
}

/// Total error of two models. Matches that neither explains, such as on a
/// moving subject, say nothing about either.
fn compare(a: &[f64], b: &[f64]) -> [f64; 2] {
    a.iter().zip(b).filter(|(&a, &b)| a.min(b) < 1.0).fold([0.0; 2], |sum, (a, b)| {
        [sum[0] + a.min(1.0).powi(2), sum[1] + b.min(1.0).powi(2)]
    })
}

fn pairs(graph: &Graph, focal: f64) -> Vec<Pair> {
    let mut links: Vec<_> = graph.links.iter().filter_map(|link| {
        let h = link.h.as_ref()?;
        let mut motion: Vec<_> = h.indices.iter().map(|&i| {
            let (x, y, u, v, _) = link.points[i];
            (u - x).hypot(v - y)
        }).collect();
        let mid = motion.len() / 2;
        (*motion.select_nth_unstable_by(mid, f64::total_cmp).1 >= MIN_MOTION).then_some((link, h))
    }).collect();
    links.sort_by_key(|(link, _)| (link.src + link.dst, link.src));
    let every = links.len().div_ceil(MAX_LINKS).max(1);
    links.into_iter().step_by(every).filter_map(|(link, h)| {
        let step = link.points.len().div_ceil(MAX_POINTS).max(1);
        Some(Pair {
            rotation: ransac::rotation(&link.points, &h.indices, (focal, focal))?,
            points: link.points.iter().copied().step_by(step).collect(),
            homography: h.matrix,
            consistent: h.indices.len() as f64 / link.points.len() as f64,
        })
    }).collect()
}

fn examine(graph: &Graph, cancel: &dyn Fn() -> bool) -> Option<Evidence> {
    let focal = graph.focal(None);
    let pairs = pairs(graph, focal);
    if pairs.len() < MIN_LINKS {
        return None;
    }
    let threshold = graph.coords.threshold;
    let cutoff = threshold * 0.3;
    let all: Vec<_> = pairs.iter().collect();
    let start = Fit {
        shared: Shared { focal: focal.ln(), k: 0.0 },
        rotations: pairs.iter().map(|p| p.rotation).collect(),
    };
    // Loose fits first, so that strong distortion is not taken for outliers.
    let solve = |free| fit(&all, &fit(&all, &start, free, threshold * 2.0), free, cutoff);
    let (curved, flat) = rayon::join(|| solve(Free::All), || solve(Free::Focal));

    let explained = {
        let (mut found, mut expected) = (0, 0.0);
        for (pair, &r) in pairs.iter().zip(&curved.rotations) {
            found += errors(pair, Pose::new(r, curved.shared), threshold).filter(|&e| e < 1.0).count();
            expected += pair.consistent * pair.points.len() as f64;
        }
        found as f64 / expected
    };

    let mut estimates = [0.0; BLOCKS];
    let (mut agreeing, mut versus_rotation, mut versus_plane) = (0, [0.0; 2], [0.0; 2]);
    for (block, estimate) in estimates.iter_mut().enumerate() {
        if cancel() {
            return None;
        }
        let range = block * all.len() / BLOCKS..(block + 1) * all.len() / BLOCKS;
        let rest: Vec<_> = all[..range.start].iter().chain(&all[range.end..]).copied().collect();
        let unseen = &all[range.clone()];
        let score = |whole: &Fit, free| {
            let shared = fit(&rest, &whole.part(|i| !range.contains(&i)), free, cutoff).shared;
            let turned = fit(unseen, &Fit { shared, ..whole.part(|i| range.contains(&i)) }, Free::Rotations, cutoff);
            let errors: Vec<_> = unseen.iter().zip(&turned.rotations)
                .flat_map(|(pair, &r)| errors(pair, Pose::new(r, shared), threshold))
                .collect();
            (shared.k, errors)
        };
        let ((_, flat), (k, curved)) =
            rayon::join(|| score(&flat, Free::Focal), || score(&curved, Free::All));
        *estimate = k;
        let plane: Vec<_> = unseen.iter()
            .flat_map(|pair| errors(pair, Pose::flat(pair.homography, 0.0), threshold))
            .collect();
        let rotation = compare(&flat, &curved);
        let plane = compare(&plane, &curved);
        agreeing += usize::from(rotation[1] < rotation[0] && plane[1] < plane[0]);
        for i in 0..2 {
            versus_rotation[i] += rotation[i];
            versus_plane[i] += plane[i];
        }
    }
    let gain = |[without, with]: [f64; 2]| 1.0 - with / without.max(1e-300);
    let blocks = BLOCKS as f64;
    let mean = estimates.iter().sum::<f64>() / blocks;
    let spread = estimates.iter().map(|k| (k - mean).powi(2)).sum::<f64>();
    Some(Evidence {
        k: curved.shared.k,
        error: (spread * (blocks - 1.0) / blocks).sqrt(),
        gain: gain(versus_rotation),
        gain_on_plane: gain(versus_plane),
        focal: curved.shared.focal.exp(),
        agreeing,
        explained,
        corner_shift: corner_shift(curved.shared.k, graph.coords.extent),
    })
}

/// The lens this shot was taken with, or `None` if it has no distortion worth
/// correcting or does not show it clearly enough.
pub(super) fn estimate(graph: &Graph, size: (usize, usize), cancel: &dyn Fn() -> bool) -> Option<Lens> {
    examine(graph, cancel).filter(Evidence::convincing).map(|e| Lens::new(e.k, size))
}

#[cfg(test)]
mod tests {
    use super::super::Coordinates;
    use super::*;
    use std::collections::HashMap;

    const SIZE: (usize, usize) = (1920, 1080);

    struct Scene {
        k: f64,
        focal: fn(usize) -> f64,
        /// Rotation in radians and position, by frame.
        camera: fn(f64) -> ([f64; 3], [f64; 3]),
        /// Frame offset of the lens center, as from digital stabilization.
        wander: f64,
        noise: f64,
        seed: u32,
        /// Everything is on a wall this far away, rather than at many depths.
        wall: Option<f64>,
        /// Turn during the readout of one frame, relative to the frame time.
        shutter: f64,
    }

    impl Default for Scene {
        fn default() -> Self {
            Self { k: 0.0, focal: |_| 0.8, camera: handheld, wander: 0.0, noise: 3e-4, shutter: 0.0, wall: None, seed: 0x51f1_5eed }
        }
    }

    fn handheld(t: f64) -> ([f64; 3], [f64; 3]) {
        ([0.10 * (t * 5.0).sin(), 0.9 * t, 0.04 * (t * 4.0).cos()], [0.0; 3])
    }

    fn noise(seed: &mut u32) -> f64 {
        let mut one = || {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 17;
            *seed ^= *seed << 5;
            f64::from(*seed) / f64::from(u32::MAX) - 0.5
        };
        (0..6).map(|_| one()).sum::<f64>() * 1.41
    }

    impl Scene {
        const FRAMES: usize = 48;

        fn see(&self, frame: usize, world: [f64; 3]) -> Option<(f64, f64)> {
            let first = self.expose(frame, world, 0.0)?;
            if self.shutter == 0.0 { Some(first) } else { self.expose(frame, world, first.1 * self.shutter) }
        }

        fn expose(&self, frame: usize, world: [f64; 3], late: f64) -> Option<(f64, f64)> {
            let (turn, at) = (self.camera)((frame as f64 + late) / Self::FRAMES as f64);
            let r = super::super::transpose(rotate(turn));
            let ray = super::super::geometry::apply(r, std::array::from_fn(|i| world[i] - at[i]));
            let f = (self.focal)(frame);
            let (x, y) = bend(self.k, f * ray[0] / ray[2], f * ray[1] / ray[2]);
            let shift = |rate: f64| self.wander * (frame as f64 * rate).sin();
            let (x, y) = (x + shift(0.7), y + shift(1.1));
            (ray[2] > 0.1 && x.abs() < 0.5 && y.abs() < 0.28125).then_some((x, y))
        }

        fn graph(&self) -> Graph {
            let mut seed = self.seed;
            let world: Vec<[f64; 3]> = (0..3500).map(|_| {
                let (yaw, y) = (noise(&mut seed) * 0.9 + 0.45, noise(&mut seed) * 0.35);
                let depth = 6.0 + 20.0 * noise(&mut seed).abs();
                match self.wall {
                    Some(z) => [yaw * z, y * z, z],
                    None => [depth * yaw.sin(), depth * y, depth * yaw.cos()],
                }
            }).collect();
            let mut graph = Graph {
                coords: Coordinates::new(SIZE, 4.0),
                links: Vec::new(),
                accepted: HashMap::new(),
            };
            for a in 0..Self::FRAMES {
                for b in [a + 1, a + 5, a + 10, a + 15] {
                    if b >= Self::FRAMES {
                        continue;
                    }
                    let points = world.iter().filter_map(|&p| {
                        let (from, to) = (self.see(a, p)?, self.see(b, p)?);
                        let mut n = || self.noise * noise(&mut seed);
                        Some((from.0 + n(), from.1 + n(), to.0 + n(), to.1 + n(), 0.9))
                    }).collect::<Vec<_>>().into_iter().map(|p| {
                        // A subject that moves on its own.
                        if noise(&mut seed) > 1.2 { (p.0, p.1, p.2 + 0.03, p.3 - 0.01, p.4) } else { p }
                    }).collect();
                    graph.add(a, b, points, 0.20);
                }
            }
            graph
        }

        fn evidence(&self) -> Option<Evidence> {
            let start = std::time::Instant::now();
            let evidence = examine(&self.graph(), &|| false);
            println!("    {} {evidence:?} {:?}", evidence.is_some_and(|e| e.convincing()), start.elapsed());
            evidence
        }
    }

    #[test]
    fn bending_undoes_straightening() {
        for k in [-1.2, -0.1, 0.0, 0.25] {
            let lens = Lens::new(k, SIZE);
            for (x, y) in [(960.0, 540.0), (0.0, 0.0), (1900.0, 30.0), (400.0, 900.0)] {
                let p = lens.bend(lens.straighten(v2(x, y)));
                assert!((p.x - x).hypot(p.y - y) < 1e-6, "{k} {p:?}");
            }
        }
        assert!(Lens::new(-0.1, SIZE).corner_shift() > 0.0);
    }

    #[test]
    fn a_panning_shot_reveals_its_distortion() {
        let mut wrong = Vec::new();
        for k in [-1.0, -0.3, -0.08, -0.03, 0.03, 0.15] {
            println!("k {k}");
            let e = Scene { k, ..Scene::default() }.evidence().unwrap();
            if !e.convincing() || (e.k - k).abs() > 0.01 + 0.05 * k.abs() {
                wrong.push((k, e));
            }
        }
        assert!(wrong.is_empty(), "{wrong:?}");
    }

    #[test]
    fn shots_that_do_not_show_distortion_are_left_alone() {
        let wrong: Vec<_> = undistorted().into_par_iter().filter(|(name, scene)| {
            println!("{name}");
            scene.evidence().is_some_and(|e| e.convincing())
        }).map(|(name, _)| name).collect();
        assert!(wrong.is_empty(), "{wrong:?}");
    }

    #[test]
    #[ignore = "a wider sweep of the same cases, for when the thresholds change"]
    fn random_shots_are_judged_correctly() {
        let runs: Vec<_> = (1..=10u32).flat_map(|seed| [2e-4, 8e-4].map(|noise| (seed.wrapping_mul(0x9e37_79b9), noise))).collect();
        let (mut wrong, mut missed) = (Vec::new(), 0);
        let results: Vec<_> = runs.par_iter().flat_map(|&(seed, noise)| {
            undistorted().into_par_iter().map(move |(name, scene)| (name, Scene { seed, noise, ..scene }))
                .chain([-0.4, -0.1, -0.05, 0.05].into_par_iter().map(move |k| ("lens", Scene { k, seed, noise, ..Scene::default() })))
        }).map(|(name, scene)| (name, scene.k, scene.noise, examine(&scene.graph(), &|| false))).collect();
        for (name, k, noise, e) in results {
            match e.filter(Evidence::convincing) {
                None => missed += usize::from(name == "lens"),
                Some(e) if name != "lens" || (e.k - k).abs() > 0.01 + 0.05 * k.abs() => wrong.push((name, noise, e)),
                _ => {}
            }
        }
        println!("missed {missed} of {} lenses", runs.len() * 4);
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Shots whose lens is perfect, or shows nothing about its distortion.
    fn undistorted() -> Vec<(&'static str, Scene)> {
        vec![
            ("perfect lens", Scene::default()),
            ("small pan", Scene { camera: |t| ([0.0, 0.02 * t, 0.0], [0.0; 3]), k: -0.1, ..Scene::default() }),
            ("walking sideways", Scene { camera: |t| ([0.0; 3], [3.0 * t, 0.0, 0.0]), ..Scene::default() }),
            ("walking while panning", Scene { camera: |t| (handheld(t).0, [2.0 * t, 0.0, 0.0]), ..Scene::default() }),
            ("walking forward", Scene { camera: |t| (handheld(t).0, [0.0, 0.0, 3.0 * t]), ..Scene::default() }),
            ("arm's length pan", Scene { camera: |t| (handheld(t).0, [0.6 * (0.9 * t).sin(), 0.0, 0.6 * (0.9 * t).cos()]), ..Scene::default() }),
            ("zoom", Scene { focal: |i| 0.8 + 0.02 * i as f64, ..Scene::default() }),
            ("slide past a wall", Scene { wall: Some(5.0), camera: |t| ([0.0; 3], [4.0 * t, 0.0, 0.0]), ..Scene::default() }),
            ("slide there and back", Scene { wall: Some(5.0), camera: |t| ([0.0; 3], [2.0 - (4.0 * t - 2.0).abs(), 0.3 * t, 0.0]), ..Scene::default() }),
            ("slide and turn at a wall", Scene { wall: Some(5.0), camera: |t| ([0.0, 0.3 * t, 0.0], [3.0 * t, 0.0, 0.0]), ..Scene::default() }),
            ("telephoto pan", Scene { focal: |_| 7.0, camera: |t| ([0.01 * (t * 5.0).sin(), 0.7 * t, 0.0], [0.0; 3]), ..Scene::default() }),
            ("slight zoom", Scene { focal: |i| 0.8 + 0.003 * i as f64, ..Scene::default() }),
            ("focus breathing", Scene { focal: |i| 0.8 + 0.01 * (i as f64 * 0.4).sin(), ..Scene::default() }),
            ("rolling shutter", Scene { shutter: 0.8, ..Scene::default() }),
            ("wandering center", Scene { wander: 0.02, ..Scene::default() }),
        ]
    }

    #[test]
    fn the_path_is_solved_with_and_without_the_lens() {
        let k = -0.2;
        let graph = Scene { k, ..Scene::default() }.graph();
        let lens = estimate(&graph, SIZE, &|| false).unwrap();
        let mut straight = graph.straightened(lens);
        assert_eq!(straight.links.len(), graph.links.len());
        let state = super::super::fit_path(&mut straight, Scene::FRAMES, 0, &|| false, &mut |_, _, _, _, _| {});
        assert!(state.rotational);
        assert!((state.focal - 0.8).abs() < 0.004, "{}", state.focal);
        let path = super::super::output(straight, state, SIZE, Some(lens));
        assert!(path.residuals.iter().all(|r| *r < 1.5), "{:?}", path.residuals);
        // Marks on the frame stay where they were seen.
        for &(x, y) in &path.inliers[0] {
            assert!((0.0..1920.0).contains(&x) && (0.0..1080.0).contains(&y));
        }
    }

    #[test]
    fn both_solves_can_be_watched() {
        use crate::engine::pipeline::TrackFrame;
        use crate::progress::Progress;
        use crate::viewer::Scene as View;
        use super::super::{fit_path, watch::Solve};
        use std::sync::Arc;

        let mut graph = Scene { k: -0.2, ..Scene::default() }.graph();
        let lens = estimate(&graph, SIZE, &|| false).unwrap();
        let mut straight = graph.straightened(lens);
        let (width, height) = (SIZE.0 as u32 / 8, SIZE.1 as u32 / 8);
        let frames: Vec<_> = (0..Scene::FRAMES).map(|n| {
            let luma = (0..(width * height) as usize).map(|i| (i * 7 + n * 13) as u8).collect();
            Some(Arc::new(TrackFrame { width, height, scale: 8.0, luma }))
        }).collect();

        let progress = Progress::default();
        *progress.viewer().record.lock().unwrap() = Some(Vec::new());
        let mut done = 0.0;
        for (turn, (graph, lens)) in [(&mut graph, None), (&mut straight, Some(lens))].into_iter().enumerate() {
            let mut solve = Solve::new(&progress, &frames, lens, (turn, 2));
            fit_path(graph, Scene::FRAMES, 0, &|| false, &mut |step, last, graph, state, score| {
                solve.step(step, last, graph, state, score);
                let run = progress.snapshot().unwrap();
                let now = run.phases[0].done as f64 / run.phases[0].total as f64;
                assert!(now >= done && now < 1.0, "went from {done} to {now}");
                done = now;
            });
            let picture = progress.viewer().look().unwrap();
            let View::Solving(solving) = &picture.scene else { panic!("{picture:?}") };
            assert_eq!(solving.lens, lens.is_some());
            assert_eq!(solving.now.len(), Scene::FRAMES);
            assert!(!solving.outlines.is_empty());
            assert!(solving.trend[0] == 1.0 && solving.trend.last().unwrap() <= &1.0);
            let gap = solving.pair.as_ref().unwrap().gap;
            assert!(gap.1.is_finite() && gap.1 <= gap.0 + 1.0, "{gap:?}");
            if lens.is_some() {
                assert!(gap.1 < 1.5, "{gap:?}");
            }
        }
        assert!(done > 0.9);
    }
}
