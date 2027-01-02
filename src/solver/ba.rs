use crate::math::Mat3;

use super::geometry::{between, normalize, project, rotate, transpose};
use super::{Link, Match};

const EPS: f64 = 1e-6;
const PROJECTIVE_PRIOR: f64 = 2e-5;

#[derive(Clone)]
pub(super) struct State {
    pub poses: Vec<Option<Mat3>>,
    /// Focal length of the anchor, as a share of the frame's longer side.
    pub focal: f64,
    /// Focal length of each frame relative to the anchor.
    pub zoom: Vec<f64>,
    pub rotational: bool,
}

impl State {
    pub fn relative(&self, a: usize, b: usize) -> Option<Mat3> {
        Some(relative(
            self.poses[a]?,
            self.poses[b]?,
            self.focals(a, b),
        ))
    }

    pub fn focal_of(&self, i: usize) -> f64 {
        self.focal * self.zoom[i]
    }

    fn focals(&self, a: usize, b: usize) -> Option<(f64, f64)> {
        self.rotational.then(|| (self.focal_of(a), self.focal_of(b)))
    }
}

fn relative(a: Mat3, b: Mat3, focals: Option<(f64, f64)>) -> Mat3 {
    match focals {
        Some((from, to)) => between(transpose(b) * a, from, to),
        None => b.inverse() * a,
    }
}

fn update<const D: usize>(pose: Mat3, delta: [f64; D]) -> Mat3 {
    if D < 8 {
        return rotate([delta[0], delta[1], delta[2]]) * pose;
    }
    normalize(
        Mat3 {
            m: [
                [1.0 + delta[0], delta[1], delta[2]],
                [delta[3], 1.0 + delta[4], delta[5]],
                [delta[6], delta[7], 1.0],
            ],
        } * pose,
    )
    .unwrap_or(pose)
}

/// What a step does to a frame's focal length, which only rotations with a zoom
/// of their own have.
fn zoomed<const D: usize>(delta: &[f64; D]) -> f64 {
    if D == 4 { delta[3].exp() } else { 1.0 }
}

fn residual(h: Mat3, inv: Mat3, p: Match) -> Option<[f64; 4]> {
    let (x, y, u, v, _) = p;
    let b = project(h, x, y)?;
    let a = project(inv, u, v)?;
    Some([b.x - u, b.y - v, a.x - x, a.y - y])
}

fn projective(h: Mat3, inv: Mat3) -> [f64; 4] {
    [
        h.m[2][0] / h.m[2][2],
        h.m[2][1] / h.m[2][2],
        inv.m[2][0] / inv.m[2][2],
        inv.m[2][1] / inv.m[2][2],
    ]
}

fn robust(res: [f64; 4], cutoff: f64) -> (f64, f64) {
    let norm = dot(&res, &res).sqrt();
    if norm < cutoff {
        (0.5 * norm * norm, 1.0)
    } else {
        (cutoff * (norm - 0.5 * cutoff), cutoff / norm)
    }
}

fn dot<const D: usize>(a: &[f64; D], b: &[f64; D]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn weight(p: Match, n: usize) -> f64 {
    f64::from(p.4) / (n.max(40) as f64)
}

fn cost(state: &State, edges: &[Link], cutoff: f64) -> f64 {
    let mut total = 0.0;
    for edge in edges {
        let Some(h) = state.relative(edge.src, edge.dst) else {
            continue;
        };
        let inv = h.inverse();
        let support = edge.support(state.rotational);
        if !state.rotational && !support.is_empty() {
            let p = projective(h, inv);
            total += 0.5 * PROJECTIVE_PRIOR * dot(&p, &p);
        }
        for &i in support {
            let p = edge.points[i];
            let Some(r) = residual(h, inv, p) else {
                return f64::INFINITY;
            };
            total += weight(p, support.len()) * robust(r, cutoff).0;
        }
    }
    total
}

struct System<const D: usize> {
    diag: Vec<[[f64; D]; D]>,
    rhs: Vec<[f64; D]>,
    cross: Vec<(usize, usize, [[f64; D]; D])>,
}

impl<const D: usize> System<D> {
    fn new(size: usize) -> Self {
        Self {
            diag: vec![[[0.0; D]; D]; size],
            rhs: vec![[0.0; D]; size],
            cross: Vec::new(),
        }
    }

    fn observe(
        &mut self,
        ids: [usize; 3],
        ja: [[[f64; D]; 4]; 3],
        residual: [f64; 4],
        weight: f64,
        cross: &mut [[[f64; D]; D]; 3],
    ) {
        for row in 0..4 {
            for k in 0..3 {
                let j = ja[k][row];
                for i in 0..D {
                    self.rhs[ids[k]][i] -= weight * j[i] * residual[row];
                    for l in 0..D {
                        self.diag[ids[k]][i][l] += weight * j[i] * j[l];
                    }
                }
            }
            for (k, (a, b)) in [(0, 1), (0, 2), (1, 2)].into_iter().enumerate() {
                for i in 0..D {
                    for j in 0..D {
                        cross[k][i][j] += weight * ja[a][row][i] * ja[b][row][j];
                    }
                }
            }
        }
    }

    fn mul(&self, input: &[[f64; D]], output: &mut [[f64; D]]) {
        for (i, matrix) in self.diag.iter().enumerate() {
            output[i] = matrix.map(|row| dot(&row, &input[i]));
        }
        for &(a, b, matrix) in &self.cross {
            for (i, row) in matrix.iter().enumerate() {
                output[a][i] += dot(row, &input[b]);
                for j in 0..D {
                    output[b][j] += row[j] * input[a][i];
                }
            }
        }
    }

    fn solve(&mut self, damping: f64, cancel: &dyn Fn() -> bool) -> Vec<[f64; D]> {
        for matrix in &mut self.diag {
            for (i, row) in matrix.iter_mut().enumerate() {
                row[i] += damping * row[i].max(1e-5);
            }
        }
        let inverse: Vec<_> = self
            .diag
            .iter()
            .map(|a| {
                // Cholesky block-Jacobi preserves coupling between a camera's
                // translation, scale and projective parameters.
                let mut lower = [[0.0; D]; D];
                for i in 0..D {
                    for j in 0..=i {
                        let mut x = a[i][j];
                        for k in 0..j {
                            x -= lower[i][k] * lower[j][k];
                        }
                        lower[i][j] = if i == j {
                            x.max(1e-15).sqrt()
                        } else {
                            x / lower[j][j]
                        };
                    }
                }
                lower
            })
            .collect();
        let precondition = |v: &[[f64; D]], out: &mut [[f64; D]]| {
            for (i, l) in inverse.iter().enumerate() {
                for j in 0..D {
                    let mut x = v[i][j];
                    for k in 0..j {
                        x -= l[j][k] * out[i][k];
                    }
                    out[i][j] = x / l[j][j];
                }
                for j in (0..D).rev() {
                    let mut x = out[i][j];
                    for k in j + 1..D {
                        x -= l[k][j] * out[i][k];
                    }
                    out[i][j] = x / l[j][j];
                }
            }
        };
        let sum =
            |a: &[[f64; D]], b: &[[f64; D]]| a.iter().zip(b).map(|(a, b)| dot(a, b)).sum::<f64>();
        let mut r = self.rhs.clone();
        let mut p = vec![[0.0; D]; r.len()];
        let mut z = p.clone();
        let mut ap = p.clone();
        let mut x = p.clone();
        precondition(&r, &mut z);
        p.copy_from_slice(&z);
        let mut prev = sum(&r, &z);
        let epsilon = (prev * 1e-12).max(1e-24);
        for _ in 0..(r.len() * D).min(1024) {
            if prev < epsilon || !prev.is_finite() || cancel() {
                break;
            }
            self.mul(&p, &mut ap);
            let denominator = sum(&p, &ap);
            if denominator <= 0.0 {
                break;
            }
            let step = prev / denominator;
            for i in 0..r.len() {
                for j in 0..D {
                    x[i][j] += step * p[i][j];
                    r[i][j] -= step * ap[i][j];
                }
            }
            precondition(&r, &mut z);
            let curr = sum(&r, &z);
            let beta = curr / prev;
            for i in 0..p.len() {
                for j in 0..D {
                    p[i][j] = z[i][j] + beta * p[i][j];
                }
            }
            prev = curr;
        }
        x
    }
}

fn linearize<const D: usize>(
    state: &State,
    edges: &[Link],
    anchor: usize,
    cutoff: f64,
    cancel: &dyn Fn() -> bool,
) -> System<D> {
    let tail = state.poses.len();
    let mut system = System::new(tail + 1);
    for edge in edges {
        if cancel() {
            break;
        }
        let (src, dst) = (edge.src, edge.dst);
        let (Some(a), Some(b)) = (state.poses[src], state.poses[dst]) else {
            continue;
        };
        let support = edge.support(state.rotational);
        if support.is_empty() {
            continue;
        }
        let focals = state.focals(src, dst);
        let h = relative(a, b, focals);
        let matrices = |which: usize| -> [(Mat3, Mat3); D] {
            std::array::from_fn(|i| {
                let mut delta = [0.0; D];
                delta[i] = EPS;
                let warped = match which {
                    0 if src != anchor => {
                        relative(update(a, delta), b, focals.map(|(from, to)| (from * zoomed(&delta), to)))
                    }
                    1 if dst != anchor => {
                        relative(a, update(b, delta), focals.map(|(from, to)| (from, to * zoomed(&delta))))
                    }
                    2 if D < 8 && i == 0 => {
                        relative(a, b, focals.map(|(from, to)| (from * EPS.exp(), to * EPS.exp())))
                    }
                    _ => h,
                };
                (warped, warped.inverse())
            })
        };
        let perturbed = [matrices(0), matrices(1), matrices(2)];
        let inv = h.inverse();
        let mut cross = [[[0.0; D]; D]; 3];
        if D == 8 {
            // Bias poorly constrained perspective toward the affine family
            // using relative warps, so the prior is independent of anchor.
            let p = projective(h, inv);
            let mut jacobians = [[[0.0; D]; 4]; 3];
            for (jac, matrices) in jacobians.iter_mut().zip(perturbed.iter()) {
                for (j, &(m, inv)) in matrices.iter().enumerate() {
                    let shifted = projective(m, inv);
                    for k in 0..4 {
                        jac[k][j] = (shifted[k] - p[k]) / EPS;
                    }
                }
            }
            system.observe([src, dst, tail], jacobians, p, PROJECTIVE_PRIOR, &mut cross);
        }
        for &i in support {
            let p = edge.points[i];
            let Some(r) = residual(h, inv, p) else {
                continue;
            };
            let mut jacobians = [[[0.0; D]; 4]; 3];
            for (jac, matrices) in jacobians.iter_mut().zip(perturbed.iter()) {
                for (j, &(m, inv)) in matrices.iter().enumerate() {
                    if m == h {
                        continue;
                    }
                    if let Some(shifted) = residual(m, inv, p) {
                        for k in 0..4 {
                            jac[k][j] = (shifted[k] - r[k]) / EPS;
                        }
                    }
                }
            }
            let (_, influence) = robust(r, cutoff);
            system.observe(
                [src, dst, tail],
                jacobians,
                r,
                weight(p, support.len()) * influence,
                &mut cross,
            );
        }
        system.cross.push((src, dst, cross[0]));
        if D < 8 {
            system.cross.push((src, tail, cross[1]));
            system.cross.push((dst, tail, cross[2]));
        }
    }
    system
}

pub(super) const MAX_ITERATIONS: usize = 28;

/// Sparse LM over direct frame poses. Relative reprojections compare each
/// bearing in the two cameras that actually observed it, so anchor-plane
/// horizons are irrelevant even on a full-circle pan.
///
/// Each frame has `D` unknowns: 3 for a rotation, 4 for a rotation and a zoom,
/// 8 for a homography.
///
/// `iteration` gets the state before each step and its cost.
pub(super) fn optimize<const D: usize>(
    state: &mut State,
    edges: &[Link],
    anchor: usize,
    cutoff: f64,
    cancel: &dyn Fn() -> bool,
    mut iteration: impl FnMut(usize, &State, f64),
) -> (usize, f64) {
    const GNC_STEPS: usize = 6;
    let active_cutoff = |step: usize| if step < GNC_STEPS { cutoff * 3.0 } else { cutoff };
    let mut damping = 1e-4_f64;
    let mut curr_cutoff = active_cutoff(0);
    let mut score = cost(state, edges, curr_cutoff);
    let mut attempted = 0;
    for i in 0..MAX_ITERATIONS {
        if cancel() || !score.is_finite() {
            break;
        }
        let next_cutoff = active_cutoff(i);
        if (next_cutoff - curr_cutoff).abs() > 1e-12 {
            curr_cutoff = next_cutoff;
            score = cost(state, edges, curr_cutoff);
            damping = damping.min(1e-3);
        }
        iteration(i, state, score);
        attempted += 1;
        let step = linearize::<D>(state, edges, anchor, curr_cutoff, cancel).solve(damping, cancel);
        let mut trial = state.clone();
        let focal_step = step[state.poses.len()][0].clamp(-0.35, 0.35);
        if D < 8 {
            trial.focal = (state.focal * focal_step.exp()).clamp(0.4, 4.0);
        }
        for (i, pose) in trial.poses.iter_mut().enumerate() {
            if i != anchor {
                *pose = pose.map(|p| update(p, step[i]));
                trial.zoom[i] *= zoomed(&step[i].map(|s| s.clamp(-0.35, 0.35)));
            }
        }
        let next = cost(&trial, edges, curr_cutoff);
        if next <= score {
            *state = trial;
            damping = (damping * 0.3).max(1e-10);
            let gained = score - next;
            let enough = (score * 1e-8).max(1e-15);
            score = next;
            if i >= GNC_STEPS && gained < enough {
                break;
            }
        } else {
            damping *= 10.0;
            if damping > 10.0 {
                break;
            }
        }
    }
    (attempted, score)
}
