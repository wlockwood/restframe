use crate::math::Mat3;

use super::geometry::{between, normalize, project, ray, safe_quad, safe_warp, solve};
use super::Match;

#[derive(Clone)]
pub(super) struct Consensus {
    pub matrix: Mat3,
    /// How much a rotation also zooms in. Homographies have it in `matrix`.
    pub zoom: f64,
    pub indices: Vec<usize>,
    pub rms: f64,
}

pub(super) fn homography(points: &[Match], indices: &[usize]) -> Option<Mat3> {
    let mut normal = [[0.0; 8]; 8];
    let mut rhs = [0.0; 8];
    for &index in indices {
        let (x, y, u, v, weight) = points[index];
        let weight = f64::from(weight);
        for (row, value) in [
            ([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y], u),
            ([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y], v),
        ] {
            for i in 0..8 {
                rhs[i] += weight * row[i] * value;
                for j in 0..=i {
                    normal[i][j] += weight * row[i] * row[j];
                }
            }
        }
    }
    for i in 0..8 {
        for j in 0..i {
            normal[j][i] = normal[i][j];
        }
    }
    let p = solve(normal, rhs)?;
    normalize(Mat3 {
        m: [[p[0], p[1], p[2]], [p[3], p[4], p[5]], [p[6], p[7], 1.0]],
    })
}

/// Davenport's quaternion form of Wahba's problem. Both input sets are
/// unit camera rays, so the best-fit matrix is a proper rotation.
pub(super) fn rotation(points: &[Match], indices: &[usize], (from, to): (f64, f64)) -> Option<Mat3> {
    let mut s = [[0.0; 3]; 3];
    for &index in indices {
        let (x, y, u, v, weight) = points[index];
        let a = ray(x, y, from);
        let b = ray(u, v, to);
        for i in 0..3 {
            for j in 0..3 {
                s[i][j] += a[i] * b[j] * f64::from(weight);
            }
        }
    }
    let z = [s[1][2] - s[2][1], s[2][0] - s[0][2], s[0][1] - s[1][0]];
    let trace = s[0][0] + s[1][1] + s[2][2];
    let mut matrix = [[0.0; 4]; 4];
    matrix[0][0] = trace;
    for i in 0..3 {
        matrix[0][i + 1] = z[i];
        matrix[i + 1][0] = z[i];
        for j in 0..3 {
            matrix[i + 1][j + 1] = s[i][j] + s[j][i];
        }
        matrix[i + 1][i + 1] -= trace;
    }

    let mut vectors = [[0.0; 4]; 4];
    for (i, row) in vectors.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _ in 0..12 {
        for i in 0..3 {
            for j in i + 1..4 {
                if matrix[i][j].abs() <= 1e-13 {
                    continue;
                }
                let angle = 0.5 * (2.0 * matrix[i][j]).atan2(matrix[j][j] - matrix[i][i]);
                let (sn, cs) = angle.sin_cos();
                for k in 0..4 {
                    let (a, b) = (matrix[k][i], matrix[k][j]);
                    matrix[k][i] = cs * a - sn * b;
                    matrix[k][j] = sn * a + cs * b;
                    let (a, b) = (vectors[k][i], vectors[k][j]);
                    vectors[k][i] = cs * a - sn * b;
                    vectors[k][j] = sn * a + cs * b;
                }
                for k in 0..4 {
                    let (a, b) = (matrix[i][k], matrix[j][k]);
                    matrix[i][k] = cs * a - sn * b;
                    matrix[j][k] = sn * a + cs * b;
                }
            }
        }
    }
    let best = (0..4).max_by(|&i, &j| matrix[i][i].total_cmp(&matrix[j][j]))?;
    let [w, x, y, z] = vectors.map(|row| row[best]);
    Some(Mat3 {
        m: [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - w * z),
                2.0 * (x * z + w * y),
            ],
            [
                2.0 * (x * y + w * z),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - w * x),
            ],
            [
                2.0 * (x * z - w * y),
                2.0 * (y * z + w * x),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ],
    })
}

/// Linear Brown-Lowe focal constraints from a centered homography and its
/// inverse, with normalized focal squared as the lone unknown.
pub(super) fn focal_guess(h: Mat3) -> Option<f64> {
    let mut aa = 0.0;
    let mut ab = 0.0;
    let mut bb = 0.0;
    for h in [h, h.inverse()] {
        let m = h.m;
        let x = m[2][0];
        let y = m[2][1];
        let a = [2.0 * x * y, x * x - y * y];
        let b = [
            -2.0 * (m[0][0] * m[0][1] + m[1][0] * m[1][1]),
            m[0][1].powi(2) + m[1][1].powi(2) - m[0][0].powi(2) - m[1][0].powi(2),
        ];
        for i in 0..2 {
            aa += a[i] * a[i];
            ab += a[i] * b[i];
            bb += b[i] * b[i];
        }
    }
    let f2 = ab / aa;
    let mismatch = (bb - ab * f2).max(0.0) / bb.max(1e-16);
    (aa > 1e-9 && mismatch < 0.12 && (0.16..=16.0).contains(&f2)).then(|| f2.sqrt())
}

pub(super) fn error2(h: Mat3, inv: Mat3, p: Match) -> f64 {
    let (x, y, u, v, _) = p;
    let Some(q) = project(h, x, y) else {
        return f64::INFINITY;
    };
    let Some(r) = project(inv, u, v) else {
        return f64::INFINITY;
    };
    ((q.x - u).powi(2) + (q.y - v).powi(2) + (r.x - x).powi(2) + (r.y - y).powi(2)) * 0.5
}

pub(super) fn border_cell_coverage(
    points: &[Match],
    indices: &[usize],
    extent: (f64, f64),
) -> (usize, usize) {
    const COLS: usize = 6;
    const ROWS: usize = 4;
    let mut cells = [false; COLS * ROWS];
    for &i in indices {
        let (_, _, u, v, _) = points[i];
        let col = ((u / extent.0 + 0.5) * COLS as f64).clamp(0.0, (COLS - 1) as f64) as usize;
        let row = ((v / extent.1 + 0.5) * ROWS as f64).clamp(0.0, (ROWS - 1) as f64) as usize;
        cells[row * COLS + col] = true;
    }
    let mut border = 0usize;
    let mut total = 0usize;
    for row in 0..ROWS {
        for col in 0..COLS {
            if cells[row * COLS + col] {
                total += 1;
                if row == 0 || row == ROWS - 1 || col == 0 || col == COLS - 1 {
                    border += 1;
                }
            }
        }
    }
    (border, total)
}

pub(super) fn weighted_flow_coverage(
    points: &[Match],
    h: Mat3,
    extent: (f64, f64),
    threshold: f64,
) -> f64 {
    const COLS: usize = 6;
    const ROWS: usize = 4;
    let inv = h.inverse();
    let cutoff = (threshold * 1.5).powi(2);
    let mut cells = [false; COLS * ROWS];
    for &p in points {
        if error2(h, inv, p) <= cutoff {
            let col = ((p.2 / extent.0 + 0.5) * COLS as f64).clamp(0.0, (COLS - 1) as f64) as usize;
            let row = ((p.3 / extent.1 + 0.5) * ROWS as f64).clamp(0.0, (ROWS - 1) as f64) as usize;
            cells[row * COLS + col] = true;
        }
    }
    let mut weight = 0.0f64;
    for row in 0..ROWS {
        for col in 0..COLS {
            if cells[row * COLS + col] {
                let is_border = row == 0 || row == ROWS - 1 || col == 0 || col == COLS - 1;
                weight += if is_border { 1.5 } else { 0.7 };
            }
        }
    }
    weight / (16.0 * 1.5 + 8.0 * 0.7)
}

pub(super) fn spread(points: &[Match], indices: &[usize], extent: (f64, f64), target: bool) -> usize {
    let mut cells = 0u16;
    for &i in indices {
        let (x, y, u, v, _) = points[i];
        let (x, y) = if target { (u, v) } else { (x, y) };
        let col = ((x / extent.0 + 0.5) * 4.0).clamp(0.0, 3.0) as u32;
        let row = ((y / extent.1 + 0.5) * 3.0).clamp(0.0, 2.0) as u32;
        cells |= 1 << (row * 4 + col);
    }
    cells.count_ones() as usize
}

/// Focal lengths of the two cameras a rotation is between.
#[derive(Clone, Copy)]
pub(super) struct Focals {
    pub from: f64,
    pub to: f64,
    /// Whether `to` is only a first guess.
    pub zooms: bool,
}

/// The rotation between two cameras, and the focal length of the second.
fn turn(points: &[Match], indices: &[usize], focals: Focals) -> Option<(Mat3, f64)> {
    let Focals { from, mut to, zooms } = focals;
    let mut matrix = rotation(points, indices, (from, to))?;
    for _ in 0..if zooms { 4 } else { 0 } {
        let h = between(matrix, from, to);
        let (mut found, mut expected) = (0.0, 0.0);
        for &index in indices {
            let (x, y, u, v, weight) = points[index];
            let p = project(h, x, y)?;
            found += f64::from(weight) * (p.x * u + p.y * v);
            expected += f64::from(weight) * (p.x * p.x + p.y * p.y);
        }
        to *= (found / expected.max(1e-12)).clamp(0.5, 2.0);
        if !(0.1..=10.0).contains(&(to / from)) {
            return None;
        }
        matrix = rotation(points, indices, (from, to))?;
    }
    Some((matrix, to))
}

/// Fits a rotation if there are `focals`, or else any homography.
pub(super) fn estimate(
    points: &[Match],
    extent: (f64, f64),
    threshold: f64,
    focals: Option<Focals>,
    seed: Option<&Consensus>,
    minimum_ratio: f64,
) -> Option<Consensus> {
    let required = 8.max((minimum_ratio * points.len() as f64).ceil() as usize);
    if points.len() < required {
        return None;
    }
    let samples = if focals.is_some() { 3 } else { 4 };
    // The second number is the focal length of the second camera.
    let fit = |indices: &[usize]| match focals {
        Some(focals) => turn(points, indices, focals),
        None => Some((homography(points, indices)?, 1.0)),
    };
    let mut best = None::<Consensus>;
    let mut best_score = f64::NEG_INFINITY;
    let mut trial = 0;
    let mut trials = 256;
    let mut rng = (0x9e3779b9u32).wrapping_add(points.len() as u32);
    let mut indices = Vec::with_capacity(points.len());
    let mut sample = [0; 4];
    while trial < trials {
        let candidate = if trial == 0 {
            if let Some(seed) = seed {
                fit(&seed.indices)
            } else {
                fit(&(0..points.len()).collect::<Vec<_>>())
            }
        } else {
            for i in 0..samples {
                loop {
                    rng ^= rng << 13;
                    rng ^= rng >> 17;
                    rng ^= rng << 5;
                    let v = rng as usize % points.len();
                    if !sample[..i].contains(&v) {
                        sample[i] = v;
                        break;
                    }
                }
            }
            fit(&sample[..samples])
        };
        trial += 1;
        let Some(mut candidate) = candidate else {
            continue;
        };
        for refine in 0..3 {
            let (matrix, to) = candidate;
            let h = focals.map_or(matrix, |focals| between(matrix, focals.from, to));
            let inv = h.inverse();
            let valid = if focals.is_some() {
                safe_warp(h, extent) && safe_warp(inv, extent)
            } else {
                safe_quad(h, extent, true) && safe_quad(inv, extent, true)
            };
            if !valid {
                break;
            }
            let cutoff = threshold * threshold;
            indices.clear();
            let mut score = 0.0;
            let mut sum = 0.0;
            for (i, &p) in points.iter().enumerate() {
                let err = error2(h, inv, p);
                if err <= cutoff {
                    indices.push(i);
                    sum += err;
                    score += 1.0 - 0.35 * err / cutoff;
                }
            }
            if indices.len() < required
                || score <= best_score
                || spread(points, &indices, extent, false) < 4
                || spread(points, &indices, extent, true) < 4
            {
                break;
            }
            best_score = score;
            let ratio = indices.len() as f64 / points.len() as f64;
            let needed = (0.005_f64.ln() / (-ratio.powi(samples as i32)).ln_1p()).ceil() as usize;
            trials = trials.min(needed.max(16));
            best = Some(Consensus {
                matrix,
                zoom: focals.map_or(1.0, |focals| to / focals.from),
                rms: (sum / indices.len() as f64).sqrt(),
                indices: indices.clone(),
            });
            if refine == 2 {
                break;
            }
            let Some(refined) = fit(&indices) else { break };
            candidate = refined;
        }
    }
    best
}
