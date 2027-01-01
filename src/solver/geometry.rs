use crate::math::{v2, Mat3, Vec2};

pub(super) fn transpose(r: Mat3) -> Mat3 {
    Mat3 {
        m: std::array::from_fn(|i| std::array::from_fn(|j| r.m[j][i])),
    }
}

pub(super) fn apply(m: Mat3, v: [f64; 3]) -> [f64; 3] {
    m.m.map(|r| r[0] * v[0] + r[1] * v[1] + r[2] * v[2])
}

pub(super) fn ray(x: f64, y: f64, focal: f64) -> [f64; 3] {
    let len = (x * x + y * y + focal * focal).sqrt();
    [x / len, y / len, focal / len]
}

pub(super) fn rotate(w: [f64; 3]) -> Mat3 {
    let [x, y, z] = w;
    let t2 = x * x + y * y + z * z;
    let (a, b) = if t2 < 1e-12 {
        (1.0 - t2 / 6.0, 0.5 - t2 / 24.0)
    } else {
        let t = t2.sqrt();
        (t.sin() / t, (1.0 - t.cos()) / t2)
    };
    Mat3 {
        m: [
            [
                1.0 - b * (y * y + z * z),
                b * x * y - a * z,
                b * x * z + a * y,
            ],
            [
                b * y * x + a * z,
                1.0 - b * (x * x + z * z),
                b * y * z - a * x,
            ],
            [
                b * z * x - a * y,
                b * z * y + a * x,
                1.0 - b * (x * x + y * y),
            ],
        ],
    }
}

pub(super) fn intrinsics(r: Mat3, focal: f64) -> Mat3 {
    Mat3::scale(focal, focal) * r * Mat3::scale(1.0 / focal, 1.0 / focal)
}

/// The homography from a camera with focal length `from` to one turned by `r`
/// with focal length `to`.
pub(super) fn between(r: Mat3, from: f64, to: f64) -> Mat3 {
    Mat3::scale(to, to) * r * Mat3::scale(1.0 / from, 1.0 / from)
}

/// How much a homography between two turned cameras zooms in. At the center,
/// turning shrinks the picture by the same factor in both directions, so it
/// cancels out, whatever the focal length is.
pub(super) fn zoom(h: Mat3) -> Option<f64> {
    let (forth, back) = (h.m[2][2], h.inverse().m[2][2]);
    let squared = h.determinant().abs() * (back / forth).abs().powf(1.5);
    Some(squared.sqrt()).filter(|z| (0.1..=10.0).contains(z))
}

pub(super) fn project(h: Mat3, x: f64, y: f64) -> Option<Vec2> {
    let [u, v, z] = apply(h, [x, y, 1.0]);
    (z.abs() > 1e-9 && z.is_finite() && u.is_finite() && v.is_finite()).then(|| v2(u / z, v / z))
}

pub(super) fn normalize(mut h: Mat3) -> Option<Mat3> {
    let size = h.m.iter().flatten().fold(0.0_f64, |a, b| a.max(b.abs()));
    if !size.is_finite() || size < 1e-100 {
        return None;
    }
    for v in h.m.iter_mut().flatten() {
        *v /= size;
    }
    let det = h.determinant();
    (det.is_finite() && det.abs() > 1e-12).then_some(h)
}

pub(super) fn safe_warp(h: Mat3, extent: (f64, f64)) -> bool {
    let (w, t) = (extent.0 * 0.5, extent.1 * 0.5);
    let center_z = h.m[2][2];
    if center_z.abs() < 1e-8 || h.determinant() / center_z < 0.0 {
        return false;
    }
    for (x, y) in [(-w, -t), (-w, t), (w, -t), (w, t)] {
        let Some(p) = project(h, x, y) else {
            return false;
        };
        let z = apply(h, [x, y, 1.0])[2] / center_z;
        if z < 0.20 || (p.x - x).hypot(p.y - y) > 3.0 {
            return false;
        }
    }
    true
}

/// Largest zoom-in, relative to the anchor, accepted for a shape-preserving pose.
const MAX_ZOOM: f64 = 10.0;
/// Longest-to-shortest edge scale still counted as shape-preserving.
const ZOOM_SHAPE_TOLERANCE: f64 = 1.35;

/// Reject homographies that extrapolate the observed matches into a folded,
/// foreshortened, or greatly enlarged frame footprint.
pub(super) fn safe_quad(h: Mat3, extent: (f64, f64), relative: bool) -> bool {
    let (w, height) = extent;
    let corners = [
        (-w * 0.5, -height * 0.5),
        (w * 0.5, -height * 0.5),
        (w * 0.5, height * 0.5),
        (-w * 0.5, height * 0.5),
    ];
    let mut warped = [(0.0, 0.0); 4];
    let center_z = h.m[2][2];
    if center_z.abs() < 1e-8 {
        return false;
    }
    for (i, (x, y)) in corners.into_iter().enumerate() {
        let z = apply(h, [x, y, 1.0])[2] / center_z;
        let range = if relative { 0.5..=2.0 } else { 0.20..=4.0 };
        if !range.contains(&z) {
            return false;
        }
        let Some(p) = project(h, x, y) else {
            return false;
        };
        if relative && ((p.x - x).abs() > 0.5 * w || (p.y - y).abs() > 0.5 * height) {
            return false;
        }
        warped[i] = (p.x, p.y);
    }
    let edges: [(f64, f64); 4] = std::array::from_fn(|i| {
        (
            warped[(i + 1) % 4].0 - warped[i].0,
            warped[(i + 1) % 4].1 - warped[i].1,
        )
    });
    let scales: [f64; 4] = std::array::from_fn(|i| {
        edges[i].0.hypot(edges[i].1) / if i % 2 == 0 { w } else { height }
    });
    let smallest = scales.into_iter().fold(f64::INFINITY, f64::min);
    let largest = scales.into_iter().fold(0.0, f64::max);
    // A deep optical zoom shrinks the whole footprint but keeps its shape,
    // unlike a drifted homography, which skews it.
    let zoom = !relative && largest <= smallest * ZOOM_SHAPE_TOLERANCE;
    for i in 0..4 {
        let (x, y) = edges[i];
        let (u, v) = edges[(i + 1) % 4];
        let scale = scales[i];
        let range = match (relative, zoom) {
            (true, _) => 0.45..=2.0,
            (false, true) => MAX_ZOOM.recip()..=4.0,
            (false, false) => 0.25..=4.0,
        };
        // Turn is an area, so it shrinks with the square of a zoom.
        let min_turn = match (relative, zoom) {
            (true, _) => 0.20,
            (false, true) => 0.06 * smallest.min(1.0).powi(2),
            (false, false) => 0.06,
        };
        if !range.contains(&scale) || x * v - y * u < min_turn * w * height {
            return false;
        }
    }
    true
}

pub(super) fn solve<const N: usize>(mut a: [[f64; N]; N], mut b: [f64; N]) -> Option<[f64; N]> {
    for i in 0..N {
        let pivot = (i..N).max_by(|&j, &k| a[j][i].abs().total_cmp(&a[k][i].abs()))?;
        if !a[pivot][i].is_finite() || a[pivot][i].abs() < 1e-12 {
            return None;
        }
        a.swap(i, pivot);
        b.swap(i, pivot);
        for j in i + 1..N {
            let s = a[j][i] / a[i][i];
            for k in i + 1..N {
                a[j][k] -= s * a[i][k];
            }
            b[j] -= s * b[i];
        }
    }
    for i in (0..N).rev() {
        let mut value = b[i];
        for j in i + 1..N {
            value -= a[i][j] * b[j];
        }
        b[i] = value / a[i][i];
    }
    b.iter().all(|v| v.is_finite()).then_some(b)
}
