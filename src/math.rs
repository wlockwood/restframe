//! Minimal 2D projective geometry.
//!
//! Row-major 3x3 in `f64`. Everything is `#[inline]` and branch-free so the
//! warp kernels can hoist the whole matrix into registers.

use std::ops::Mul;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec2 {
    pub x: f64,
    pub y: f64,
}

#[inline]
pub const fn v2(x: f64, y: f64) -> Vec2 {
    Vec2 { x, y }
}

impl Vec2 {
    #[inline]
    pub fn len(self) -> f64 {
        (self.x * self.x + self.y * self.y).sqrt()
    }
}

/// `m[row][col]`, applied as `p' = M * p` with `p = (x, y, 1)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat3 {
    pub m: [[f64; 3]; 3],
}

impl Mat3 {
    pub const IDENTITY: Mat3 = Mat3 {
        m: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    };

    #[inline]
    pub const fn affine(a: f64, b: f64, tx: f64, c: f64, d: f64, ty: f64) -> Mat3 {
        Mat3 {
            m: [[a, b, tx], [c, d, ty], [0.0, 0.0, 1.0]],
        }
    }

    #[inline]
    pub const fn translation(tx: f64, ty: f64) -> Mat3 {
        Mat3::affine(1.0, 0.0, tx, 0.0, 1.0, ty)
    }

    #[inline]
    pub const fn scale(sx: f64, sy: f64) -> Mat3 {
        Mat3::affine(sx, 0.0, 0.0, 0.0, sy, 0.0)
    }

    /// Counter-clockwise rotation by `radians` about the origin.
    #[inline]
    pub fn rotation(radians: f64) -> Mat3 {
        let (s, c) = radians.sin_cos();
        Mat3::affine(c, -s, 0.0, s, c, 0.0)
    }

    /// Rotate + uniform scale about `pivot`, then translate.
    pub fn similarity(pivot: Vec2, radians: f64, scale: f64, translate: Vec2) -> Mat3 {
        Mat3::translation(pivot.x + translate.x, pivot.y + translate.y)
            * Mat3::rotation(radians)
            * Mat3::scale(scale, scale)
            * Mat3::translation(-pivot.x, -pivot.y)
    }

    #[inline]
    pub fn transform_point(&self, p: Vec2) -> Vec2 {
        let m = &self.m;
        let x = m[0][0] * p.x + m[0][1] * p.y + m[0][2];
        let y = m[1][0] * p.x + m[1][1] * p.y + m[1][2];
        let w = m[2][0] * p.x + m[2][1] * p.y + m[2][2];
        // Every transform this plugin builds today is affine (similarity
        // compositions and a 6-DOF Lucas-Kanade solve), so `w` is exactly 1.0
        // and this branch predicts perfectly. Paying it beats an unconditional
        // divide in the per-pixel warp, and it keeps the projective path
        // available for a future homography model.
        if w == 1.0 {
            return Vec2 { x, y };
        }
        let inv_w = if w != 0.0 { 1.0 / w } else { 0.0 };
        Vec2 {
            x: x * inv_w,
            y: y * inv_w,
        }
    }

    /// True when the bottom row is `[0, 0, 1]`, i.e. the warp kernel can skip
    /// the perspective divide entirely.
    #[inline]
    pub fn is_affine(&self) -> bool {
        self.m[2][0] == 0.0 && self.m[2][1] == 0.0 && self.m[2][2] == 1.0
    }

    pub fn determinant(&self) -> f64 {
        let m = &self.m;
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    }

    /// Full 3x3 inverse via the adjugate. Returns identity for a singular
    /// or non-finite matrix — a degenerate transform must not produce NaNs in
    /// the inner loop.
    pub fn inverse(&self) -> Mat3 {
        let det = self.determinant();
        if !det.is_finite() || det.abs() < 1e-18 {
            return Mat3::IDENTITY;
        }
        let inv_det = 1.0 / det;
        let m = &self.m;
        let mut o = [[0.0f64; 3]; 3];
        o[0][0] = (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv_det;
        o[0][1] = (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv_det;
        o[0][2] = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv_det;
        o[1][0] = (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * inv_det;
        o[1][1] = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv_det;
        o[1][2] = (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv_det;
        o[2][0] = (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv_det;
        o[2][1] = (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv_det;
        o[2][2] = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv_det;
        if !o.iter().flatten().all(|v| v.is_finite()) {
            return Mat3::IDENTITY;
        }
        Mat3 { m: o }
    }

    /// Affine parameters in the Lucas-Kanade ordering
    /// `[1+p0, p2, p4; p1, 1+p3, p5]`.
    #[inline]
    pub fn from_lk_params(p: &[f64; 6]) -> Mat3 {
        Mat3::affine(1.0 + p[0], p[2], p[4], p[1], 1.0 + p[3], p[5])
    }
}

impl Mul for Mat3 {
    type Output = Mat3;
    // Indexed loops over a fixed 3x3: the iterator form of a matrix product is
    // strictly less readable and compiles to the same thing after unrolling.
    #[allow(clippy::needless_range_loop)]
    #[inline]
    fn mul(self, r: Mat3) -> Mat3 {
        let mut o = [[0.0f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                o[i][j] = self.m[i][0] * r.m[0][j]
                    + self.m[i][1] * r.m[1][j]
                    + self.m[i][2] * r.m[2][j];
            }
        }
        Mat3 { m: o }
    }
}

#[cfg(feature = "glam-interop")]
impl From<Mat3> for glam::DMat3 {
    fn from(v: Mat3) -> glam::DMat3 {
        // glam is column-major, ours is row-major.
        glam::DMat3::from_cols_array(&[
            v.m[0][0], v.m[1][0], v.m[2][0], v.m[0][1], v.m[1][1], v.m[2][1], v.m[0][2],
            v.m[1][2], v.m[2][2],
        ])
    }
}

/// In-place Gaussian elimination with partial pivoting for the 6x6 normal
/// equations of the affine Lucas-Kanade step. Returns `false` if singular.
// Row/column indices are the algorithm; rewriting the sweeps as iterator chains
// would obscure the pivoting.
#[allow(clippy::needless_range_loop)]
pub fn solve6(a: &mut [[f64; 6]; 6], b: &mut [f64; 6]) -> bool {
    for col in 0..6 {
        // Pivot.
        let mut piv = col;
        let mut best = a[col][col].abs();
        for row in (col + 1)..6 {
            let v = a[row][col].abs();
            if v > best {
                best = v;
                piv = row;
            }
        }
        if best < 1e-12 || !best.is_finite() {
            return false;
        }
        if piv != col {
            a.swap(piv, col);
            b.swap(piv, col);
        }
        let inv = 1.0 / a[col][col];
        for row in (col + 1)..6 {
            let f = a[row][col] * inv;
            if f == 0.0 {
                continue;
            }
            for k in col..6 {
                a[row][k] -= f * a[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    // Back-substitution.
    for col in (0..6).rev() {
        if a[col][col].abs() < 1e-12 || !a[col][col].is_finite() {
            return false;
        }
        let mut acc = b[col];
        for k in (col + 1)..6 {
            acc -= a[col][k] * b[k];
        }
        b[col] = acc / a[col][col];
    }
    b.iter().all(|v| v.is_finite())
}

#[inline]
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if edge1 <= edge0 {
        return if x < edge0 { 0.0 } else { 1.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Rec.709 luma. Used for ghost rejection and for the LK template; the choice
/// of primaries is not critical, monotonicity is.
#[inline]
pub fn luma(rgba: &[f32; 4]) -> f32 {
    0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_roundtrip() {
        let m = Mat3::similarity(
            v2(960.0, 540.0),
            std::f64::consts::FRAC_PI_4,
            1.2,
            v2(13.0, -7.0),
        );
        let inv = m.inverse();
        let p = v2(123.0, 456.0);
        let q = inv.transform_point(m.transform_point(p));
        assert!((q.x - p.x).abs() < 1e-9, "{q:?}");
        assert!((q.y - p.y).abs() < 1e-9, "{q:?}");
    }

    #[test]
    fn inverse_singular_and_nan_safe() {
        let singular = Mat3 {
            m: [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        };
        assert_eq!(singular.inverse(), Mat3::IDENTITY);

        let nan_mat = Mat3 {
            m: [[f64::NAN, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        };
        assert_eq!(nan_mat.inverse(), Mat3::IDENTITY);
    }

    #[test]
    fn rotation_is_ccw() {
        let p = Mat3::rotation(std::f64::consts::FRAC_PI_2).transform_point(v2(1.0, 0.0));
        assert!(p.x.abs() < 1e-12 && (p.y - 1.0).abs() < 1e-12);
    }

    #[test]
    fn solve6_identity() {
        let mut a = [[0.0f64; 6]; 6];
        for (i, row) in a.iter_mut().enumerate() {
            row[i] = 2.0;
        }
        let mut b = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert!(solve6(&mut a, &mut b));
        for (i, v) in b.iter().enumerate() {
            assert!((v - (i as f64 + 1.0) / 2.0).abs() < 1e-12);
        }
    }
}
