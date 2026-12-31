//! MeshFlow-style residual corrections in inverse sampling coordinates.
use crate::{math::v2, solver::CameraPath};

const COLS: usize = 16;
const ROWS: usize = 9;
const STRIDE: usize = COLS + 1;
const COUNT: usize = STRIDE * (ROWS + 1);

#[derive(Clone, Debug)]
pub struct GridWarp {
    scale: [f64; 2],
    offsets: Vec<[f64; 2]>,
}

impl GridWarp {
    #[inline]
    pub fn correct(&self, x: f64, y: f64) -> (f64, f64) {
        let u = (x * self.scale[0]).clamp(0., COLS as f64);
        let v = (y * self.scale[1]).clamp(0., ROWS as f64);
        let i = (u as usize).min(COLS - 1);
        let j = (v as usize).min(ROWS - 1);
        let (a, b) = (u - i as f64, v - j as f64);
        let k = i + j * STRIDE;
        let interp = |d: usize| {
            let row = |r: usize| self.offsets[r][d] * (1. - a) + self.offsets[r + 1][d] * a;
            row(k) * (1. - b) + row(k + STRIDE) * b
        };
        (x + interp(0), y + interp(1))
    }
}

pub(super) fn fit(path: &CameraPath, size: (usize, usize)) -> Vec<Option<GridWarp>> {
    let scale = [COLS as f64 / size.0 as f64, ROWS as f64 / size.1 as f64];
    // Each derivative of the correction is bounded by 0.36. Even
    // opposing extremes at neighboring vertices keep det(J) >= 0.28.
    let limit = 8f64.min(0.18 / scale[0].max(scale[1]));
    let mut result: Vec<Option<GridWarp>> = vec![None];
    for n in 1..path.to_anchor.len() {
        let (Some(prev), Some(now)) = (path.to_anchor[n - 1], path.to_anchor[n]) else {
            result.push(None);
            continue;
        };
        let warp = now.inverse() * prev;
        let mut bins = vec![Vec::new(); COUNT];
        for &(x, y, px, py) in &path.motion[n] {
            let p = warp.transform_point(v2(px as f64, py as f64));
            let d = [x as f64 - p.x, y as f64 - p.y];
            if d.iter().any(|v| !v.is_finite() || v.abs() > 8.) {
                continue;
            }
            let i = (p.x * scale[0]).clamp(0., (COLS - 1) as f64) as usize;
            let j = (p.y * scale[1]).clamp(0., (ROWS - 1) as f64) as usize;
            let k = i + j * STRIDE;
            for index in [k, k + 1, k + STRIDE, k + STRIDE + 1] {
                bins[index].push(d);
            }
        }
        if bins.iter().all(Vec::is_empty) {
            result.push(None);
            continue;
        }
        let mut offsets = vec![[0.; 2]; COUNT];
        for (k, bin) in bins.iter_mut().enumerate() {
            for d in 0..2 {
                let mid = bin.len() / 2;
                let value = if mid > 0 {
                    bin.select_nth_unstable_by(mid, |a, b| a[d].total_cmp(&b[d]))
                        .1[d]
                } else {
                    0.
                };
                let prior = result[n - 1].as_ref().map_or(0., |g| g.offsets[k][d]);
                offsets[k][d] = (0.8 * prior + value).clamp(-limit, limit);
            }
        }
        // Two Laplacian passes propagate support into empty cells.
        for _ in 0..2 {
            let old = offsets.clone();
            for (k, out) in offsets.iter_mut().enumerate() {
                let (x, y) = (k % STRIDE, k / STRIDE);
                for d in 0..2 {
                    let neighbors = [
                        k - usize::from(x > 0),
                        k + usize::from(x < COLS),
                        k - STRIDE * usize::from(y > 0),
                        k + STRIDE * usize::from(y < ROWS),
                    ];
                    out[d] =
                        0.5 * old[k][d] + 0.125 * neighbors.iter().map(|&i| old[i][d]).sum::<f64>();
                }
            }
        }
        result.push(Some(GridWarp { scale, offsets }));
    }
    result
}

#[test]
fn local_correction_dies_off_away_from_support() {
    use crate::math::Mat3;
    let mut path = CameraPath::from_affine(vec![Some(Mat3::IDENTITY); 2], (640, 360));
    path.motion[1] = vec![(81., 80., 80., 80.); 4];
    let grids = fit(&path, (640, 360));
    let grid = grids[1].as_ref().unwrap();
    assert!(grid.correct(80., 80.).0 > 80.5);
    assert_eq!(grid.correct(600., 300.), (600., 300.));
}
