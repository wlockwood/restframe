//! Shared zero-mean, unit-norm inverse-compositional translation patches.

use crate::engine::pipeline::TrackFrame;
use crate::motion::{Level, Pyramid};

pub(super) type Point = [f32; 2];

pub(super) fn build(pyramid: &mut Pyramid, frame: &TrackFrame, levels: usize) {
    pyramid.build_luma8(
        &frame.luma,
        frame.width as usize,
        frame.height as usize,
        frame.width.max(frame.height) as usize,
        levels,
    );
}

pub(super) fn distance_sq(a: Point, b: Point) -> f32 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)
}

/// Shi–Tomasi minimum eigenvalue, with a five-pixel integration window.
pub(super) fn texture(level: &Level) -> Vec<f32> {
    let (w, h) = (level.w, level.h);
    let stride = w + 1;
    let mut integral = vec![[0.0f64; 3]; stride * (h + 1)];
    for y in 1..h.saturating_sub(1) {
        let mut sum = [0.0; 3];
        for x in 1..w.saturating_sub(1) {
            let i = y * w + x;
            let dx = (level.img[i + 1] - level.img[i - 1]) as f64 * 0.5;
            let dy = (level.img[i + w] - level.img[i - w]) as f64 * 0.5;
            for (k, value) in [dx * dx, dx * dy, dy * dy].into_iter().enumerate() {
                sum[k] += value;
                integral[(y + 1) * stride + x + 1][k] = integral[y * stride + x + 1][k] + sum[k];
            }
        }
    }

    let mut result = vec![0.0; w * h];
    for y in 3..h.saturating_sub(3) {
        for x in 3..w.saturating_sub(3) {
            let a = integral[(y - 2) * stride + x - 2];
            let b = integral[(y - 2) * stride + x + 3];
            let c = integral[(y + 3) * stride + x - 2];
            let d = integral[(y + 3) * stride + x + 3];
            let [xx, xy, yy] = std::array::from_fn(|i| (a[i] + d[i] - b[i] - c[i]) / 25.0);
            result[y * w + x] = ((xx + yy - (xx - yy).hypot(2.0 * xy)) * 0.5) as f32;
        }
    }
    result
}

const MAX_PIXELS: usize = 15 * 15;

#[derive(Clone, Copy)]
struct Sampling {
    index: usize,
    u: f32,
    v: f32,
}

impl Sampling {
    fn new(level: &Level, center: Point, side: usize, margin: usize) -> Option<Self> {
        let half_extent = (side - 1) as f32 * 0.5;
        // Continuous coordinates have pixel centers at 0.5, 1.5, etc.
        let x = center[0] - half_extent - 0.5;
        let y = center[1] - half_extent - 0.5;
        if !(x >= margin as f32
            && y >= margin as f32
            && x + ((side + margin) as f32) < level.w as f32
            && y + ((side + margin) as f32) < level.h as f32)
        {
            return None;
        }
        let ix = x as usize;
        let iy = y as usize;
        Some(Self {
            index: iy * level.w + ix,
            u: x - ix as f32,
            v: y - iy as f32,
        })
    }

    #[inline]
    fn sample(self, image: &[f32], stride: usize, i: usize) -> f32 {
        let a = image[i];
        let b = image[i + 1];
        let c = image[i + stride];
        let d = image[i + stride + 1];
        let top = a + (b - a) * self.u;
        let bottom = c + (d - c) * self.u;
        top + (bottom - top) * self.v
    }
}

fn normalize(values: &mut [f32]) -> Option<f32> {
    let mean = values.iter().sum::<f32>() / values.len() as f32;
    let mut norm_sq = 0.0;
    for v in values.iter_mut() {
        *v -= mean;
        norm_sq += *v * *v;
    }
    if norm_sq < values.len() as f32 * 1e-5 {
        return None;
    }
    let inv_norm = norm_sq.sqrt().recip();
    for v in values {
        *v *= inv_norm;
    }
    Some(inv_norm)
}

pub(super) struct Template {
    side: usize,
    intensity: [f32; MAX_PIXELS],
    derivative_x: [f32; MAX_PIXELS],
    derivative_y: [f32; MAX_PIXELS],
    inverse_hessian: [f32; 3],
}

impl Template {
    pub(super) fn new(level: &Level, center: Point, side: usize) -> Option<Self> {
        let sampling = Sampling::new(level, center, side, 1)?;
        let mut intensity = [0.0; MAX_PIXELS];
        let mut derivative_x = [0.0; MAX_PIXELS];
        let mut derivative_y = [0.0; MAX_PIXELS];
        for row in 0..side {
            for col in 0..side {
                let i = sampling.index + row * level.w + col;
                let j = row * side + col;
                let s = |index| sampling.sample(&level.img, level.w, index);
                intensity[j] = s(i);
                derivative_x[j] = (s(i + 1) - s(i - 1)) * 0.5;
                derivative_y[j] = (s(i + level.w) - s(i - level.w)) * 0.5;
            }
        }

        let n = side * side;
        let inv_norm = normalize(&mut intensity[..n])?;
        // Differentiate the zero-mean, unit-norm template. The derivative is
        // orthogonal both to a constant offset and to an intensity rescaling.
        for derivative in [&mut derivative_x[..n], &mut derivative_y[..n]] {
            let mean = derivative.iter().sum::<f32>() / n as f32;
            let projection: f32 = intensity[..n]
                .iter()
                .zip(derivative.iter())
                .map(|(a, b)| a * b)
                .sum();
            for (gradient, value) in derivative.iter_mut().zip(&intensity[..n]) {
                *gradient = (*gradient - mean - *value * projection) * inv_norm;
            }
        }

        let mut xx = 0.0;
        let mut xy = 0.0;
        let mut yy = 0.0;
        for (&gx, &gy) in derivative_x[..n].iter().zip(&derivative_y[..n]) {
            xx += gx * gx;
            xy += gx * gy;
            yy += gy * gy;
        }
        let determinant = xx * yy - xy * xy;
        if determinant <= 1e-8 || determinant <= (xx + yy).powi(2) * 0.002 {
            return None;
        }
        Some(Self {
            side,
            intensity,
            derivative_x,
            derivative_y,
            inverse_hessian: [yy / determinant, -xy / determinant, xx / determinant],
        })
    }

    fn sample(&self, level: &Level, center: Point, values: &mut [f32]) -> Option<f32> {
        let sampling = Sampling::new(level, center, self.side, 0)?;
        for (row, values) in values.chunks_exact_mut(self.side).enumerate() {
            let offset = sampling.index + row * level.w;
            for (col, value) in values.iter_mut().enumerate() {
                *value = sampling.sample(&level.img, level.w, offset + col);
            }
        }
        normalize(values)?;
        Some(
            self.intensity
                .iter()
                .zip(values.iter())
                .map(|(a, b)| a * b)
                .sum(),
        )
    }

    pub(super) fn correlation(&self, level: &Level, center: Point) -> Option<f32> {
        self.sample(
            level,
            center,
            &mut [0.0; MAX_PIXELS][..self.side * self.side],
        )
    }

    pub(super) fn align(
        &self,
        level: &Level,
        mut center: Point,
        iterations: usize,
    ) -> Option<(Point, f32)> {
        let mut values = [0.0; MAX_PIXELS];
        let n = self.side * self.side;
        let mut best = (center, f32::NEG_INFINITY);
        for _ in 0..=iterations {
            let Some(correlation) = self.sample(level, center, &mut values[..n]) else {
                break;
            };
            if correlation < best.1 - 0.0001 {
                break;
            }
            if correlation > best.1 {
                best = (center, correlation);
            }
            let mut x = 0.0;
            let mut y = 0.0;
            for (i, value) in values[..n].iter().enumerate() {
                let residual = value - self.intensity[i];
                x += self.derivative_x[i] * residual;
                y += self.derivative_y[i] * residual;
            }
            let [xx, xy, yy] = self.inverse_hessian;
            let dx = (xx * x + xy * y).clamp(-2.0, 2.0);
            let dy = (xy * x + yy * y).clamp(-2.0, 2.0);
            if dx * dx + dy * dy < 0.000025 {
                break;
            }
            center[0] -= dx;
            center[1] -= dy;
        }
        best.1.is_finite().then_some(best)
    }
}

#[cfg(test)]
pub(super) fn test_frame(dx: f32, dy: f32, gain: f32, bias: f32) -> TrackFrame {
    warped_test_frame(|x, y| (x - dx, y - dy), gain, bias)
}
#[cfg(test)]
pub(super) fn warped_test_frame(
    warp: impl Fn(f32, f32) -> (f32, f32),
    gain: f32,
    bias: f32,
) -> TrackFrame {
    let (width, height) = (192, 144);
    let mut luma = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let (x, y) = warp(x as f32, y as f32);
            let a = (0.049 * x + 0.093 * y + (0.17 * x).sin()).sin();
            let b = (0.118 * x - 0.16 * y + (0.21 * y).sin()).cos();
            let c = (0.43 * x + 0.07 * y + (0.07 * y).cos()).cos();
            let d = (0.17 * x + 0.46 * y + (0.12 * x).sin()).sin();
            let signal = 0.48 + 0.13 * a + 0.14 * b + 0.10 * c + 0.095 * d;
            luma.push(((signal * gain + bias).clamp(0.0, 1.0) * 255.0).round() as u8);
        }
    }
    TrackFrame {
        width,
        height,
        luma,
        scale: 1.0,
    }
}
