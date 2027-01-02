use std::f64::consts::{PI, TAU};

use super::MAX_CANVAS_DIM;
use crate::{
    math::{v2, Mat3, Vec2},
    ofx::OfxRectI,
    solver::{CameraPath, Lens},
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Projection {
    #[default]
    Auto,
    Planar,
    Cylindrical,
}

#[derive(Clone, Debug)]
pub struct ProjectedPlan {
    pub w: usize,
    pub h: usize,
    pub projection: Projection,
    pub scale: f64,
    pub polish: bool,
    /// Frames per second of the shot.
    pub fps: f32,
    pub meshes: Vec<Option<crate::engine::mesh::GridWarp>>,
    pub(crate) frames: Vec<Option<ProjectedFrame>>,
    pub(super) bounds: OfxRectI,
    // One ray per column for horizontal pans, per row for vertical pans.
    pub(super) rays: Vec<(f64, f64)>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ProjectedFrame {
    pub(super) rect: OfxRectI,
    pub(super) warp: Warp,
    pub(super) offset: Vec2,
    origin: Vec2,
    scale: f64,
    lens: Option<Lens>,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Warp {
    Planar {
        forward: Mat3,
        inverse: Mat3,
    },
    Cylinder {
        forward: Mat3,
        inverse: Mat3,
        /// Radius of the cylinder, and the focal length of the frame itself.
        focal: f64,
        own: f64,
        vertical: bool,
        yaw: f64,
        center: Vec2,
    },
}

/// Samples along each edge of a frame when the lens curves it.
const EDGE_STEPS: usize = 32;

fn mul_ray(m: Mat3, x: f64, y: f64, z: f64) -> [f64; 3] {
    m.m.map(|r| r[0] * x + r[1] * y + r[2] * z)
}

fn nearest_angle(angle: f64, reference: f64) -> f64 {
    reference + (angle - reference + PI).rem_euclid(TAU) - PI
}

impl Warp {
    fn forward(self, x: f64, y: f64) -> Vec2 {
        match self {
            Self::Planar { forward, .. } => forward.transform_point(v2(x, y)),
            Self::Cylinder {
                forward,
                focal,
                own,
                yaw,
                vertical,
                center,
                ..
            } => {
                let [rx, ry, rz] =
                    mul_ray(forward, (x - center.x) / own, (y - center.y) / own, 1.0);
                let along = focal * nearest_angle(rx.atan2(rz), yaw);
                let across = focal * ry / rx.hypot(rz);
                if vertical {
                    v2(across, along)
                } else {
                    v2(along, across)
                }
            }
        }
    }

    fn bounds(self, source: OfxRectI, lens: Option<Lens>) -> Option<[f64; 4]> {
        let x1 = f64::from(source.x1);
        let y1 = f64::from(source.y1);
        let x2 = f64::from(source.x2);
        let y2 = f64::from(source.y2);
        let corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)];
        // Correcting the lens curves the edges of the frame.
        let outline: Vec<_> = match lens {
            None => corners.into(),
            Some(lens) => (0..4 * EDGE_STEPS)
                .map(|i| {
                    let ((x, y), (nx, ny)) = (corners[i / EDGE_STEPS], corners[(i / EDGE_STEPS + 1) % 4]);
                    let t = (i % EDGE_STEPS) as f64 / EDGE_STEPS as f64;
                    let p = lens.straighten(v2(x + t * (nx - x), y + t * (ny - y)));
                    (p.x, p.y)
                })
                .collect(),
        };
        if let Self::Planar { forward, .. } = self {
            let depth = |&(x, y): &(f64, f64)| mul_ray(forward, x, y, 1.0)[2];
            if !(outline.iter().all(|p| depth(p) > 1e-6) || outline.iter().all(|p| depth(p) < -1e-6)) {
                return None;
            }
        }
        let mut bb = [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ];
        let mut add = |x, y| {
            let p = self.forward(x, y);
            if !(p.x.is_finite() && p.y.is_finite()) {
                return None;
            }
            bb[0] = bb[0].min(p.x);
            bb[1] = bb[1].min(p.y);
            bb[2] = bb[2].max(p.x);
            bb[3] = bb[3].max(p.y);
            Some(())
        };
        for (x, y) in outline {
            add(x, y)?;
        }
        if lens.is_some() {
            // The outline can pass just outside its samples.
            return Some([bb[0] - 1.0, bb[1] - 1.0, bb[2] + 1.0, bb[3] + 1.0]);
        }
        if let Self::Cylinder {
            forward,
            own,
            center,
            ..
        } = self
        {
            // Along each edge the rotated ray is a + t*b. The derivative of
            // ray.y / hypot(ray.x, ray.z) has a linear numerator in t.
            // Azimuth is monotone on each edge as long as it misses the poles.
            for i in 0..4 {
                let ((x, y), (nx, ny)) = (corners[i], corners[(i + 1) % 4]);
                let a = mul_ray(forward, (x - center.x) / own, (y - center.y) / own, 1.0);
                let b = mul_ray(forward, (nx - x) / own, (ny - y) / own, 0.0);
                let aa = a[0] * a[0] + a[2] * a[2];
                let ab = a[0] * b[0] + a[2] * b[2];
                let bb = b[0] * b[0] + b[2] * b[2];
                let t = (a[1] * ab - b[1] * aa) / (b[1] * ab - a[1] * bb);
                if t > 0.0 && t < 1.0 {
                    add(x + t * (nx - x), y + t * (ny - y))?;
                }
            }
        }
        Some(bb)
    }
}

impl ProjectedFrame {
    pub(super) fn to_canvas(self, x: f64, y: f64) -> Vec2 {
        let mut p = v2(x - self.offset.x, y - self.offset.y);
        if let Some(lens) = self.lens {
            p = lens.straighten(p);
        }
        let p = self.warp.forward(p.x, p.y);
        v2(
            (p.x - self.origin.x) * self.scale,
            (p.y - self.origin.y) * self.scale,
        )
    }

    #[inline]
    pub(super) fn source(self, x: usize, y: usize, rays: &[(f64, f64)]) -> Vec2 {
        let py = self.origin.y + (y as f64 + 0.5) / self.scale;
        match self.warp {
            Warp::Planar { inverse, .. } => {
                inverse.transform_point(v2(self.origin.x + (x as f64 + 0.5) / self.scale, py))
            }
            Warp::Cylinder {
                inverse,
                focal,
                own,
                vertical,
                center,
                ..
            } => {
                let (sx, sz) = rays[if vertical { y } else { x }];
                let across = if vertical {
                    self.origin.x + (x as f64 + 0.5) / self.scale
                } else {
                    py
                };
                let [a, b, c] = mul_ray(inverse, sx, across / focal, sz);
                if c <= 1e-8 {
                    return v2(f64::NAN, f64::NAN);
                }
                v2(center.x + own * a / c, center.y + own * b / c)
            }
        }
    }
}

impl ProjectedPlan {
    pub fn new(
        path: &CameraPath,
        bounds: OfxRectI,
        projection: Projection,
        budget: usize,
    ) -> Option<Self> {
        Self::with_padding(path, bounds, projection, budget, 0.0)
    }

    pub fn with_mesh_padding(
        path: &CameraPath,
        bounds: OfxRectI,
        projection: Projection,
        budget: usize,
    ) -> Option<Self> {
        Self::with_padding(path, bounds, projection, budget, 8.0)
    }

    fn with_padding(
        path: &CameraPath,
        bounds: OfxRectI,
        projection: Projection,
        budget: usize,
        padding: f64,
    ) -> Option<Self> {
        if bounds.is_empty() || budget == 0 || path.to_anchor.len() >= u32::MAX as usize {
            return None;
        }
        let can_cylinder = path.focal.is_finite()
            && path.focal > 0.0
            && path.rotations.iter().any(Option::is_some);
        let (min_pitch, max_pitch) = path.rotations.iter().flatten().fold(
            (f64::INFINITY, f64::NEG_INFINITY),
            |(lo, hi), r| {
                let pitch = r.m[1][2].atan2(r.m[0][2].hypot(r.m[2][2]));
                (lo.min(pitch), hi.max(pitch))
            },
        );
        // Orient the cylinder along the pan. A vertical shot can cross
        // the horizontal cylinder's pole even before the lens points straight up.
        let pitch_range = max_pitch - min_pitch;
        // How far the camera looks to the side and up or down. Yaw alone jumps
        // by half a turn where a vertical shot passes straight up or down.
        let most = |axis: usize| path.rotations.iter().flatten().fold(0.0_f64, |most, r| most.max(r.m[axis][2].abs()));
        let vertical = pitch_range > path.sweep || (pitch_range > PI / 3.0 && most(0) < most(1));
        let sweep = path.sweep.max(pitch_range);
        let projection = match projection {
            Projection::Auto if can_cylinder && sweep > PI / 4.0 => Projection::Cylindrical,
            Projection::Cylindrical if can_cylinder => Projection::Cylindrical,
            Projection::Cylindrical | Projection::Auto => Projection::Planar,
            other => other,
        };
        let center = v2(
            f64::from(bounds.x1) + f64::from(bounds.width()) * 0.5,
            f64::from(bounds.y1) + f64::from(bounds.height()) * 0.5,
        );
        let mut previous_yaw = 0.0;
        let frames: Vec<_> = path
            .to_anchor
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let warp = match projection {
                    Projection::Cylindrical => {
                        let mut forward = (*path.rotations.get(i)?)?;
                        let own = path.focal * path.zoom.get(i)?;
                        if vertical {
                            forward.m.swap(0, 1);
                        }
                        let yaw =
                            nearest_angle(forward.m[0][2].atan2(forward.m[2][2]), previous_yaw);
                        previous_yaw = yaw;
                        // A cylinder is singular when the camera footprint contains a pole.
                        let inverse = forward.inverse();
                        for sign in [-1.0, 1.0] {
                            let [a, b, c] = mul_ray(inverse, 0.0, sign, 0.0);
                            if c > 0.0 {
                                let x = center.x + own * a / c;
                                let y = center.y + own * b / c;
                                let v = path.lens.map_or(v2(x, y), |lens| lens.bend(v2(x, y)));
                                let (x, y) = (v.x, v.y);
                                if x >= f64::from(bounds.x1)
                                    && x <= f64::from(bounds.x2)
                                    && y >= f64::from(bounds.y1)
                                    && y <= f64::from(bounds.y2)
                                {
                                    return None;
                                }
                            }
                        }
                        Warp::Cylinder {
                            forward,
                            inverse,
                            focal: path.focal,
                            own,
                            yaw,
                            vertical,
                            center,
                        }
                    }
                    _ => {
                        let forward = (*m)?;
                        let d = forward.determinant();
                        if !d.is_finite() || d.abs() < 1e-18 {
                            return None;
                        }
                        Warp::Planar {
                            forward,
                            inverse: forward.inverse(),
                        }
                    }
                };
                let [x1, y1, x2, y2] = warp.bounds(bounds, path.lens)?;
                Some((
                    warp,
                    [x1 - padding, y1 - padding, x2 + padding, y2 + padding],
                ))
            })
            .collect();

        let [x1, y1, x2, y2] = frames.iter().flatten().fold(
            [
                f64::INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
            ],
            |a, (_, b)| {
                [
                    a[0].min(b[0]),
                    a[1].min(b[1]),
                    a[2].max(b[2]),
                    a[3].max(b[3]),
                ]
            },
        );
        let (raw_w, raw_h) = (x2 - x1, y2 - y1);
        if !raw_w.is_finite() || !raw_h.is_finite() || raw_w <= 0.0 || raw_h <= 0.0 {
            return None;
        }
        let budget = budget.min(super::PANOGIF_BUDGET_CELLS);
        let max_scale = 1.0f64
            .min(MAX_CANVAS_DIM as f64 / raw_w)
            .min(MAX_CANVAS_DIM as f64 / raw_h);
        let dims = |s: f64| {
            (
                (raw_w * s).ceil().max(1.0) as usize,
                (raw_h * s).ceil().max(1.0) as usize,
            )
        };
        let mut scale = max_scale;
        let (mut w, mut h) = dims(scale);
        if w.saturating_mul(h) > budget {
            let (mut low, mut high) = (0.0, max_scale);
            for _ in 0..56 {
                let mid = (low + high) * 0.5;
                let (a, b) = dims(mid);
                if a.saturating_mul(b) <= budget {
                    low = mid;
                } else {
                    high = mid;
                }
            }
            scale = low;
            (w, h) = dims(scale);
        }
        if scale <= 0.0 || w > MAX_CANVAS_DIM || h > MAX_CANVAS_DIM {
            return None;
        }
        let frames = frames
            .into_iter()
            .map(|frame| {
                frame.map(|(warp, bb)| ProjectedFrame {
                    warp,
                    offset: Vec2::default(),
                    origin: v2(x1, y1),
                    scale,
                    lens: path.lens,
                    rect: OfxRectI {
                        x1: ((bb[0] - x1) * scale).floor() as i32,
                        y1: ((bb[1] - y1) * scale).floor() as i32,
                        x2: (((bb[2] - x1) * scale).ceil() as i32).min(w as i32),
                        y2: (((bb[3] - y1) * scale).ceil() as i32).min(h as i32),
                    },
                })
            })
            .collect();
        let rays = if projection == Projection::Cylindrical {
            let (span, origin) = if vertical { (h, y1) } else { (w, x1) };
            (0..span)
                .map(|x| ((origin + (x as f64 + 0.5) / scale) / path.focal).sin_cos())
                .collect()
        } else {
            Vec::new()
        };
        Some(Self {
            w,
            h,
            projection,
            scale,
            polish: false,
            fps: 30.0,
            meshes: Vec::new(),
            frames,
            bounds,
            rays,
        })
    }

    #[inline]
    pub(super) fn source(
        &self,
        frame: usize,
        geometry: ProjectedFrame,
        x: usize,
        y: usize,
    ) -> Vec2 {
        let mut p = geometry.source(x, y, &self.rays);
        if let Some(lens) = geometry.lens {
            if let Some(mesh) = self.meshes.get(frame).and_then(Option::as_ref) {
                if p.x.is_finite() && p.y.is_finite() {
                    let (x, y) = mesh.correct(p.x, p.y);
                    p = v2(x, y);
                }
            }
            p = lens.bend(p);
            return v2(p.x + geometry.offset.x, p.y + geometry.offset.y);
        }
        p.x += geometry.offset.x;
        p.y += geometry.offset.y;
        if let Some(mesh) = self.meshes.get(frame).and_then(Option::as_ref) {
            if p.x.is_finite() && p.y.is_finite() {
                let (x, y) = mesh.correct(p.x, p.y);
                return v2(x, y);
            }
        }
        p
    }

    pub fn canvas_to_source(&self, frame: usize, x: usize, y: usize) -> Option<(f64, f64)> {
        if x >= self.w || y >= self.h {
            return None;
        }
        let p = self.source(frame, self.frames.get(frame).copied().flatten()?, x, y);
        (p.x.is_finite() && p.y.is_finite()).then_some((p.x, p.y))
    }

    pub fn rect(&self) -> OfxRectI {
        OfxRectI {
            x1: 0,
            y1: 0,
            x2: self.w as i32,
            y2: self.h as i32,
        }
    }

    pub fn frame_rect(&self, frame: usize) -> Option<OfxRectI> {
        self.frames.get(frame).copied().flatten().map(|g| g.rect)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bounds() -> OfxRectI {
        OfxRectI {
            x1: 0,
            y1: 0,
            x2: 200,
            y2: 100,
        }
    }

    fn yaw(angle: f64) -> Mat3 {
        let (s, c) = angle.sin_cos();
        Mat3 {
            m: [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
        }
    }

    #[test]
    fn cylindrical_plan_crosses_the_wrap_with_bounded_dimensions() {
        let mut path = CameraPath::from_affine(vec![Some(Mat3::IDENTITY); 25], (200, 100));
        path.rotations = (0..25)
            .map(|i| Some(yaw((i as f64 * 15.0).to_radians())))
            .collect();
        path.focal = 180.0;
        path.sweep = TAU;
        let plan = ProjectedPlan::new(&path, bounds(), Projection::Auto, 300_000).unwrap();
        assert_eq!(plan.projection, Projection::Cylindrical);
        assert!(plan.w > 1100 && plan.w < 1400);
        assert!(plan.h < 120);
        assert_eq!(plan.scale, 1.0);
        let mut previous = f64::NEG_INFINITY;
        for (i, geometry) in plan.frames.iter().enumerate() {
            let center = geometry.unwrap().to_canvas(100.0, 50.0);
            assert!(center.x > previous);
            previous = center.x;
            let (x, y) = plan
                .canvas_to_source(i, center.x.floor() as usize, center.y.floor() as usize)
                .unwrap();
            assert!((x - 100.0).abs() < 1.0 && (y - 50.0).abs() < 1.0);
        }
    }

    #[test]
    fn vertical_sweep_stays_continuous_across_zenith() {
        let mut path = CameraPath::from_affine(vec![Some(Mat3::IDENTITY); 9], (200, 100));
        path.focal = 180.;
        path.sweep = PI;
        for (i, rotation) in path.rotations.iter_mut().enumerate().take(9) {
            let (s, c) = (i as f64 * PI / 12.).sin_cos();
            *rotation = Some(Mat3 {
                m: [[1., 0., 0.], [0., c, s], [0., -s, c]],
            });
        }
        let plan = ProjectedPlan::new(&path, bounds(), Projection::Auto, 300_000).unwrap();
        assert!(plan.h > 450 && plan.w < 220);
        for (i, g) in plan.frames.iter().enumerate() {
            let p = g.unwrap().to_canvas(100., 50.);
            let (x, y) = plan
                .canvas_to_source(i, p.x as usize, p.y as usize)
                .unwrap();
            assert!((x - 100.).abs() < 1. && (y - 50.).abs() < 1.);
        }
    }

    #[test]
    fn a_zoomed_frame_is_drawn_to_scale() {
        let mut path = CameraPath::from_affine(vec![Some(Mat3::IDENTITY); 3], (200, 100));
        path.rotations = [0.0, 0.5, 1.0].map(|angle| Some(yaw(angle))).into();
        path.focal = 180.0;
        path.sweep = 1.0;
        path.zoom = vec![1.0, 2.0, 0.5];
        let plan = ProjectedPlan::new(&path, bounds(), Projection::Auto, 1_000_000).unwrap();
        assert_eq!(plan.projection, Projection::Cylindrical);
        for (i, zoom) in path.zoom.iter().enumerate() {
            let frame = plan.frames[i].unwrap();
            let at = |x, y| frame.to_canvas(x, y);
            assert!((at(101.0, 50.0).x - at(99.0, 50.0).x - 2.0 / zoom).abs() < 1e-3);
            for (x, y) in [(3.0, 4.0), (100.0, 50.0), (196.0, 95.0)] {
                let p = at(x, y);
                let (u, v) = plan.canvas_to_source(i, p.x as usize, p.y as usize).unwrap();
                assert!((u - x).hypot(v - y) < 1.5 * zoom, "{x} {y} -> {u} {v}");
            }
        }
    }

    #[test]
    fn a_shot_that_tilts_past_straight_down_is_drawn_along_the_tilt() {
        let mut path = CameraPath::from_affine(vec![Some(Mat3::IDENTITY); 13], (200, 100));
        path.focal = 180.0;
        // Yaw turns around where the camera passes straight down.
        path.sweep = PI;
        path.rotations = (0..13).map(|i| {
            let (s, c) = (f64::from(i) * PI / 18.0).sin_cos();
            let aside = yaw(0.55 * f64::from(i) / 12.0);
            Some(Mat3 { m: [[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]] } * aside)
        }).collect();
        let plan = ProjectedPlan::new(&path, bounds(), Projection::Auto, 1_000_000).unwrap();
        assert!(plan.h > plan.w && plan.h < 900, "{}x{}", plan.w, plan.h);
        assert!(plan.frames.iter().all(Option::is_some));
    }

    #[test]
    fn a_corrected_frame_maps_both_ways_and_stays_on_the_canvas() {
        for (k, projection) in [(-0.8, Projection::Planar), (-0.8, Projection::Cylindrical), (0.3, Projection::Cylindrical)] {
            let mut path = CameraPath::from_affine(vec![Some(Mat3::IDENTITY), Some(Mat3::translation(40.0, 6.0))], (200, 100));
            path.rotations = vec![Some(yaw(0.0)), Some(yaw(0.4))];
            path.focal = 160.0;
            path.lens = Some(Lens::new(k, (200, 100)));
            let plan = ProjectedPlan::new(&path, bounds(), projection, 300_000).unwrap();
            assert_eq!(plan.projection, projection);
            for (i, frame) in plan.frames.iter().enumerate() {
                let frame = frame.unwrap();
                for (x, y) in [(0.0, 0.0), (200.0, 0.0), (200.0, 100.0), (0.0, 100.0), (100.0, 0.0), (0.0, 50.0), (61.0, 83.0)] {
                    let p = frame.to_canvas(x, y);
                    assert!(p.x >= f64::from(frame.rect.x1) && p.x <= f64::from(frame.rect.x2), "{k} {p:?}");
                    assert!(p.y >= f64::from(frame.rect.y1) && p.y <= f64::from(frame.rect.y2), "{k} {p:?}");
                    let (u, v) = plan.canvas_to_source(i, p.x as usize, p.y as usize).unwrap();
                    assert!((u - x).hypot(v - y) < 1.5, "{k} {x} {y} -> {u} {v}");
                }
            }
        }
    }

    #[test]
    fn planar_auto_fallback_preserves_scale_and_budget() {
        let path = CameraPath::from_affine(
            vec![Some(Mat3::IDENTITY), Some(Mat3::translation(3200.0, 0.0))],
            (200, 100),
        );
        let plan = ProjectedPlan::new(&path, bounds(), Projection::Cylindrical, 5000).unwrap();
        assert_eq!(plan.projection, Projection::Planar);
        assert!(plan.w * plan.h <= 5000);
        assert!(plan.scale < 1.0);
    }
}
