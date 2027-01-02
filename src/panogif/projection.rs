use std::f64::consts::{PI, TAU};

mod flatten;
use flatten::Profile;
mod structure;
pub use structure::StructureGuide;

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
    Stacked360,
    LittlePlanet,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout360 {
    /// Wrap 360°+ cylindrical panoramas modulo 360° instead of unrolling multiple laps.
    pub wrap_360: bool,
    /// Break/rotation azimuth in degrees (0..360). `None` chooses automatically.
    pub seam_degrees: Option<i16>,
    /// Rows for `Stacked360`: 0 = Auto (target balanced aspect, typically 2), or 2..=4.
    pub stack_rows: u8,
    /// Horizontal overlap between adjacent stacked rows (% of a row span, 0..=25).
    pub stack_overlap_pct: u8,
    /// Mirror alternating rows horizontally for continuous snake flow.
    pub stack_mirror: bool,
    /// Separator bar thickness in pixels between stacked rows (0..=32).
    pub stack_separator_px: u8,
    /// Strength of the shared vertical correction around a horizontal panorama.
    pub straighten_pct: u8,
    /// Use repeated straight edges to guide the shared vertical correction.
    pub structure_aware: bool,
    /// Maximum combined loss from the top and bottom of a row.
    pub trim_edges_pct: u8,
}

impl Default for Layout360 {
    fn default() -> Self {
        Self {
            wrap_360: true,
            seam_degrees: None,
            stack_rows: 0,
            stack_overlap_pct: 10,
            stack_mirror: false,
            stack_separator_px: 8,
            straighten_pct: 0,
            structure_aware: false,
            trim_edges_pct: 0,
        }
    }
}

/// Up to 4 non-overlapping rectangles describing a frame's footprint on the canvas
/// (1 normally, 2 when wrapping across a 360° seam, up to 4 across stacked rows).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameRects {
    items: [OfxRectI; 4],
    len: u8,
}

impl FrameRects {
    pub fn single(r: OfxRectI) -> Self {
        let mut out = Self::default();
        if !r.is_empty() {
            out.push(r);
        }
        out
    }

    pub fn push(&mut self, r: OfxRectI) {
        if !r.is_empty() && (self.len as usize) < self.items.len() {
            self.items[self.len as usize] = r;
            self.len += 1;
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[OfxRectI] {
        &self.items[..self.len as usize]
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn contains(&self, x: usize, y: usize) -> bool {
        let (x, y) = (x as i32, y as i32);
        self.as_slice()
            .iter()
            .any(|r| x >= r.x1 && x < r.x2 && y >= r.y1 && y < r.y2)
    }

    #[inline]
    pub fn intersects(&self, other: OfxRectI) -> bool {
        self.as_slice().iter().any(|r| !r.intersect(&other).is_empty())
    }

    pub fn union(&self) -> Option<OfxRectI> {
        let mut iter = self.as_slice().iter();
        let first = *iter.next()?;
        Some(iter.fold(first, |a, b| OfxRectI {
            x1: a.x1.min(b.x1),
            y1: a.y1.min(b.y1),
            x2: a.x2.max(b.x2),
            y2: a.y2.max(b.y2),
        }))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StackLayout {
    pub rows: usize,
    pub row_h: usize,
    pub sep: usize,
    pub seam_rad: f64,
    pub step: f64,
    pub pad: f64,
    pub mirror: bool,
}

impl StackLayout {
    #[inline]
    pub fn stride(&self) -> usize {
        self.row_h + self.sep
    }

    #[inline]
    pub fn row_angle(&self) -> f64 {
        self.step + 2.0 * self.pad
    }

    #[inline]
    pub fn is_separator_row(&self, y: usize) -> bool {
        let stride = self.stride();
        let r = y / stride;
        let local_y = y % stride;
        r < self.rows && local_y >= self.row_h
    }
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
    pub wrapped_360: bool,
    pub seam_degrees: f64,
    pub stack: Option<StackLayout>,
    pub meshes: Vec<Option<crate::engine::mesh::GridWarp>>,
    pub(crate) frames: Vec<Option<ProjectedFrame>>,
    pub(super) bounds: OfxRectI,
    // One ray per column for horizontal pans, per row for vertical pans,
    // or `rows * w` entries for `Stacked360`.
    // Sine, cosine and the vertical displacement in unscaled panorama pixels.
    rays: Vec<(f64, f64, f64)>,
    profile: Profile,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ProjectedFrame {
    pub(crate) rects: FrameRects,
    pub(super) warp: Warp,
    pub(super) offset: Vec2,
    origin: Vec2,
    scale: f64,
    lens: Option<Lens>,
    wrap_w: f64,
    stack: Option<StackLayout>,
    canvas_w: usize,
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
    LittlePlanet {
        forward: Mat3,
        inverse: Mat3,
        radius: f64,
        own: f64,
        center: Vec2,
        max_r: f64,
    },
}

/// Samples along each edge of a frame when the lens curves it.
const EDGE_STEPS: usize = 32;
/// Maximum stereographic radius before zenith cutoff (`tan(145° / 2)`).
const PLANET_MAX_R: f64 = 3.17;

fn mul_ray(m: Mat3, x: f64, y: f64, z: f64) -> [f64; 3] {
    m.m.map(|r| r[0] * x + r[1] * y + r[2] * z)
}

fn nearest_angle(angle: f64, reference: f64) -> f64 {
    reference + (angle - reference + PI).rem_euclid(TAU) - PI
}

fn yaw_matrix(angle: f64) -> Mat3 {
    let (s, c) = angle.sin_cos();
    Mat3 {
        m: [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
    }
}

/// Choose an automatic break azimuth in `[0, TAU)` minimizing dwell time,
/// outlier/subject activity, and downward close-up pitch across `rows` evenly
/// spaced cuts.
fn auto_seam_rad(
    rotations: &[Option<Mat3>],
    path: &CameraPath,
    bounds: OfxRectI,
    mattes: &[Option<super::ForegroundMask>],
    rows: usize,
) -> f64 {
    const BINS: usize = 72;
    let rows = rows.max(1);
    let mut raw = [0.0f64; BINS];
    for (i, r) in rotations.iter().enumerate() {
        let Some(r) = r else { continue };
        let yaw = r.m[0][2].atan2(r.m[2][2]).rem_euclid(TAU);
        let pitch_down = r.m[1][2]
            .atan2(r.m[0][2].hypot(r.m[2][2]))
            .max(0.0);
        // Vote where the silhouette actually lands, including off-axis
        // subjects. Sample the motion matte between cached ML observations.
        let motion;
        let mask = if let Some(matte) = mattes.get(i).and_then(Option::as_ref) {
            Some(matte)
        } else {
            motion = super::ForegroundMask::motion(bounds, &path.inliers[i], &path.outliers[i]);
            motion.as_ref()
        };
        if let Some(mask) = mask {
            let (w,h) = (f64::from(bounds.width()), f64::from(bounds.height()));
            for j in 0..16 {
                for k in 0..32 {
                    let x = (k as f64 + 0.5) * w / 32.;
                    let y = (j as f64 + 0.5) * h / 16.;
                    let alpha = mask.at(v2(x + bounds.x1 as f64, y + bounds.y1 as f64), bounds);
                    if alpha < 0.25 {continue;}
                    let p = v2(x - w * 0.5, y - h * 0.5);
                    let p = path.lens.map_or(p, |lens| lens.straighten(p));
                    let [rx,_,rz] = mul_ray(*r,p.x,p.y,path.focal * path.zoom[i]);
                    let b = (rx.atan2(rz).rem_euclid(TAU) * BINS as f64 / TAU) as usize % BINS;
                    raw[b] += f64::from(alpha) / 4.;
                }
            }
        }
        let bin = ((yaw / TAU) * BINS as f64).floor() as usize % BINS;
        raw[bin] += 1.0 + 2.0 * pitch_down;
    }
    let kernel = [1.0, 2.0, 3.0, 2.0, 1.0];
    let mut smooth = [0.0f64; BINS];
    for b in 0..BINS {
        let mut s = 0.0;
        for (k, &w) in kernel.iter().enumerate() {
            let idx = (b + k + BINS - 2) % BINS;
            s += raw[idx] * w;
        }
        smooth[b] = s;
    }
    let mut best_b = 0;
    let mut best_cost = f64::INFINITY;
    for b in 0..BINS {
        let cost: f64 = (0..rows)
            .map(|k| smooth[(b + k * BINS / rows) % BINS])
            .sum();
        if cost < best_cost {
            best_cost = cost;
            best_b = b;
        }
    }
    (best_b as f64 + 0.5) * TAU / BINS as f64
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
            Self::LittlePlanet {
                forward,
                radius,
                own,
                center,
                max_r,
                ..
            } => {
                let [rx, ry, rz] =
                    mul_ray(forward, (x - center.x) / own, (y - center.y) / own, 1.0);
                let len = (rx * rx + ry * ry + rz * rz).sqrt();
                if !len.is_finite() || len < 1e-12 {
                    return v2(f64::NAN, f64::NAN);
                }
                let (nx, ny, nz) = (rx / len, ry / len, rz / len);
                let denom = 1.0 + ny;
                if denom <= 1e-6 {
                    return v2(f64::NAN, f64::NAN);
                }
                let u = nx / denom;
                let v = -nz / denom;
                if u * u + v * v > max_r * max_r {
                    return v2(f64::NAN, f64::NAN);
                }
                v2(radius * u, radius * v)
            }
        }
    }

    fn bounds(self, source: OfxRectI, lens: Option<Lens>) -> Option<[f64; 4]> {
        let x1 = f64::from(source.x1);
        let y1 = f64::from(source.y1);
        let x2 = f64::from(source.x2);
        let y2 = f64::from(source.y2);
        let corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)];
        // Correcting the lens or stereographic projection curves frame edges.
        let dense = lens.is_some() || matches!(self, Self::LittlePlanet { .. });
        let outline: Vec<_> = if !dense {
            corners.into()
        } else {
            (0..4 * EDGE_STEPS)
                .map(|i| {
                    let ((x, y), (nx, ny)) =
                        (corners[i / EDGE_STEPS], corners[(i / EDGE_STEPS + 1) % 4]);
                    let t = (i % EDGE_STEPS) as f64 / EDGE_STEPS as f64;
                    let p = v2(x + t * (nx - x), y + t * (ny - y));
                    let p = lens.map_or(p, |l| l.straighten(p));
                    (p.x, p.y)
                })
                .collect()
        };
        if let Self::Planar { forward, .. } = self {
            let depth = |&(x, y): &(f64, f64)| mul_ray(forward, x, y, 1.0)[2];
            if !(outline.iter().all(|p| depth(p) > 1e-6)
                || outline.iter().all(|p| depth(p) < -1e-6))
            {
                return None;
            }
        }
        let mut bb = [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ];
        let mut any = false;
        let mut add = |x, y| {
            let p = self.forward(x, y);
            if !(p.x.is_finite() && p.y.is_finite()) {
                return false;
            }
            bb[0] = bb[0].min(p.x);
            bb[1] = bb[1].min(p.y);
            bb[2] = bb[2].max(p.x);
            bb[3] = bb[3].max(p.y);
            any = true;
            true
        };
        if matches!(self, Self::LittlePlanet { .. }) {
            for (x, y) in outline {
                add(x, y);
            }
            if !any {
                return None;
            }
            return Some([bb[0] - 1.0, bb[1] - 1.0, bb[2] + 1.0, bb[3] + 1.0]);
        }
        for (x, y) in outline {
            if !add(x, y) {
                return None;
            }
        }
        if lens.is_some() {
            return Some([bb[0] - 1.0, bb[1] - 1.0, bb[2] + 1.0, bb[3] + 1.0]);
        }
        if let Self::Cylinder {
            forward,
            own,
            center,
            ..
        } = self
        {
            for i in 0..4 {
                let ((x, y), (nx, ny)) = (corners[i], corners[(i + 1) % 4]);
                let a = mul_ray(forward, (x - center.x) / own, (y - center.y) / own, 1.0);
                let b = mul_ray(forward, (nx - x) / own, (ny - y) / own, 0.0);
                let aa = a[0] * a[0] + a[2] * a[2];
                let ab = a[0] * b[0] + a[2] * b[2];
                let bb_v = b[0] * b[0] + b[2] * b[2];
                let t = (a[1] * ab - b[1] * aa) / (b[1] * ab - a[1] * bb_v);
                if t > 0.0 && t < 1.0 && !add(x + t * (nx - x), y + t * (ny - y)) {
                    return None;
                }
            }
        }
        Some(bb)
    }
}

impl ProjectedFrame {
    pub(super) fn to_canvas(self, plan: &ProjectedPlan, x: f64, y: f64) -> Vec2 {
        let mut p = v2(x - self.offset.x, y - self.offset.y);
        if let Some(lens) = self.lens {
            p = lens.straighten(p);
        }
        let mut p = self.warp.forward(p.x, p.y);
        if let Warp::Cylinder { focal, vertical: false, .. } = self.warp {
            p.y -= plan.profile.at(p.x / focal);
        }
        if let (Some(stack), Warp::Cylinder { focal, .. }) = (self.stack, self.warp) {
            let theta = p.x / focal;
            let rel = (theta - stack.seam_rad).rem_euclid(TAU);
            let r = ((rel / stack.step).floor() as usize).min(stack.rows - 1);
            let u = (rel - r as f64 * stack.step + stack.pad) / stack.row_angle();
            let u_eff = if stack.mirror && r % 2 == 1 { 1.0 - u } else { u };
            let cx = u_eff * self.canvas_w as f64;
            let cy = (r * stack.stride()) as f64 + (p.y - self.origin.y) * self.scale;
            return v2(cx, cy);
        }
        let mut px = p.x - self.origin.x;
        if self.wrap_w > 0.0 {
            px = px.rem_euclid(self.wrap_w);
        }
        v2(px * self.scale, (p.y - self.origin.y) * self.scale)
    }

    #[inline]
    fn source(self, x: usize, y: usize, rays: &[(f64, f64, f64)]) -> Vec2 {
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
                let (sx, sz, across) = if let Some(stack) = self.stack {
                    let stride = stack.stride();
                    let r = y / stride;
                    let local_y = y % stride;
                    if r >= stack.rows || local_y >= stack.row_h {
                        return v2(f64::NAN, f64::NAN);
                    }
                    let (sx, sz, shift) = rays[r * self.canvas_w + x];
                    (sx, sz, self.origin.y + (local_y as f64 + 0.5) / self.scale + shift)
                } else {
                    let (sx, sz, shift) = rays[if vertical { y } else { x }];
                    let across = if vertical {
                        self.origin.x + (x as f64 + 0.5) / self.scale
                    } else {
                        py + shift
                    };
                    (sx, sz, across)
                };
                let [a, b, c] = mul_ray(inverse, sx, across / focal, sz);
                if c <= 1e-8 {
                    return v2(f64::NAN, f64::NAN);
                }
                v2(center.x + own * a / c, center.y + own * b / c)
            }
            Warp::LittlePlanet {
                inverse,
                radius,
                own,
                center,
                max_r,
                ..
            } => {
                let u = (self.origin.x + (x as f64 + 0.5) / self.scale) / radius;
                let v = -py / radius;
                let r2 = u * u + v * v;
                if r2 > max_r * max_r {
                    return v2(f64::NAN, f64::NAN);
                }
                let inv_d = 1.0 / (1.0 + r2);
                let [a, b, c] = mul_ray(
                    inverse,
                    2.0 * u * inv_d,
                    (1.0 - r2) * inv_d,
                    2.0 * v * inv_d,
                );
                if c <= 1e-8 {
                    return v2(f64::NAN, f64::NAN);
                }
                v2(center.x + own * a / c, center.y + own * b / c)
            }
        }
    }
}

fn fit_scale(raw_w: f64, raw_h: f64, budget: usize, max_h: usize) -> Option<(f64, usize, usize)> {
    if !raw_w.is_finite() || !raw_h.is_finite() || raw_w <= 0.0 || raw_h <= 0.0 {
        return None;
    }
    let budget = budget.min(super::PANOGIF_BUDGET_CELLS);
    let max_scale = 1.0f64
        .min(MAX_CANVAS_DIM as f64 / raw_w)
        .min(max_h as f64 / raw_h);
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
    if scale <= 0.0 || w > MAX_CANVAS_DIM || h > max_h {
        return None;
    }
    Some((scale, w, h))
}

impl ProjectedPlan {
    pub fn new(
        path: &CameraPath,
        bounds: OfxRectI,
        projection: Projection,
        budget: usize,
    ) -> Option<Self> {
        Self::new_with_layout(path, bounds, projection, Layout360::default(), budget)
    }

    pub fn new_with_layout(
        path: &CameraPath,
        bounds: OfxRectI,
        projection: Projection,
        layout: Layout360,
        budget: usize,
    ) -> Option<Self> {
        Self::with_padding(path, bounds, projection, layout, budget, 0.0, &[], None)
    }

    pub fn with_mesh_padding(
        path: &CameraPath,
        bounds: OfxRectI,
        projection: Projection,
        budget: usize,
    ) -> Option<Self> {
        Self::with_padding(
            path,
            bounds,
            projection,
            Layout360::default(),
            budget,
            8.0,
            &[],
            None,
        )
    }

    pub fn with_mesh_padding_layout(
        path: &CameraPath,
        bounds: OfxRectI,
        projection: Projection,
        layout: Layout360,
        budget: usize,
    ) -> Option<Self> {
        Self::with_padding(path, bounds, projection, layout, budget, 8.0, &[], None)
    }

    /// Supply image evidence from the same camera path for seam selection and
    /// structure-aware straightening. Without a guide the outline is used.
    #[allow(clippy::too_many_arguments)]
    pub fn with_padding(
        path: &CameraPath,
        bounds: OfxRectI,
        projection: Projection,
        layout: Layout360,
        budget: usize,
        padding: f64,
        mattes: &[Option<super::ForegroundMask>],
        guide: Option<&StructureGuide>,
    ) -> Option<Self> {
        if !padding.is_finite() || padding < 0.0 || bounds.is_empty() || budget == 0 || path.to_anchor.len() >= u32::MAX as usize {
            return None;
        }
        let can_cylinder = path.focal.is_finite()
            && path.focal > 0.0
            && path.rotations.iter().any(Option::is_some);
        let level = path.level.unwrap_or(Mat3::IDENTITY);
        let leveled_rotations: Vec<Option<Mat3>> = path
            .rotations
            .iter()
            .map(|r| r.map(|m| level * m))
            .collect();
        let (min_pitch, max_pitch) = leveled_rotations.iter().flatten().fold(
            (f64::INFINITY, f64::NEG_INFINITY),
            |(lo, hi), r| {
                let pitch = r.m[1][2].atan2(r.m[0][2].hypot(r.m[2][2]));
                (lo.min(pitch), hi.max(pitch))
            },
        );
        let pitch_range = max_pitch - min_pitch;
        let most = |axis: usize| {
            leveled_rotations
                .iter()
                .flatten()
                .fold(0.0_f64, |most, r| most.max(r.m[axis][2].abs()))
        };
        let vertical = pitch_range > path.sweep || (pitch_range > PI / 3.0 && most(0) < most(1));
        let sweep = path.sweep.max(pitch_range);
        // An explicit cylinder or stack is a manual override. Auto must
        // establish that the two views agree before folding them together.
        let allow_wrap = projection != Projection::Auto || path.closure.verified();
        let projection = match projection {
            Projection::Auto if can_cylinder && sweep > PI / 4.0 => Projection::Cylindrical,
            Projection::Cylindrical if can_cylinder => Projection::Cylindrical,
            Projection::Stacked360 if can_cylinder && !vertical && path.sweep >= 330_f64.to_radians() => {
                Projection::Stacked360
            }
            Projection::Stacked360 if can_cylinder => Projection::Cylindrical,
            Projection::LittlePlanet if can_cylinder => Projection::LittlePlanet,
            Projection::Cylindrical
            | Projection::Stacked360
            | Projection::LittlePlanet
            | Projection::Auto => Projection::Planar,
            Projection::Planar => Projection::Planar,
        };
        let is_full_circle = can_cylinder && !vertical && path.sweep >= 330_f64.to_radians();
        let wrapped_360 =
            projection == Projection::Cylindrical && is_full_circle && layout.wrap_360 && allow_wrap;
        // Stacked rows choose their seam after the common crop determines the row count.
        let seam_rad = if wrapped_360 || projection == Projection::Stacked360 || projection == Projection::LittlePlanet {
            match layout.seam_degrees {
                Some(deg) => f64::from(deg).rem_euclid(360.0).to_radians(),
                None if projection == Projection::Stacked360 => 0.0,
                None => auto_seam_rad(&leveled_rotations, path, bounds, mattes, 1),
            }
        } else {
            0.0
        };
        let center = v2(
            f64::from(bounds.x1) + f64::from(bounds.width()) * 0.5,
            f64::from(bounds.y1) + f64::from(bounds.height()) * 0.5,
        );
        let seam_rot = yaw_matrix(-seam_rad);
        let planet_radius = path.focal * 0.60;
        let mut previous_yaw = 0.0;
        let mut raw_frames: Vec<_> = path
            .to_anchor
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let warp = match projection {
                    Projection::Cylindrical | Projection::Stacked360 => {
                        let mut forward = (*leveled_rotations.get(i)?)?;
                        let own = path.focal * path.zoom.get(i)?;
                        if vertical {
                            forward.m.swap(0, 1);
                        }
                        let raw_yaw = forward.m[0][2].atan2(forward.m[2][2]);
                        let yaw = if wrapped_360 || projection == Projection::Stacked360 {
                            nearest_angle(raw_yaw, seam_rad + PI)
                        } else {
                            let y = nearest_angle(raw_yaw, previous_yaw);
                            previous_yaw = y;
                            y
                        };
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
                    Projection::LittlePlanet => {
                        let forward = seam_rot * (*leveled_rotations.get(i)?)?;
                        let own = path.focal * path.zoom.get(i)?;
                        Warp::LittlePlanet {
                            forward,
                            inverse: forward.inverse(),
                            radius: planet_radius,
                            own,
                            center,
                            max_r: PLANET_MAX_R,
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

        let profile = if is_full_circle && matches!(projection, Projection::Stacked360 | Projection::Cylindrical) {
            Profile::fit(&mut raw_frames, bounds, path.lens, path.focal, layout, guide)
        } else {
            Profile::default()
        };
        let [mut x1, y1, mut x2, y2] = raw_frames.iter().flatten().fold(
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
        if !(x1.is_finite() && y1.is_finite() && x2.is_finite() && y2.is_finite()) {
            return None;
        }
        let (mut out_y1, mut out_y2) = profile.crop(y1, y2, layout.trim_edges_pct);
        if projection == Projection::LittlePlanet && is_full_circle {
            let half = x1.abs().max(x2.abs()).max(y1.abs()).max(y2.abs());
            x1 = -half;
            x2 = half;
            out_y1 = -half;
            out_y2 = half;
        }

        if projection == Projection::Stacked360 {
            let row_raw_h = (out_y2 - out_y1).max(1.0);
            let rows = if layout.stack_rows >= 2 {
                layout.stack_rows.clamp(2, 4) as usize
            } else {
                ((TAU * path.focal / row_raw_h) / 1.8)
                    .sqrt()
                    .round()
                    .clamp(2.0, 4.0) as usize
            };
            let seam_rad = if layout.seam_degrees.is_none() {
                auto_seam_rad(&leveled_rotations, path, bounds, mattes, rows)
            } else {
                seam_rad
            };
            let overlap_frac = f64::from(layout.stack_overlap_pct.min(25)) / 100.0;
            let step = TAU / rows as f64;
            let pad = step * overlap_frac * 0.5;
            let row_angle = step + 2.0 * pad;
            let raw_w = row_angle * path.focal;
            let sep = layout.stack_separator_px.min(32) as usize;
            let sep_total = (rows - 1) * sep;
            let max_row_h_budget = MAX_CANVAS_DIM.saturating_sub(sep_total) / rows;
            let (mut scale, mut w, mut row_h) = fit_scale(raw_w, row_raw_h, budget, max_row_h_budget)?;
            // Ensure `rows * row_h + sep_total` fits the total cell budget.
            let budget_cap = budget.min(super::PANOGIF_BUDGET_CELLS);
            while w.saturating_mul(rows * row_h + sep_total) > budget_cap && scale > f64::EPSILON {
                scale *= 0.96;
                w = (raw_w * scale).ceil().max(1.0) as usize;
                row_h = (row_raw_h * scale).ceil().max(1.0) as usize;
            }
            let h = rows * row_h + sep_total;
            if w == 0 || h == 0 || w > MAX_CANVAS_DIM || h > MAX_CANVAS_DIM {
                return None;
            }
            let stack = StackLayout {
                rows,
                row_h,
                sep,
                seam_rad,
                step,
                pad,
                mirror: layout.stack_mirror,
            };
            let mut rays = Vec::with_capacity(rows * w);
            for r in 0..rows {
                for x in 0..w {
                    let u = (x as f64 + 0.5) / w as f64;
                    let u_eff = if stack.mirror && r % 2 == 1 { 1.0 - u } else { u };
                    let theta = seam_rad + r as f64 * step - pad + u_eff * row_angle;
                    rays.push(profile.ray(theta));
                }
            }
            let frames = raw_frames
                .into_iter()
                .map(|frame| {
                    frame.map(|(warp, bb)| {
                        // Recenter the unwrapped interval on the final seam, which
                        // may have changed after choosing the number of rows.
                        let mid = (bb[0] + bb[2]) / (2.0 * path.focal);
                        let turn = nearest_angle(mid, seam_rad + PI) - mid;
                        let a_lo = bb[0] / path.focal + turn;
                        let a_hi = bb[2] / path.focal + turn;
                        let fy1 = (((bb[1] - out_y1) * scale).floor() as i32).clamp(0, row_h as i32);
                        let fy2 = (((bb[3] - out_y1) * scale).ceil() as i32).clamp(fy1, row_h as i32);
                        let mut rects = FrameRects::default();
                        for r in 0..rows {
                            let s0 = seam_rad + r as f64 * step - pad;
                            let s1 = s0 + row_angle;
                            let mut rx1 = w as i32;
                            let mut rx2 = 0i32;
                            for k in -1..=1 {
                                let lo = (a_lo + k as f64 * TAU).max(s0);
                                let hi = (a_hi + k as f64 * TAU).min(s1);
                                if lo < hi {
                                    let mut u_lo = (lo - s0) / row_angle;
                                    let mut u_hi = (hi - s0) / row_angle;
                                    if stack.mirror && r % 2 == 1 {
                                        (u_lo, u_hi) = (1.0 - u_hi, 1.0 - u_lo);
                                    }
                                    let px1 = ((u_lo * w as f64).floor() as i32).clamp(0, w as i32);
                                    let px2 = ((u_hi * w as f64).ceil() as i32).clamp(0, w as i32);
                                    rx1 = rx1.min(px1);
                                    rx2 = rx2.max(px2);
                                }
                            }
                            if rx1 < rx2 && fy1 < fy2 {
                                let y_off = (r * stack.stride()) as i32;
                                rects.push(OfxRectI {
                                    x1: rx1,
                                    y1: y_off + fy1,
                                    x2: rx2,
                                    y2: y_off + fy2,
                                });
                            }
                        }
                        ProjectedFrame {
                            warp,
                            offset: Vec2::default(),
                            origin: v2(0.0, out_y1),
                            scale,
                            lens: path.lens,
                            wrap_w: 0.0,
                            stack: Some(stack),
                            canvas_w: w,
                            rects,
                        }
                    })
                })
                .collect();
            return Some(Self {
                w,
                h,
                projection,
                scale,
                polish: false,
                fps: 30.0,
                wrapped_360: true,
                profile,
                seam_degrees: seam_rad.to_degrees().rem_euclid(360.0),
                stack: Some(stack),
                meshes: Vec::new(),
                frames,
                bounds,
                rays,
            });
        }

        let (origin_x, raw_w, wrap_w) = if wrapped_360 {
            (seam_rad * path.focal, TAU * path.focal, TAU * path.focal)
        } else {
            (x1, x2 - x1, 0.0)
        };
        let raw_h = out_y2 - out_y1;
        let (scale, w, h) = fit_scale(raw_w, raw_h, budget, MAX_CANVAS_DIM)?;
        let frames = raw_frames
            .into_iter()
            .map(|frame| {
                frame.map(|(warp, bb)| {
                    let fy1 = (((bb[1] - out_y1) * scale).floor() as i32).clamp(0, h as i32);
                    let fy2 = (((bb[3] - out_y1) * scale).ceil() as i32).clamp(fy1, h as i32);
                    let mut rects = FrameRects::default();
                    if wrapped_360 {
                        let s0 = origin_x;
                        let s1 = origin_x + wrap_w;
                        for k in -1..=1 {
                            let lo = (bb[0] + k as f64 * wrap_w).max(s0);
                            let hi = (bb[2] + k as f64 * wrap_w).min(s1);
                            if lo < hi {
                                let rx1 = (((lo - s0) * scale).floor() as i32).clamp(0, w as i32);
                                let rx2 = (((hi - s0) * scale).ceil() as i32).clamp(rx1, w as i32);
                                rects.push(OfxRectI {
                                    x1: rx1,
                                    y1: fy1,
                                    x2: rx2,
                                    y2: fy2,
                                });
                            }
                        }
                    } else {
                        let rx1 = (((bb[0] - origin_x) * scale).floor() as i32).clamp(0, w as i32);
                        let rx2 = (((bb[2] - origin_x) * scale).ceil() as i32).clamp(rx1, w as i32);
                        rects.push(OfxRectI {
                            x1: rx1,
                            y1: fy1,
                            x2: rx2,
                            y2: fy2,
                        });
                    }
                    ProjectedFrame {
                        warp,
                        offset: Vec2::default(),
                        origin: v2(origin_x, out_y1),
                        scale,
                        lens: path.lens,
                        wrap_w,
                        stack: None,
                        canvas_w: w,
                        rects,
                    }
                })
            })
            .collect();
        let rays = if projection == Projection::Cylindrical {
            let (span, origin) = if vertical { (h, out_y1) } else { (w, origin_x) };
            (0..span)
                .map(|x| profile.ray((origin + (x as f64 + 0.5) / scale) / path.focal))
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
            wrapped_360,
            profile,
            seam_degrees: seam_rad.to_degrees().rem_euclid(360.0),
            stack: None,
            meshes: Vec::new(),
            frames,
            bounds,
            rays,
        })
    }

    #[inline]
    pub fn is_separator_row(&self, y: usize) -> bool {
        self.stack.is_some_and(|s| s.is_separator_row(y))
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
        self.frames
            .get(frame)
            .copied()
            .flatten()
            .and_then(|g| g.rects.union())
    }

    pub fn frame_rects(&self, frame: usize) -> &[OfxRectI] {
        self.frames
            .get(frame)
            .and_then(Option::as_ref)
            .map_or(&[], |g| g.rects.as_slice())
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

    fn circle_path(frames: usize, step_deg: f64) -> CameraPath {
        let mut path = CameraPath::from_affine(vec![Some(Mat3::IDENTITY); frames], (200, 100));
        path.rotations = (0..frames)
            .map(|i| Some(yaw((i as f64 * step_deg).to_radians())))
            .collect();
        path.focal = 180.0;
        path.sweep = (frames.saturating_sub(1) as f64 * step_deg).to_radians();
        path
    }

    #[test]
    fn cylindrical_plan_crosses_the_wrap_with_bounded_dimensions() {
        let path = circle_path(25, 15.0);
        let layout = Layout360 {
            wrap_360: false,
            ..Layout360::default()
        };
        let plan =
            ProjectedPlan::new_with_layout(&path, bounds(), Projection::Auto, layout, 300_000)
                .unwrap();
        assert_eq!(plan.projection, Projection::Cylindrical);
        assert!(!plan.wrapped_360);
        assert!(plan.w > 1100 && plan.w < 1400);
        assert!(plan.h < 120);
        assert_eq!(plan.scale, 1.0);
        let mut previous = f64::NEG_INFINITY;
        for (i, geometry) in plan.frames.iter().enumerate() {
            let center = geometry.unwrap().to_canvas(&plan, 100.0, 50.0);
            assert!(center.x > previous);
            previous = center.x;
            let (x, y) = plan
                .canvas_to_source(i, center.x.floor() as usize, center.y.floor() as usize)
                .unwrap();
            assert!((x - 100.0).abs() < 1.0 && (y - 50.0).abs() < 1.0);
        }
    }

    #[test]
    fn automatic_wrapping_requires_registration_and_honors_opt_out() {
        let mut path = circle_path(44, 15.);
        for (pairs, error, expected) in [(0, None, false), (1, Some(0.), false),
            (5, Some(0.08), false), (5, Some(0.01), true)] {
            path.closure = crate::solver::Closure { pairs, error };
            let plan = ProjectedPlan::new(&path, bounds(), Projection::Auto, 400_000).unwrap();
            assert_eq!(plan.wrapped_360, expected);
        }
        let layout = Layout360 { wrap_360: false, ..Default::default() };
        let plan = ProjectedPlan::new_with_layout(&path, bounds(), Projection::Auto, layout, 400_000).unwrap();
        assert!(!plan.wrapped_360);
    }

    #[test]
    fn masked_breaks_use_the_final_row_count() {
        let mut path = circle_path(72, 5.);
        path.focal = 400.;
        let layout = Layout360 { stack_overlap_pct: 0, ..Default::default() };
        let make = |masks: &[Option<crate::panogif::ForegroundMask>]| {
            ProjectedPlan::with_padding(&path, bounds(), Projection::Stacked360, layout, 1_000_000, 0., masks, None).unwrap()
        };
        let base = make(&[]);
        let rows = base.stack.unwrap().rows;
        assert!(rows > 2);
        // Put a subject at the second break. All the other cuts must move too.
        let step = 360. / rows as f64;
        let index = ((base.seam_degrees + step) / 5.).round() as usize % 72;
        let mut masks = vec![None; 72];
        masks[index] = crate::panogif::ForegroundMask::new(16, 8, vec![1.;128]);
        let plan = make(&masks);
        let shift = (plan.seam_degrees - base.seam_degrees).rem_euclid(step);
        assert!(shift.min(step - shift) > 5.);
    }

    #[test]
    fn wrapped_360_bounds_width_and_splits_seam_frames() {
        let path = circle_path(44, 15.0); // ~645° = 1.8 turns
        let layout = Layout360 {
            wrap_360: true,
            seam_degrees: Some(0),
            ..Layout360::default()
        };
        let plan = ProjectedPlan::new_with_layout(
            &path,
            bounds(),
            Projection::Cylindrical,
            layout,
            400_000,
        )
        .unwrap();
        assert_eq!(plan.projection, Projection::Cylindrical);
        assert!(plan.wrapped_360);
        let expected_w = (TAU * path.focal).ceil() as usize;
        assert!((plan.w as i32 - expected_w as i32).abs() <= 2, "w={}", plan.w);
        assert_eq!(plan.frame_rects(0).len(), 2, "frame 0 straddles seam 0");
        for (i, geometry) in plan.frames.iter().enumerate() {
            let center = geometry.unwrap().to_canvas(&plan, 100.0, 50.0);
            let (x, y) = plan
                .canvas_to_source(i, center.x.floor() as usize, center.y.floor() as usize)
                .unwrap();
            assert!((x - 100.0).abs() < 1.5 && (y - 50.0).abs() < 1.5, "frame {i}: {x},{y}");
        }
    }

    #[test]
    fn stacked_360_overlap_mirror_and_separator() {
        let path = circle_path(36, 15.0);
        for mirror in [false, true] {
            let layout = Layout360 {
                wrap_360: true,
                seam_degrees: Some(0),
                stack_rows: 2,
                stack_overlap_pct: 10,
                stack_mirror: mirror,
                stack_separator_px: 8,
                ..Layout360::default()
            };
            let plan = ProjectedPlan::new_with_layout(
                &path,
                bounds(),
                Projection::Stacked360,
                layout,
                1_000_000,
            )
            .unwrap();
            assert_eq!(plan.projection, Projection::Stacked360);
            let stack = plan.stack.unwrap();
            assert_eq!(stack.rows, 2);
            assert_eq!(stack.sep, 8);
            assert!(plan.is_separator_row(stack.row_h));
            assert!(!plan.is_separator_row(stack.row_h - 1));
            assert!(plan.canvas_to_source(0, plan.w / 2, stack.row_h).is_none());
            for i in [0, 6, 12, 18, 24] {
                let p = plan.frames[i].unwrap().to_canvas(&plan, 100.0, 50.0);
                let (u, v) = plan
                    .canvas_to_source(i, p.x.floor() as usize, p.y.floor() as usize)
                    .unwrap();
                assert!((u - 100.0).abs() < 1.5 && (v - 50.0).abs() < 1.5, "mirror={mirror} i={i}: {u},{v}");
            }
            if mirror {
                // At 180° (the fold between row 0 and mirrored row 1), both rows align vertically.
                let theta = PI;
                let col_of = |r: usize| {
                    (0..plan.w)
                        .min_by(|&a, &b| {
                            let da = (plan.rays[r * plan.w + a].0 - theta.sin()).hypot(plan.rays[r * plan.w + a].1 - theta.cos());
                            let db = (plan.rays[r * plan.w + b].0 - theta.sin()).hypot(plan.rays[r * plan.w + b].1 - theta.cos());
                            da.total_cmp(&db)
                        })
                        .unwrap()
                };
                assert!((col_of(0) as i32 - col_of(1) as i32).abs() <= 1);
            }
        }
    }

    #[test]
    fn flattening_is_periodic_bounded_and_reversible_across_rows() {
        let mut path = circle_path(145, 5.0);
        for (i, rotation) in path.rotations.iter_mut().enumerate() {
            let a = (i as f64 * 5.0).to_radians();
            let (s, c) = (0.08 * (2.0 * a).sin()).sin_cos();
            *rotation = Some(yaw(a) * Mat3 {
                m: [[1., 0., 0.], [0., c, s], [0., -s, c]],
            });
        }
        let layout = Layout360 {
            stack_rows: 2,
            stack_mirror: true,
            seam_degrees: Some(355),
            straighten_pct: 100,
            ..Layout360::default()
        };
        let project = |projection, layout| {
            ProjectedPlan::new_with_layout(&path, bounds(), projection, layout, 1_000_000).unwrap()
        };
        let plan = project(Projection::Stacked360, layout);
        let row = plan.stack.unwrap();
        let mut ys = Vec::new();
        for (i, frame) in plan.frames.iter().enumerate() {
            let frame = frame.unwrap();
            let p = frame.to_canvas(&plan, 100., 50.);
            let (x, y) = (p.x.floor() as usize, p.y.floor() as usize);
            assert!(frame.rects.contains(x, y));
            let (u, v) = plan.canvas_to_source(i, x, y).unwrap();
            assert!((u - 100.).hypot(v - 50.) < 1.5);
            ys.push(p.y % row.stride() as f64);
            if i >= 72 {
                assert!((ys[i] - ys[i - 72]).abs() < 1e-6);
            }
        }
        let range = ys.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            - ys.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(range < 2.0 * path.focal * 0.08 * 0.75, "remaining wave {range}");
        for x in 0..plan.w {
            assert!(plan.canvas_to_source(0, x, row.row_h).is_none());
        }
        let cylinder = project(Projection::Cylindrical, layout);
        for i in 0..360 {
            let theta = (i as f64).to_radians();
            let y = plan.profile.at(theta);
            assert!((y - cylinder.profile.at(theta + TAU)).abs() < 1e-6);
            let dy = plan.profile.at(theta + 1_f64.to_radians()) - y;
            assert!(dy.abs() <= path.focal * 1_f64.to_radians() * 0.10 + 1e-6);
        }
        let cropped = project(Projection::Stacked360, Layout360 { trim_edges_pct: 12, ..layout });
        let trimmed = cropped.stack.unwrap().row_h;
        assert!(trimmed < row.row_h && trimmed >= (row.row_h as f64 * 0.88).floor() as usize);
        assert_eq!(cropped.w, plan.w);
        assert_eq!(cropped.scale, plan.scale);
    }

    #[test]
    fn flattening_leaves_partial_pans_alone() {
        let path = circle_path(12, 15.);
        let layout = Layout360 { straighten_pct: 100, trim_edges_pct: 50, ..Layout360::default() };
        let plan = ProjectedPlan::new_with_layout(
            &path, bounds(), Projection::Cylindrical, layout, 1_000_000,
        ).unwrap();
        let original = ProjectedPlan::new(&path, bounds(), Projection::Cylindrical, 1_000_000).unwrap();
        assert_eq!((plan.w, plan.h), (original.w, original.h));
        assert_eq!(plan.rays, original.rays);
    }

    #[test]
    fn little_planet_round_trips_full_circle() {
        let path = circle_path(24, 15.0);
        let plan = ProjectedPlan::new_with_layout(
            &path,
            bounds(),
            Projection::LittlePlanet,
            Layout360 {
                seam_degrees: Some(0),
                ..Layout360::default()
            },
            1_000_000,
        )
        .unwrap();
        assert_eq!(plan.projection, Projection::LittlePlanet);
        assert_eq!(plan.w, plan.h);
        for i in [0, 6, 12, 18] {
            let p = plan.frames[i].unwrap().to_canvas(&plan, 100.0, 50.0);
            let (u, v) = plan
                .canvas_to_source(i, p.x.floor() as usize, p.y.floor() as usize)
                .unwrap();
            assert!((u - 100.0).abs() < 1.5 && (v - 50.0).abs() < 1.5, "i={i}: {u},{v}");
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
            let p = g.unwrap().to_canvas(&plan, 100., 50.);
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
            let at = |x, y| frame.to_canvas(&plan, x, y);
            assert!((at(101.0, 50.0).x - at(99.0, 50.0).x - 2.0 / zoom).abs() < 1e-3);
            for (x, y) in [(3.0, 4.0), (100.0, 50.0), (196.0, 95.0)] {
                let p = at(x, y);
                let (u, v) = plan
                    .canvas_to_source(i, p.x as usize, p.y as usize)
                    .unwrap();
                assert!((u - x).hypot(v - y) < 1.5 * zoom, "{x} {y} -> {u} {v}");
            }
        }
    }

    #[test]
    fn a_shot_that_tilts_past_straight_down_is_drawn_along_the_tilt() {
        let mut path = CameraPath::from_affine(vec![Some(Mat3::IDENTITY); 13], (200, 100));
        path.focal = 180.0;
        path.sweep = PI;
        path.rotations = (0..13)
            .map(|i| {
                let (s, c) = (f64::from(i) * PI / 18.0).sin_cos();
                let aside = yaw(0.55 * f64::from(i) / 12.0);
                Some(Mat3 {
                    m: [[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]],
                } * aside)
            })
            .collect();
        let plan = ProjectedPlan::new(&path, bounds(), Projection::Auto, 1_000_000).unwrap();
        assert!(plan.h > plan.w && plan.h < 900, "{}x{}", plan.w, plan.h);
        assert!(plan.frames.iter().all(Option::is_some));
    }

    #[test]
    fn a_corrected_frame_maps_both_ways_and_stays_on_the_canvas() {
        for (k, projection) in [
            (-0.8, Projection::Planar),
            (-0.8, Projection::Cylindrical),
            (0.3, Projection::Cylindrical),
        ] {
            let mut path = CameraPath::from_affine(
                vec![Some(Mat3::IDENTITY), Some(Mat3::translation(40.0, 6.0))],
                (200, 100),
            );
            path.rotations = vec![Some(yaw(0.0)), Some(yaw(0.4))];
            path.focal = 160.0;
            path.lens = Some(Lens::new(k, (200, 100)));
            let plan = ProjectedPlan::new(&path, bounds(), projection, 300_000).unwrap();
            assert_eq!(plan.projection, projection);
            for (i, frame) in plan.frames.iter().enumerate() {
                let frame = frame.unwrap();
                let r = frame.rects.union().unwrap();
                for (x, y) in [
                    (0.0, 0.0),
                    (200.0, 0.0),
                    (200.0, 100.0),
                    (0.0, 100.0),
                    (100.0, 0.0),
                    (0.0, 50.0),
                    (61.0, 83.0),
                ] {
                    let p = frame.to_canvas(&plan, x, y);
                    assert!(
                        p.x >= f64::from(r.x1) && p.x <= f64::from(r.x2),
                        "{k} {p:?}"
                    );
                    assert!(
                        p.y >= f64::from(r.y1) && p.y <= f64::from(r.y2),
                        "{k} {p:?}"
                    );
                    let (u, v) = plan
                        .canvas_to_source(i, p.x as usize, p.y as usize)
                        .unwrap();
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
