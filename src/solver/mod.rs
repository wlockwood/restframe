mod ba;
mod registration;
pub use registration::Closure;
mod dis;
mod geometry;
mod klt;
mod lens;
#[cfg(feature = "ml")]
pub mod ml;
mod patch;
mod ransac;
mod sift;
mod slips;
mod watch;
mod zoom;

use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::path::Path;
use std::sync::Arc;

use rayon::prelude::*;

use crate::progress::{Progress, Stage};
use crate::engine::pipeline::TrackFrame;
use crate::math::Mat3;
use crate::viewer::FOOTAGE;

use ba::State;
use geometry::{angular_distance, between, level_rotation, normalize, project, slerp, transpose};
pub use lens::Lens;
use ransac::{Consensus, Focals};

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub enum TrackSolver {
    #[default]
    AffineLk = 0,
    KltRotationBa = 1,
    DisKeyframeBa = 2,
    SiftRotationBa = 3,
    SuperPointLightGlueBa = 4,
    AdaptiveBa = 5,
}

/// (source x, source y, destination x, destination y, confidence).
pub type Match = (f64, f64, f64, f64, f32);

/// Camera poses relative to the first available frame in the clip.
pub struct CameraPath {
    pub to_anchor: Vec<Option<Mat3>>,
    pub rotations: Vec<Option<Mat3>>,
    /// Focal length of the first available frame, in full-resolution pixels.
    pub focal: f64,
    /// Focal length of each frame relative to `focal`. Not 1 if the shot zooms.
    pub zoom: Vec<f64>,
    pub inliers: Vec<Vec<(f32, f32)>>,
    pub outliers: Vec<Vec<(f32, f32)>>,
    /// Those of `outliers` that move by themselves. The others are off by only a
    /// part of the camera's own motion, as things close to it are.
    pub moving: Vec<Vec<(f32, f32)>>,
    /// RMS reprojection error in full-resolution pixels per frame.
    pub residuals: Vec<f64>,
    /// Inlier (x, y, previous_x, previous_y) measurements indexed by the later frame.
    pub motion: Vec<Vec<(f32, f32, f32, f32)>>,
    /// Range of unwrapped optical-axis yaw angles, in radians.
    pub sweep: f64,
    pub closure: Closure,
    /// Rotation leveling the horizon plane of a wide rotational pan.
    pub level: Option<Mat3>,
    /// Distortion taken out before solving. Poses and `motion` describe the
    /// corrected frame. `inliers` and `outliers` are in source pixels.
    pub lens: Option<Lens>,
    /// The path solved without `lens`, for when correction is turned off.
    pub uncorrected: Option<Box<CameraPath>>,
}

impl CameraPath {
    pub fn from_affine(to_anchor: Vec<Option<Mat3>>, size: (usize, usize)) -> Self {
        let len = to_anchor.len();
        Self {
            to_anchor,
            rotations: vec![None; len],
            focal: size.0.max(size.1) as f64,
            zoom: vec![1.0; len],
            inliers: vec![Vec::new(); len],
            outliers: vec![Vec::new(); len],
            moving: vec![Vec::new(); len],
            residuals: vec![0.0; len],
            motion: vec![Vec::new(); len],
            sweep: 0.0,
            closure: Closure::default(),
            level: None,
            lens: None,
            uncorrected: None,
        }
    }

    pub fn with_correction(&self, on: bool) -> &Self {
        self.uncorrected.as_deref().filter(|_| !on).unwrap_or(self)
    }
}

#[derive(Clone)]
struct Link {
    src: usize,
    dst: usize,
    points: Vec<Match>,
    min_ratio: f64,
    h: Option<Consensus>,
    r: Option<Consensus>,
}

impl Link {
    fn support(&self, rotational: bool) -> &[usize] {
        let fit = if rotational { &self.r } else { &self.h };
        fit.as_ref().map_or(&[], |c| c.indices.as_slice())
    }

    /// Focal lengths to start from in a shot that zooms. The matches tell how
    /// much it zooms here better than a long chain of other frames does.
    fn focals(&self, focal: f64, zoom: &[f64]) -> Focals {
        let (from, to) = (zoom[self.src], zoom[self.dst]);
        let change = self.h.as_ref().and_then(|h| geometry::zoom(h.matrix)).unwrap_or(to / from);
        let middle = focal * (from * to).sqrt();
        Focals { from: middle / change.sqrt(), to: middle * change.sqrt(), zooms: true }
    }
}

#[derive(Clone, Copy)]
struct Coordinates {
    cx: f64,
    cy: f64,
    scale: f64,
    extent: (f64, f64),
    threshold: f64,
}

impl Coordinates {
    fn new(size: (usize, usize), tracking_scale: f64) -> Self {
        let (w, h) = (size.0 as f64, size.1 as f64);
        let scale = w.max(h);
        Self {
            cx: w * 0.5,
            cy: h * 0.5,
            scale,
            extent: (w / scale, h / scale),
            threshold: 2.0 * tracking_scale / scale,
        }
    }

    fn convert(self, points: Vec<Match>, a: &TrackFrame, b: &TrackFrame) -> Vec<Match> {
        points
            .into_iter()
            .filter_map(|(x, y, u, v, weight)| {
                if ![x, y, u, v].into_iter().all(f64::is_finite)
                    || !weight.is_finite()
                    || x < 0.0
                    || y < 0.0
                    || u < 0.0
                    || v < 0.0
                    || x >= a.width as f64
                    || y >= a.height as f64
                    || u >= b.width as f64
                    || v >= b.height as f64
                {
                    return None;
                }
                // Matchers use index coordinates. Renderers use coordinates
                // measured from the edge of the first pixel.
                let lift = |x: f64, dim: u32| (x + 0.5) / f64::from(dim) - 0.5;
                Some((
                    lift(x, a.width) * self.extent.0,
                    lift(y, a.height) * self.extent.1,
                    lift(u, b.width) * self.extent.0,
                    lift(v, b.height) * self.extent.1,
                    weight.clamp(0.05, 1.0),
                ))
            })
            .collect()
    }

    fn point(self, x: f64, y: f64) -> (f32, f32) {
        (
            (x * self.scale + self.cx) as f32,
            (y * self.scale + self.cy) as f32,
        )
    }

    fn matrix(self, h: Mat3) -> Mat3 {
        Mat3::translation(self.cx, self.cy)
            * Mat3::scale(self.scale, self.scale)
            * h
            * Mat3::scale(self.scale.recip(), self.scale.recip())
            * Mat3::translation(-self.cx, -self.cy)
    }
}

/// Which frames are linked, directly or through others.
struct Parts(Vec<usize>);

impl Parts {
    fn new(count: usize) -> Self {
        Self((0..count).collect())
    }

    fn of(&mut self, mut i: usize) -> usize {
        while self.0[i] != i {
            self.0[i] = self.0[self.0[i]];
            i = self.0[i];
        }
        i
    }

    fn joined(&mut self, a: usize, b: usize) -> bool {
        self.of(a) == self.of(b)
    }

    /// Whether this joined two parts that were apart.
    fn join(&mut self, a: usize, b: usize) -> bool {
        let (a, b) = (self.of(a), self.of(b));
        self.0[a] = b;
        a != b
    }
}

#[derive(Clone)]
struct Graph {
    coords: Coordinates,
    links: Vec<Link>,
    accepted: HashMap<(usize, usize), usize>,
}

impl Graph {
    fn add(&mut self, src: usize, dst: usize, points: Vec<Match>, ratio: f64) -> bool {
        self.add_at(src, dst, points, ratio, 1.0)
    }

    /// The homography between frames of which the second is zoomed in by about
    /// `zoom`. Without that, a large change of scale looks like a mistake.
    fn fit_at(&self, points: &[Match], ratio: f64, zoom: f64) -> Option<Consensus> {
        let fit = |points: &[Match]| {
            ransac::estimate(points, self.coords.extent, self.coords.threshold, None, None, ratio)
        };
        if zoom == 1.0 {
            return fit(points);
        }
        let (a, b) = (zoom.max(1.0), zoom.recip().max(1.0));
        let level: Vec<_> = points.iter().map(|&(x, y, u, v, w)| (x * a, y * a, u * b, v * b, w)).collect();
        let fit = fit(&level)?;
        let matrix = normalize(Mat3::scale(b.recip(), b.recip()) * fit.matrix * Mat3::scale(a, a))?;
        Some(Consensus { matrix, ..fit })
    }

    fn add_at(&mut self, src: usize, dst: usize, points: Vec<Match>, ratio: f64, zoom: f64) -> bool {
        let h = self.fit_at(&points, ratio, zoom);
        if h.is_none() {
            return false;
        }
        let edge = Link {
            src,
            dst,
            points,
            min_ratio: ratio,
            h,
            r: None,
        };
        if let Some(&i) = self.accepted.get(&(src, dst)) {
            let old = self.links[i].h.as_ref().unwrap();
            let new = edge.h.as_ref().unwrap();
            let quality = |c: &Consensus| c.indices.len() as f64 / (self.coords.threshold + c.rms);
            if quality(new) > quality(old) {
                self.links[i] = edge;
            }
        } else {
            self.accepted.insert((src, dst), self.links.len());
            self.links.push(edge);
        }
        true
    }

    fn replace(&mut self, src: usize, dst: usize, points: Vec<Match>, ratio: f64, h: Consensus) {
        let edge = Link {
            src,
            dst,
            points,
            min_ratio: ratio,
            h: Some(h),
            r: None,
        };
        if let Some(&i) = self.accepted.get(&(src, dst)) {
            self.links[i] = edge;
        } else {
            self.accepted.insert((src, dst), self.links.len());
            self.links.push(edge);
        }
    }

    fn contains(&self, a: usize, b: usize) -> bool {
        self.accepted.contains_key(&(a, b))
    }

    fn temporal_warp(&self, a: usize, b: usize) -> Option<Mat3> {
        let mut warp = Mat3::IDENTITY;
        for i in a..b {
            let &index = self.accepted.get(&(i, i + 1))?;
            let h = self.links[index].h.as_ref()?.matrix;
            warp = normalize(h * warp)?;
        }
        Some(warp)
    }

    /// The focal length that explains the homographies best. `zoom` is that of
    /// each frame, if it changes.
    fn focal(&self, zoom: Option<&[f64]>) -> f64 {
        let mut estimates: Vec<_> = self
            .links
            .iter()
            .filter_map(|edge| {
                let c = edge.h.as_ref()?;
                // As if neither frame was zoomed.
                let matrix = zoom.map_or(c.matrix, |zoom| {
                    between(c.matrix, zoom[edge.src].recip(), zoom[edge.dst].recip())
                });
                let estimate = ransac::focal_guess(matrix)?;
                let m = matrix.m;
                let perspective = m[2][0].hypot(m[2][1]) / m[2][2].abs();
                let confidence = perspective * perspective * (c.indices.len() as f64).sqrt()
                    / (self.coords.threshold * 0.25 + c.rms);
                Some((estimate, confidence))
            })
            .collect();
        if estimates.is_empty() {
            return 1.0;
        }
        estimates.sort_by(|a, b| b.1.total_cmp(&a.1));
        estimates.truncate(12);
        let half = estimates.iter().map(|e| e.1).sum::<f64>() * 0.5;
        estimates.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut cumulative = 0.0;
        for &(estimate, confidence) in &estimates {
            cumulative += confidence;
            if cumulative >= half {
                return estimate;
            }
        }
        1.0
    }

    fn fit_rotations(&mut self, focal: f64, zoom: Option<&[f64]>, cancel: &dyn Fn() -> bool) {
        for edge in &mut self.links {
            if cancel() {
                break;
            }
            let focals = zoom.map_or(Focals { from: focal, to: focal, zooms: false }, |zoom| edge.focals(focal, zoom));
            edge.r = ransac::estimate(
                &edge.points,
                self.coords.extent,
                self.coords.threshold,
                Some(focals),
                edge.h.as_ref(),
                0.20,
            );
        }
    }
}

impl Graph {
    fn parts(&self, count: usize) -> Parts {
        let mut parts = Parts::new(count);
        for link in &self.links {
            parts.join(link.src, link.dst);
        }
        parts
    }

    /// The focal length with which turning and zooming explains the widest links
    /// best. A zoom hides the signs that `focal` goes by.
    fn search_focal(&self, zoom: &[f64]) -> f64 {
        const LINKS: usize = 48;
        let mut links: Vec<_> = self.links.iter().filter_map(|edge| {
            let h = edge.h.as_ref()?;
            let center = project(h.matrix, 0.0, 0.0)?;
            Some((center.x.hypot(center.y) * (h.indices.len() as f64).sqrt(), edge))
        }).collect();
        links.sort_by(|a, b| b.0.total_cmp(&a.0));
        links.truncate(LINKS);
        let score = |focal: f64| -> f64 {
            links.par_iter().filter_map(|(_, edge)| {
                let fit = ransac::estimate(
                    &edge.points,
                    self.coords.extent,
                    self.coords.threshold,
                    Some(edge.focals(focal, zoom)),
                    edge.h.as_ref(),
                    0.20,
                )?;
                let share = fit.indices.len() as f64 / edge.points.len() as f64;
                Some(share * (1.0 - 0.35 * (fit.rms / self.coords.threshold).powi(2)))
            }).sum()
        };
        let first = self.focal(Some(zoom));
        std::iter::once(first)
            .chain((0..20).map(|i| 0.4 * 1.17_f64.powi(i)))
            .map(|focal| (focal, score(focal)))
            .fold((first, 0.0), |best, new| if new.1 > best.1 { new } else { best })
            .0
    }

    /// Join parts of the shot that no rotation links, as where the camera zooms
    /// quickly or somebody fills the picture. Fits there are loose, so they only
    /// serve where nothing better does.
    fn reconnect(&mut self, count: usize, focal: f64, zoom: &[f64], cancel: &dyn Fn() -> bool) {
        let mut parts = Parts::new(count);
        for edge in self.links.iter().filter(|edge| edge.r.is_some()) {
            parts.join(edge.src, edge.dst);
        }
        let mut loose = Vec::new();
        for (i, edge) in self.links.iter().enumerate() {
            if cancel() {
                return;
            }
            if edge.r.is_none() && !parts.joined(edge.src, edge.dst) {
                let fit = ransac::estimate(
                    &edge.points,
                    self.coords.extent,
                    self.coords.threshold * 2.5,
                    Some(edge.focals(focal, zoom)),
                    edge.h.as_ref(),
                    0.15,
                );
                loose.extend(fit.map(|fit| (i, fit)));
            }
        }
        loose.sort_by_key(|(i, fit)| (std::cmp::Reverse(fit.indices.len()), *i));
        for (i, fit) in loose {
            if parts.join(self.links[i].src, self.links[i].dst) {
                self.links[i].r = Some(fit);
            }
        }
    }

    /// Whether turning the camera explains how frames follow each other. A better
    /// unconstrained fit is expected, so that has to be markedly worse.
    fn turns(&self) -> bool {
        let (mut mismatches, mut tested) = (0, 0);
        for edge in self.links.iter().filter(|edge| edge.dst == edge.src + 1) {
            let Some(h) = &edge.h else { continue };
            tested += 1;
            if edge.r.as_ref().is_none_or(|r| {
                (r.indices.len() as f64) < 0.70 * h.indices.len() as f64
                    || r.rms > h.rms * 2.0 + self.coords.threshold * 0.18
            }) {
                mismatches += 1;
            }
        }
        mismatches * 3 <= tested.max(1)
    }

    /// The same matches as a lens without distortion would have given.
    fn straightened(&self, lens: Lens) -> Self {
        let mut graph = Self { coords: self.coords, links: Vec::new(), accepted: HashMap::new() };
        for link in &self.links {
            let points = link.points.iter().map(|&p| lens.straighten_match(p)).collect();
            graph.add(link.src, link.dst, points, link.min_ratio);
        }
        graph
    }
}

struct Matcher<'a> {
    frames: &'a [Option<Arc<TrackFrame>>],
    sift: HashMap<usize, Vec<sift::Feature>>,
    #[cfg(feature = "ml")]
    ml: Option<ml::Matcher>,
}

#[derive(Clone, Copy)]
enum Method {
    Sift,
    Dis,
    Ml,
}

impl<'a> Matcher<'a> {
    fn new(frames: &'a [Option<Arc<TrackFrame>>], _models: Option<&Path>) -> Self {
        Self {
            frames,
            sift: HashMap::new(),
            #[cfg(feature = "ml")]
            ml: _models.and_then(|models| {
                let mut sizes = frames.iter().flatten().map(|f| (f.width as usize, f.height as usize));
                let first = sizes.next()?;
                ml::Matcher::new(models, sizes.all(|size| size == first).then_some(first))
            }),
        }
    }

    fn has_ml(&self) -> bool {
        #[cfg(feature = "ml")]
        {
            self.ml.is_some()
        }
        #[cfg(not(feature = "ml"))]
        {
            false
        }
    }

    fn pair(&mut self, a: usize, b: usize, method: Method, coords: Coordinates) -> Vec<Match> {
        let (Some(first), Some(second)) = (&self.frames[a], &self.frames[b]) else {
            return Vec::new();
        };
        let points = match method {
            Method::Dis => dis::matches(first, second),
            Method::Sift | Method::Ml => {
                #[cfg(feature = "ml")]
                if matches!(method, Method::Ml) {
                    if let Some(points) = self
                        .ml
                        .as_mut()
                        .and_then(|ml| ml.matches((a, 1.0), (b, 1.0), first, second))
                    {
                        if points.len() >= 8 {
                            return coords.convert(points, first, second);
                        }
                    }
                }
                self.sift.entry(a).or_insert_with(|| sift::extract(first));
                self.sift.entry(b).or_insert_with(|| sift::extract(second));
                sift::matches(&self.sift[&a], &self.sift[&b])
            }
        };
        coords.convert(points, first, second)
    }

    /// Match frames of which the second is zoomed in by about `zoom`.
    fn pair_at(&mut self, a: usize, b: usize, method: Method, coords: Coordinates, zoom: f64) -> Vec<Match> {
        let (Some(first), Some(second)) = (&self.frames[a], &self.frames[b]) else {
            return Vec::new();
        };
        if zoom == 1.0 {
            return self.pair(a, b, method, coords);
        }
        // Show the wider one as the other camera would have seen it.
        let (by_first, by_second) = (zoom.max(1.0), zoom.recip().max(1.0));
        let sized = |frame: &Arc<TrackFrame>, by: f64| {
            if by > 1.0 { Arc::new(zoom::enlarged(frame, by)) } else { Arc::clone(frame) }
        };
        let (first, second) = (sized(first, by_first), sized(second, by_second));
        #[cfg(feature = "ml")]
        let found = match (method, &mut self.ml) {
            (Method::Ml, Some(ml)) => ml.matches((a, by_first), (b, by_second), &first, &second),
            _ => None,
        };
        #[cfg(not(feature = "ml"))]
        let found = None;
        // SIFT seldom finds what the models do not, and takes long to try, so it
        // is only for when they cannot run.
        let points = found.unwrap_or_else(|| sift::matches(&sift::extract(&first), &sift::extract(&second)));
        let mut points = coords.convert(points, &first, &second);
        for (x, y, u, v, _) in &mut points {
            (*x, *y, *u, *v) = (*x / by_first, *y / by_first, *u / by_second, *v / by_second);
        }
        points
    }

    fn attempt(&mut self, graph: &mut Graph, a: usize, b: usize, method: Method) -> bool {
        if graph.contains(a, b) {
            return true;
        }
        let points = self.pair(a, b, method, graph.coords);
        if graph.add(a, b, points, 0.20) {
            return true;
        }
        #[cfg(feature = "ml")]
        if matches!(method, Method::Ml) {
            let points = self.pair(a, b, Method::Sift, graph.coords);
            return graph.add(a, b, points, 0.20);
        }
        false
    }
}

fn bridge(
    graph: &mut Graph,
    matcher: &mut Matcher<'_>,
    a: usize,
    b: usize,
    cancel: &dyn Fn() -> bool,
) {
    if cancel() || matcher.attempt(graph, a, b, Method::Dis) || b - a <= 3 {
        return;
    }
    let mid = (a + b) / 2;
    bridge(graph, matcher, a, mid, cancel);
    bridge(graph, matcher, mid, b, cancel);
}

fn thumbnail(frame: &TrackFrame) -> [f64; 48] {
    let (w, h) = (frame.width as usize, frame.height as usize);
    let mut result = [0.0; 48];
    for row in 0..6 {
        for col in 0..8 {
            let x = ((col * 2 + 1) * w / 16).min(w - 1);
            let y = ((row * 2 + 1) * h / 12).min(h - 1);
            result[row * 8 + col] = f64::from(frame.luma[y * w + x]);
        }
    }
    let mean = result.iter().sum::<f64>() / 48.0;
    let energy = result
        .iter()
        .map(|v| (v - mean).powi(2))
        .sum::<f64>()
        .sqrt()
        .max(1.0);
    result.map(|v| (v - mean) / energy)
}

fn gap(x: Mat3, y: Mat3) -> f64 {
    [(0.0, 0.0), (-0.25, -0.15), (0.25, 0.15)]
        .into_iter()
        .map(|(u, v)| match (project(x, u, v), project(y, u, v)) {
            (Some(a), Some(b)) => (a.x - b.x).hypot(a.y - b.y),
            _ => f64::INFINITY,
        })
        .fold(0.0, f64::max)
}

/// The key frames that are at least `spacing` apart, and those that nothing links
/// to the one before. Where tracking is difficult there are many more, and finding
/// the points of each takes long.
fn spaced(graph: &Graph, keys: &[usize], count: usize, spacing: usize) -> Vec<usize> {
    let mut parts = graph.parts(count);
    let mut kept: Vec<usize> = Vec::new();
    for &key in keys {
        if kept.last().is_none_or(|&last| key - last >= spacing || !parts.joined(last, key)) {
            kept.push(key);
        }
    }
    kept
}

/// Of the 12 parts of a picture that `ransac::spread` counts, how many a match
/// between laps has to cover where tracking was difficult.
const WIDE: usize = 7;

fn explain_score(a: &TrackFrame, b: &TrackFrame, h: Mat3, coords: Coordinates) -> f64 {
    let (w, ht) = (a.width as usize, a.height as usize);
    let (bw, bh) = (b.width as usize, b.height as usize);
    if w < 12 || ht < 12 || bw < 12 || bh < 12 {
        return 0.0;
    }
    let lift = |x: f64, dim: usize| ((x + 0.5) / dim as f64 - 0.5) * coords.scale;
    let to_norm_x = |x: f64| lift(x, w) * (coords.extent.0 / coords.scale);
    let to_norm_y = |y: f64| lift(y, ht) * (coords.extent.1 / coords.scale);
    let from_norm_x = |nx: f64| (nx / coords.extent.0 + 0.5) * bw as f64 - 0.5;
    let from_norm_y = |ny: f64| (ny / coords.extent.1 + 0.5) * bh as f64 - 0.5;
    let sample_luma = |frame: &TrackFrame, fx: f64, fy: f64| -> Option<f64> {
        let (fw, fh) = (frame.width as usize, frame.height as usize);
        if fx < 0.0 || fy < 0.0 || fx > (fw - 1) as f64 || fy > (fh - 1) as f64 {
            return None;
        }
        let ix = (fx.floor() as usize).min(fw.saturating_sub(2));
        let iy = (fy.floor() as usize).min(fh.saturating_sub(2));
        let tx = fx - ix as f64;
        let ty = fy - iy as f64;
        let i00 = f64::from(frame.luma[iy * fw + ix]);
        let i10 = f64::from(frame.luma[iy * fw + ix + 1]);
        let i01 = f64::from(frame.luma[(iy + 1) * fw + ix]);
        let i11 = f64::from(frame.luma[(iy + 1) * fw + ix + 1]);
        let top = i00 + (i10 - i00) * tx;
        let bot = i01 + (i11 - i01) * tx;
        Some((top + (bot - top) * ty) / 255.0)
    };

    const COLS: usize = 16;
    const ROWS: usize = 10;
    let mut sum_score = 0.0;
    let mut total_weight = 0.0;
    let mut pa = [0.0f64; 25];
    let mut pb = [0.0f64; 25];
    for gy in 0..ROWS {
        let y = 4.0 + (gy as f64 + 0.5) * (ht.saturating_sub(8) as f64) / ROWS as f64;
        for gx in 0..COLS {
            let x = 4.0 + (gx as f64 + 0.5) * (w.saturating_sub(8) as f64) / COLS as f64;
            let is_border = gx <= 2 || gx >= COLS - 3 || gy <= 1 || gy >= ROWS - 2;
            let w_cell = if is_border { 1.5 } else { 0.65 };
            let mut mean_a = 0.0;
            let mut k = 0;
            for dy in -2..=2 {
                for dx in -2..=2 {
                    let px = (x + dx as f64).round().clamp(0.0, (w - 1) as f64) as usize;
                    let py = (y + dy as f64).round().clamp(0.0, (ht - 1) as f64) as usize;
                    let v = f64::from(a.luma[py * w + px]) / 255.0;
                    pa[k] = v;
                    mean_a += v;
                    k += 1;
                }
            }
            mean_a /= 25.0;
            let var_a: f64 = pa.iter().map(|v| (v - mean_a).powi(2)).sum::<f64>() / 25.0;
            if var_a < 1e-4 {
                continue;
            }
            total_weight += w_cell;
            let Some(center) = project(h, to_norm_x(x), to_norm_y(y)) else {
                continue;
            };
            let cx = from_norm_x(center.x);
            let cy = from_norm_y(center.y);
            if cx < 2.0 || cy < 2.0 || cx > (bw - 3) as f64 || cy > (bh - 3) as f64 {
                continue;
            }
            let mut mean_b = 0.0;
            let mut ok = true;
            let mut k = 0;
            for dy in -2..=2 {
                for dx in -2..=2 {
                    let Some(v) = sample_luma(b, cx + dx as f64, cy + dy as f64) else {
                        ok = false;
                        break;
                    };
                    pb[k] = v;
                    mean_b += v;
                    k += 1;
                }
                if !ok {
                    break;
                }
            }
            if !ok {
                continue;
            }
            mean_b /= 25.0;
            let var_b: f64 = pb.iter().map(|v| (v - mean_b).powi(2)).sum::<f64>() / 25.0;
            let denom = (var_a * var_b).sqrt();
            if denom < 1e-5 {
                continue;
            }
            let cov: f64 = pa
                .iter()
                .zip(&pb)
                .map(|(va, vb)| (va - mean_a) * (vb - mean_b))
                .sum::<f64>()
                / 25.0;
            let zncc = cov / denom;
            let agree = ((zncc - 0.45) / 0.15).clamp(0.0, 1.0);
            sum_score += w_cell * agree;
        }
    }
    if total_weight <= 0.0 {
        0.0
    } else {
        sum_score / total_weight
    }
}

fn unwrapped_yaws(state: &State) -> Vec<Option<f64>> {
    let mut out = vec![None; state.poses.len()];
    let mut previous = 0.0;
    let mut yaw = 0.0;
    for (i, pose) in state.poses.iter().enumerate() {
        if let Some(p) = pose {
            let angle = p.m[0][2].atan2(p.m[2][2]);
            let delta = angle - previous;
            yaw += (delta + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
                - std::f64::consts::PI;
            previous = angle;
            out[i] = Some(yaw);
        }
    }
    out
}

fn p70_step(steps: &VecDeque<f64>) -> f64 {
    if steps.is_empty() {
        return 0.0;
    }
    let mut sorted: Vec<f64> = steps.iter().copied().collect();
    let idx = (sorted.len() * 7 / 10).min(sorted.len() - 1);
    *sorted.select_nth_unstable_by(idx, f64::total_cmp).1
}

fn step_magnitude(h: Mat3) -> f64 {
    project(h, 0.0, 0.0).map_or(0.0, |p| p.x.hypot(p.y))
}

fn schedule(
    graph: &mut Graph,
    matcher: &mut Matcher<'_>,
    solver: TrackSolver,
    cancel: &dyn Fn() -> bool,
    progress: &Progress,
) -> (Vec<bool>, usize) {
    let frames = matcher.frames;
    let mut keys = Vec::new();
    let mut tracker = None;
    let mut last: Option<usize> = None;
    let mut observed = VecDeque::<(usize, HashMap<usize, (f64, f64)>)>::new();
    let adaptive = solver == TrackSolver::AdaptiveBa;
    let use_ml = solver == TrackSolver::SuperPointLightGlueBa || (adaptive && matcher.has_ml());
    let stride = if use_ml { 8 } else { 15 };
    let feature_method = if use_ml { Method::Ml } else { Method::Sift };
    let need_klt = matches!(
        solver,
        TrackSolver::KltRotationBa | TrackSolver::SuperPointLightGlueBa | TrackSolver::AdaptiveBa
    );
    let mut recent_steps = VecDeque::<f64>::new();
    let mut dis_frames = vec![false; frames.len()];
    progress.set(Stage::Tracking, 0, frames.len());
    for (b, frame) in frames.iter().enumerate() {
        if cancel() {
            return (dis_frames, 0);
        }
        progress.set(Stage::Tracking, b, frames.len());
        let Some(frame) = frame else {
            tracker = None;
            observed.clear();
            continue;
        };
        let mut key = keys.last().is_none_or(|&k| b - k >= stride);
        if let Some(a) = last {
            let mut accepted = false;
            if b == a + 1 {
                if need_klt {
                    if let Some(tracker) = &mut tracker {
                        let tracked: Vec<klt::TrackedPoint> = klt::Tracker::advance(tracker, frame);
                        if tracked.len() < 150 && keys.last().is_some_and(|k| b - k >= 5) {
                            key = true;
                        }
                        let points: Vec<Match> = tracked.iter().map(|p| p.point).collect();
                        let klt_pts = graph
                            .coords
                            .convert(points, frames[a].as_ref().unwrap(), frame);
                        accepted = graph.add(a, b, klt_pts, 0.20);
                        let mut used_dis = false;
                        if adaptive {
                            let recent_p70 = p70_step(&recent_steps);
                            let klt_info = graph.accepted.get(&(a, b)).and_then(|&idx| {
                                let link = &graph.links[idx];
                                let fit = link.h.as_ref()?;
                                let (border_cov, total_cov) = ransac::border_cell_coverage(
                                    &link.points,
                                    &fit.indices,
                                    graph.coords.extent,
                                );
                                let ratio = fit.indices.len() as f64 / link.points.len().max(1) as f64;
                                let mag = step_magnitude(fit.matrix);
                                Some((fit.matrix, border_cov, total_cov, ratio, mag))
                            });
                            let hysteresis = dis_frames[a.saturating_sub(3)..=a]
                                .iter()
                                .any(|&d| d);
                            let needs_dis = hysteresis
                                || match klt_info {
                                    None => true,
                                    Some((_, border_cov, total_cov, ratio, mag)) => {
                                        border_cov < 12
                                            || total_cov < 16
                                            || ratio < 0.80
                                            || tracked.len() < 180
                                            || (recent_p70 > 0.010
                                                && (mag < 0.45 * recent_p70
                                                    || mag > 2.8 * recent_p70))
                                    }
                                };
                            if needs_dis {
                                let dis_pts = matcher.pair(a, b, Method::Dis, graph.coords);
                                if let Some(dis_fit) = graph.fit_at(&dis_pts, 0.20, 1.0) {
                                    if !accepted {
                                        graph.replace(a, b, dis_pts, 0.20, dis_fit);
                                        accepted = true;
                                        used_dis = true;
                                    } else if let Some((klt_h, _, _, _, klt_mag)) = klt_info {
                                        if gap(klt_h, dis_fit.matrix) > graph.coords.threshold * 1.5 {
                                            let dis_mag = step_magnitude(dis_fit.matrix);
                                            let prev_frame = frames[a].as_ref().unwrap();
                                            let mut klt_score =
                                                0.50 * explain_score(prev_frame, frame, klt_h, graph.coords)
                                                    + 0.50 * ransac::weighted_flow_coverage(
                                                        &dis_pts,
                                                        klt_h,
                                                        graph.coords.extent,
                                                        graph.coords.threshold,
                                                    );
                                            let mut dis_score =
                                                0.50 * explain_score(prev_frame, frame, dis_fit.matrix, graph.coords)
                                                    + 0.50 * ransac::weighted_flow_coverage(
                                                        &dis_pts,
                                                        dis_fit.matrix,
                                                        graph.coords.extent,
                                                        graph.coords.threshold,
                                                    );
                                            if recent_p70 > 0.010 {
                                                let ok = |m: f64| {
                                                    m >= 0.45 * recent_p70 && m <= 2.2 * recent_p70
                                                };
                                                if ok(dis_mag) && klt_mag < 0.35 * recent_p70 {
                                                    dis_score += 0.15;
                                                } else if ok(klt_mag) && dis_mag < 0.35 * recent_p70 {
                                                    klt_score += 0.15;
                                                }
                                            }
                                            if dis_score > klt_score {
                                                graph.replace(a, b, dis_pts, 0.20, dis_fit);
                                                used_dis = true;
                                            }
                                        }
                                    }
                                }
                            }
                            if used_dis {
                                dis_frames[b] = true;
                                key = true;
                            }
                            if let Some(&idx) = graph.accepted.get(&(a, b)) {
                                if let Some(fit) = &graph.links[idx].h {
                                    let mag = step_magnitude(fit.matrix);
                                    if mag > 0.004 || recent_steps.is_empty() {
                                        recent_steps.push_back(mag);
                                        if recent_steps.len() > 15 {
                                            recent_steps.pop_front();
                                        }
                                    }
                                }
                            }
                        }
                        let poisoned = adaptive && dis_frames[b];
                        for (i, points) in &observed {
                            let interval = b - i;
                            if (interval != 5 && interval != 15 && interval != 30)
                                && !(key && (8..=30).contains(&interval))
                            {
                                continue;
                            }
                            if poisoned || (adaptive && dis_frames[*i..=b].iter().any(|&d| d)) {
                                continue;
                            }
                            let pair = tracked
                                .iter()
                                .filter_map(|p| {
                                    let &(x, y) = points.get(&p.id)?;
                                    Some((x, y, p.point.2, p.point.3, p.point.4))
                                })
                                .collect();
                            let from = frames[*i].as_ref().unwrap();
                            graph.add(*i, b, graph.coords.convert(pair, from, frame), 0.20);
                        }
                        if b % 5 == 0 || key {
                            observed.push_back((
                                b,
                                tracked
                                    .iter()
                                    .map(|p| (p.id, (p.point.2, p.point.3)))
                                    .collect(),
                            ));
                        }
                    }
                } else {
                    let method = if solver == TrackSolver::DisKeyframeBa {
                        Method::Dis
                    } else {
                        Method::Sift
                    };
                    accepted = matcher.attempt(graph, a, b, method);
                }
            }
            if !accepted {
                if !keys.contains(&a) {
                    keys.push(a);
                }
                key = true;
                // Retry directly, then use several preceding frames so a blurred
                // predecessor cannot disconnect the rest of the clip.
                let primary_method = if solver == TrackSolver::DisKeyframeBa || adaptive {
                    Method::Dis
                } else {
                    feature_method
                };
                for gap in [b - a, 2, 3, 5, 10, 15, 30] {
                    if cancel() {
                        return (dis_frames, 0);
                    }
                    if let Some(i) = b.checked_sub(gap) {
                        let ok = matcher.attempt(graph, i, b, primary_method)
                            || (adaptive && matcher.attempt(graph, i, b, feature_method));
                        if ok {
                            if adaptive {
                                dis_frames[b] = true;
                            }
                            if gap > 1 {
                                break;
                            }
                        }
                    }
                }
            }
        }
        if key {
            keys.push(b);
        }
        if tracker.is_none() && need_klt {
            tracker = Some(klt::Tracker::new(frame));
        }
        progress.viewer().offer(Stage::Tracking, FOOTAGE, || watch::tracked(graph, frames, b));
        while observed.front().is_some_and(|(i, _)| b - i >= 30) {
            observed.pop_front();
        }
        last = Some(b);
        // Hold previous descriptors long enough for scheduled skips, plus
        // keyframes for the revisit phase.
        if b % 32 == 0 {
            matcher
                .sift
                .retain(|&i, _| b - i <= 32 || keys.binary_search(&i).is_ok());
        }
    }
    if adaptive {
        slips::repair(graph, matcher, &mut dis_frames, cancel);
    }
    // Bridge DIS-rescued intervals with dense multi-frame DIS skip links.
    let dis_rescued = dis_frames.iter().filter(|&&d| d).count();
    if adaptive && dis_rescued > 0 {
        let mut idx = 0;
        while idx < dis_frames.len() {
            if !dis_frames[idx] {
                idx += 1;
                continue;
            }
            let start = idx.saturating_sub(15);
            while idx < dis_frames.len() && dis_frames[idx] {
                idx += 1;
            }
            let end = (idx + 15).min(frames.len());
            for a in (start..end).step_by(5) {
                for step in [5, 10, 15, 30] {
                    if cancel() {
                        return (dis_frames, 0);
                    }
                    let b = a + step;
                    if b < end && frames[a].is_some() && frames[b].is_some() {
                        bridge(graph, matcher, a, b, cancel);
                    }
                }
            }
        }
        // While the camera follows a subject, only that is in view at both ends
        // of a bridge. Laps are sought where these links say the camera points.
        remove_inconsistent_skips(graph);
        graph.accepted = graph.links.iter().enumerate().map(|(i, l)| ((l.src, l.dst), i)).collect();
    }
    let spans_dis = |a: usize, b: usize| {
        adaptive && dis_frames[a.min(b)..=a.max(b)].iter().any(|&d| d)
    };
    // Once a pair of frames has matched, matches are all there is to see.
    let mut finds = watch::Finds::new(progress, frames);
    let search = |index| progress.viewer().offer(Stage::Revisits, FOOTAGE, || watch::frame(frames, index));
    if solver == TrackSolver::DisKeyframeBa {
        let total = frames.len().div_ceil(5);
        for (done, a) in (0..frames.len()).step_by(5).enumerate() {
            progress.set(Stage::Revisits, done, total);
            if finds.none() {
                search(a);
            }
            let mut reached = None;
            for step in [5, 10, 15, 30] {
                if cancel() {
                    return (dis_frames, 0);
                }
                let b = a + step;
                if b < frames.len() && frames[a].is_some() && frames[b].is_some() {
                    bridge(graph, matcher, a, b, cancel);
                    reached = graph.contains(a, b).then_some(b).or(reached);
                }
            }
            if let Some(b) = reached {
                finds.add(graph, a, b);
            }
        }
        finds.finish(graph);
        return (dis_frames, 0);
    }

    let all_keys = keys.clone();
    if use_ml {
        keys = spaced(graph, &keys, frames.len(), stride);
    }
    progress.set(Stage::Revisits, 0, keys.len());
    // Compute a rotational open-loop prediction using local links only so
    // predictions remain valid past 90° and across 360° laps.
    let focal_guess = graph.focal(None);
    for edge in &mut graph.links {
        if edge.dst - edge.src <= 30 {
            edge.r = ransac::estimate(
                &edge.points,
                graph.coords.extent,
                graph.coords.threshold,
                Some(Focals {
                    from: focal_guess,
                    to: focal_guess,
                    zooms: false,
                }),
                edge.h.as_ref(),
                0.20,
            );
        }
    }
    let rot_pred = chronological_initial(graph, frames.len(), keys[0], focal_guess, true);
    let rot_placed = rot_pred.poses.iter().flatten().count();
    let total_valid = frames.iter().flatten().count();
    let prediction = if graph.turns() && rot_placed * 5 >= total_valid * 4 {
        rot_pred
    } else {
        chronological_initial(graph, frames.len(), keys[0], 1.0, false)
    };
    let pred_yaws = if prediction.rotational {
        unwrapped_yaws(&prediction)
    } else {
        vec![None; frames.len()]
    };
    let thumbnails: Vec<_> = keys
        .iter()
        .map(|&i| thumbnail(frames[i].as_ref().unwrap()))
        .collect();
    let mut lap_links = Vec::<(usize, usize, f64)>::new();
    let mut lap_link_count = 0usize;
    for (key_index, &b) in keys.iter().enumerate() {
        if cancel() {
            return (dis_frames, lap_link_count);
        }
        progress.set(Stage::Revisits, key_index, keys.len());
        if finds.none() {
            search(b);
        }
        // The frame furthest back that this one was newly matched with.
        let mut furthest: Option<usize> = None;
        let mut tried = HashSet::new();
        let nearby: Vec<_> = if use_ml {
            // Tracking has linked most key frames up to 30 frames apart. This
            // reaches a little further, and only to key frames: finding the
            // points of yet another frame takes longer than matching them.
            keys[..key_index].iter().rfind(|&&a| b - a > 30).copied().into_iter().collect()
        } else {
            [5, 15, 30].into_iter().filter_map(|stride| b.checked_sub(stride)).collect()
        };
        for a in nearby {
            tried.insert(a);
            if b - a <= 45 && spans_dis(a, b) {
                continue;
            }
            let known = graph.contains(a, b);
            if matcher.attempt(graph, a, b, feature_method) && !known {
                furthest = Some(furthest.map_or(a, |other| other.min(a)));
            }
        }
        if let Some(&a) = key_index.checked_sub(1).and_then(|i| keys.get(i)) {
            if tried.insert(a) && !(b - a <= 45 && spans_dis(a, b)) {
                let known = graph.contains(a, b);
                if matcher.attempt(graph, a, b, feature_method) && !known {
                    furthest = Some(furthest.map_or(a, |other| other.min(a)));
                }
            }
        }
        let mut shortlist: Vec<_> = keys[..key_index]
            .iter()
            .enumerate()
            .filter(|&(_, &a)| {
                b - a > 30
                    && !tried.contains(&a)
                    && !(adaptive && (dis_frames[a] || dis_frames[b]))
            })
            .filter_map(|(i, &a)| {
                let similarity = thumbnails[i]
                    .iter()
                    .zip(thumbnails[key_index])
                    .map(|(x, y)| x * y)
                    .sum::<f64>();
                let mut bonus = 0.0;
                if prediction.rotational {
                    if let (Some(ya), Some(yb), Some(ra), Some(rb)) = (
                        pred_yaws[a],
                        pred_yaws[b],
                        prediction.poses[a],
                        prediction.poses[b],
                    ) {
                        let d_yaw = (yb - ya).abs();
                        let ang = angular_distance(ra, rb);
                        // Reject short non-reversing self-matches (e.g. a large
                        // moving subject followed by the camera).
                        if b - a <= 90 && d_yaw < std::f64::consts::FRAC_PI_2 && ang > 25_f64.to_radians() {
                            return None;
                        }
                        let wrap_diff = ((yb - ya + std::f64::consts::PI)
                            .rem_euclid(std::f64::consts::TAU)
                            - std::f64::consts::PI)
                            .abs();
                        if d_yaw > std::f64::consts::PI && (wrap_diff < 45_f64.to_radians() || ang < 40_f64.to_radians()) {
                            bonus = 0.30;
                        } else if ang < 25_f64.to_radians() {
                            bonus = 0.25;
                        }
                    }
                } else {
                    let overlap = prediction.relative(a, b).is_some_and(|p| {
                        geometry::safe_warp(p, graph.coords.extent) && gap(p, Mat3::IDENTITY) < 0.25
                    });
                    if overlap {
                        bonus = 0.25;
                    }
                }
                let score = similarity + bonus;
                (score > 0.30).then_some((score, a))
            })
            .collect();
        shortlist.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        for (_, a) in shortlist.into_iter().take(3) {
            let points = matcher.pair(a, b, feature_method, graph.coords);
            let ratio = if prediction.relative(a, b).is_some() {
                if b - a <= 90 { 0.45 } else { 0.35 }
            } else {
                0.20
            };
            // Guard against subject self-matches on short revisits with real yaw change.
            if prediction.rotational && b - a <= 120 {
                if let (Some(ya), Some(yb), Some(fit)) = (
                    pred_yaws[a],
                    pred_yaws[b],
                    graph.fit_at(&points, ratio, 1.0),
                ) {
                    let d_yaw = (yb - ya).abs();
                    if d_yaw > 30_f64.to_radians() && d_yaw < std::f64::consts::PI {
                        let rot_est = ransac::rotation(
                            &points,
                            &fit.indices,
                            (focal_guess, focal_guess),
                        );
                        if rot_est.is_some_and(|r| {
                            angular_distance(r, Mat3::IDENTITY) < 5_f64.to_radians()
                        }) {
                            continue;
                        }
                    }
                }
            }
            if graph.add(a, b, points, ratio) {
                if let (Some(ya), Some(yb)) = (pred_yaws[a], pred_yaws[b]) {
                    let d_yaw = (yb - ya).abs();
                    if d_yaw >= 240_f64.to_radians() {
                        lap_links.push((a, b, d_yaw));
                        lap_link_count += 1;
                    }
                }
                furthest = Some(a);
                break;
            }
        }
        if let Some(a) = furthest {
            finds.add(graph, a, b);
        }
    }
    // Dedicated dense inter-lap linking pass for 360°+ multi-lap shots to pin
    // pitch/roll/yaw across laps around the entire circle.
    if prediction.rotational && !keys.is_empty() {
        let (min_yaw, max_yaw) = pred_yaws.iter().flatten().fold(
            (f64::INFINITY, f64::NEG_INFINITY),
            |(lo, hi), &y| (lo.min(y), hi.max(y)),
        );
        let open_sweep = if min_yaw.is_finite() { max_yaw - min_yaw } else { 0.0 };
        if open_sweep >= 270_f64.to_radians() || !lap_links.is_empty() {
            if lap_links.is_empty() {
                let mut candidates = Vec::new();
                for (bi, &b) in keys.iter().enumerate() {
                    let Some(yb) = pred_yaws[b] else { continue };
                    for (ai, &a) in keys[..bi].iter().enumerate() {
                        if b - a <= 60
                            || graph.contains(a, b)
                            || (adaptive && (dis_frames[a] || dis_frames[b]))
                        {
                            continue;
                        }
                        let Some(ya) = pred_yaws[a] else { continue };
                        let d_yaw = (yb - ya).abs();
                        if !(260_f64.to_radians()..=460_f64.to_radians()).contains(&d_yaw) {
                            continue;
                        }
                        let sim: f64 = thumbnails[ai]
                            .iter()
                            .zip(thumbnails[bi])
                            .map(|(x, y)| x * y)
                            .sum();
                        let angle_pen = (d_yaw - std::f64::consts::TAU).abs() * 0.25;
                        candidates.push((sim - angle_pen, a, b, d_yaw));
                    }
                }
                candidates.sort_unstable_by(|x, y| y.0.total_cmp(&x.0));
                for (_, a, b, d_yaw) in candidates.into_iter().take(12) {
                    if cancel() {
                        return (dis_frames, lap_link_count);
                    }
                    let pts = matcher.pair(a, b, feature_method, graph.coords);
                    if graph.add(a, b, pts, 0.30) {
                        lap_links.push((a, b, d_yaw));
                        lap_link_count += 1;
                        finds.add(graph, a, b);
                        if lap_links.len() >= 3 {
                            break;
                        }
                    }
                }
            }
            let calibrated_yaws = if !lap_links.is_empty() {
                let mut ratios: Vec<f64> = lap_links
                    .iter()
                    .map(|&(_, _, d_yaw)| {
                        let k = (d_yaw / std::f64::consts::TAU).round().max(1.0);
                        d_yaw / (k * std::f64::consts::TAU)
                    })
                    .collect();
                ratios.sort_by(f64::total_cmp);
                let scale = ratios[ratios.len() / 2];
                let f_loop = (focal_guess * scale).clamp(0.4, 4.0);
                for edge in &mut graph.links {
                    if edge.dst - edge.src <= 30 {
                        edge.r = ransac::estimate(
                            &edge.points,
                            graph.coords.extent,
                            graph.coords.threshold,
                            Some(Focals {
                                from: f_loop,
                                to: f_loop,
                                zooms: false,
                            }),
                            edge.h.as_ref(),
                            0.20,
                        );
                    }
                }
                let cal = chronological_initial(graph, frames.len(), keys[0], f_loop, true);
                unwrapped_yaws(&cal)
            } else {
                pred_yaws.clone()
            };
            let base_yaw = calibrated_yaws[keys[0]].unwrap_or(0.0);
            let mut last_hard = None;
            for &b in &keys {
                if cancel() {
                    return (dis_frames, lap_link_count);
                }
                // A subject that the camera follows also looks the same on every
                // lap. Where there may be one, try fewer frames, look further since
                // the heading is less certain, and only match the scene.
                let hard = adaptive && dis_frames[b];
                if hard {
                    if last_hard.is_some_and(|last| b - last < stride) {
                        continue;
                    }
                    last_hard = Some(b);
                }
                let Some(yb) = calibrated_yaws[b] else { continue };
                if (yb - base_yaw).abs() <= 300_f64.to_radians() {
                    continue;
                }
                let mut matches_b: Vec<(f64, usize)> = keys
                    .iter()
                    .copied()
                    .filter(|&a| {
                        a + 60 < b
                            && !graph.contains(a, b)
                            && (hard || !(adaptive && dis_frames[a]))
                    })
                    .filter_map(|a| {
                        let ya = calibrated_yaws[a]?;
                        let d_yaw = (yb - ya).abs();
                        if d_yaw < 270_f64.to_radians() {
                            return None;
                        }
                        let wrap = ((yb - ya + std::f64::consts::PI)
                            .rem_euclid(std::f64::consts::TAU)
                            - std::f64::consts::PI)
                            .abs();
                        let reach = if hard { 32_f64 } else { 18.0 };
                        (wrap < reach.to_radians()).then_some((wrap, a))
                    })
                    .collect();
                matches_b.sort_unstable_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
                if hard {
                    let mut tried = Vec::<usize>::new();
                    let mut best = None::<(usize, Vec<Match>, Consensus)>;
                    for (_, a) in matches_b.drain(..) {
                        if cancel() {
                            return (dis_frames, lap_link_count);
                        }
                        if tried.iter().any(|&other| a.abs_diff(other) < stride) {
                            continue;
                        }
                        tried.push(a);
                        let mut pts = matcher.pair(a, b, Method::Sift, graph.coords);
                        slips::on_scene(graph, a, b, &mut pts);
                        let Some(fit) = graph.fit_at(&pts, 0.35, 1.0) else { continue };
                        let wide = [false, true].iter().all(|&end| {
                            ransac::spread(&pts, &fit.indices, graph.coords.extent, end) >= WIDE
                        });
                        if wide && best.as_ref().is_none_or(|(_, _, other)| fit.indices.len() > other.indices.len()) {
                            best = Some((a, pts, fit));
                        }
                    }
                    if let Some((a, pts, fit)) = best {
                        graph.replace(a, b, pts, 0.35, fit);
                        lap_link_count += 1;
                        finds.add(graph, a, b);
                    }
                }
                for (_, a) in matches_b.into_iter().take(2) {
                    if cancel() {
                        return (dis_frames, lap_link_count);
                    }
                    let pts = matcher.pair(a, b, feature_method, graph.coords);
                    let mut linked = graph.add(a, b, pts, 0.30);
                    if !linked && adaptive {
                        let dis_pts = matcher.pair(a, b, Method::Dis, graph.coords);
                        if let Some(fit) = graph.fit_at(&dis_pts, 0.30, 1.0) {
                            if ransac::spread(&dis_pts, &fit.indices, graph.coords.extent, true) >= 5 {
                                graph.replace(a, b, dis_pts, 0.30, fit);
                                linked = true;
                            }
                        }
                    }
                    if linked {
                        lap_link_count += 1;
                        finds.add(graph, a, b);
                    }
                }
            }
        }
    }
    if use_ml {
        // Where the shot is still in parts, as around a flash, more frames are
        // worth their time.
        let mut parts = graph.parts(frames.len());
        for &b in &all_keys {
            for a in [5, 15, 30].into_iter().filter_map(|stride| b.checked_sub(stride)) {
                if cancel() {
                    return (dis_frames, lap_link_count);
                }
                if !parts.joined(a, b) && matcher.attempt(graph, a, b, feature_method) {
                    parts.join(a, b);
                    finds.add(graph, a, b);
                }
            }
        }
    }
    finds.finish(graph);
    (dis_frames, lap_link_count)
}

#[derive(Clone, Copy)]
struct Candidate {
    node: usize,
    cost: f64,
}

impl PartialEq for Candidate {
    fn eq(&self, b: &Self) -> bool {
        self.node == b.node && self.cost.total_cmp(&b.cost).is_eq()
    }
}

impl Eq for Candidate {}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, b: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(b))
    }
}
impl Ord for Candidate {
    fn cmp(&self, b: &Self) -> std::cmp::Ordering {
        b.cost.total_cmp(&self.cost).then(self.node.cmp(&b.node))
    }
}

/// A first path along the best chain of links from the anchor. The zoom it gives
/// is only for shots that change it.
fn initial(graph: &Graph, count: usize, anchor: usize, focal: f64, rotational: bool) -> State {
    let mut neighbors = vec![Vec::new(); count];
    for edge in &graph.links {
        let fit = if rotational { &edge.r } else { &edge.h };
        let Some(fit) = fit else { continue };
        let quality = fit.indices.len() as f64 / edge.points.len() as f64;
        let cost = 1.0
            + fit.rms / graph.coords.threshold
            + (1.0 - quality)
            + 8.0 / fit.indices.len() as f64;
        let h = fit.matrix;
        let zoom = if rotational { fit.zoom } else { geometry::zoom(h).unwrap_or(1.0) };
        neighbors[edge.src].push((edge.dst, h, cost, zoom));
        neighbors[edge.dst].push((
            edge.src,
            if rotational {
                transpose(h)
            } else {
                h.inverse()
            },
            cost,
            zoom.recip(),
        ));
    }
    let mut poses = vec![None; count];
    let mut zoom = vec![1.0; count];
    let mut distance = vec![f64::INFINITY; count];
    let mut queue = BinaryHeap::new();
    distance[anchor] = 0.0;
    poses[anchor] = Some(Mat3::IDENTITY);
    queue.push(Candidate {
        node: anchor,
        cost: 0.0,
    });
    while let Some(Candidate { node, cost }) = queue.pop() {
        if cost > distance[node] {
            continue;
        }
        let pose = poses[node].unwrap();
        for &(next, warp, score, change) in &neighbors[node] {
            let cost = cost + score;
            if cost >= distance[next] {
                continue;
            }
            let next_pose = if rotational {
                Some(pose * transpose(warp))
            } else {
                normalize(pose * warp.inverse())
            };
            if let Some(next_pose) = next_pose {
                distance[next] = cost;
                poses[next] = Some(next_pose);
                zoom[next] = zoom[node] * change;
                queue.push(Candidate { node: next, cost });
            }
        }
    }
    State {
        poses,
        focal,
        zoom,
        rotational,
    }
}

fn remove_inconsistent_skips(graph: &mut Graph) {
    let mut bad = Vec::new();
    for (i, edge) in graph.links.iter().enumerate() {
        if (2..=45).contains(&(edge.dst - edge.src)) {
            if let (Some(chain), Some(estimate)) =
                (graph.temporal_warp(edge.src, edge.dst), &edge.h)
            {
                // Short direct matches should agree broadly with the local
                // route. Leave revisit links free to correct accumulated drift.
                let tol = graph.coords.threshold * (4.0 + (edge.dst - edge.src) as f64 * 0.45);
                if gap(chain, estimate.matrix) > tol {
                    bad.push(i);
                }
            }
        }
    }
    for i in bad {
        graph.links[i].h = None;
    }
    graph.links.retain(|edge| edge.h.is_some());
}

pub(crate) const OPTIMIZATION_STEPS: usize = ba::MAX_ITERATIONS + 2;

/// `report` gets the number of steps taken, whether that was the last, and the
/// path with its cost.
/// A first path preferring local links (`dst - src <= 30`) so closed loops
/// do not tear at a Dijkstra branch cut, falling back to long links only to
/// connect otherwise unreachable components.
fn chronological_initial(
    graph: &Graph,
    count: usize,
    anchor: usize,
    focal: f64,
    rotational: bool,
) -> State {
    let mut local = vec![Vec::new(); count];
    let mut long = vec![Vec::new(); count];
    for edge in &graph.links {
        let fit = if rotational { &edge.r } else { &edge.h };
        let Some(fit) = fit else { continue };
        let quality = fit.indices.len() as f64 / edge.points.len() as f64;
        let cost = 1.0
            + fit.rms / graph.coords.threshold
            + (1.0 - quality)
            + 8.0 / fit.indices.len() as f64;
        let h = fit.matrix;
        let zoom = if rotational { fit.zoom } else { geometry::zoom(h).unwrap_or(1.0) };
        let bucket = if edge.dst - edge.src <= 30 { &mut local } else { &mut long };
        bucket[edge.src].push((edge.dst, h, cost, zoom));
        bucket[edge.dst].push((
            edge.src,
            if rotational {
                transpose(h)
            } else {
                h.inverse()
            },
            cost,
            zoom.recip(),
        ));
    }
    let mut poses = vec![None; count];
    let mut zoom = vec![1.0; count];
    let mut distance = vec![f64::INFINITY; count];
    let mut queue = BinaryHeap::new();
    distance[anchor] = 0.0;
    poses[anchor] = Some(Mat3::IDENTITY);
    queue.push(Candidate {
        node: anchor,
        cost: 0.0,
    });
    let relax = |neighbors: &[Vec<(usize, Mat3, f64, f64)>],
                 poses: &mut [Option<Mat3>],
                 zoom: &mut [f64],
                 distance: &mut [f64],
                 queue: &mut BinaryHeap<Candidate>| {
        while let Some(Candidate { node, cost }) = queue.pop() {
            if cost > distance[node] {
                continue;
            }
            let pose = poses[node].unwrap();
            for &(next, warp, score, change) in &neighbors[node] {
                let cost = cost + score;
                if cost >= distance[next] {
                    continue;
                }
                let next_pose = if rotational {
                    Some(pose * transpose(warp))
                } else {
                    normalize(pose * warp.inverse())
                };
                if let Some(next_pose) = next_pose {
                    distance[next] = cost;
                    poses[next] = Some(next_pose);
                    zoom[next] = zoom[node] * change;
                    queue.push(Candidate { node: next, cost });
                }
            }
        }
    };
    relax(&local, &mut poses, &mut zoom, &mut distance, &mut queue);
    // Bridge any still-unreachable components using long revisit links.
    for node in 0..count {
        if poses[node].is_some() {
            for &(next, warp, score, change) in &long[node] {
                if poses[next].is_some() {
                    continue;
                }
                let pose = poses[node].unwrap();
                let next_pose = if rotational {
                    Some(pose * transpose(warp))
                } else {
                    normalize(pose * warp.inverse())
                };
                if let Some(next_pose) = next_pose {
                    let cost = distance[node] + score + 100.0;
                    if cost < distance[next] {
                        distance[next] = cost;
                        poses[next] = Some(next_pose);
                        zoom[next] = zoom[node] * change;
                        queue.push(Candidate { node: next, cost });
                    }
                }
            }
        }
    }
    relax(&local, &mut poses, &mut zoom, &mut distance, &mut queue);
    State {
        poses,
        focal,
        zoom,
        rotational,
    }
}

fn calibrate_loop_closure(graph: &mut Graph, count: usize, anchor: usize, focal: f64, cancel: &dyn Fn() -> bool) -> State {
    let mut state = chronological_initial(graph, count, anchor, focal, true);
    let yaws = unwrapped_yaws(&state);
    let long_links: Vec<(usize, usize, f64)> = graph
        .links
        .iter()
        .enumerate()
        .filter_map(|(i, edge)| {
            if edge.dst - edge.src <= 30 || edge.r.is_none() {
                return None;
            }
            let d_yaw = (yaws[edge.dst]? - yaws[edge.src]?).abs();
            (d_yaw >= 240_f64.to_radians()).then_some((i, edge.dst - edge.src, d_yaw))
        })
        .collect();
    if long_links.is_empty() {
        return state;
    }
    let mut ratios: Vec<f64> = long_links
        .iter()
        .map(|&(_, _, d_yaw)| {
            let k = (d_yaw / std::f64::consts::TAU).round().max(1.0);
            d_yaw / (k * std::f64::consts::TAU)
        })
        .collect();
    ratios.sort_by(f64::total_cmp);
    let f_est = (focal * ratios[ratios.len() / 2]).clamp(0.4, 4.0);
    // 1D focal search scoring revisit rotational agreement.
    let mut best_f = f_est;
    let mut best_err = f64::INFINITY;
    for step in 0..15 {
        if cancel() {
            return state;
        }
        let mult = 0.7 + (0.65 * step as f64) / 14.0;
        let f_try = (f_est * mult).clamp(0.4, 4.0);
        let mut trial_graph_links = Vec::with_capacity(graph.links.len());
        for edge in &graph.links {
            let r = if edge.dst - edge.src <= 30 {
                edge.h.as_ref().and_then(|h| {
                    ransac::rotation(&edge.points, &h.indices, (f_try, f_try))
                })
            } else {
                None
            };
            trial_graph_links.push((edge.src, edge.dst, r));
        }
        // Propagate rotation along local chain only for scoring.
        let mut local_rot = vec![None; count];
        local_rot[anchor] = Some(Mat3::IDENTITY);
        let mut adj = vec![Vec::new(); count];
        for (src, dst, r) in trial_graph_links {
            if let Some(r) = r {
                adj[src].push((dst, transpose(r)));
                adj[dst].push((src, r));
            }
        }
        let mut q = VecDeque::new();
        q.push_back(anchor);
        while let Some(u) = q.pop_front() {
            let pose = local_rot[u].unwrap();
            for &(v, step_r) in &adj[u] {
                if local_rot[v].is_none() {
                    local_rot[v] = Some(pose * step_r);
                    q.push_back(v);
                }
            }
        }
        let mut err = 0.0;
        let mut scored = 0;
        for &(idx, _, _) in &long_links {
            let edge = &graph.links[idx];
            let (Some(ra), Some(rb), Some(h)) = (local_rot[edge.src], local_rot[edge.dst], edge.h.as_ref()) else {
                continue;
            };
            let Some(obs) = ransac::rotation(&edge.points, &h.indices, (f_try, f_try)) else {
                continue;
            };
            let pred = transpose(rb) * ra;
            err += angular_distance(pred, obs);
            scored += 1;
        }
        if scored > 0 && err < best_err {
            best_err = err;
            best_f = f_try;
        }
    }
    graph.fit_rotations(best_f, None, cancel);
    state = chronological_initial(graph, count, anchor, best_f, true);
    // Smoothly distribute residual closure discrepancy across the earliest wide loop.
    if let Some(&(idx, _, _)) = long_links.iter().min_by_key(|&&(_, span, _)| span) {
        let edge = &graph.links[idx];
        if let (Some(ra), Some(rb), Some(r_fit)) = (state.poses[edge.src], state.poses[edge.dst], edge.r.as_ref()) {
            let target_rb = ra * transpose(r_fit.matrix);
            let err_r = transpose(rb) * target_rb;
            let err_ang = angular_distance(err_r, Mat3::IDENTITY);
            if err_ang > 0.005 && err_ang < 60_f64.to_radians() {
                let span = (edge.dst - edge.src) as f64;
                for i in edge.src + 1..=edge.dst {
                    let t = (i - edge.src) as f64 / span;
                    let corr = slerp(Mat3::IDENTITY, err_r, t);
                    if let Some(pose) = state.poses[i].as_mut() {
                        *pose = *pose * corr;
                    }
                }
                for i in edge.dst + 1..count {
                    if let Some(pose) = state.poses[i].as_mut() {
                        *pose = *pose * err_r;
                    }
                }
            }
        }
    }
    state
}

fn fit_path(
    graph: &mut Graph,
    count: usize,
    anchor: usize,
    cancel: &dyn Fn() -> bool,
    report: &mut dyn FnMut(usize, bool, &Graph, &State, f64),
) -> State {
    remove_inconsistent_skips(graph);
    let focal = graph.focal(None);
    let mut homography = initial(graph, count, anchor, focal, false);
    let zoom = std::mem::replace(&mut homography.zoom, vec![1.0; count]);
    let placed = |state: &State| state.poses.iter().flatten().count();
    let n_homography = placed(&homography);
    graph.fit_rotations(focal, None, cancel);
    let mut rotation = calibrate_loop_closure(graph, count, anchor, focal, cancel);
    let mut fits = graph.turns() && placed(&rotation) * 100 >= n_homography * 95;
    let mut zooms = false;
    if !fits {
        // The camera may have zoomed.
        let before: Vec<_> = graph.links.iter_mut().map(|edge| edge.r.take()).collect();
        let focal = graph.search_focal(&zoom);
        graph.fit_rotations(focal, Some(&zoom), cancel);
        graph.reconnect(count, focal, &zoom, cancel);
        let zoomed = chronological_initial(graph, count, anchor, focal, true);
        if graph.turns() && placed(&zoomed) * 100 >= n_homography * 95 {
            (rotation, fits, zooms) = (zoomed, true, true);
        } else {
            for (edge, r) in graph.links.iter_mut().zip(before) {
                edge.r = r;
            }
        }
    }
    let cutoff = graph.coords.threshold * 0.85;
    let graph = &*graph;
    let each = |step, state: &State, score| report(step, false, graph, state, score);
    let (state, (steps, score)) = if !fits {
        let mut state = homography;
        let result = ba::optimize::<8>(&mut state, &graph.links, anchor, cutoff, cancel, each);
        (state, result)
    } else if zooms {
        let mut state = rotation;
        let result = ba::optimize::<4>(&mut state, &graph.links, anchor, cutoff, cancel, each);
        (state, result)
    } else {
        let mut state = rotation;
        let result = ba::optimize::<3>(&mut state, &graph.links, anchor, cutoff, cancel, each);
        (state, result)
    };
    report(steps, true, graph, &state, score);
    state
}

/// What is off by more than this part of the camera's motion moves by itself.
const MOVING_PART: f64 = 0.5;

fn output(graph: Graph, state: State, size: (usize, usize), lens: Option<Lens>) -> CameraPath {
    let mut path = CameraPath::from_affine(
        state
            .poses
            .iter()
            .enumerate()
            .map(|(i, pose)| {
                pose.and_then(|p| {
                    if state.rotational {
                        Some(graph.coords.matrix(between(p, state.focal_of(i), state.focal)))
                    } else if geometry::safe_quad(p, graph.coords.extent, false) {
                        Some(graph.coords.matrix(p))
                    } else {
                        None
                    }
                })
            })
            .collect(),
        size,
    );
    path.focal = state.focal * graph.coords.scale;
    path.lens = lens;
    if state.rotational {
        path.rotations = state.poses.clone();
        path.zoom = state.zoom.clone();
        let (mut previous, mut yaw, mut low, mut high) = (0.0, 0.0_f64, 0.0_f64, 0.0_f64);
        for pose in state.poses.iter().flatten() {
            let angle = pose.m[0][2].atan2(pose.m[2][2]);
            let delta = angle - previous;
            yaw += (delta + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
                - std::f64::consts::PI;
            low = low.min(yaw);
            high = high.max(yaw);
            previous = angle;
        }
        path.sweep = high - low;
        path.level = level_rotation(&path.rotations, path.sweep);
    }
    let mut counts = vec![0; state.poses.len()];
    let mut good = vec![HashMap::new(); state.poses.len()];
    let mut bad = vec![HashMap::new(); state.poses.len()];
    let mut moving = vec![HashMap::new(); state.poses.len()];
    let step = graph.coords.threshold * graph.coords.scale;
    let bin = |p: (f32, f32)| {
        (
            (f64::from(p.0) / step).round() as i32,
            (f64::from(p.1) / step).round() as i32,
        )
    };
    let seen = |x: f64, y: f64| {
        let (x, y) = lens.map_or((x, y), |lens| lens.bend_normalized(x, y));
        graph.coords.point(x, y)
    };
    for edge in &graph.links {
        let Some(h) = state.relative(edge.src, edge.dst) else {
            continue;
        };
        let inv = h.inverse();
        // Loop-closure outliers can be incorrect associations between widely
        // separated views. Short-baseline outliers are more reliable seeds.
        let local = edge.dst - edge.src <= 3;
        for &p in &edge.points {
            let (x, y) = seen(p.0, p.1);
            let (u, v) = seen(p.2, p.3);
            let error2 = ransac::error2(h, inv, p);
            if error2 <= graph.coords.threshold.powi(2) {
                for (i, point) in [(edge.src, (x, y)), (edge.dst, (u, v))] {
                    counts[i] += 1;
                    path.residuals[i] += error2;
                    good[i].insert(bin(point), point);
                }
                if edge.dst == edge.src + 1 {
                    let (x, y) = graph.coords.point(p.0, p.1);
                    let (u, v) = graph.coords.point(p.2, p.3);
                    path.motion[edge.dst].push((u, v, x, y));
                }
            } else if local {
                bad[edge.src].insert(bin((x, y)), (x, y));
                bad[edge.dst].insert(bin((u, v)), (u, v));
                let step = project(h, p.0, p.1).map_or(0.0, |q| (q.x - p.0).hypot(q.y - p.1));
                if error2 > (MOVING_PART * step).powi(2) {
                    moving[edge.src].insert(bin((x, y)), (x, y));
                    moving[edge.dst].insert(bin((u, v)), (u, v));
                }
            }
        }
    }
    for i in 0..counts.len() {
        if counts[i] > 0 {
            path.residuals[i] = (path.residuals[i] / counts[i] as f64).sqrt() * graph.coords.scale;
        }
        path.inliers[i].extend(good[i].values().copied());
        for (found, out) in [(&bad[i], &mut path.outliers[i]), (&moving[i], &mut path.moving[i])] {
            out.extend(found.iter().filter_map(|(cell, p)| (!good[i].contains_key(cell)).then_some(*p)));
        }
        let sort = |a: &(f32, f32), b: &(f32, f32)| a.1.total_cmp(&b.1).then(a.0.total_cmp(&b.0));
        path.inliers[i].sort_unstable_by(sort);
        path.outliers[i].sort_unstable_by(sort);
        path.moving[i].sort_unstable_by(sort);
    }
    path
}

/// Solve one globally consistent path from tracking luma and correspondence
/// loops. The legacy affine solver uses its existing pipeline and trajectory.
pub fn solve_camera_path(
    frames: &[Option<Arc<TrackFrame>>],
    size: (usize, usize),
    solver: TrackSolver,
    models: Option<&Path>,
    cancel: &dyn Fn() -> bool,
    progress: &Progress,
) -> Option<CameraPath> {
    if solver == TrackSolver::AffineLk || size.0 == 0 || size.1 == 0 || cancel() {
        return None;
    }
    let valid = |f: &TrackFrame| {
        f.width >= 8
            && f.height >= 8
            && f.width as usize * f.height as usize == f.luma.len()
            && f.scale.is_finite()
            && f.scale > 0.0
    };
    let frames: Vec<_> = frames
        .iter()
        .map(|f| f.as_ref().filter(|f| valid(f)).cloned())
        .collect();
    let anchor = frames.iter().position(Option::is_some)?;
    let coords = Coordinates::new(size, frames[anchor].as_ref()?.scale);
    let mut graph = Graph {
        coords,
        links: Vec::new(),
        accepted: HashMap::new(),
    };
    let mut matcher = Matcher::new(
        &frames,
        models.filter(|_| matches!(solver, TrackSolver::SuperPointLightGlueBa | TrackSolver::AdaptiveBa)),
    );
    let (rescued, lap_links) = schedule(&mut graph, &mut matcher, solver, cancel, progress);
    // SIFT seldom finds anything across such a gap, and takes long to try.
    if matches!(solver, TrackSolver::SuperPointLightGlueBa | TrackSolver::AdaptiveBa) && matcher.has_ml() {
        zoom::bridge_gaps(&mut graph, &mut matcher, Method::Ml, cancel, progress);
    }
    if cancel() {
        return None;
    }
    progress.set(Stage::Optimizing, 0, OPTIMIZATION_STEPS);
    // `fit_path` drops links, so the lens and its matches come from before it.
    let straight = lens::estimate(&graph, size, cancel).map(|lens| (lens, graph.straightened(lens)));
    let adaptive = solver == TrackSolver::AdaptiveBa;
    let solves = 1 + usize::from(straight.is_some()) + usize::from(adaptive);
    let mut solve = watch::Solve::new(progress, &frames, None, (0, solves));
    let state = fit_path(&mut graph, frames.len(), anchor, cancel, &mut |step, last, graph, state, score| {
        solve.step(step, last, graph, state, score);
    });
    if cancel() {
        return None;
    }
    let dis_rescued = rescued.iter().filter(|&&v| v).count();
    let mut state = state;
    let checks = registration::review(&mut graph, &mut state, &mut matcher, &rescued,
        adaptive, cancel, &|fraction| {
            let done = (OPTIMIZATION_STEPS as f64 * (1. + fraction) / solves as f64) as usize;
            progress.set(Stage::Optimizing, done.min(OPTIMIZATION_STEPS-1), OPTIMIZATION_STEPS);
        });
    if adaptive {
        progress.set(Stage::Optimizing, (2 * OPTIMIZATION_STEPS - 1) / solves, OPTIMIZATION_STEPS);
    }
    if cancel() { return None; }
    let mut plain = output(graph, state, size, None);
    plain.closure = checks;
    let print_stats = |path: &CameraPath| {
        if std::env::var_os("RESTFRAME_SOLVER_STATS").is_some() {
            let posed = path.to_anchor.iter().flatten().count();
            let mut max_step = 0.0_f64;
            for w in path.rotations.windows(2) {
                if let (Some(a), Some(b)) = (w[0], w[1]) {
                    max_step = max_step.max(angular_distance(a, b).to_degrees());
                }
            }
            eprintln!(
                "solver={solver:?} frames={} posed={posed} dis_rescued={dis_rescued} focal={:.1}px sweep={:.1}° max_step={max_step:.2}° lap_links={lap_links} closure={closure:?}",
                frames.len(),
                path.focal,
                path.sweep.to_degrees(),
                closure = path.closure,
            );
        }
    };
    let Some((lens, mut graph)) = straight else {
        print_stats(&plain);
        return Some(plain);
    };
    let mut solve = watch::Solve::new(progress, &frames, Some(lens), (solves - 1, solves));
    let state = fit_path(&mut graph, frames.len(), anchor, cancel, &mut |step, last, graph, state, score| {
        solve.step(step, last, graph, state, score);
    });
    if cancel() {
        return None;
    }
    // The lens was measured on rotations, and must not cost any frames.
    let posed = |poses: &[Option<Mat3>]| poses.iter().flatten().count();
    if !state.rotational || posed(&state.poses) < posed(&plain.to_anchor) {
        print_stats(&plain);
        return Some(plain);
    }
    let corrected = registration::measure_graph(&graph, &state);
    if plain.closure.verified() && !corrected.verified() {
        print_stats(&plain);
        return Some(plain);
    }
    let mut path = output(graph, state, size, Some(lens));
    path.closure = corrected;
    path.uncorrected = Some(Box::new(plain));
    print_stats(&path);
    Some(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::geometry::{intrinsics, rotate};

    const SIZE: (usize, usize) = (640, 384);

    fn matches(warp: Mat3, outliers: bool) -> Vec<Match> {
        let mut rng = 0x4f842e91_u32;
        let mut noise = || {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            f64::from(rng) / f64::from(u32::MAX)
        };
        let mut points = Vec::new();
        for row in 0..10 {
            for col in 0..17 {
                let x = (col as f64 - 8.0) * 0.050;
                let y = (row as f64 - 4.5) * 0.050;
                let p = project(warp, x, y).unwrap();
                if p.x.abs() >= 0.49 || p.y.abs() >= 0.29 {
                    continue;
                }
                if outliers && (col * 7 + row * 3) % 5 < 2 {
                    points.push((x, y, 0.92 * (noise() - 0.5), 0.55 * (noise() - 0.5), 0.9));
                } else {
                    points.push((x, y, p.x, p.y, 0.9));
                }
            }
        }
        points
    }

    fn new_graph() -> Graph {
        Graph {
            coords: Coordinates::new(SIZE, 1.0),
            links: Vec::new(),
            accepted: HashMap::new(),
        }
    }

    #[test]
    fn tracking_index_centers_lift_to_full_image_centers() {
        let small = TrackFrame {
            width: 320,
            height: 192,
            luma: Vec::new(),
            scale: 2.0,
        };
        let coords = Coordinates::new(SIZE, small.scale);
        let pair = coords.convert(vec![(0.0, 0.0, 12.0, 17.0, 1.0)], &small, &small)[0];
        assert_eq!(coords.point(pair.0, pair.1), (1.0, 1.0));
        assert_eq!(coords.point(pair.2, pair.3), (25.0, 35.0));
    }

    #[test]
    fn close_key_frames_are_skipped_unless_tracking_broke_between_them() {
        let mut graph = new_graph();
        for (a, b) in [(0, 5), (5, 10), (10, 15), (20, 25)] {
            assert!(graph.add(a, b, matches(Mat3::translation(0.02, 0.0), false), 0.20));
        }
        // Nothing links 15 and 20.
        assert_eq!(spaced(&graph, &[0, 5, 10, 15, 20, 25], 30, 8), [0, 10, 20]);
        assert_eq!(spaced(&graph, &[0, 15, 20, 25], 30, 8), [0, 15, 20]);
    }

    #[test]
    fn homography_guards_reject_an_unusable_frame_footprint() {
        let extent = (1.0, 0.6);
        let folded = Mat3 {
            m: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [3.0, 0.0, 1.0]],
        };
        assert!(!geometry::safe_quad(folded, extent, false));
        assert!(!geometry::safe_quad(Mat3::scale(10.0, 1.0), extent, false));
        let long_pan = Mat3::translation(1.5, 0.2);
        assert!(geometry::safe_quad(long_pan, extent, false));
        // A 5x zoom keeps its shape and is usable; a skewed shrink is not.
        assert!(geometry::safe_quad(Mat3::scale(0.2, 0.2), extent, false));
        assert!(!geometry::safe_quad(Mat3::scale(0.2, 0.2), extent, true));
        assert!(!geometry::safe_quad(Mat3::scale(0.2, 0.6), extent, false));
        assert!(!geometry::safe_quad(long_pan, extent, true));
    }

    #[test]
    fn rotation_and_focal_recover_through_wide_revisit_with_outliers() {
        let focal = 0.77;
        let known: Vec<_> = (0..23)
            .map(|i| {
                let step = i.min(22 - i) as f64;
                rotate([
                    0.015 * (step * 0.3).sin(),
                    step * 0.16,
                    0.02 * (step * 0.25).sin(),
                ])
            })
            .collect();
        let mut graph = new_graph();
        for i in 0..known.len() - 1 {
            if i == 5 || i == 6 {
                continue;
            }
            let warp = intrinsics(transpose(known[i + 1]) * known[i], focal);
            assert!(graph.add(i, i + 1, matches(warp, true), 0.20));
        }
        for (a, b) in [(5, 7), (1, 21), (2, 20), (0, 22)] {
            let warp = intrinsics(transpose(known[b]) * known[a], focal);
            assert!(graph.add(a, b, matches(warp, true), 0.20));
        }
        let state = fit_path(&mut graph, known.len(), 0, &|| false, &mut |_, _, _, _, _| {});
        assert!(state.rotational);
        assert!(
            (state.focal - focal).abs() * (SIZE.0 as f64) < 0.05,
            "{}",
            state.focal
        );
        let path = output(graph, state, SIZE, None);
        assert!(path.sweep > 1.70);
        assert!(path.to_anchor[6].is_none());
        assert!(!path.outliers[1].is_empty());
        let returned = path.to_anchor[22].unwrap();
        assert!(gap(returned, Mat3::IDENTITY) < 0.05);
        for (i, (predicted, expected)) in path.rotations.iter().zip(known).enumerate() {
            if i != 6 {
                let error = gap(
                    intrinsics(predicted.unwrap(), focal),
                    intrinsics(expected, focal),
                );
                assert!(error * (SIZE.0 as f64) < 0.05, "frame {i} error {error}");
            }
        }
    }

    #[test]
    fn what_turning_cannot_explain_uses_homographies() {
        let mut graph = new_graph();
        let pair = Mat3::affine(1.12, 0.08, 0.01, 0.0, 1.0, -0.01);
        for i in 0..3 {
            assert!(graph.add(i, i + 1, matches(pair, false), 0.20));
        }
        let state = fit_path(&mut graph, 4, 0, &|| false, &mut |_, _, _, _, _| {});
        assert!(!state.rotational);
        assert!(gap(state.relative(2, 3).unwrap(), pair) * (SIZE.0 as f64) < 0.05);
    }

    #[test]
    fn a_shot_that_zooms_while_it_tilts_keeps_its_turns() {
        // Tilts down by 88 degrees and zooms out twice, like a phone that changes
        // lenses on the way.
        let focal = 1.5;
        let zoom = |i: usize| match i { 0..=7 => 1.0, 8 => 0.8, 9 => 0.62, 10..=17 => 0.5, 18 => 0.38, _ => 0.27 };
        let known: Vec<_> = (0..28).map(|i| rotate([i as f64 * -0.057, 0.02 * (i as f64 * 0.4).sin(), 0.0])).collect();
        let mut graph = new_graph();
        for step in [1, 2, 3] {
            for i in 0..known.len() - step {
                let warp = between(transpose(known[i + step]) * known[i], focal * zoom(i), focal * zoom(i + step));
                let added = graph.add(i, i + step, matches(warp, true), 0.20);
                assert!(added || step > 1, "{i}");
            }
        }
        let state = fit_path(&mut graph, known.len(), 0, &|| false, &mut |_, _, _, _, _| {});
        assert!(state.rotational);
        assert!((state.focal / focal - 1.0).abs() < 0.01, "{}", state.focal);
        for (i, known) in known.iter().enumerate() {
            assert!((state.zoom[i] / zoom(i) - 1.0).abs() < 0.01, "frame {i}: {}", state.zoom[i]);
            let error = gap(transpose(*known) * state.poses[i].unwrap(), Mat3::IDENTITY);
            assert!(error < 0.01, "frame {i}: {error}");
        }
        let path = output(graph, state, SIZE, None);
        let bounds = crate::ofx::OfxRectI { x1: 0, y1: 0, x2: SIZE.0 as i32, y2: SIZE.1 as i32 };
        let plan = crate::panogif::ProjectedPlan::new(&path, bounds, crate::panogif::Projection::Auto, 1 << 24).unwrap();
        assert_eq!(plan.projection, crate::panogif::Projection::Cylindrical);
        for i in 0..known.len() {
            assert!((0..plan.h).step_by(8).any(|y| plan.canvas_to_source(i, plan.w / 2, y).is_some()), "frame {i} is missing");
        }
    }

    #[test]
    fn a_steady_shot_has_no_zoom() {
        let mut graph = new_graph();
        for i in 0..6 {
            let warp = intrinsics(rotate([0.0, 0.1, 0.01]), 0.8);
            assert!(graph.add(i, i + 1, matches(warp, true), 0.20));
        }
        let state = fit_path(&mut graph, 7, 0, &|| false, &mut |_, _, _, _, _| {});
        assert!(state.rotational);
        assert_eq!(state.zoom, [1.0; 7]);
    }

    #[test]
    fn a_zoom_between_two_frames_is_told_apart_from_the_turn() {
        for (focal, zoom) in [(0.7, 2.0), (1.4, 0.4), (3.0, 1.0)] {
            let h = between(rotate([0.2, -0.12, 0.05]), focal, focal * zoom);
            assert!((geometry::zoom(normalize(h).unwrap()).unwrap() - zoom).abs() < 1e-9);
        }
    }

    #[test]
    fn frames_a_large_zoom_apart_can_be_linked() {
        let warp = between(rotate([0.03, -0.02, 0.0]), 0.8, 0.8 * 3.2);
        let points: Vec<_> = (0..180).filter_map(|i| {
            let (u, v) = ((i % 15) as f64 * 0.06 - 0.42, (i / 15) as f64 * 0.045 - 0.25);
            let p = project(warp.inverse(), u, v)?;
            Some((p.x, p.y, u, v, 0.9))
        }).collect();
        let mut graph = new_graph();
        assert!(!graph.add(0, 1, points.clone(), 0.25));
        assert!(graph.add_at(0, 1, points, 0.25, 2.8));
        assert!(gap(graph.links[0].h.as_ref().unwrap().matrix, warp) < 1e-6);
    }

    #[test]
    fn optimizer_refines_an_incorrect_focal_seed() {
        let mut graph = new_graph();
        let focal = 0.68;
        for (a, b) in [(0, 1), (1, 2), (0, 2)] {
            let r = rotate([
                0.03 * (b - a) as f64,
                (b - a) as f64 * 0.13,
                0.02 * (b - a) as f64,
            ]);
            assert!(graph.add(a, b, matches(intrinsics(r, focal), true), 0.20));
            let edge = graph.links.last_mut().unwrap();
            let h = edge.h.as_ref().unwrap();
            edge.r = Some(Consensus {
                matrix: ransac::rotation(&edge.points, &h.indices, (0.95, 0.95)).unwrap(),
                zoom: 1.0,
                indices: h.indices.clone(),
                rms: h.rms,
            });
        }
        let mut state = initial(&graph, 3, 0, 0.95, true);
        ba::optimize::<3>(&mut state, &graph.links, 0, graph.coords.threshold, &|| {
            false
        }, |_, _, _| {});
        assert!(
            (state.focal - focal).abs() * (SIZE.0 as f64) < 0.05,
            "{}",
            state.focal
        );
    }

    #[test]
    fn adaptive_solver_rejects_large_moving_subject_hijack() {
        // Synthetic panning background with a large centered stationary sharp block
        // (simulating a camera tracking a go-kart that fills the middle of the frame).
        let (w, h) = (192u32, 144u32);
        let shift = 10.0f32;
        let render = |t: usize| {
            let mut luma = vec![0u8; (w * h) as usize];
            for y in 0..h {
                for x in 0..w {
                    let fx = x as f32;
                    let fy = y as f32;
                    // Smooth low-frequency textured background that pans horizontally.
                    let bx = fx + t as f32 * shift;
                    let by = fy;
                    let bg = 0.45
                        + 0.16 * (0.055 * bx + 0.08 * by).sin()
                        + 0.14 * (0.11 * bx - 0.13 * by).cos()
                        + 0.12 * (0.24 * bx + 0.09 * by).cos();
                    // Sharp high-contrast centered moving subject staying fixed in frame.
                    let in_kart = (48..144).contains(&x) && (36..108).contains(&y);
                    let val = if in_kart {
                        let checker = ((x / 6) + (y / 6)) % 2;
                        let fine = ((x * 3 + y * 5) % 11) as f32 / 11.0;
                        if checker == 0 { 0.12 + 0.18 * fine } else { 0.85 - 0.15 * fine }
                    } else {
                        bg
                    };
                    luma[(y * w + x) as usize] = (val.clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
            Some(Arc::new(TrackFrame {
                width: w,
                height: h,
                luma,
                scale: 1.0,
            }))
        };
        let frames: Vec<_> = (0..5).map(render).collect();
        let coords = Coordinates::new((w as usize, h as usize), 1.0);
        let mut graph = Graph {
            coords,
            links: Vec::new(),
            accepted: HashMap::new(),
        };
        let mut matcher = Matcher::new(&frames, None);
        schedule(&mut graph, &mut matcher, TrackSolver::AdaptiveBa, &|| false, &Progress::default());
        let link = &graph.links[*graph.accepted.get(&(0, 1)).expect("frame 0->1 linked")];
        let fit = link.h.as_ref().expect("homography fitted");
        let moved = project(fit.matrix, 0.0, 0.0).unwrap();
        let dx_px = moved.x * coords.scale;
        // True background moves left by -shift pixels; a hijacked subject stays near 0.
        assert!(
            (dx_px + shift as f64).abs() < 2.5,
            "expected background shift ~-{shift} px, got {dx_px:.2} px"
        );
    }

    #[test]
    fn lap_verification_needs_independent_background_support() {
        let mut graph = new_graph();
        let state = State {
            poses: (0..61).map(|i| Some(rotate([0., (i as f64 * 9.).to_radians(), 0.]))).collect(),
            zoom: vec![1.;61], focal: 1., rotational: true,
        };
        let points = matches(Mat3::IDENTITY, false);
        assert!(graph.add(0, 40, points.clone(), 0.2));
        assert!(!registration::measure_graph(&graph, &state).verified());
        // A second match with incompatible motion must not validate the first.
        assert!(graph.add(5, 45, matches(Mat3::translation(0.13,0.), false), 0.2));
        assert!(!registration::measure_graph(&graph, &state).verified());
        assert!(graph.add(2, 42, points, 0.2));
        let check = registration::measure_graph(&graph, &state);
        assert!(check.verified(), "{check:?}");
        assert_eq!(check.pairs, 2);
    }

    #[test]
    fn full_circle_revisits_calibrate_focal_and_level_horizon() {
        // 1.8 turns (648°) tilted around a horizontal plane with 15° tilt.
        let focal = 0.82;
        let tilt = rotate([0.26, 0.0, -0.18]);
        let frames_n = 73; // 9° per frame = 648°
        let known: Vec<Mat3> = (0..frames_n)
            .map(|i| tilt * rotate([0.0, (i as f64 * 9.0).to_radians(), 0.0]) * transpose(tilt))
            .collect();
        let mut graph = new_graph();
        for i in 0..frames_n - 1 {
            let warp = intrinsics(transpose(known[i + 1]) * known[i], focal);
            assert!(graph.add(i, i + 1, matches(warp, false), 0.20));
        }
        // Add inter-lap revisits 40 frames (360°) apart.
        for a in (0..frames_n - 40).step_by(5) {
            let b = a + 40;
            let warp = intrinsics(transpose(known[b]) * known[a], focal);
            assert!(graph.add(a, b, matches(warp, false), 0.20));
        }
        let state = fit_path(&mut graph, frames_n, 0, &|| false, &mut |_, _, _, _, _| {});
        assert!(state.rotational);
        assert!(
            (state.focal / focal - 1.0).abs() < 0.01,
            "expected focal {focal}, got {}",
            state.focal
        );
        let path = output(graph, state, SIZE, None);
        assert!(path.sweep > 600_f64.to_radians(), "sweep {}", path.sweep.to_degrees());
        let mut max_step = 0.0_f64;
        for w in path.rotations.windows(2) {
            if let (Some(a), Some(b)) = (w[0], w[1]) {
                max_step = max_step.max(angular_distance(a, b).to_degrees());
            }
        }
        assert!(max_step < 10.5, "max step {max_step:.2}°");
        // Verify horizon leveling flattens pitch variation across the full 360° loop.
        let level = path.level.expect("tilted 360 pan should produce level rotation");
        let (min_p, max_p) = path
            .rotations
            .iter()
            .flatten()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), r| {
                let lr = level * *r;
                let p = lr.m[1][2].atan2(lr.m[0][2].hypot(lr.m[2][2])).to_degrees();
                (lo.min(p), hi.max(p))
            });
        assert!(
            max_p - min_p < 1.0,
            "leveled pitch spread {:.2}° ({min_p:.2}°..{max_p:.2}°)",
            max_p - min_p
        );
    }
}
