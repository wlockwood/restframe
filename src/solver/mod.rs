mod ba;
mod dis;
mod geometry;
mod klt;
mod lens;
#[cfg(feature = "ml")]
pub mod ml;
mod patch;
mod ransac;
mod sift;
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
use geometry::{between, normalize, project, transpose};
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
    /// RMS reprojection error in full-resolution pixels per frame.
    pub residuals: Vec<f64>,
    /// Inlier (x, y, previous_x, previous_y) measurements indexed by the later frame.
    pub motion: Vec<Vec<(f32, f32, f32, f32)>>,
    /// Range of unwrapped optical-axis yaw angles, in radians.
    pub sweep: f64,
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
            residuals: vec![0.0; len],
            motion: vec![Vec::new(); len],
            sweep: 0.0,
            lens: None,
            uncorrected: None,
        }
    }

    pub fn with_correction(&self, on: bool) -> &Self {
        self.uncorrected.as_deref().filter(|_| !on).unwrap_or(self)
    }
}

struct Link {
    src: usize,
    dst: usize,
    points: Vec<Match>,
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
            graph.add(link.src, link.dst, points, 0.20);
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

fn schedule(
    graph: &mut Graph,
    matcher: &mut Matcher<'_>,
    solver: TrackSolver,
    cancel: &dyn Fn() -> bool,
    progress: &Progress,
) {
    let frames = matcher.frames;
    let mut keys = Vec::new();
    let mut tracker = None;
    let mut last = None;
    let mut observed = VecDeque::<(usize, HashMap<usize, (f64, f64)>)>::new();
    let stride = if solver == TrackSolver::SuperPointLightGlueBa {
        8
    } else {
        15
    };
    let feature_method = if solver == TrackSolver::SuperPointLightGlueBa {
        Method::Ml
    } else {
        Method::Sift
    };
    let need_klt = matches!(
        solver,
        TrackSolver::KltRotationBa | TrackSolver::SuperPointLightGlueBa
    );
    progress.set(Stage::Tracking, 0, frames.len());
    for (b, frame) in frames.iter().enumerate() {
        if cancel() {
            return;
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
                        let points = tracked.iter().map(|p| p.point).collect();
                        accepted = graph.add(
                            a,
                            b,
                            graph
                                .coords
                                .convert(points, frames[a].as_ref().unwrap(), frame),
                            0.20,
                        );
                        for (i, points) in &observed {
                            let interval = b - i;
                            if (interval != 5 && interval != 15 && interval != 30)
                                && !(key && (8..=30).contains(&interval))
                            {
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
                let method = if solver == TrackSolver::DisKeyframeBa {
                    Method::Dis
                } else {
                    feature_method
                };
                for gap in [b - a, 2, 3, 5, 10, 15, 30] {
                    if cancel() {
                        return;
                    }
                    if let Some(i) = b.checked_sub(gap) {
                        if matcher.attempt(graph, i, b, method) && gap > 1 {
                            break;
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
                    return;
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
        return;
    }

    let all_keys = keys.clone();
    if solver == TrackSolver::SuperPointLightGlueBa {
        keys = spaced(graph, &keys, frames.len(), stride);
    }
    progress.set(Stage::Revisits, 0, keys.len());
    let prediction = initial(graph, frames.len(), keys[0], 1.0, false);
    let thumbnails: Vec<_> = keys
        .iter()
        .map(|&i| thumbnail(frames[i].as_ref().unwrap()))
        .collect();
    for (key_index, &b) in keys.iter().enumerate() {
        if cancel() {
            return;
        }
        progress.set(Stage::Revisits, key_index, keys.len());
        if finds.none() {
            search(b);
        }
        // The frame furthest back that this one was newly matched with.
        let mut furthest: Option<usize> = None;
        let mut tried = HashSet::new();
        let nearby: Vec<_> = if solver == TrackSolver::SuperPointLightGlueBa {
            // Tracking has linked most key frames up to 30 frames apart. This
            // reaches a little further, and only to key frames: finding the
            // points of yet another frame takes longer than matching them.
            keys[..key_index].iter().rfind(|&&a| b - a > 30).copied().into_iter().collect()
        } else {
            [5, 15, 30].into_iter().filter_map(|stride| b.checked_sub(stride)).collect()
        };
        for a in nearby {
            tried.insert(a);
            let known = graph.contains(a, b);
            if matcher.attempt(graph, a, b, feature_method) && !known {
                furthest = Some(furthest.map_or(a, |other| other.min(a)));
            }
        }
        if let Some(&a) = key_index.checked_sub(1).and_then(|i| keys.get(i)) {
            if tried.insert(a) {
                let known = graph.contains(a, b);
                if matcher.attempt(graph, a, b, feature_method) && !known {
                    furthest = Some(furthest.map_or(a, |other| other.min(a)));
                }
            }
        }
        let mut shortlist: Vec<_> = keys[..key_index]
            .iter()
            .enumerate()
            .filter(|&(_, &a)| b - a > 30 && !tried.contains(&a))
            .map(|(i, &a)| {
                let similarity = thumbnails[i]
                    .iter()
                    .zip(thumbnails[key_index])
                    .map(|(x, y)| x * y)
                    .sum::<f64>();
                // A near-identity prediction indicates a revisit even when
                // exposure changes spoil the thumbnail. Thumbnails also
                // shortlist candidates across disconnected intervals.
                let overlap = prediction.relative(a, b).is_some_and(|p| {
                    geometry::safe_warp(p, graph.coords.extent) && gap(p, Mat3::IDENTITY) < 0.25
                });
                (similarity + if overlap { 0.25 } else { 0.0 }, a)
            })
            .filter(|(score, _)| *score > 0.30)
            .collect();
        shortlist.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        for (_, a) in shortlist.into_iter().take(3) {
            let points = matcher.pair(a, b, feature_method, graph.coords);
            let ratio = if prediction.relative(a, b).is_some() {
                0.45
            } else {
                0.20
            };
            if graph.add(a, b, points, ratio) {
                furthest = Some(a);
                break;
            }
        }
        if let Some(a) = furthest {
            finds.add(graph, a, b);
        }
    }
    if solver == TrackSolver::SuperPointLightGlueBa {
        // Where the shot is still in parts, as around a flash, more frames are
        // worth their time.
        let mut parts = graph.parts(frames.len());
        for &b in &all_keys {
            for a in [5, 15, 30].into_iter().filter_map(|stride| b.checked_sub(stride)) {
                if cancel() {
                    return;
                }
                if !parts.joined(a, b) && matcher.attempt(graph, a, b, feature_method) {
                    parts.join(a, b);
                    finds.add(graph, a, b);
                }
            }
        }
    }
    finds.finish(graph);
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
        if (3..=30).contains(&(edge.dst - edge.src)) {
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
    let mut rotation = initial(graph, count, anchor, focal, true);
    let mut fits = graph.turns() && placed(&rotation) * 100 >= n_homography * 95;
    let mut zooms = false;
    if !fits {
        // The camera may have zoomed.
        let before: Vec<_> = graph.links.iter_mut().map(|edge| edge.r.take()).collect();
        let focal = graph.search_focal(&zoom);
        graph.fit_rotations(focal, Some(&zoom), cancel);
        graph.reconnect(count, focal, &zoom, cancel);
        let zoomed = initial(graph, count, anchor, focal, true);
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
    }
    let mut counts = vec![0; state.poses.len()];
    let mut good = vec![HashMap::new(); state.poses.len()];
    let mut bad = vec![HashMap::new(); state.poses.len()];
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
            }
        }
    }
    for i in 0..counts.len() {
        if counts[i] > 0 {
            path.residuals[i] = (path.residuals[i] / counts[i] as f64).sqrt() * graph.coords.scale;
        }
        path.inliers[i].extend(good[i].values().copied());
        path.outliers[i].extend(
            bad[i]
                .iter()
                .filter_map(|(cell, p)| (!good[i].contains_key(cell)).then_some(*p)),
        );
        let sort = |a: &(f32, f32), b: &(f32, f32)| a.1.total_cmp(&b.1).then(a.0.total_cmp(&b.0));
        path.inliers[i].sort_unstable_by(sort);
        path.outliers[i].sort_unstable_by(sort);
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
        models.filter(|_| solver == TrackSolver::SuperPointLightGlueBa),
    );
    schedule(&mut graph, &mut matcher, solver, cancel, progress);
    // SIFT seldom finds anything across such a gap, and takes long to try.
    if solver == TrackSolver::SuperPointLightGlueBa {
        zoom::bridge_gaps(&mut graph, &mut matcher, Method::Ml, cancel, progress);
    }
    if cancel() {
        return None;
    }
    progress.set(Stage::Optimizing, 0, OPTIMIZATION_STEPS);
    // `fit_path` drops links, so the lens and its matches come from before it.
    let straight = lens::estimate(&graph, size, cancel).map(|lens| (lens, graph.straightened(lens)));
    let solves = 1 + usize::from(straight.is_some());
    let mut solve = watch::Solve::new(progress, &frames, None, (0, solves));
    let state = fit_path(&mut graph, frames.len(), anchor, cancel, &mut |step, last, graph, state, score| {
        solve.step(step, last, graph, state, score);
    });
    if cancel() {
        return None;
    }
    let plain = output(graph, state, size, None);
    let Some((lens, mut graph)) = straight else {
        return Some(plain);
    };
    let mut solve = watch::Solve::new(progress, &frames, Some(lens), (1, solves));
    let state = fit_path(&mut graph, frames.len(), anchor, cancel, &mut |step, last, graph, state, score| {
        solve.step(step, last, graph, state, score);
    });
    if cancel() {
        return None;
    }
    // The lens was measured on rotations, and must not cost any frames.
    let posed = |poses: &[Option<Mat3>]| poses.iter().flatten().count();
    if !state.rotational || posed(&state.poses) < posed(&plain.to_anchor) {
        return Some(plain);
    }
    let mut path = output(graph, state, size, Some(lens));
    path.uncorrected = Some(Box::new(plain));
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
}
