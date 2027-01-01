//! Pictures of the solver at work. None of this changes what it finds.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::ba::State;
use super::geometry::{apply, project, ray, safe_quad};
use super::{Coordinates, Graph, Lens, Link, Match};
use crate::engine::pipeline::TrackFrame;
use crate::math::{v2, Mat3, Vec2};
use crate::progress::{Progress, Stage};
use crate::viewer::{CloseUp, Grey, Join, Mark, Matched, Pair, Route, Scene, Solving, COMPARISON, MATCHED, STEADY};

type Frames = [Option<Arc<TrackFrame>>];

/// How many frames back a detail is followed.
const TRAIL: usize = 8;
/// At most one detail is marked in each cell of a grid with this many columns.
const COLUMNS: f64 = 20.0;
/// The part of a frame's width and height that a close-up shows.
const WINDOW: f32 = 1.0 / 3.0;
/// Matches further apart than this fraction of the long side are more likely
/// to be wrong than to be put right by the solve.
const MAX_GAP: f64 = 0.1;
const OUTLINES: usize = 12;
/// Lines between matched frames: at most one in each of these parts.
const JOIN_GRID: (f32, f32) = (6.0, 5.0);
const MAX_IGNORED: usize = 6;
/// Frames further apart than this only match if the camera comes back, or
/// hardly moves.
const FAR: usize = 30;
/// The first match that is shown has to be this [`telling`], which takes a move
/// by about a tenth of the frame, unless none turns up for this long.
const TELLING: f64 = 0.07;
const PATIENCE: Duration = Duration::from_millis(900);

/// Solver coordinates to fractions of the frame.
fn unit(coords: Coordinates) -> Mat3 {
    Mat3::translation(0.5, 0.5) * Mat3::scale(coords.extent.0.recip(), coords.extent.1.recip())
}

fn place(coords: Coordinates, x: f64, y: f64) -> (f32, f32) {
    let p = unit(coords).transform_point(v2(x, y));
    (p.x as f32, p.y as f32)
}

pub(super) fn frame(frames: &Frames, index: usize) -> Option<Scene> {
    Some(Scene::Frame { image: Grey::of_track(frames[index].as_ref()?), frame: index })
}

/// What was matched between a frame and the one before it.
pub(super) fn tracked(graph: &Graph, frames: &Frames, index: usize) -> Option<Scene> {
    let link = |i: usize| {
        let before = i.checked_sub(1)?;
        graph.accepted.get(&(before, i)).map(|&at| &graph.links[at])
    };
    let Some(current) = link(index) else {
        // Without a match, old marks would be wrong. The first has none.
        return (index > 0).then(|| frame(frames, index)).flatten();
    };
    // A tracker that follows details starts from exactly where it left them,
    // so equal positions are the same detail.
    let back: Vec<HashMap<(u64, u64), (f64, f64)>> = (1..TRAIL)
        .map_while(|age| link(index.checked_sub(age)?))
        .map(|link| link.points.iter().map(|p| ((p.2.to_bits(), p.3.to_bits()), (p.0, p.1))).collect())
        .collect();
    let used: HashSet<usize> = current.support(false).iter().copied().collect();
    let mut taken = HashSet::new();
    let marks = current.points.iter().enumerate().filter_map(|(i, p)| {
        let cell = |v: f64| (v / graph.coords.extent.0 * COLUMNS).floor() as i32;
        if !taken.insert((cell(p.2), cell(p.3))) {
            return None;
        }
        let mut trail = vec![(p.2, p.3), (p.0, p.1)];
        for earlier in &back {
            let (x, y) = trail[trail.len() - 1];
            let Some(&from) = earlier.get(&(x.to_bits(), y.to_bits())) else { break };
            trail.push(from);
        }
        Some(Mark {
            trail: trail.into_iter().map(|(x, y)| place(graph.coords, x, y)).collect(),
            used: used.contains(&i),
        })
    }).collect();
    Some(Scene::Tracked { image: Grey::of_track(frames[index].as_ref()?), frame: index, marks })
}

/// Two frames that were found to match, and the details that show it.
pub(super) fn matched(graph: &Graph, frames: &Frames, a: usize, b: usize) -> Option<Scene> {
    let link = &graph.links[*graph.accepted.get(&(a, b))?];
    let unit = unit(graph.coords);
    let support = link.support(false);
    let used: HashSet<usize> = support.iter().copied().collect();
    let mut taken = HashSet::new();
    let mut ignored = 0;
    let joins = link.points.iter().enumerate().filter_map(|(i, p)| {
        let join = Join {
            earlier: place(graph.coords, p.0, p.1),
            later: place(graph.coords, p.2, p.3),
            used: used.contains(&i),
        };
        // One of each kind for each part of the frame, or it is all lines.
        let cell = |(x, y): (f32, f32)| ((x * JOIN_GRID.0) as i32, (y * JOIN_GRID.1) as i32);
        if !join.used && ignored == MAX_IGNORED || !taken.insert((join.used, cell(join.later))) {
            return None;
        }
        ignored += usize::from(!join.used);
        Some(join)
    }).collect();
    Some(Scene::Matched(Box::new(Matched {
        pair: Pair {
            earlier: Arc::new(Grey::of_track(frames[a].as_ref()?)),
            later: Arc::new(Grey::of_track(frames[b].as_ref()?)),
            frames: (a, b),
            warp: unit * link.h.as_ref()?.matrix * unit.inverse(),
        },
        joins,
        agree: (support.len(), link.points.len()),
    })))
}

/// Shows the most telling of the matches that were found since the last picture.
pub(super) struct Finds<'a> {
    progress: &'a Progress,
    frames: &'a Frames,
    /// Whether the frames are far apart, how much there is to see, and which.
    best: Option<((bool, f64), (usize, usize))>,
    shown: bool,
    since: Instant,
}

impl<'a> Finds<'a> {
    pub fn new(progress: &'a Progress, frames: &'a Frames) -> Self {
        Self { progress, frames, best: None, shown: false, since: Instant::now() }
    }

    /// Whether there is nothing to see yet.
    pub fn none(&self) -> bool {
        !self.shown
    }

    pub fn add(&mut self, graph: &Graph, a: usize, b: usize) {
        let telling = (b - a > FAR, telling(graph, a, b));
        if self.best.is_none_or(|(most, _)| telling > most) {
            self.best = Some((telling, (a, b)));
        }
        if self.shown {
            let (best, frames) = (&mut self.best, self.frames);
            self.progress.viewer().offer(Stage::Revisits, MATCHED, || {
                let (_, (a, b)) = best.take()?;
                matched(graph, frames, a, b)
            });
        } else if telling.1 >= TELLING || self.since.elapsed() > PATIENCE {
            self.show_first(graph);
        }
    }

    fn show_first(&mut self, graph: &Graph) {
        self.progress.viewer().insist(Stage::Revisits, MATCHED, || {
            let (_, (a, b)) = self.best.take()?;
            self.shown = true;
            matched(graph, self.frames, a, b)
        });
    }

    /// A quick search may be over before there was a reason to show anything.
    pub fn finish(mut self, graph: &Graph) {
        if !self.shown {
            self.show_first(graph);
        }
    }
}

/// How well a match shows what matching is for: the view moved by a good part
/// of the frame, the frames still overlap, and most details agree.
fn telling(graph: &Graph, a: usize, b: usize) -> f64 {
    let Some(link) = graph.accepted.get(&(a, b)).map(|&at| &graph.links[at]) else { return 0.0 };
    let moved = link.h.as_ref().and_then(|fit| project(fit.matrix, 0.0, 0.0))
        .map_or(0.0, |p| (p.x / graph.coords.extent.0).hypot(p.y / graph.coords.extent.1).min(1.0));
    moved * (1.0 - moved) * link.support(false).len() as f64 / link.points.len().max(1) as f64
}

/// The pair of frames that stands for the whole solve.
struct Chosen {
    earlier: Arc<Grey>,
    later: Arc<Grey>,
    frames: (usize, usize),
    points: Vec<Match>,
    center: (f32, f32),
    start: f64,
}

/// Median distance between the matches, in solver units.
fn gap(state: &State, frames: (usize, usize), points: &[Match]) -> Option<f64> {
    let h = state.relative(frames.0, frames.1)?;
    let mut errors = points.iter()
        .map(|p| project(h, p.0, p.1).map(|q| (q.x - p.2).hypot(q.y - p.3)))
        .collect::<Option<Vec<_>>>()?;
    let middle = errors.len() / 2;
    (!errors.is_empty()).then(|| *errors.select_nth_unstable_by(middle, f64::total_cmp).1)
}

/// The matches agree on enough of the frame to make a good demonstration.
fn well_spread(link: &Link, support: &[usize], coords: Coordinates) -> bool {
    let cells: HashSet<_> = support.iter().map(|&i| {
        let (x, y) = place(coords, link.points[i].2, link.points[i].3);
        ((x * 6.0) as i32, (y * 4.0) as i32)
    }).collect();
    support.len() >= 24 && cells.len() >= 8
}

/// The pair of frames that the starting path places worst, out of those with
/// plenty to look at. It is not simply a return to an earlier place, because
/// the starting path is made of such links and may already fit them.
fn choose(graph: &Graph, state: &State, frames: &Frames, lens: Option<Lens>) -> Option<Chosen> {
    let (link, support, _) = graph.links.iter().filter_map(|link| {
        let support = link.support(state.rotational);
        if !well_spread(link, support, graph.coords) || frames[link.src].is_none() || frames[link.dst].is_none() {
            return None;
        }
        let some: Vec<_> = support.iter().step_by(support.len().div_ceil(40)).map(|&i| link.points[i]).collect();
        let gap = gap(state, (link.src, link.dst), &some).filter(|gap| *gap < MAX_GAP)?;
        Some((link, support, gap))
    }).max_by(|a, b| a.2.total_cmp(&b.2))?;
    let points: Vec<_> = support.iter().map(|&i| link.points[i]).collect();
    let places: Vec<_> = points.iter().map(|p| place(graph.coords, p.2, p.3)).collect();
    // Look where most of the matches are.
    let edge = |v: f32| v.clamp(WINDOW / 2.0, 1.0 - WINDOW / 2.0);
    let center = places.iter().step_by(places.len().div_ceil(40)).map(|&(x, y)| (edge(x), edge(y)))
        .max_by_key(|c| places.iter()
            .filter(|p| (p.0 - c.0).abs() < WINDOW / 2.0 && (p.1 - c.1).abs() < WINDOW / 2.0)
            .count())?;
    let picture = |index: usize| {
        let image = Grey::of_track(frames[index].as_ref()?);
        let Some(lens) = lens else { return Some(Arc::new(image)) };
        // The path describes frames without distortion.
        let (to, from) = (unit(graph.coords), unit(graph.coords).inverse());
        Some(Arc::new(image.moved(|p: Vec2| {
            let p = from.transform_point(p);
            let (x, y) = lens.bend_normalized(p.x, p.y);
            to.transform_point(v2(x, y))
        })))
    };
    let frames = (link.src, link.dst);
    Some(Chosen {
        earlier: picture(frames.0)?,
        later: picture(frames.1)?,
        frames,
        center,
        start: gap(state, frames, &points)?,
        points,
    })
}

/// The direction of a ray as an angle across and an angle down, with the first
/// one within half a turn of `near`.
fn angles([x, y, z]: [f64; 3], near: f64) -> (f64, f64) {
    use std::f64::consts::{PI, TAU};
    let across = x.atan2(z);
    (near + (across - near + PI).rem_euclid(TAU) - PI, y.atan2(x.hypot(z)))
}

/// Where the camera looked in each frame, and the outlines of some frames. A
/// camera that turns is drawn by angle, because on a flat map a wide pan would
/// run off to infinity.
fn route(state: &State, extent: (f64, f64), outlines: usize) -> (Route, Vec<[(f32, f32); 4]>) {
    let corners = [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)].map(|(x, y)| (x * extent.0, y * extent.1));
    let every = state.poses.len().div_ceil(outlines.max(1)).max(1);
    let small = |(x, y): (f64, f64)| (x as f32, y as f32);
    let (mut route, mut frames, mut near) = (Vec::with_capacity(state.poses.len()), Vec::new(), 0.0);
    for (i, pose) in state.poses.iter().enumerate() {
        let outlined = i % every == every / 2;
        route.push(pose.and_then(|pose| {
            if state.rotational {
                let center = angles(apply(pose, [0.0, 0.0, 1.0]), near);
                near = center.0;
                if outlined {
                    frames.push(corners.map(|(x, y)| small(angles(apply(pose, ray(x, y, state.focal_of(i))), near))));
                }
                return Some(small(center));
            }
            if !safe_quad(pose, extent, false) {
                return None;
            }
            let at = |(x, y)| project(pose, x, y).map(|p| small((p.x, p.y)));
            if outlined {
                if let [Some(a), Some(b), Some(c), Some(d)] = corners.map(at) {
                    frames.push([a, b, c, d]);
                }
            }
            at((0.0, 0.0))
        }));
    }
    (route, frames)
}

/// Follows one solve, for the progress display and for the pictures.
pub(super) struct Solve<'a> {
    progress: &'a Progress,
    frames: &'a Frames,
    lens: Option<Lens>,
    /// Which solve this is, out of how many.
    turn: (usize, usize),
    start: Option<(State, Arc<Route>, f64)>,
    chosen: Option<Option<Chosen>>,
    trend: Vec<f32>,
}

impl<'a> Solve<'a> {
    pub fn new(progress: &'a Progress, frames: &'a Frames, lens: Option<Lens>, turn: (usize, usize)) -> Self {
        Self { progress, frames, lens, turn, start: None, chosen: None, trend: Vec::new() }
    }

    /// Called with the path before each step, and once more with the last.
    pub fn step(&mut self, step: usize, last: bool, graph: &Graph, state: &State, score: f64) {
        let steps = super::OPTIMIZATION_STEPS;
        let done = if last { steps - 1 } else { (step + 1).min(steps - 1) };
        self.progress.set(Stage::Optimizing, (self.turn.0 * steps + done) / self.turn.1, steps);
        let (start, ghost, first_score) = self.start.get_or_insert_with(|| {
            (state.clone(), Arc::new(route(state, graph.coords.extent, 0).0), score)
        });
        self.trend.push(if *first_score > 0.0 { (score / *first_score) as f32 } else { 0.0 });
        let make = || {
            let chosen = self.chosen.get_or_insert_with(|| choose(graph, start, self.frames, self.lens));
            let unit = unit(graph.coords);
            let pair = chosen.as_ref().and_then(|chosen| {
                let warp = state.relative(chosen.frames.0, chosen.frames.1)?;
                let pixels = |gap: f64| (gap * graph.coords.scale) as f32;
                Some(CloseUp {
                    pair: Pair {
                        earlier: Arc::clone(&chosen.earlier),
                        later: Arc::clone(&chosen.later),
                        frames: chosen.frames,
                        warp: unit * warp * unit.inverse(),
                    },
                    center: chosen.center,
                    gap: (pixels(chosen.start), pixels(gap(state, chosen.frames, &chosen.points)?)),
                })
            });
            let (now, outlines) = route(state, graph.coords.extent, OUTLINES);
            Some(Scene::Solving(Box::new(Solving {
                step,
                steps: super::ba::MAX_ITERATIONS,
                lens: self.lens.is_some(),
                pair,
                trend: self.trend.clone(),
                start: Arc::clone(ghost),
                now,
                outlines,
            })))
        };
        let viewer = self.progress.viewer();
        if last {
            viewer.insist(Stage::Optimizing, COMPARISON, make);
        } else {
            viewer.offer(Stage::Optimizing, STEADY, make);
        }
    }
}
