//! Grid-distributed sparse KLT tracks with normalized patch alignment.

use rayon::prelude::*;

use crate::engine::pipeline::TrackFrame;
use crate::motion::{Level, Pyramid};

use super::patch::{build, distance_sq, texture, Point, Template};
use super::Match;

const COLS: usize = 8;
const ROWS: usize = 6;
const QUOTA: usize = 6;
const SEPARATION: f32 = 10.0;

struct ActivePoint {
    id: usize,
    center: Point,
    displacement: Point,
}

pub(super) struct TrackedPoint {
    pub(super) id: usize,
    pub(super) point: Match,
}

pub(super) struct Tracker {
    previous: Pyramid,
    current: Pyramid,
    active: Vec<ActivePoint>,
    next_id: usize,
}

impl Tracker {
    pub(super) fn new(frame: &TrackFrame) -> Self {
        let mut tracker = Self {
            previous: Pyramid::new(),
            current: Pyramid::new(),
            active: Vec::with_capacity(COLS * ROWS * QUOTA),
            next_id: 0,
        };
        build(&mut tracker.previous, frame, 5);
        tracker.replenish();
        tracker
    }

    pub(super) fn advance(&mut self, frame: &TrackFrame) -> Vec<TrackedPoint> {
        build(&mut self.current, frame, 5);
        let tracked: Vec<_> = self
            .active
            .par_iter()
            .with_min_len(32)
            .map(|active| {
                let from = active.center;
                let predicted = [
                    from[0] + active.displacement[0],
                    from[1] + active.displacement[1],
                ];
                let (to, confidence) = align(&self.previous, &self.current, from, predicted)
                    .or_else(|| {
                        (predicted != from)
                            .then(|| align(&self.previous, &self.current, from, from))
                            .flatten()
                    })?;
                let (round_trip, back_confidence) = align(&self.current, &self.previous, to, from)?;
                (distance_sq(from, round_trip) <= 1.0).then_some((
                    ActivePoint {
                        id: active.id,
                        center: to,
                        displacement: [to[0] - from[0], to[1] - from[1]],
                    },
                    TrackedPoint {
                        id: active.id,
                        point: (
                            f64::from(from[0] - 0.5),
                            f64::from(from[1] - 0.5),
                            f64::from(to[0] - 0.5),
                            f64::from(to[1] - 0.5),
                            confidence.min(back_confidence).min(1.0),
                        ),
                    },
                ))
            })
            .collect();

        self.active.clear();
        let mut observations = Vec::with_capacity(tracked.len());
        for (active, observation) in tracked.into_iter().flatten() {
            self.active.push(active);
            observations.push(observation);
        }
        std::mem::swap(&mut self.previous, &mut self.current);
        self.replenish();
        observations
    }

    fn replenish(&mut self) {
        let Some(level) = self.previous.levels.first() else {
            return;
        };
        let mut counts = [0; COLS * ROWS];
        for p in &self.active {
            counts[cell(p.center[0] as usize, p.center[1] as usize, level)] += 1;
        }
        if counts.iter().all(|&count| count >= QUOTA) {
            return;
        }

        let scores = texture(level);
        let mut candidates: [Vec<(f32, Point)>; COLS * ROWS] = std::array::from_fn(|_| Vec::new());
        let (w, h) = (level.w, level.h);
        let max_score = scores.iter().copied().fold(0.0, f32::max);
        let floor = (max_score * 0.001).max(1e-5);
        for y in 8..h.saturating_sub(8) {
            for x in 8..w.saturating_sub(8) {
                let bucket = cell(x, y, level);
                let index = y * w + x;
                let score = scores[index];
                if counts[bucket] >= QUOTA
                    || score < floor
                    || [index - w, index, index + w]
                        .into_iter()
                        .any(|row| scores[row - 1..=row + 1].iter().any(|&v| v > score))
                {
                    continue;
                }
                candidates[bucket].push((score, [x as f32 + 0.5, y as f32 + 0.5]));
            }
        }

        for (candidates, count) in candidates.iter_mut().zip(&mut counts) {
            candidates.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            for &(_, center) in candidates.iter() {
                if *count >= QUOTA {
                    break;
                }
                if self
                    .active
                    .iter()
                    .any(|p| distance_sq(p.center, center) < SEPARATION.powi(2))
                {
                    continue;
                }
                self.active.push(ActivePoint {
                    id: self.next_id,
                    center,
                    displacement: [0.0; 2],
                });
                self.next_id += 1;
                *count += 1;
            }
        }
    }
}

fn cell(x: usize, y: usize, level: &Level) -> usize {
    (x * COLS / level.w).min(COLS - 1) + COLS * (y * ROWS / level.h).min(ROWS - 1)
}

pub(super) fn align(from: &Pyramid, to: &Pyramid, p: Point, mut q: Point) -> Option<(Point, f32)> {
    for l in (0..from.depth().min(to.depth())).rev() {
        let scale = (1 << l) as f32;
        let p = [p[0] / scale, p[1] / scale];
        let seed = [q[0] / scale, q[1] / scale];
        let result = Template::new(&from.levels[l], p, 11)
            .and_then(|patch| patch.align(&to.levels[l], seed, 6));
        if let Some((target, correlation)) = result {
            if l == 0 {
                return (correlation >= 0.75).then_some((target, correlation));
            }
            if correlation > 0.45 {
                q = [target[0] * scale, target[1] * scale];
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracks_keep_identity_across_exposure_and_translation() {
        let start = super::super::patch::test_frame(0.0, 0.0, 1.0, 0.0);
        let second = super::super::patch::test_frame(3.2, -2.4, 0.65, 0.14);
        let third = super::super::patch::test_frame(6.4, -4.8, 1.02, -0.01);
        let mut tracker = Tracker::new(&start);
        let a = tracker.advance(&second);
        let b = tracker.advance(&third);
        let mut persistent = 0;
        for track in &b {
            if let Some(prior) = a.iter().find(|point| point.id == track.id) {
                let (x, y, u, v, _) = track.point;
                assert_eq!((x, y), (prior.point.2, prior.point.3));
                if ((u - prior.point.0) - 6.4).hypot((v - prior.point.1) + 4.8) < 0.35 {
                    persistent += 1;
                }
            }
        }
        assert!(persistent > 30, "{persistent} persistent accurate tracks");
    }
}
