//! One progress bar for a whole batch, or for a single video.
//!
//! Every video gets a stretch of the bar in proportion to its frames, divided
//! into sections by how long each phase usually takes. The position comes only
//! from completed work, so it never moves back. The time left is worked out
//! separately, because estimates do change in both directions.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::timing::plan_seconds;
use crate::progress::{PhasePlan, Progress, ProgressSnapshot, Stage};

/// What a stretch of the bar stands for. Phases that take turns, or are too
/// short to see, share one.
const SECTIONS: &[(&str, &[Stage])] = &[
    ("Decode source video", &[Stage::Decoding]),
    ("Track camera", &[Stage::Reading, Stage::Tracking]),
    ("Match revisits", &[Stage::Revisits]),
    ("Optimize camera path", &[Stage::Optimizing]),
    ("Match exposure", &[Stage::Exposure]),
    ("Build panorama", &[Stage::Panorama]),
    ("Find subject", &[Stage::Subject]),
    ("Find loop", &[Stage::Looping]),
    ("Render and write frames", &[Stage::Rendering, Stage::Compressing, Stage::Writing]),
    ("Finalize export", &[Stage::Finalizing]),
];

/// How quickly the shown finish time follows the estimate, in seconds. A job
/// with little time left has to follow sooner to be of use.
fn settle(left: f64) -> f64 {
    (left / 4.0).clamp(0.5, 4.0)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClipState {
    Waiting,
    Running,
    Done,
    /// Failed or cancelled.
    Stopped,
}

#[derive(Clone, Debug)]
pub struct SectionView {
    pub label: &'static str,
    /// The phase that takes most of the section's time.
    pub stage: Stage,
    /// Share of this video's time that the section usually takes.
    pub share: f64,
    pub end: f64,
}

/// One video's stretch of the bar. Positions run from 0 to 1 over the batch.
#[derive(Clone, Debug)]
pub struct ClipView {
    /// Index in the list of jobs.
    pub job: usize,
    pub frames: usize,
    pub start: f64,
    pub end: f64,
    pub sections: Vec<SectionView>,
    pub state: ClipState,
}

#[derive(Clone, Debug)]
pub struct TimelineView {
    pub clips: Vec<ClipView>,
    pub position: f64,
    pub elapsed: Duration,
    pub remaining: Duration,
}

struct Clip {
    job: usize,
    frames: usize,
    /// Seconds each phase should take, before any correction.
    expected: Vec<(Stage, f64)>,
    /// Frames that were going to be rendered.
    output: usize,
    /// Section index and its share of the clip. Fixed once the clip starts.
    sections: Vec<(usize, f64)>,
    state: ClipState,
    timing: Option<Arc<Progress>>,
    /// Completed share of this clip, which only grows.
    reached: f64,
}

/// Time that phases took, against what was expected of them.
#[derive(Clone, Default)]
struct Evidence(Vec<(Stage, f64, f64)>);

impl Evidence {
    fn add(&mut self, stage: Stage, took: f64, expected: f64) {
        match self.0.iter_mut().find(|entry| entry.0 == stage) {
            Some(entry) => {
                entry.1 += took;
                entry.2 += expected;
            }
            None => self.0.push((stage, took, expected)),
        }
    }

    /// How much longer than planned `stage` takes here. A phase that has not
    /// run yet leans on the others, since a slow computer slows them all.
    fn factor(&self, stage: Stage) -> f64 {
        let (took, expected) = self.0.iter().fold((0.0, 0.0), |sum, e| (sum.0 + e.1, sum.1 + e.2));
        let overall = ((took + 2.0) / (expected + 2.0)).sqrt();
        let own = self.0.iter().find(|entry| entry.0 == stage).map_or((0.0, 0.0), |e| (e.1, e.2));
        (own.0 + overall) / (own.1 + 1.0)
    }
}

/// `(completed share, seconds spent)` of a phase.
fn phase_state(run: &ProgressSnapshot, stage: Stage) -> (f64, f64) {
    run.phases.iter().find(|phase| phase.stage == stage).map_or((0.0, 0.0), |phase| {
        let done = if phase.complete || phase.skipped {
            1.0
        } else if phase.total == 0 {
            0.0
        } else {
            (phase.done as f64 / phase.total as f64).min(1.0)
        };
        (done, phase.elapsed.as_secs_f64())
    })
}

/// How much of the planned output is still wanted. Trimming for a loop drops
/// frames, and so does running out of memory for previews.
fn output_share(run: &ProgressSnapshot, planned: usize) -> f64 {
    run.phases.iter()
        .find(|phase| phase.stage == Stage::Rendering && phase.total > 0 && planned > 0)
        .map_or(1.0, |phase| phase.total as f64 / planned as f64)
}

impl Clip {
    fn new(job: usize, frames: usize, plan: &[PhasePlan]) -> Self {
        let mut clip = Self {
            job,
            frames: frames.max(1),
            expected: plan.iter().map(|phase| (phase.stage, plan_seconds(phase))).collect(),
            output: plan.iter().find(|phase| phase.stage == Stage::Rendering).map_or(0, |phase| phase.total),
            sections: Vec::new(),
            state: ClipState::Waiting,
            timing: None,
            reached: 0.0,
        };
        clip.divide(&Evidence::default());
        clip
    }

    /// Give the room of phases that turned out not to be needed to the others.
    fn drop_skipped(&mut self, run: &ProgressSnapshot, evidence: &Evidence) {
        let planned = self.expected.len();
        self.expected.retain(|(stage, _)| !run.phases.iter().any(|phase| phase.stage == *stage && phase.skipped));
        if self.expected.len() < planned {
            self.divide(evidence);
        }
    }

    fn divide(&mut self, evidence: &Evidence) {
        let seconds: Vec<_> = SECTIONS.iter().map(|(_, stages)| {
            self.expected.iter()
                .filter(|(stage, _)| stages.contains(stage))
                .map(|&(stage, seconds)| seconds * evidence.factor(stage))
                .sum::<f64>()
        }).collect();
        let total: f64 = seconds.iter().sum();
        self.sections = seconds.into_iter().enumerate()
            .filter(|(_, seconds)| *seconds > 0.0)
            .map(|(section, seconds)| (section, seconds / total))
            .collect();
    }

    fn completed(&self, run: &ProgressSnapshot) -> f64 {
        self.sections.iter().map(|&(section, share)| {
            let (mut done, mut whole) = (0.0, 0.0);
            for &(stage, seconds) in &self.expected {
                if SECTIONS[section].1.contains(&stage) {
                    done += seconds * phase_state(run, stage).0;
                    whole += seconds;
                }
            }
            share * done / whole
        }).sum::<f64>().min(1.0)
    }

    fn seconds(&self, evidence: &Evidence) -> f64 {
        self.expected.iter().map(|&(stage, seconds)| seconds * evidence.factor(stage)).sum()
    }

    /// Time left on a running clip. Its own pace soon outweighs `evidence`.
    fn seconds_left(&self, run: &ProgressSnapshot, evidence: &Evidence) -> f64 {
        let output = output_share(run, self.output);
        self.expected.iter().map(|&(stage, planned)| {
            let mut planned = planned * evidence.factor(stage);
            if matches!(stage, Stage::Rendering | Stage::Compressing | Stage::Writing | Stage::Finalizing) {
                planned *= output;
            }
            let (done, spent) = phase_state(run, stage);
            if done < 0.02 {
                (planned - spent).max(planned * 0.2)
            } else {
                let trust = 0.15;
                planned * (1.0 - done) * (spent / planned.max(1e-6) + trust) / (done + trust)
            }
        }).sum::<f64>() + run.overhead.as_secs_f64()
    }
}

#[derive(Default)]
struct State {
    started: Option<Instant>,
    clips: Vec<Clip>,
    evidence: Evidence,
    /// Shown finish time and when it was last moved, in seconds from the start.
    finish: Option<(f64, f64)>,
}

#[derive(Default)]
pub struct Timeline(Mutex<State>);

impl Timeline {
    /// Lay out the videos that will be processed: job index, frames and phases.
    pub(super) fn plan(&self, clips: Vec<(usize, usize, Vec<PhasePlan>)>) {
        let mut state = self.0.lock().unwrap();
        state.started = Some(Instant::now());
        state.clips = clips.into_iter().map(|(job, frames, plan)| Clip::new(job, frames, &plan)).collect();
    }

    /// Follow a single job from the phases it has planned.
    pub fn follow(timing: &Arc<Progress>) -> Self {
        let mut clip = Clip::new(0, 1, &timing.plan());
        clip.state = ClipState::Running;
        clip.timing = Some(Arc::clone(timing));
        Self(Mutex::new(State { started: Some(Instant::now()), clips: vec![clip], ..State::default() }))
    }

    pub(super) fn begin(&self, job: usize, timing: &Arc<Progress>) {
        if let Some(clip) = self.0.lock().unwrap().clips.iter_mut().find(|clip| clip.job == job) {
            clip.state = ClipState::Running;
            clip.timing = Some(Arc::clone(timing));
        }
    }

    pub(super) fn end(&self, job: usize, success: bool) {
        let mut state = self.0.lock().unwrap();
        let State { clips, evidence, .. } = &mut *state;
        let Some(clip) = clips.iter_mut().find(|clip| clip.job == job) else { return };
        let run = clip.timing.take().and_then(|timing| timing.snapshot());
        clip.state = if success { ClipState::Done } else { ClipState::Stopped };
        if let Some(run) = run.filter(|_| success) {
            for &(stage, expected) in &clip.expected {
                evidence.add(stage, phase_state(&run, stage).1, expected);
            }
            // What this computer is slow at shows in the videos still to come.
            for clip in clips.iter_mut().filter(|clip| clip.state == ClipState::Waiting) {
                clip.divide(evidence);
            }
        }
    }

    /// `None` until the videos have been measured, or if there is nothing to do.
    pub fn view(&self) -> Option<TimelineView> {
        let mut state = self.0.lock().unwrap();
        let State { started, clips, evidence, finish } = &mut *state;
        let elapsed = (*started)?.elapsed();
        let frames: usize = clips.iter().map(|clip| clip.frames).sum();
        if frames == 0 {
            return None;
        }

        let mut position = 0.0;
        let mut left = 0.0;
        let mut pace = evidence.clone();
        for clip in clips.iter_mut() {
            if let Some(run) = clip.timing.as_ref().and_then(|timing| timing.snapshot()) {
                if run.finished {
                    // `Stopped` leaves the bar where it was.
                    clip.reached = if run.success { 1.0 } else { clip.reached };
                    continue;
                }
                clip.drop_skipped(&run, evidence);
                clip.reached = clip.reached.max(clip.completed(&run));
                left += clip.seconds_left(&run, evidence);
                for &(stage, expected) in &clip.expected {
                    let (done, spent) = phase_state(&run, stage);
                    if done >= 0.1 {
                        pace.add(stage, spent, expected * done);
                    }
                }
            }
        }
        let mut at = 0;
        let views = clips.iter().map(|clip| {
            let start = at as f64 / frames as f64;
            at += clip.frames;
            let end = at as f64 / frames as f64;
            match clip.state {
                ClipState::Waiting => left += clip.seconds(&pace),
                ClipState::Running => position = start + (end - start) * clip.reached,
                ClipState::Done | ClipState::Stopped => position = end,
            }
            let mut section_end = start;
            ClipView {
                job: clip.job,
                frames: clip.frames,
                start,
                end,
                sections: clip.sections.iter().map(|&(section, share)| {
                    section_end += share * (end - start);
                    let (label, stages) = SECTIONS[section];
                    let longest = clip.expected.iter()
                        .filter(|(stage, _)| stages.contains(stage))
                        .max_by(|a, b| a.1.total_cmp(&b.1));
                    SectionView {
                        label,
                        stage: longest.map_or(stages[0], |(stage, _)| *stage),
                        share,
                        end: section_end,
                    }
                }).collect(),
                state: clip.state,
            }
        }).collect();

        let now = elapsed.as_secs_f64();
        let (shown, moved) = finish.unwrap_or((now + left, now));
        let shown = shown + (now + left - shown) * (1.0 - (-(now - moved) / settle(left)).exp());
        *finish = Some((shown, now));
        Some(TimelineView {
            clips: views,
            position,
            elapsed,
            remaining: Duration::from_secs_f64((shown - now).max(0.0)),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn phases() -> Vec<PhasePlan> {
        vec![
            PhasePlan::new(Stage::Decoding, 10, 0.1),
            PhasePlan::new(Stage::Panorama, 10, 0.5),
            PhasePlan::new(Stage::Rendering, 10, 0.3),
            PhasePlan::new(Stage::Writing, 10, 0.1),
        ]
    }

    #[test]
    fn frames_set_the_width_of_a_video_and_time_the_width_of_a_phase() {
        let timeline = Timeline::default();
        assert!(timeline.view().is_none());
        timeline.plan(vec![(0, 300, phases()), (2, 100, phases())]);
        let view = timeline.view().unwrap();
        assert_eq!((view.clips[0].start, view.clips[0].end), (0.0, 0.75));
        assert_eq!((view.clips[1].job, view.clips[1].end), (2, 1.0));
        let shares: Vec<_> = view.clips[0].sections.iter().map(|s| (s.label, (s.share * 100.0).round())).collect();
        assert_eq!(shares, [("Decode source video", 10.0), ("Build panorama", 50.0), ("Render and write frames", 40.0)]);
        assert!((view.remaining.as_secs_f64() - 20.0).abs() < 0.1);
    }

    #[test]
    fn the_position_never_moves_back() {
        let timeline = Timeline::default();
        timeline.plan(vec![(0, 100, phases()), (1, 100, phases())]);
        let mut last = 0.0;
        let mut check = |expected: f64| {
            let view = timeline.view().unwrap();
            let position = view.position;
            assert!(position >= last, "{position} after {last}");
            // The second video is divided by what the first one took.
            let exact = view.clips[0].state != ClipState::Done || [0.5, 1.0].contains(&expected);
            assert!(!exact || (position - expected).abs() < 1e-9, "{position} instead of {expected}");
            last = position;
        };
        for clip in 0..2 {
            let base = clip as f64 * 0.5;
            let run = Arc::new(Progress::new(phases()));
            timeline.begin(clip, &run);
            run.set(Stage::Decoding, 5, 10);
            check(base + 0.025);
            run.set(Stage::Panorama, 0, 10);
            check(base + 0.05);
            // A phase that turns out longer, or starts over, holds the bar still.
            run.set(Stage::Panorama, 5, 10);
            check(base + 0.175);
            run.set(Stage::Panorama, 5, 40);
            check(base + 0.175);
            run.set(Stage::Panorama, 10, 10);
            for _ in 0..10 {
                run.enter(Stage::Rendering);
                run.advance(Stage::Rendering);
                run.enter(Stage::Writing);
                run.advance(Stage::Writing);
            }
            check(base + 0.5);
            run.finish(true);
            check(base + 0.5);
            timeline.end(clip, true);
            check(base + 0.5);
        }
    }

    #[test]
    fn a_slow_phase_raises_the_estimate_for_later_videos() {
        let mut evidence = Evidence::default();
        assert_eq!(evidence.factor(Stage::Panorama), 1.0);
        evidence.add(Stage::Panorama, 60.0, 20.0);
        evidence.add(Stage::Rendering, 20.0, 20.0);
        assert!((2.8..3.1).contains(&evidence.factor(Stage::Panorama)));
        assert!((0.9..1.1).contains(&evidence.factor(Stage::Rendering)));
        assert!((1.2..1.6).contains(&evidence.factor(Stage::Tracking)));
    }

    #[test]
    fn a_single_job_follows_what_is_skipped_trimmed_and_finished() {
        let run = Arc::new(Progress::new(phases()));
        let timeline = Timeline::follow(&run);
        let view = timeline.view().unwrap();
        assert_eq!((view.position, view.clips[0].sections.len()), (0.0, 3));
        assert!((view.remaining.as_secs_f64() - 10.0).abs() < 0.1);

        // A panorama kept from last time leaves only the frames to draw, and
        // half of those are no longer wanted.
        run.replan(PhasePlan::new(Stage::Rendering, 5, 0.3));
        run.replan(PhasePlan::new(Stage::Writing, 5, 0.1));
        run.enter(Stage::Rendering);
        run.advance(Stage::Rendering);
        run.frame_ready();
        let view = timeline.view().unwrap();
        assert_eq!(view.clips[0].sections.len(), 1);
        assert!((view.position - 0.15).abs() < 1e-9, "{}", view.position);
        let left = {
            let state = timeline.0.lock().unwrap();
            state.clips[0].seconds_left(&run.snapshot().unwrap(), &state.evidence)
        };
        assert!(left < 2.0, "{left}");

        run.finish(false);
        assert!((timeline.view().unwrap().position - 0.15).abs() < 1e-9);
        let run = Arc::new(Progress::new(phases()));
        let timeline = Timeline::follow(&run);
        run.enter(Stage::Rendering);
        run.finish(true);
        assert_eq!(timeline.view().unwrap().position, 1.0);
    }

    #[test]
    fn a_failed_video_passes_its_stretch_and_teaches_nothing() {
        let timeline = Timeline::default();
        timeline.plan(vec![(0, 100, phases()), (1, 300, phases())]);
        let run = Arc::new(Progress::new(phases()));
        timeline.begin(0, &run);
        run.set(Stage::Decoding, 1, 10);
        run.finish(false);
        timeline.end(0, false);
        let view = timeline.view().unwrap();
        assert_eq!(view.position, 0.25);
        assert_eq!(view.clips[0].state, ClipState::Stopped);
        assert!(timeline.0.lock().unwrap().evidence.0.is_empty());
    }
}
