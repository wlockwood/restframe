//! Timed progress shared by workers and the GUI.
use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::viewer::Viewer;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Decoding,
    Reading,
    Tracking,
    Revisits,
    Optimizing,
    Exposure,
    Panorama,
    Subject,
    Looping,
    Rendering,
    Compressing,
    Writing,
    Finalizing,
}

impl Stage {
    pub fn label(self) -> &'static str {
        match self {
            Self::Decoding => "Decode source video",
            Self::Reading => "Read tracking frames",
            Self::Tracking => "Track camera",
            Self::Revisits => "Match revisits",
            Self::Optimizing => "Optimize camera path",
            Self::Exposure => "Match exposure",
            Self::Panorama => "Build panorama",
            Self::Subject => "Find subject",
            Self::Looping => "Find loop",
            Self::Rendering => "Render frames",
            Self::Compressing => "Compress previews",
            Self::Writing => "Write frames",
            Self::Finalizing => "Finalize export",
        }
    }

    /// Whether this comes before the first finished frame.
    pub fn setup(self) -> bool {
        matches!(
            self,
            Self::Decoding
                | Self::Reading
                | Self::Tracking
                | Self::Revisits
                | Self::Optimizing
                | Self::Exposure
                | Self::Panorama
                | Self::Subject
                | Self::Looping
        )
    }
}

#[derive(Clone, Copy)]
pub struct PhasePlan {
    pub stage: Stage,
    pub total: usize,
    pub seconds_per_unit: f64,
}

impl PhasePlan {
    pub fn new(stage: Stage, total: usize, seconds_per_unit: f64) -> Self {
        Self {
            stage,
            total,
            seconds_per_unit,
        }
    }
}

#[derive(Clone)]
struct Phase {
    plan: PhasePlan,
    done: usize,
    prior_units: usize,
    samples: VecDeque<(usize, Duration)>,
    elapsed: Duration,
    visited: bool,
    complete: bool,
    skipped: bool,
    reused: bool,
}

impl From<PhasePlan> for Phase {
    fn from(plan: PhasePlan) -> Self {
        Self {
            plan,
            done: 0,
            prior_units: 0,
            samples: VecDeque::new(),
            elapsed: Duration::ZERO,
            visited: false,
            complete: false,
            skipped: false,
            reused: false,
        }
    }
}

#[derive(Default)]
struct Run {
    phases: Vec<Phase>,
    start: Option<Instant>,
    /// When the first phase began. Before that, the job waits for the worker.
    first: Option<Instant>,
    active: Option<(usize, Instant)>,
    end: Option<Instant>,
    success: bool,
}

impl Run {
    fn select(&mut self, stage: Stage, now: Instant) -> usize {
        self.start.get_or_insert(now);
        self.first.get_or_insert(now);
        let index = self
            .phases
            .iter()
            .position(|p| p.plan.stage == stage)
            .unwrap_or_else(|| {
                self.phases.push(PhasePlan::new(stage, 0, 0.0).into());
                self.phases.len() - 1
            });
        if !self.active.is_some_and(|(current, _)| current == index) {
            self.close_phase(now, true);
            let phase = &mut self.phases[index];
            if phase.complete && phase.plan.stage.setup() {
                phase.prior_units += phase.done;
                phase.done = 0;
            }
            phase.visited = true;
            phase.skipped = false;
            phase.reused = false;
            phase.complete = false;
            self.active = Some((index, now));
        }
        index
    }

    fn sample(&mut self, index: usize, now: Instant) {
        let phase = &mut self.phases[index];
        let completed = phase.prior_units + phase.done;
        if phase
            .samples
            .back()
            .is_some_and(|(units, _)| *units >= completed)
        {
            return;
        }
        let active = self.active.filter(|(current, _)| *current == index);
        let elapsed =
            phase.elapsed + active.map_or(Duration::ZERO, |(_, since)| now.duration_since(since));
        if phase.samples.len() == 7 {
            phase.samples.pop_front();
        }
        phase.samples.push_back((completed, elapsed));
    }

    fn close_phase(&mut self, now: Instant, complete_setup: bool) {
        if let Some((index, started)) = self.active.take() {
            let phase = &mut self.phases[index];
            phase.elapsed += now.duration_since(started);
            if complete_setup && phase.plan.stage.setup() {
                phase.complete = true;
                phase.done = phase.plan.total;
            }
        }
    }
}

#[derive(Default)]
pub struct Progress(Mutex<Run>, Viewer);

pub struct PhaseProgress {
    pub stage: Stage,
    pub done: usize,
    pub total: usize,
    pub elapsed: Duration,
    pub remaining: Option<Duration>,
    pub active: bool,
    pub complete: bool,
    pub skipped: bool,
    /// This step was skipped because its result was already available.
    pub reused: bool,
}

pub struct ProgressSnapshot {
    pub phases: Vec<PhaseProgress>,
    pub elapsed: Duration,
    pub remaining: Option<Duration>,
    /// Part of `remaining` that is spent between phases.
    pub overhead: Duration,
    pub finished: bool,
    pub success: bool,
}

impl Progress {
    pub fn new(plan: Vec<PhasePlan>) -> Self {
        Self(Mutex::new(Run {
            start: Some(Instant::now()),
            phases: plan.into_iter().map(Phase::from).collect(),
            ..Run::default()
        }), Viewer::default())
    }

    /// Pictures of the work, for a window that wants to show them.
    pub fn viewer(&self) -> &Viewer {
        &self.1
    }

    /// Reports completed units in a setup phase. A zero total denotes an
    /// indeterminate step whose initial ETA is a calibrated workload estimate.
    pub fn set(&self, stage: Stage, done: usize, total: usize) {
        let mut run = self.0.lock().unwrap();
        if run.end.is_some() {
            return;
        }
        let index = run.select(stage, Instant::now());
        let phase = &mut run.phases[index];
        if done < phase.done {
            // A cancelled setup can restart within a batch. Keep the units
            // already measured so the elapsed time still has a denominator.
            phase.prior_units += phase.done;
        }
        phase.done = done;
        phase.plan.total = total;
        run.sample(index, Instant::now());
    }

    pub fn enter(&self, stage: Stage) {
        let mut run = self.0.lock().unwrap();
        if run.end.is_some() {
            return;
        }
        let now = Instant::now();
        let index = run.select(stage, now);
        run.sample(index, now);
    }

    pub fn frame_ready(&self) {
        let mut run = self.0.lock().unwrap();
        for phase in &mut run.phases {
            if phase.plan.stage.setup() && !phase.visited {
                phase.skipped = true;
            }
        }
    }

    /// Mark stages whose results are cached, so this run will not enter them.
    /// Stages it has already entered keep their progress.
    pub fn reuse(&self, stages: &[Stage]) {
        let mut run = self.0.lock().unwrap();
        for phase in &mut run.phases {
            if stages.contains(&phase.plan.stage) && !phase.visited {
                phase.skipped = true;
                phase.reused = true;
            }
        }
    }

    /// Show the preparation another job is doing as if it were this one's, for a
    /// job that waits for the result.
    pub fn follow(&self, other: &Progress) {
        // Each job unpacks its source, or waits for that, by itself.
        let shared = |stage: Stage| stage.setup() && stage != Stage::Decoding;
        let (phases, active) = {
            let run = other.0.lock().unwrap();
            let phases: Vec<_> = run.phases.iter()
                .filter(|p| shared(p.plan.stage) && (p.visited || p.skipped))
                .cloned().collect();
            (phases, run.active.map(|(index, since)| (run.phases[index].plan.stage, since)))
        };
        let mut run = self.0.lock().unwrap();
        if run.end.is_some() {
            return;
        }
        let now = Instant::now();
        run.start.get_or_insert(now);
        run.first.get_or_insert(now);
        run.close_phase(now, false);
        for phase in phases {
            match run.phases.iter_mut().find(|own| own.plan.stage == phase.plan.stage) {
                Some(own) => *own = phase,
                None => run.phases.push(phase),
            }
        }
        if let Some((stage, since)) = active.filter(|active| shared(active.0)) {
            run.active = run.phases.iter().position(|p| p.plan.stage == stage).map(|index| (index, since));
        }
    }

    pub fn pause(&self) {
        self.0.lock().unwrap().close_phase(Instant::now(), false);
    }

    pub fn advance(&self, stage: Stage) {
        let mut run = self.0.lock().unwrap();
        if run.end.is_some() {
            return;
        }
        if let Some(index) = run.phases.iter().position(|p| p.plan.stage == stage) {
            run.phases[index].done += 1;
            run.sample(index, Instant::now());
        }
    }

    pub fn replan(&self, plan: PhasePlan) {
        let mut run = self.0.lock().unwrap();
        if let Some(phase) = run.phases.iter_mut().find(|phase| phase.plan.stage == plan.stage) {
            phase.plan = plan;
        }
    }

    /// The phases as planned so far.
    #[cfg(feature = "cli")]
    pub(crate) fn plan(&self) -> Vec<PhasePlan> {
        self.0.lock().unwrap().phases.iter().map(|phase| phase.plan).collect()
    }

    /// Add the phases of work that has just become known, or correct their
    /// estimates if they were planned earlier.
    pub fn plan_ahead(&self, plan: Vec<PhasePlan>) {
        let mut run = self.0.lock().unwrap();
        for next in plan {
            match run.phases.iter_mut().find(|phase| phase.plan.stage == next.stage) {
                Some(phase) => phase.plan = next,
                None => run.phases.push(next.into()),
            }
        }
    }

    pub fn estimate_preview_count(&self, remaining: usize) {
        let mut run = self.0.lock().unwrap();
        for phase in &mut run.phases {
            if matches!(phase.plan.stage, Stage::Rendering | Stage::Compressing) {
                phase.plan.total = phase.done.saturating_add(remaining);
            }
        }
    }

    pub fn finish(&self, success: bool) {
        let mut run = self.0.lock().unwrap();
        if run.end.is_some() {
            return;
        }
        let now = Instant::now();
        run.close_phase(now, success);
        run.end = Some(now);
        run.success = success;
    }

    pub fn snapshot(&self) -> Option<ProgressSnapshot> {
        let run = self.0.lock().unwrap();
        let start = run.start?;
        let now = run.end.unwrap_or_else(Instant::now);
        let finished = run.end.is_some();
        let speed_adjustment = machine_factor(&run.phases);
        let phases: Vec<_> = run
            .phases
            .iter()
            .enumerate()
            .map(|(index, phase)| {
                let active_for = run
                    .active
                    .filter(|(i, _)| *i == index)
                    .map(|(_, since)| now.duration_since(since));
                let elapsed = phase.elapsed + active_for.unwrap_or_default();
                let complete = phase.complete
                    || (finished && run.success && phase.visited)
                    || (active_for.is_none()
                        && phase.plan.total > 0
                        && phase.done >= phase.plan.total);
                PhaseProgress {
                    stage: phase.plan.stage,
                    done: phase.prior_units + phase.done,
                    total: phase.prior_units + phase.plan.total,
                    elapsed,
                    remaining: estimate(phase, elapsed, complete, finished, speed_adjustment),
                    active: active_for.is_some(),
                    complete,
                    reused: phase.reused,
                    skipped: phase.skipped || (finished && run.success && !phase.visited),
                }
            })
            .collect();
        let elapsed = now.duration_since(start);
        let working = run.first.map_or(Duration::ZERO, |first| now.saturating_duration_since(first));
        let overhead = if finished { Duration::ZERO } else { preview_dispatch_time(&phases, working) };
        let remaining = if finished {
            run.success.then_some(Duration::ZERO)
        } else {
            phases
                .iter()
                .filter(|p| !p.skipped)
                .try_fold(Duration::ZERO, |sum, p| p.remaining.map(|time| sum + time))
                .map(|work| work + overhead)
        };
        Some(ProgressSnapshot {
            phases,
            elapsed,
            remaining,
            overhead,
            finished,
            success: run.success,
        })
    }
}

fn preview_dispatch_time(phases: &[PhaseProgress], elapsed: Duration) -> Duration {
    let Some(previews) = phases
        .iter()
        .find(|phase| phase.stage == Stage::Compressing && phase.done >= 3)
    else {
        return Duration::ZERO;
    };
    let worker = phases.iter().map(|phase| phase.elapsed).sum::<Duration>();
    let units = previews.total.saturating_sub(previews.done);
    let per_frame = (elapsed.saturating_sub(worker).as_secs_f64() / previews.done as f64).min(0.1);
    Duration::from_secs_f64(per_frame * units as f64)
}

fn compute_bound(stage: Stage) -> bool {
    matches!(
        stage,
        Stage::Tracking
            | Stage::Revisits
            | Stage::Optimizing
            | Stage::Exposure
            | Stage::Panorama
            | Stage::Looping
            | Stage::Rendering
            | Stage::Compressing
    )
}

fn machine_factor(phases: &[Phase]) -> f64 {
    let mut ratios: Vec<_> = phases
        .iter()
        .filter(|p| {
            p.complete
                && compute_bound(p.plan.stage)
                && p.done >= 5
                && p.plan.seconds_per_unit > 0.0
                && p.elapsed.as_millis() >= 150
        })
        .map(|p| {
            p.elapsed.as_secs_f64() / ((p.prior_units + p.done) as f64 * p.plan.seconds_per_unit)
        })
        .collect();
    ratios.sort_unstable_by(f64::total_cmp);
    ratios
        .get(ratios.len() / 2)
        .map_or(1.0, |ratio| ratio.clamp(0.5, 2.0))
}

fn estimate(
    phase: &Phase,
    elapsed: Duration,
    complete: bool,
    finished: bool,
    machine_factor: f64,
) -> Option<Duration> {
    if complete || phase.skipped {
        return Some(Duration::ZERO);
    }
    if finished {
        return None;
    }
    let prior = if compute_bound(phase.plan.stage) {
        phase.plan.seconds_per_unit * machine_factor
    } else {
        phase.plan.seconds_per_unit
    };
    let elapsed = elapsed.as_secs_f64();
    let seconds = if phase.plan.total == 0 {
        // Keep an explicit unknown once an uncounted phase exceeds its estimate.
        (prior > elapsed).then_some(prior - elapsed)?
    } else {
        if phase.done == 0 && prior <= 0.0 {
            return None;
        }
        let completed = phase.prior_units + phase.done;
        let (old_units, old_time) = if phase.samples.len() == 7 {
            let (units, time) = phase.samples[0];
            (units, time.as_secs_f64())
        } else {
            (0, 0.0)
        };
        // Keep the seed influential until a short run of actual samples exists.
        let weight = if prior <= 0.0 {
            0.0
        } else if old_units > 0 {
            1.0
        } else {
            3.0
        };
        let samples = completed.saturating_sub(old_units);
        let rate = ((elapsed - old_time).max(0.0) + weight * prior) / (samples as f64 + weight);
        let units = phase.plan.total.saturating_sub(phase.done);
        rate * units.max(1) as f64
    };
    Duration::try_from_secs_f64(seconds).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combines_current_and_future_etas_and_measures_finished_phases() {
        let progress = Progress::new(vec![
            PhasePlan::new(Stage::Tracking, 20, 1.0),
            PhasePlan::new(Stage::Rendering, 10, 2.0),
            PhasePlan::new(Stage::Compressing, 10, 1.0),
        ]);
        assert_eq!(
            progress.snapshot().unwrap().remaining,
            Some(Duration::from_secs(50))
        );
        let started = Instant::now() - Duration::from_secs(10);
        {
            let mut run = progress.0.lock().unwrap();
            run.start = Some(started);
            let index = run.select(Stage::Tracking, started);
            run.phases[index].done = 5;
        }
        let active = progress.snapshot().unwrap();
        assert!(active.phases[0].active);
        assert!(active.remaining.unwrap() > Duration::from_secs(50));

        progress.enter(Stage::Rendering);
        progress.advance(Stage::Rendering);
        progress.enter(Stage::Compressing);
        progress.advance(Stage::Compressing);
        progress.enter(Stage::Rendering);
        progress.advance(Stage::Rendering);
        let run = progress.snapshot().unwrap();
        assert!(run.phases[0].complete);
        assert_eq!(run.phases[1].done, 2);
        assert_eq!(run.phases[2].done, 1);
        progress.finish(true);
        let run = progress.snapshot().unwrap();
        assert!(run.success && run.finished);
        assert_eq!(run.remaining, Some(Duration::ZERO));
        assert!(run.elapsed >= Duration::from_secs(10));
    }

    #[test]
    fn recent_samples_replace_an_expensive_startup() {
        let mut phase: Phase = PhasePlan::new(Stage::Rendering, 24, 0.025).into();
        phase.done = 12;
        phase.visited = true;
        for units in 6..=12 {
            phase
                .samples
                .push_back((units, Duration::from_millis(600 + units as u64 * 10)));
        }
        let remaining = estimate(&phase, Duration::from_millis(720), false, false, 1.0).unwrap();
        assert!(remaining < Duration::from_millis(160), "{remaining:?}");
        assert!(remaining > Duration::from_millis(100), "{remaining:?}");
    }

    #[test]
    fn restarting_setup_keeps_progress_samples_consistent() {
        let progress = Progress::new(vec![PhasePlan::new(Stage::Tracking, 20, 0.1)]);
        for i in 0..10 {
            progress.set(Stage::Tracking, i, 20);
        }
        progress.pause();
        progress.set(Stage::Tracking, 0, 20);
        let run = progress.snapshot().unwrap();
        assert_eq!(run.phases[0].done, 9);
        assert_eq!(run.phases[0].total, 29);
        assert!(run.remaining.is_some());
    }

    #[test]
    fn waiting_for_the_worker_is_not_a_cost_of_every_preview() {
        let progress = Progress::new(vec![
            PhasePlan::new(Stage::Rendering, 100, 0.001),
            PhasePlan::new(Stage::Compressing, 100, 0.001),
        ]);
        std::thread::sleep(Duration::from_millis(200));
        for _ in 0..5 {
            progress.enter(Stage::Rendering);
            progress.advance(Stage::Rendering);
            progress.enter(Stage::Compressing);
            progress.advance(Stage::Compressing);
        }
        // Spread over the frames, the wait would come to 3.8 seconds.
        assert!(progress.snapshot().unwrap().overhead < Duration::from_secs(1));
    }

    #[test]
    fn cached_stages_are_skipped_before_the_frame_is_ready() {
        let progress = Progress::new(vec![
            PhasePlan::new(Stage::Tracking, 20, 1.0),
            PhasePlan::new(Stage::Panorama, 20, 1.0),
        ]);
        progress.set(Stage::Panorama, 5, 20);
        progress.reuse(&[Stage::Tracking, Stage::Panorama]);
        let run = progress.snapshot().unwrap();
        assert!(run.phases[0].skipped && run.phases[0].reused);
        assert!(!run.phases[1].skipped);
        assert_eq!(run.phases[1].done, 5);
    }

    #[test]
    fn skips_reused_setup_and_freezes_cancelled_work() {
        let progress = Progress::new(vec![
            PhasePlan::new(Stage::Tracking, 20, 1.0),
            PhasePlan::new(Stage::Rendering, 10, 2.0),
        ]);
        progress.enter(Stage::Rendering);
        progress.frame_ready();
        let run = progress.snapshot().unwrap();
        assert!(run.phases[0].skipped && !run.phases[0].reused);
        progress.finish(false);
        progress.advance(Stage::Rendering);
        let run = progress.snapshot().unwrap();
        assert!(run.finished && !run.success);
        assert!(run.remaining.is_none());
        assert_eq!(run.phases[1].done, 0);
    }
}
