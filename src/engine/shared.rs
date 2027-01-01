//! The camera path and panorama of one clip, shared by its preview and exports.
//!
//! Either of them may need the work first. Whoever does takes a turn, and the
//! others wait for the result instead of doing the same work again.
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use super::projected::Shot;
use crate::progress::Progress;

#[derive(Default)]
pub struct SharedSetup(Mutex<State>);

#[derive(Default)]
struct State {
    shot: Option<Shot>,
    /// Set while somebody has a turn.
    busy: Option<Arc<Progress>>,
}

impl SharedSetup {
    fn state(&self) -> MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Wait for a turn. Meanwhile `progress` shows the work it is waiting for.
    /// `None` if cancelled.
    pub(super) fn turn(&self, progress: &Arc<Progress>, cancelled: &dyn Fn() -> bool) -> Option<Turn<'_>> {
        let mut followed: Option<Arc<Progress>> = None;
        loop {
            let busy = {
                let mut state = self.state();
                if state.busy.is_none() {
                    state.busy = Some(Arc::clone(progress));
                }
                state.busy.clone().filter(|busy| !Arc::ptr_eq(busy, progress))
            };
            if let Some(other) = busy.as_ref().or(followed.as_ref()) {
                progress.follow(other);
            }
            if busy.is_none() {
                return Some(Turn(self));
            }
            if cancelled() {
                return None;
            }
            followed = busy;
            std::thread::sleep(Duration::from_millis(30));
        }
    }
}

/// The right to work on the setup, until it is dropped.
pub(super) struct Turn<'a>(&'a SharedSetup);

impl Turn<'_> {
    /// Take out what is there. It is not kept as well, because a panorama that
    /// is about to be replaced can take gigabytes.
    pub(super) fn take(&self) -> Option<Shot> {
        self.0.state().shot.take()
    }

    pub(super) fn finish(self, shot: Option<&Shot>) {
        self.0.state().shot = shot.cloned();
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        self.0.state().busy = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::pipeline::{render_frame_cancellable, FrameBuffer, FrameSource, GuiParams, PipelineScratch, TrackFrame};
    use crate::panogif::CanvasMode;
    use crate::progress::Stage;
    use crate::solver::TrackSolver;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    const LEN: usize = 8;

    /// A still scene that a box moves through. Reading it to track the camera
    /// can be held up, and is counted.
    #[derive(Default)]
    struct Shot {
        tracks: AtomicUsize,
        hold: AtomicBool,
    }

    impl FrameSource for Shot {
        fn source_len(&self) -> usize {
            LEN
        }
        fn get_frame(&self, i: isize) -> Option<Arc<FrameBuffer>> {
            let mut fb = FrameBuffer::new(160, 96);
            for (k, pixel) in fb.data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let (x, y) = (k % 160, k / 160);
                let l = (50 + (x / 8 * 37 + y / 8 * 53) % 90) as u8;
                let left = 30 + 8 * i as usize;
                let hit = (left..left + 12).contains(&x) && (40..60).contains(&y);
                *pixel = if hit { [230, 20, 20, 255] } else { [l, l, l, 255] };
            }
            Some(Arc::new(fb))
        }
        fn get_track_frame(&self, i: isize) -> Option<Arc<TrackFrame>> {
            self.tracks.fetch_add(1, Ordering::SeqCst);
            while self.hold.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(1));
            }
            let fb = self.get_frame(i)?;
            let luma = fb.data.as_chunks::<4>().0.iter().map(|p| p[1]).collect();
            Some(Arc::new(TrackFrame { width: fb.width, height: fb.height, scale: 1.0, luma }))
        }
    }

    fn params() -> GuiParams {
        let mut params = GuiParams::default();
        params.pano.solver = TrackSolver::KltRotationBa;
        params.pano.canvas = CanvasMode::Medoid;
        params
    }

    fn user(setup: &Arc<SharedSetup>) -> PipelineScratch {
        let mut scratch = PipelineScratch::default();
        scratch.shared = Some(Arc::clone(setup));
        scratch
    }

    fn draw(source: &Shot, params: &GuiParams, scratch: &mut PipelineScratch) -> Vec<u8> {
        render_frame_cancellable(5, source, params, scratch, None).unwrap().data
    }

    fn until(what: impl Fn() -> bool) {
        let started = std::time::Instant::now();
        while !what() {
            assert!(started.elapsed().as_secs() < 30);
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn finished_work_is_not_done_again() {
        let (source, setup) = (Shot::default(), Arc::default());
        let (mut first, mut second) = (user(&setup), user(&setup));
        let mut params = params();
        params.panogif_show_live = false;
        let drawn = draw(&source, &params, &mut first);
        assert!(draw(&source, &params, &mut second) == drawn);
        assert_eq!(source.tracks.load(Ordering::SeqCst), LEN);

        // Other settings only repeat the steps they change, for either of them.
        params.pano.canvas = CanvasMode::FirstWriter;
        let other = draw(&source, &params, &mut second);
        assert!(other != drawn);
        assert!(draw(&source, &params, &mut first) == other);
        assert_eq!(source.tracks.load(Ordering::SeqCst), LEN);
        assert!(draw(&source, &params, &mut PipelineScratch::default()) == other);
        assert_eq!(source.tracks.load(Ordering::SeqCst), 2 * LEN);
    }

    #[test]
    fn a_loop_is_only_searched_for_once() {
        let (source, setup) = (Shot::default(), Arc::default());
        let (mut first, mut second) = (user(&setup), user(&setup));
        let mut params = params();
        params.pano.trim_loop = true;
        let searched = |scratch: &mut PipelineScratch| {
            scratch.progress = Arc::new(Progress::new(vec![crate::progress::PhasePlan::new(Stage::Looping, LEN, 0.1)]));
            draw(&source, &params, scratch);
            let found = scratch.find_loop(&source, &params, 0..=LEN - 1, 4.0, &|| false).unwrap();
            let skipped = scratch.progress.snapshot().unwrap().phases.iter().any(|p| p.stage == Stage::Looping && p.skipped);
            (found, skipped)
        };
        let (found, skipped) = searched(&mut first);
        assert!(!skipped);
        assert_eq!(searched(&mut second), (found, true));
    }

    #[test]
    fn a_job_waits_for_work_in_progress_and_shows_it() {
        let (source, setup, params) = (Shot::default(), Arc::default(), params());
        source.hold.store(true, Ordering::SeqCst);
        let cancel = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let preview = scope.spawn(|| draw(&source, &params, &mut user(&setup)));
            until(|| source.tracks.load(Ordering::SeqCst) == 1);
            let mut export = user(&setup);
            let progress = Arc::clone(&export.progress);
            let export = { let (source, params) = (&source, &params); scope.spawn(move || draw(source, params, &mut export)) };
            until(|| progress.snapshot().is_some_and(|s| s.phases.iter().any(|p| p.stage == Stage::Reading && p.active)));

            // Giving up does not disturb the others.
            let mut third = user(&setup);
            let waiting = Arc::clone(&third.progress);
            let third = scope.spawn({
                let (source, params, cancel) = (&source, &params, &cancel);
                move || render_frame_cancellable(5, source, params, &mut third, Some(cancel)).is_none()
            });
            until(|| waiting.snapshot().is_some_and(|s| s.phases.iter().any(|p| p.stage == Stage::Reading && p.active)));
            cancel.store(true, Ordering::SeqCst);
            assert!(third.join().unwrap());

            source.hold.store(false, Ordering::SeqCst);
            assert!(preview.join().unwrap() == export.join().unwrap());
        });
        assert_eq!(source.tracks.load(Ordering::SeqCst), LEN);
    }

    #[test]
    fn work_that_is_cancelled_is_taken_over() {
        let (source, setup, params) = (Shot::default(), Arc::default(), params());
        source.hold.store(true, Ordering::SeqCst);
        let cancel = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let preview = scope.spawn(|| render_frame_cancellable(5, &source, &params, &mut user(&setup), Some(&cancel)).is_none());
            until(|| source.tracks.load(Ordering::SeqCst) == 1);
            let export = scope.spawn(|| draw(&source, &params, &mut user(&setup)));
            cancel.store(true, Ordering::SeqCst);
            source.hold.store(false, Ordering::SeqCst);
            assert!(preview.join().unwrap());
            assert!(export.join().unwrap() == draw(&source, &params, &mut PipelineScratch::default()));
        });
    }

    #[test]
    fn a_crash_does_not_leave_the_others_waiting() {
        let setup = SharedSetup::default();
        let crash = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _turn = setup.turn(&Arc::default(), &|| false);
            panic!("on purpose");
        }));
        assert!(crash.is_err());
        assert!(setup.turn(&Arc::default(), &|| false).is_some());
    }
}
