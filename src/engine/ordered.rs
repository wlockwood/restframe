//! Encodes the parts of an animation side by side and writes them in order.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use crossbeam_channel::Sender;

type Failure = Arc<Mutex<Option<String>>>;

/// Threads that encode parts, and one that writes them. `submit` waits while
/// every encoder is busy, which bounds the memory.
pub(super) struct Ordered<J> {
    jobs: Option<Sender<(usize, J)>>,
    submitted: usize,
    encoders: Vec<thread::JoinHandle<()>>,
    writer: Option<thread::JoinHandle<()>>,
    failure: Failure,
}

fn fail(failure: &Failure, reason: String) {
    failure.lock().unwrap().get_or_insert(reason);
}

impl<J: Send + 'static> Ordered<J> {
    /// `write` gets the encoded parts in the order they were submitted, and then
    /// `None` if all of them arrived.
    pub fn new<R: Send + 'static>(
        threads: usize,
        encode: impl Fn(J) -> Result<R, String> + Send + Sync + 'static,
        mut write: impl FnMut(Option<R>) -> Result<(), String> + Send + 'static,
    ) -> Self {
        let (jobs, queue) = crossbeam_channel::bounded::<(usize, J)>(0);
        let (done, encoded) = crossbeam_channel::unbounded::<(usize, R)>();
        let failure = Failure::default();
        let encode = Arc::new(encode);
        let encoders = (0..threads.max(1)).map(|_| {
            let (queue, done, encode, failure) = (queue.clone(), done.clone(), Arc::clone(&encode), Arc::clone(&failure));
            thread::spawn(move || {
                crate::priority::lower_current_thread_priority();
                for (number, job) in queue {
                    match encode(job) {
                        Ok(part) => drop(done.send((number, part))),
                        Err(reason) => fail(&failure, reason),
                    }
                }
            })
        }).collect();
        let writer_failure = Arc::clone(&failure);
        let writer = thread::spawn(move || {
            crate::priority::lower_current_thread_priority();
            let mut early = BTreeMap::new();
            let mut next = 0;
            for (number, part) in encoded {
                early.insert(number, part);
                while let Some(part) = early.remove(&next) {
                    if let Err(reason) = write(Some(part)) {
                        return fail(&writer_failure, reason);
                    }
                    next += 1;
                }
            }
            if early.is_empty() && writer_failure.lock().unwrap().is_none() {
                if let Err(reason) = write(None) {
                    fail(&writer_failure, reason);
                }
            }
        });
        Self { jobs: Some(jobs), submitted: 0, encoders, writer: Some(writer), failure }
    }

    pub fn check(&self) -> Result<(), String> {
        self.failure.lock().unwrap().clone().map_or(Ok(()), Err)
    }

    pub fn submit(&mut self, job: J) -> Result<(), String> {
        self.check()?;
        let jobs = self.jobs.as_ref().expect("open until it is finished");
        jobs.send((self.submitted, job)).map_err(|_| "The encoder stopped".to_string())?;
        self.submitted += 1;
        Ok(())
    }

    /// Wait for everything to be written, calling `waiting` all the while. It
    /// can give up by returning an error.
    pub fn finish(&mut self, mut waiting: impl FnMut() -> Result<(), String>) -> Result<(), String> {
        self.jobs = None;
        while self.writer.as_ref().is_some_and(|writer| !writer.is_finished()) {
            waiting()?;
            thread::sleep(Duration::from_millis(10));
        }
        self.join()?;
        self.check()
    }

    fn join(&mut self) -> Result<(), String> {
        self.jobs = None;
        let mut result = Ok(());
        for thread in self.encoders.drain(..).chain(self.writer.take()) {
            if thread.join().is_err() {
                result = Err("The encoder hit an internal error".to_string());
            }
        }
        result
    }
}

impl<J> Drop for Ordered<J> {
    fn drop(&mut self) {
        self.jobs = None;
        for thread in self.encoders.drain(..).chain(self.writer.take()) {
            let _ = thread.join();
        }
    }
}

/// Chooses which frames to keep for a lower frame rate.
pub(super) struct FramePicker {
    step: f64,
    taken: usize,
}

impl FramePicker {
    pub fn new(source_fps: f32, out_fps: f32) -> Self {
        Self { step: (f64::from(source_fps) / f64::from(out_fps)).max(1.0), taken: 0 }
    }

    pub(super) fn source_of(&self, number: usize) -> usize {
        (number as f64 * self.step).round() as usize
    }

    /// Whether to keep the frame `index`. Ask for each of them, in order.
    pub fn takes(&mut self, index: usize) -> bool {
        let takes = self.source_of(self.taken) == index;
        self.taken += usize::from(takes);
        takes
    }

    /// How many of `total` frames are kept.
    pub fn count(&self, total: usize) -> usize {
        (0..total).take_while(|&number| self.source_of(number) < total).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_are_written_in_order() {
        let written = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&written);
        let mut parts = Ordered::new(4, |n: u64| {
            thread::sleep(Duration::from_millis((20 - n) % 7));
            Ok(n)
        }, move |part| {
            sink.lock().unwrap().push(part);
            Ok(())
        });
        (0..20).for_each(|n| parts.submit(n).unwrap());
        parts.finish(|| Ok(())).unwrap();
        assert_eq!(*written.lock().unwrap(), (0..20).map(Some).chain([None]).collect::<Vec<_>>());
    }

    #[test]
    fn a_failure_is_reported_and_nothing_is_completed() {
        let completed = Arc::new(Mutex::new(false));
        let sink = Arc::clone(&completed);
        let mut parts = Ordered::new(2, |n: u32| if n == 3 { Err("three".to_string()) } else { Ok(n) }, move |part| {
            *sink.lock().unwrap() |= part.is_none();
            Ok(())
        });
        let submitted = (0..8).try_for_each(|n| parts.submit(n));
        assert_eq!(submitted.and(parts.finish(|| Ok(()))), Err("three".to_string()));
        assert!(!*completed.lock().unwrap());
    }

    #[test]
    fn a_lower_rate_keeps_evenly_spaced_frames() {
        for (source, out, total, kept) in [(30.0, 30.0, 7, 7), (30.0, 15.0, 9, 5), (29.75, 12.0, 442, 179), (60.0, 50.0, 60, 50)] {
            let mut picker = FramePicker::new(source, out);
            assert_eq!(picker.count(total), kept, "{source} to {out}");
            let frames: Vec<_> = (0..total).filter(|&index| picker.takes(index)).collect();
            assert_eq!(frames.len(), kept, "{source} to {out}");
            let step = f64::from(source) / f64::from(out);
            assert!(frames.iter().enumerate().all(|(n, &index)| (index as f64 - n as f64 * step).abs() <= 0.5));
        }
    }
}
