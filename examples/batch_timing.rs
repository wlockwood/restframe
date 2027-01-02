//! Trace the phases of a real batch, to calibrate `engine::timing`.
//!
//! `batch_timing <output folder> <solver> <canvas> <format> <videos...>`
//!
//! Prints `phase,<video>,<stage>,<seconds>,<units>` when a video ends, and a
//! `trace` line whenever the reported progress changes. `bar` lines hold the
//! position of the progress bar and the estimated time left, twice a second.
//!
//! Set RESTFRAME_WATCH=1 to ask for pictures of the work all the while, as a
//! window does, and compare the times with a run without it.
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use restframe::engine::batch::{self, BatchEvent, BatchSettings, Outcome};
use restframe::engine::export::{ExportFormat, ExportOptions};
use restframe::engine::options::{Choice, CANVASES, SOLVERS};
use restframe::engine::pipeline::GuiParams;
use restframe::engine::timeline::Timeline;
use restframe::progress::Progress;

fn choice<T: Copy>(value: &str, options: &[Choice<T>]) -> T {
    options.iter().find(|option| option.1 == value).unwrap_or_else(|| panic!("unknown option {value}")).0
}

/// The video being worked on, and its progress.
type Current = Arc<Mutex<Option<(usize, Arc<Progress>)>>>;

fn main() {
    restframe::priority::init_low_priority_rayon_pool();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut params = GuiParams::default();
    params.pano.solver = choice(&args[1], SOLVERS);
    params.pano.canvas = choice(&args[2], CANVASES);
    let settings = BatchSettings {
        output_dir: Some(PathBuf::from(&args[0])),
        format: ExportFormat::from_str_loose(&args[3]).expect("unknown format"),
        retain_audio: true,
        overwrite: true,
        params,
        options: ExportOptions::default(),
    };
    let inputs: Vec<PathBuf> = args[4..].iter().map(PathBuf::from).collect();
    let jobs = batch::plan(&inputs, &settings);

    let watch = std::env::var_os("RESTFRAME_WATCH").is_some();
    let started = Instant::now();
    let current: Current = Arc::default();
    let stop = Arc::new(AtomicBool::new(false));
    let timeline = Arc::new(Timeline::default());
    let sampler = {
        let (current, stop, timeline) = (Arc::clone(&current), Arc::clone(&stop), Arc::clone(&timeline));
        std::thread::spawn(move || {
            let mut last = String::new();
            for tick in 0.. {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                if let Some(view) = timeline.view().filter(|_| tick % 25 == 0) {
                    println!("bar,{:.3},{:.5},{:.2}", started.elapsed().as_secs_f64(), view.position, view.remaining.as_secs_f64());
                }
                let now = current.lock().unwrap().clone();
                if let Some((_, timing)) = now.as_ref().filter(|_| watch) {
                    timing.viewer().look();
                }
                if let Some((video, run)) = now.and_then(|(video, timing)| Some((video, timing.snapshot()?))) {
                    let phase = run.phases.iter().find(|phase| phase.active);
                    let line = phase.map_or("None,0,0".into(), |p| format!("{:?},{},{}", p.stage, p.done, p.total));
                    if line != last {
                        println!("trace,{video},{:.3},{line}", started.elapsed().as_secs_f64());
                        last = line;
                    }
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        })
    };
    batch::run(&jobs, &settings, &Arc::new(AtomicBool::new(false)), &timeline, &mut |video, event| match event {
        BatchEvent::Working { timing, .. } => {
            let mut current = current.lock().unwrap();
            if current.is_none() {
                println!("start,{video},{:.3}", started.elapsed().as_secs_f64());
                *current = Some((video, timing));
            }
        }
        BatchEvent::Finished(outcome) => {
            println!("end,{video},{:.3}", started.elapsed().as_secs_f64());
            if !matches!(outcome, Outcome::Done { .. }) {
                println!("outcome,{video},{outcome:?}");
            }
            let run = current.lock().unwrap().take().and_then(|(_, timing)| timing.snapshot());
            for phase in run.iter().flat_map(|run| &run.phases).filter(|phase| !phase.skipped) {
                println!("phase,{video},{:?},{:.3},{}", phase.stage, phase.elapsed.as_secs_f64(), phase.done);
            }
        }
    });
    stop.store(true, Ordering::Relaxed);
    sampler.join().unwrap();
}
