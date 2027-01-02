//! Run one set of settings over many videos, one after another.
//!
//! Each video unpacks all its frames to the temp folder and a render already
//! uses every core, so running several at once would mostly cost disk space.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crossbeam_channel::RecvTimeoutError;
use rayon::prelude::*;

use super::export::{
    rename_with_retry, start_export_timed, ExportConfig, ExportFormat, ExportOptions,
};
use super::leftovers::{Unfinished, PARTIAL_MARK};
use super::pipeline::GuiParams;
use super::sequence::{natural_cmp, MediaSequence};
use super::timeline::Timeline;
use super::timing::{video_plan, Workload};
use super::video::{probe_video, VideoSequence};
use crate::params::DebugView;
use crate::progress::{Progress, Stage};

pub const VIDEO_EXTENSIONS: &[&str] = &[
    "mp4", "mov", "mkv", "avi", "webm", "m4v", "ts", "mts", "m2ts", "3gp", "mpg", "mpeg", "wmv",
];

/// Ends the name of every batch output, and keeps folder scans from picking
/// earlier results up as sources.
const SUFFIX: &str = "_restframe";

/// Stop extracting before the temp drive is completely full.
const MIN_FREE_BYTES: u64 = 2 * 1024 * 1024 * 1024;

#[derive(Clone, Debug)]
pub struct BatchSettings {
    /// `None` saves each result beside its source.
    pub output_dir: Option<PathBuf>,
    pub format: ExportFormat,
    pub retain_audio: bool,
    pub overwrite: bool,
    pub params: GuiParams,
    pub options: ExportOptions,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchJob {
    pub input: PathBuf,
    /// A video file, or a folder when the format is an image sequence.
    pub output: PathBuf,
    /// The output was already there when the batch was planned.
    pub exists: bool,
    /// Why this video cannot be processed.
    pub problem: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    Done { warning: Option<String> },
    Skipped,
    Failed(String),
    Cancelled,
}

pub enum BatchEvent {
    /// Sent when a video starts, and then about four times a second or more.
    /// `total` is zero until its frames are unpacked.
    Working { timing: Arc<Progress>, written: usize, total: usize },
    Finished(Outcome),
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct FolderScan {
    pub videos: Vec<PathBuf>,
    /// Earlier Restframe results that were left out.
    pub left_out: usize,
}

pub fn is_video(path: &Path) -> bool {
    let hidden = path.file_name().is_some_and(|name| name.to_string_lossy().starts_with('.'));
    !hidden && path.extension().is_some_and(|ext| {
        VIDEO_EXTENSIONS.iter().any(|known| ext.eq_ignore_ascii_case(known))
    })
}

/// Videos directly inside `folder`, in natural order.
pub fn videos_in_folder(folder: &Path) -> io::Result<FolderScan> {
    let mut scan = FolderScan::default();
    for entry in fs::read_dir(folder)? {
        let path = entry?.path();
        if !is_video(&path) || !path.is_file() {
            continue;
        }
        let stem = stem_of(&path).to_lowercase();
        if stem.ends_with(SUFFIX) || stem.contains(PARTIAL_MARK) {
            scan.left_out += 1;
        } else {
            scan.videos.push(path);
        }
    }
    scan.videos.sort_by(|a, b| natural_cmp(&name_of(a), &name_of(b)));
    Ok(scan)
}

fn name_of(path: &Path) -> String {
    path.file_name().unwrap_or_default().to_string_lossy().into_owned()
}

fn stem_of(path: &Path) -> String {
    path.file_stem().unwrap_or_default().to_string_lossy().into_owned()
}

/// Compares paths the way the file system does.
pub(super) fn path_key(path: &Path) -> String {
    let full = fs::canonicalize(path).unwrap_or_else(|_| {
        // Not there yet, so resolve the folder that will hold it.
        match (path.parent().map(fs::canonicalize), path.file_name()) {
            (Some(Ok(parent)), Some(name)) => parent.join(name),
            _ => path.to_path_buf(),
        }
    });
    let text = full.to_string_lossy();
    if cfg!(any(windows, target_os = "macos")) { text.to_lowercase() } else { text.into_owned() }
}

/// Decide where each result goes. Repeated inputs are dropped.
///
/// A name depends on the source and its folder rather than on what else was
/// selected, so a rerun with a different selection finds the same outputs. The
/// exception is one destination for several folders that share file names, where
/// the folder's name goes in front.
pub fn plan(inputs: &[PathBuf], settings: &BatchSettings) -> Vec<BatchJob> {
    let mut sources = HashSet::new();
    let inputs: Vec<&PathBuf> = inputs.iter().filter(|path| sources.insert(path_key(path))).collect();

    let mut folders: HashMap<PathBuf, HashMap<String, usize>> = HashMap::new();
    let mut names: Vec<String> = inputs.iter().map(|input| {
        let folder = input.parent().unwrap_or(Path::new("")).to_path_buf();
        let stems = folders.entry(folder).or_insert_with_key(|folder| {
            let folder = if folder.as_os_str().is_empty() { Path::new(".") } else { folder };
            let mut stems = HashMap::new();
            for entry in fs::read_dir(folder).into_iter().flatten().flatten() {
                if is_video(&entry.path()) {
                    *stems.entry(stem_of(&entry.path()).to_lowercase()).or_default() += 1;
                }
            }
            stems
        });
        let stem = stem_of(input);
        if stems.get(&stem.to_lowercase()).is_some_and(|&count| count > 1) {
            let extension = input.extension().unwrap_or_default().to_string_lossy().to_lowercase();
            format!("{stem}_{extension}{SUFFIX}")
        } else {
            format!("{stem}{SUFFIX}")
        }
    }).collect();

    if settings.output_dir.is_some() {
        let mut uses: HashMap<String, usize> = HashMap::new();
        for name in &names {
            *uses.entry(name.to_lowercase()).or_default() += 1;
        }
        for (name, input) in names.iter_mut().zip(&inputs) {
            if uses[&name.to_lowercase()] > 1 {
                if let Some(folder) = input.parent().and_then(Path::file_name) {
                    *name = format!("{}_{name}", folder.to_string_lossy());
                }
            }
        }
    }

    let mut taken = HashSet::new();
    inputs.into_iter().zip(names).map(|(input, name)| {
        let folder = settings.output_dir.as_deref()
            .unwrap_or_else(|| input.parent().unwrap_or(Path::new("")));
        let output = if settings.format.is_video() {
            folder.join(format!("{name}.{}", settings.format.extension()))
        } else {
            folder.join(name)
        };
        let key = path_key(&output);
        let problem = if sources.contains(&key) {
            Some(format!("The result would replace {}, which is also in this batch", output.display()))
        } else if !taken.insert(key) {
            Some(format!("Another video in this batch is also saved as {}", output.display()))
        } else {
            None
        };
        BatchJob { input: input.clone(), exists: output.exists(), output, problem }
    }).collect()
}

/// Measure the videos that will be processed, to lay out the progress bar.
fn workloads(jobs: &[BatchJob], settings: &BatchSettings, cancel: &AtomicBool) -> Vec<Option<Workload>> {
    jobs.par_iter().map(|job| {
        let runs = job.problem.is_none() && (settings.overwrite || !job.output.exists());
        if !runs || cancel.load(Ordering::Relaxed) {
            return None;
        }
        probe_video(&job.input).ok().map(|video| Workload::of_video(&video))
    }).collect()
}

/// Process every job in order. A failure is reported and the next job starts.
/// `timeline` follows the whole batch and can be read from another thread.
pub fn run(
    jobs: &[BatchJob],
    settings: &BatchSettings,
    cancel: &Arc<AtomicBool>,
    timeline: &Timeline,
    on_event: &mut dyn FnMut(usize, BatchEvent),
) {
    let plans: Vec<_> = workloads(jobs, settings, cancel).into_iter()
        .map(|work| work.map(|work| (work.frames, video_plan(&settings.params, settings.format, &work))))
        .collect();
    timeline.plan(plans.iter().enumerate()
        .filter_map(|(index, plan)| plan.clone().map(|(frames, plan)| (index, frames, plan)))
        .collect());
    for ((index, job), plan) in jobs.iter().enumerate().zip(plans) {
        let outcome = if cancel.load(Ordering::Relaxed) {
            Outcome::Cancelled
        } else if let Some(problem) = &job.problem {
            Outcome::Failed(problem.clone())
        } else if job.output.exists() && !settings.overwrite {
            Outcome::Skipped
        } else {
            let timing = Arc::new(Progress::new(plan.map_or(Vec::new(), |(_, plan)| plan)));
            timeline.begin(index, &timing);
            let work = std::panic::AssertUnwindSafe(|| {
                process(job, settings, cancel, &timing, &mut |event| on_event(index, event))
            });
            match std::panic::catch_unwind(work) {
                Ok(Ok(warning)) => Outcome::Done { warning },
                Ok(Err(_)) if cancel.load(Ordering::Relaxed) => Outcome::Cancelled,
                Ok(Err(reason)) => Outcome::Failed(reason),
                Err(_) => Outcome::Failed("Restframe hit an internal error on this video".into()),
            }
        };
        timeline.end(index, matches!(outcome, Outcome::Done { .. }));
        on_event(index, BatchEvent::Finished(outcome));
    }
}

fn process(
    job: &BatchJob,
    settings: &BatchSettings,
    cancel: &Arc<AtomicBool>,
    timing: &Arc<Progress>,
    on_event: &mut dyn FnMut(BatchEvent),
) -> Result<Option<String>, String> {
    timing.enter(Stage::Decoding);
    on_event(BatchEvent::Working { timing: Arc::clone(timing), written: 0, total: 0 });
    if !job.input.is_file() {
        return Err("File not found".into());
    }
    let folder = match job.output.parent() {
        Some(folder) if !folder.as_os_str().is_empty() => folder,
        _ => Path::new("."),
    };
    // Tracking can take minutes, so find an unwritable destination first.
    check_writable(folder).map_err(|e| format!("Cannot write to {} ({e})", folder.display()))?;

    let is_video = settings.format.is_video();
    let name = if is_video { stem_of(&job.output) } else { name_of(&job.output) };
    if !is_video && job.output.exists() {
        check_replaceable(&job.output, &name)?;
    }

    check_disk()?;
    let mut video = VideoSequence::open(&job.input)?;
    let last_check = std::cell::Cell::new(Instant::now());
    let last_report = std::cell::Cell::new(Instant::now());
    let expected = Workload::of_video(&video.metadata).frames;
    let report = std::cell::RefCell::new(&mut *on_event);
    let unpacking = video.temp_dir.clone();
    let warning = video.finish_extraction(&|unpacked| {
        timing.set(Stage::Decoding, unpacked.min(expected), expected);
        VideoSequence::show_unpacking(timing, &unpacking, unpacked, expected);
        if last_report.get().elapsed() >= Duration::from_millis(250) {
            last_report.set(Instant::now());
            (report.borrow_mut())(BatchEvent::Working { timing: Arc::clone(timing), written: 0, total: 0 });
        }
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
        if last_check.get().elapsed() >= Duration::from_secs(1) {
            last_check.set(Instant::now());
            check_disk()?;
        }
        Ok(())
    })?;
    let mut total = video.frame_count();

    let mut params = settings.params;
    params.debug = DebugView::Off;
    let staging = (!is_video).then(|| {
        StagingFolder(Unfinished::new(folder.join(format!("{name}{PARTIAL_MARK}{}", std::process::id()))))
    });
    let config = ExportConfig {
        output_dir: staging.as_ref().map_or(folder, |staging| staging.0.path()).to_path_buf(),
        filename: name.clone(),
        format: settings.format,
        retain_audio: settings.retain_audio,
        start_frame: 0,
        end_frame: total - 1,
        params,
        options: settings.options,
    };
    let handle = start_export_timed(
        Arc::new(MediaSequence::Video(video)), config, Arc::clone(cancel), Arc::clone(timing), None,
    )?;
    let mut written = 0;
    let result = loop {
        on_event(BatchEvent::Working { timing: Arc::clone(timing), written, total });
        match handle.progress_rx.recv_timeout(Duration::from_millis(250)) {
            Ok(progress) if progress.is_complete => break progress.error.map_or(Ok(()), Err),
            // Trimming for a loop exports fewer frames than the video has.
            Ok(progress) => (written, total) = (progress.current, progress.total),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => {
                break Err("The export worker stopped before finishing".into());
            }
        }
    };
    // Deletes this video's frames before the next one needs the space.
    handle.wait();
    result?;
    if let Some(staging) = staging {
        staging.install(&job.output, &name)?;
    }
    Ok(warning)
}

fn check_writable(folder: &Path) -> io::Result<()> {
    fs::create_dir_all(folder)?;
    let probe = folder.join(format!("{PARTIAL_MARK}{}-check", std::process::id()));
    fs::write(&probe, [])?;
    fs::remove_file(probe)
}

/// Image sequences are built in a folder of their own and moved in one step.
struct StagingFolder(Unfinished);

impl StagingFolder {
    fn install(self, output: &Path, name: &str) -> Result<(), String> {
        let finished = self.0.finished();
        let retired = finished.with_file_name(format!("{name}{PARTIAL_MARK}{}-old", std::process::id()));
        let replacing = output.exists();
        let moved = (|| {
            if replacing {
                check_replaceable(output, name)?;
                rename_with_retry(output, &retired).map_err(|e| e.to_string())?;
            }
            rename_with_retry(&finished, output).map_err(|e| {
                if replacing {
                    let _ = rename_with_retry(&retired, output);
                }
                e.to_string()
            })
        })();
        if let Err(reason) = moved {
            return Err(format!(
                "The frames are finished but could not be moved to {} ({reason}). They are at {}",
                output.display(), finished.display(),
            ));
        }
        if replacing {
            // The new frames are in place, so nobody needs the old ones.
            drop(Unfinished::new(retired));
        }
        Ok(())
    }
}

/// Only a folder holding nothing but Restframe's own frames may be replaced.
fn check_replaceable(folder: &Path, name: &str) -> Result<(), String> {
    let ours = |entry: &fs::DirEntry| {
        let file = entry.file_name().to_string_lossy().into_owned();
        let Some(rest) = file.strip_prefix(name) else { return false };
        let numbered = rest.strip_prefix('_').and_then(|rest| rest.split_once('.'))
            .is_some_and(|(digits, extension)| {
                // The old frames may be in another format than the new ones.
                let written = ["png", "jpg", "tiff"].contains(&extension);
                written && digits.len() >= 5 && digits.bytes().all(|b| b.is_ascii_digit())
            });
        entry.file_type().is_ok_and(|kind| kind.is_file()) && (numbered || rest == ".wav")
    };
    let entries: Result<Vec<_>, _> = fs::read_dir(folder).and_then(Iterator::collect::<io::Result<_>>)
        .map_err(|e| format!("Cannot replace {} ({e})", folder.display()));
    match entries?.iter().find(|entry| !ours(entry)) {
        Some(other) => Err(format!(
            "{} also contains {}, which Restframe did not write, so it was left alone",
            folder.display(), other.file_name().to_string_lossy(),
        )),
        None => Ok(()),
    }
}

fn check_disk() -> Result<(), String> {
    let temp = std::env::temp_dir();
    match free_bytes(&temp) {
        Some(free) if free < MIN_FREE_BYTES => Err(format!(
            "Less than 2 GB is free for temporary frames in {}. Free some space, or set TMP to a folder on another drive",
            temp.display(),
        )),
        _ => Ok(()),
    }
}

/// Available disk space on the drive holding `folder` (or its nearest existing parent).
pub fn free_space(folder: &Path) -> Option<u64> {
    let existing = folder.ancestors().find(|dir| dir.exists())?;
    free_bytes(existing)
}

#[cfg(windows)]
pub(crate) fn free_bytes(folder: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetDiskFreeSpaceExW(folder: *const u16, available: *mut u64, total: *mut u64, free: *mut u64) -> i32;
    }
    let wide: Vec<u16> = folder.as_os_str().encode_wide().chain([0]).collect();
    let mut available = 0;
    // SAFETY: `wide` is NUL-terminated and outlives the call, `available` is a
    // valid out-pointer, and the other two are documented as optional.
    let ok = unsafe {
        GetDiskFreeSpaceExW(wide.as_ptr(), &mut available, std::ptr::null_mut(), std::ptr::null_mut())
    };
    (ok != 0).then_some(available)
}

/// Elsewhere a full disk still fails the video, through FFmpeg's exit status.
#[cfg(not(windows))]
pub(crate) fn free_bytes(_: &Path) -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!("restframe-batch-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn file(&self, name: &str) -> PathBuf {
            let path = self.0.join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, name).unwrap();
            path
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn settings(output_dir: Option<PathBuf>) -> BatchSettings {
        BatchSettings {
            output_dir,
            format: ExportFormat::Mp4H264,
            retain_audio: true,
            overwrite: false,
            params: GuiParams::default(),
            options: ExportOptions::default(),
        }
    }

    fn outputs(jobs: &[BatchJob]) -> Vec<String> {
        jobs.iter().map(|job| name_of(&job.output)).collect()
    }

    #[test]
    fn a_folder_scan_finds_sources_in_natural_order() {
        let dir = Folder::new("scan");
        for name in ["clip10.MOV", "clip2.mp4", "clip2_restframe.mp4", "._clip2.mp4", "notes.txt", "sub/deep.mp4",
            "clip3_restframe.restframe-partial-9.mp4"] {
            dir.file(name);
        }
        fs::create_dir(dir.0.join("folder.mp4")).unwrap();
        let scan = videos_in_folder(&dir.0).unwrap();
        assert_eq!(scan.videos.iter().map(|p| name_of(p)).collect::<Vec<_>>(), ["clip2.mp4", "clip10.MOV"]);
        assert_eq!(scan.left_out, 2);
    }

    #[test]
    fn names_do_not_depend_on_the_selection() {
        let dir = Folder::new("names");
        let (mov, mp4, other) = (dir.file("a.mov"), dir.file("a.mp4"), dir.file("b.mp4"));
        let all = plan(&[mov.clone(), mp4, other, mov.clone()], &settings(None));
        assert_eq!(outputs(&all), ["a_mov_restframe.mp4", "a_mp4_restframe.mp4", "b_restframe.mp4"]);
        assert_eq!(plan(&[mov], &settings(None))[0], all[0]);
    }

    #[test]
    fn same_names_from_two_folders_stay_apart_in_one_destination() {
        let dir = Folder::new("folders");
        let inputs = [dir.file("day1/IMG_1.mov"), dir.file("day2/IMG_1.mov")];
        let jobs = plan(&inputs, &settings(Some(dir.0.join("out"))));
        assert_eq!(outputs(&jobs), ["day1_IMG_1_restframe.mp4", "day2_IMG_1_restframe.mp4"]);

        let inputs = [dir.file("x/day/IMG_1.mov"), dir.file("y/day/IMG_1.mov")];
        let jobs = plan(&inputs, &settings(Some(dir.0.join("out"))));
        assert!(jobs[0].problem.is_none());
        assert!(jobs[1].problem.is_some());
    }

    #[test]
    fn a_source_is_never_a_destination() {
        let dir = Folder::new("source");
        let inputs = [dir.file("a.mp4"), dir.file("A_restframe.mp4")];
        let mut settings = settings(None);
        settings.overwrite = true;
        let jobs = plan(&inputs, &settings);
        assert_eq!(jobs[0].problem.is_some(), cfg!(any(windows, target_os = "macos")));
        assert!(jobs[1].problem.is_none());
    }

    #[test]
    fn existing_results_are_skipped_and_cancelling_reaches_every_job() {
        let dir = Folder::new("skip");
        let inputs = [dir.file("a.mp4"), dir.file("b.mp4")];
        dir.file("a_restframe.mp4");
        let settings = settings(None);
        let jobs = plan(&inputs[..1], &settings);
        assert!(jobs[0].exists);
        let run_all = |jobs: &[BatchJob], cancelled| {
            let mut outcomes = Vec::new();
            run(jobs, &settings, &Arc::new(AtomicBool::new(cancelled)), &Timeline::default(), &mut |index, event| {
                if let BatchEvent::Finished(outcome) = event {
                    outcomes.push((index, outcome));
                }
            });
            outcomes
        };
        assert_eq!(run_all(&jobs, false), [(0, Outcome::Skipped)]);
        assert_eq!(run_all(&plan(&inputs, &settings), true), [(0, Outcome::Cancelled), (1, Outcome::Cancelled)]);
    }

    #[test]
    fn replacing_a_frame_folder_spares_files_from_elsewhere() {
        let dir = Folder::new("replace");
        dir.file("clip_restframe/clip_restframe_00000.png");
        dir.file("clip_restframe/clip_restframe_00001.png");
        dir.file("new/clip_restframe_00000.png");
        let output = dir.0.join("clip_restframe");
        let staging = || StagingFolder(Unfinished::new(dir.0.join("new")));
        staging().install(&output, "clip_restframe").unwrap();
        assert!(!output.join("clip_restframe_00001.png").exists());
        assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 1);

        dir.file("clip_restframe/holiday.png");
        dir.file("new/clip_restframe_00000.png");
        assert!(staging().install(&output, "clip_restframe").is_err());
        assert!(output.join("holiday.png").exists());
        assert!(dir.0.join("new/clip_restframe_00000.png").exists());

        // Somebody's work on a frame has the name of the frame.
        fs::remove_file(output.join("holiday.png")).unwrap();
        for name in ["clip_restframe_00000.psd", "clip_restframe_00000.xmp", "clip_restframe_7.png"] {
            dir.file(&format!("clip_restframe/{name}"));
            assert!(staging().install(&output, "clip_restframe").is_err(), "{name}");
            assert!(output.join(name).exists(), "{name}");
            fs::remove_file(output.join(name)).unwrap();
        }
        dir.file("clip_restframe/clip_restframe.wav");
        dir.file("new/clip_restframe_00000.jpg");
        staging().install(&output, "clip_restframe").unwrap();
    }
}
