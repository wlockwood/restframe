//! Batch export worker for saving processed videos and image sequences with retained audio.

use crate::progress::{PhasePlan, Progress, Stage};
use crate::viewer::{Color, Scene, FOOTAGE};
use super::timing::{export_phases, render_plan, unpack_seconds, Workload};

use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, Sender};

use super::pipeline::{
    render_frame_cancellable, FrameBuffer, FrameSource, GuiParams, PipelineScratch, ReadAhead, SubjectCrop,
};
use super::sequence::MediaSequence;
use super::shared::SharedSetup;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ExportFormat {
    Mp4H264,
    Mp4H265,
    MovProRes,
    Gif,
    PngSequence,
    JpegSequence,
    TiffSequence,
}

impl ExportFormat {
    pub fn is_video(&self) -> bool {
        matches!(self, Self::Mp4H264 | Self::Mp4H265 | Self::MovProRes | Self::Gif)
    }

    pub fn extension(&self) -> &'static str {
        match self {
            Self::Mp4H264 | Self::Mp4H265 => "mp4",
            Self::MovProRes => "mov",
            Self::Gif => "gif",
            Self::PngSequence => "png",
            Self::JpegSequence => "jpg",
            Self::TiffSequence => "tiff",
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Mp4H264 => "MP4 Video (H.264 / AAC Audio)",
            Self::Mp4H265 => "MP4 Video (H.265 / AAC Audio)",
            Self::MovProRes => "QuickTime MOV (ProRes 422 HQ / PCM Audio)",
            Self::Gif => "Animated GIF (.gif)",
            Self::PngSequence => "PNG Image Sequence",
            Self::JpegSequence => "JPEG Image Sequence",
            Self::TiffSequence => "TIFF Image Sequence",
        }
    }

    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "mp4" | "mp4-h264" | "h264" => Some(Self::Mp4H264),
            "mp4-h265" | "h265" | "hevc" => Some(Self::Mp4H265),
            "mov" | "prores" | "mov-prores" => Some(Self::MovProRes),
            "gif" => Some(Self::Gif),
            "png" | "png-sequence" => Some(Self::PngSequence),
            "jpg" | "jpeg" | "jpeg-sequence" => Some(Self::JpegSequence),
            "tiff" | "tif" | "tiff-sequence" => Some(Self::TiffSequence),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ExportConfig {
    pub output_dir: PathBuf,
    pub filename: String,
    pub format: ExportFormat,
    pub retain_audio: bool,
    pub start_frame: usize,
    /// Inclusive. Anything past the end, such as `usize::MAX`, stands for the end.
    pub end_frame: usize,
    pub params: GuiParams,
}

#[derive(Clone, Debug)]
pub struct ExportProgress {
    pub current: usize,
    pub total: usize,
    pub fps: f32,
    pub is_complete: bool,
    pub error: Option<String>,
}

pub struct ExportHandle {
    pub cancel_flag: Arc<AtomicBool>,
    pub progress_rx: Receiver<ExportProgress>,
    pub timing: Arc<Progress>,
    encoded_frames: Option<Arc<AtomicUsize>>,
    worker: thread::JoinHandle<()>,
}

impl ExportHandle {
    pub fn encoded_frames(&self) -> Option<usize> {
        self.encoded_frames.as_ref().map(|count| count.load(Ordering::Relaxed))
    }

    pub fn cancel(&self) {
        self.cancel_flag.store(true, Ordering::Relaxed);
    }

    /// Wait until the worker has let go of the source. The last progress event
    /// arrives before that, and a process that exits in between leaves every
    /// extracted frame of the video behind.
    pub fn wait(self) {
        let _ = self.worker.join();
    }
}

/// Marks files and folders that are still being written.
pub(super) const PARTIAL_MARK: &str = ".restframe-partial-";

/// Rename, waiting out the short locks that virus scanners, players and sync
/// clients take on new files.
pub(super) fn rename_with_retry(from: &Path, to: &Path) -> io::Result<()> {
    let mut attempts = 0;
    loop {
        match fs::rename(from, to) {
            Err(e) if e.kind() != io::ErrorKind::NotFound && attempts < 15 => {
                attempts += 1;
                thread::sleep(Duration::from_millis(200));
            }
            result => return result,
        }
    }
}

/// A video under construction. It only takes its real name once it is whole, so
/// a cancelled export neither leaves a truncated file nor destroys an older one.
struct PartialFile {
    path: PathBuf,
    target: PathBuf,
    keep: bool,
}

impl PartialFile {
    fn new(config: &ExportConfig) -> Self {
        let extension = config.format.extension();
        let name = format!("{}{PARTIAL_MARK}{}.{extension}", config.filename, std::process::id());
        Self {
            path: config.output_dir.join(name),
            target: config.output_dir.join(format!("{}.{extension}", config.filename)),
            keep: false,
        }
    }

    fn commit(mut self) -> Result<(), String> {
        // Either it has its real name now, or it is the only copy of the result.
        self.keep = true;
        rename_with_retry(&self.path, &self.target).map_err(|e| format!(
            "The export finished but could not be saved as {} ({e}). It is at {}",
            self.target.display(), self.path.display(),
        ))
    }
}

impl Drop for PartialFile {
    fn drop(&mut self) {
        if !self.keep {
            let _ = fs::remove_file(&self.path);
        }
    }
}

pub fn start_export(
    sequence: Arc<MediaSequence>,
    config: ExportConfig,
) -> Result<ExportHandle, String> {
    start_export_cancellable(sequence, config, Arc::new(AtomicBool::new(false)))
}

pub fn start_export_cancellable(
    sequence: Arc<MediaSequence>,
    config: ExportConfig,
    cancel_flag: Arc<AtomicBool>,
) -> Result<ExportHandle, String> {
    start_export_timed(sequence, config, cancel_flag, Arc::new(Progress::new(Vec::new())), None)
}

/// Export with the camera path and panorama that a preview of `sequence` has
/// made or is making, as far as the settings are the same.
pub fn start_export_shared(
    sequence: Arc<MediaSequence>,
    config: ExportConfig,
    setup: Arc<SharedSetup>,
) -> Result<ExportHandle, String> {
    start_export_timed(sequence, config, Arc::default(), Arc::new(Progress::new(Vec::new())), Some(setup))
}

/// Export as the last part of work that `timing` already covers.
pub(super) fn start_export_timed(
    sequence: Arc<MediaSequence>,
    mut config: ExportConfig,
    cancel_flag: Arc<AtomicBool>,
    timing: Arc<Progress>,
    setup: Option<Arc<SharedSetup>>,
) -> Result<ExportHandle, String> {
    if config.start_frame > config.end_frame {
        return Err(format!(
            "There is nothing to export, because the first frame ({}) comes after the last ({})",
            config.start_frame, config.end_frame,
        ));
    }
    if !config.output_dir.exists() {
        fs::create_dir_all(&config.output_dir)
            .map_err(|e| format!("Failed to create output directory: {}", e))?;
    }

    // Until the video is unpacked, its length is only what the container claims.
    // Going up to that means going up to the end, wherever it turns out to be.
    if sequence.extraction_status().is_some_and(|(_, claimed, done)| !done && config.end_frame.saturating_add(1) >= claimed) {
        config.end_frame = usize::MAX;
    }

    let cancel_flag_thread = Arc::clone(&cancel_flag);
    let (tx, rx) = crossbeam_channel::unbounded();

    timing.plan_ahead(export_plan(&sequence, &config));
    let worker_timing = Arc::clone(&timing);
    let encoded_frames = config.format.is_video().then(|| Arc::new(AtomicUsize::new(0)));
    let worker_frames = encoded_frames.clone();
    let worker = thread::spawn(move || {
        crate::priority::lower_current_thread_priority();
        let success = run_export(sequence, config, cancel_flag_thread, tx, &worker_timing, worker_frames, setup);
        worker_timing.finish(success);
    });

    Ok(ExportHandle {
        cancel_flag,
        progress_rx: rx,
        timing,
        encoded_frames,
        worker,
    })
}

fn export_plan(sequence: &MediaSequence, config: &ExportConfig) -> Vec<PhasePlan> {
    let end = config.end_frame.min(sequence.frame_count().saturating_sub(1));
    let frames = end.saturating_sub(config.start_frame) + 1;
    let mut plan = Vec::new();
    if let Some((unpacked, expected, false)) = sequence.extraction_status() {
        let left = expected.saturating_sub(unpacked);
        plan.push(PhasePlan::new(Stage::Decoding, left, unpack_seconds(Workload::of(sequence).pixels)));
    }
    plan.extend(render_plan(&config.params, sequence, config.start_frame, frames));
    plan.extend(export_phases(&config.params, config.format, &Workload::of(sequence), frames));
    plan
}

pub fn run_export_thread(
    sequence: Arc<MediaSequence>,
    config: ExportConfig,
    cancel_flag: Arc<AtomicBool>,
    progress_tx: Sender<ExportProgress>,
) {
    let timing = Arc::new(Progress::new(export_plan(&sequence, &config)));
    let encoded_frames = config.format.is_video().then(|| Arc::new(AtomicUsize::new(0)));
    let success = run_export(sequence, config, cancel_flag, progress_tx, &timing, encoded_frames, None);
    timing.finish(success);
}

fn run_export(
    sequence: Arc<MediaSequence>,
    config: ExportConfig,
    cancel_flag: Arc<AtomicBool>,
    progress_tx: Sender<ExportProgress>,
    timing: &Arc<Progress>,
    encoded_frames: Option<Arc<AtomicUsize>>,
    setup: Option<Arc<SharedSetup>>,
) -> bool {
    let mut report = Report {
        sender: progress_tx,
        started: Instant::now(),
        written: 0,
        total: config.end_frame.saturating_sub(config.start_frame).saturating_add(1),
    };
    let result = export_frames(&sequence, config, &cancel_flag, &mut report, timing, encoded_frames, setup);
    timing.finish(result.is_ok());
    let error = result.err().map(|reason| {
        if cancel_flag.load(Ordering::Relaxed) { "Export cancelled by user".into() } else { reason }
    });
    let success = error.is_none();
    report.send(true, error);
    success
}

/// What the window or the command line hears about an export.
struct Report {
    sender: Sender<ExportProgress>,
    started: Instant,
    written: usize,
    total: usize,
}

impl Report {
    fn send(&self, is_complete: bool, error: Option<String>) {
        let elapsed = self.started.elapsed().as_secs_f32();
        let fps = if error.is_none() && elapsed > 0.0 { self.written as f32 / elapsed } else { 0.0 };
        let _ = self.sender.send(ExportProgress { current: self.written, total: self.total, fps, is_complete, error });
    }
}

/// A file that is deleted however the export ends.
struct TemporaryFile(PathBuf);

impl Drop for TemporaryFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Where the sound of a source can be read from, if it has any. The demo clip
/// only has it in memory, so it is written out for as long as the guard lives.
fn audio_file(sequence: &MediaSequence) -> Option<(PathBuf, Option<TemporaryFile>)> {
    let audio = sequence.audio_info()?;
    if let Some(path) = &audio.wav_path {
        return Some((path.clone(), None));
    }
    static WRITTEN: AtomicUsize = AtomicUsize::new(0);
    let name = format!("restframe_exp_audio_{}_{}.wav", std::process::id(), WRITTEN.fetch_add(1, Ordering::Relaxed));
    let file = TemporaryFile(std::env::temp_dir().join(name));
    fs::write(&file.0, audio.wav_bytes.as_ref()?.as_ref()).ok()?;
    Some((file.0.clone(), Some(file)))
}

/// An error is only worth its text if the export was not cancelled.
fn export_frames(
    sequence: &Arc<MediaSequence>,
    mut config: ExportConfig,
    cancel_flag: &Arc<AtomicBool>,
    report: &mut Report,
    timing: &Arc<Progress>,
    encoded_frames: Option<Arc<AtomicUsize>>,
    setup: Option<Arc<SharedSetup>>,
) -> Result<(), String> {
    let cancelled = || cancel_flag.load(Ordering::Relaxed);
    const CANCELLED: &str = "Export cancelled by user";
    if !sequence.wait_for(None, timing, &cancelled) {
        return Err(CANCELLED.into());
    }
    if let MediaSequence::Video(video) = sequence.as_ref() {
        video.check_extraction()?;
    }
    let count = sequence.frame_count();
    if config.start_frame >= count {
        return Err(format!("There is no frame {}. The source has {count} frames, counted from 0", config.start_frame));
    }
    config.end_frame = config.end_frame.min(count - 1);
    report.total = config.end_frame - config.start_frame + 1;

    let mut scratch = PipelineScratch::default();
    scratch.shared = setup;
    scratch.progress = Arc::clone(timing);
    timing.enter(Stage::Rendering);

    let is_video = config.format.is_video();
    let mut first = if config.params.panogif {
        let mut frame = render_frame_cancellable(config.start_frame, sequence.as_ref(),
            &config.params, &mut scratch, Some(cancel_flag)).ok_or("Could not build the panorama")?;
        timing.advance(Stage::Rendering);
        if config.params.pano.trim_loop {
            let fps = sequence.fps();
            let found = scratch.find_loop(sequence.as_ref(), &config.params,
                config.start_frame..=config.end_frame, fps, &cancelled);
            match found {
                Some(found) => {
                    eprintln!("Trim for loop: {}.", found.describe(fps));
                    let moved = found.first != config.start_frame;
                    config.start_frame = found.first;
                    config.end_frame = found.last;
                    let total = found.frames();
                    report.total = total;
                    // The first frame was already rendered once to size the panorama.
                    for (stage, frames) in [(Stage::Rendering, total + usize::from(moved)), (Stage::Writing, total)] {
                        if let Some(phase) = export_plan(sequence, &config).into_iter().find(|p| p.stage == stage) {
                            timing.replan(PhasePlan { total: frames, ..phase });
                        }
                    }
                    if moved {
                        timing.enter(Stage::Rendering);
                        frame = render_frame_cancellable(found.first, sequence.as_ref(),
                            &config.params, &mut scratch, Some(cancel_flag))
                            .ok_or_else(|| format!("Failed to render frame {}", found.first))?;
                        timing.advance(Stage::Rendering);
                    }
                }
                None if !cancelled() => eprintln!(
                    "Trim for loop: too few frames to choose from. Exporting all of them."),
                None => {}
            }
        }
        timing.frame_ready();
        timing.enter(Stage::Writing);
        if let Some(stats) = scratch.panogif_stats() {
            if stats.unsupported > 0 {
                eprintln!("Panogif has {} frames without a reliable pose. These frames show the accumulated background.", stats.unsupported);
            }
            if config.params.pano.projection == crate::panogif::Projection::Cylindrical &&
                stats.projection == crate::panogif::Projection::Planar {
                eprintln!("Rotation fit unavailable. Using planar projection.");
            }
            if let Some(shift) = stats.lens {
                eprintln!("Corrected lens distortion. The corners of each frame moved {:+.1}%.", shift * 100.0);
            }
            if stats.crop == SubjectCrop::NotFound {
                eprintln!("No subject stood out from the scene. Exporting the whole panorama.");
            }
        }
        Some(frame)
    } else { None };
    timing.enter(Stage::Writing);
    let (width,height) = first.as_ref().map_or_else(
        || (sequence.width(),sequence.height()), |fb| (fb.width,fb.height));
    let fps = sequence.fps();

    let total = report.total;
    // Images get the sound in a file beside them. A GIF cannot have any.
    let audio = (config.retain_audio && config.format != ExportFormat::Gif).then(|| audio_file(sequence)).flatten();

    // Declared before the encoder, which has to close the file first.
    let partial = is_video.then(|| PartialFile::new(&config));
    let mut ffmpeg_child = if let Some(partial) = &partial {
        let mut cmd = Command::new("ffmpeg");
        crate::priority::configure_background_command(&mut cmd);
        cmd.args(["-y", "-nostats", "-loglevel", "error", "-progress", "pipe:1"])
            .arg("-f")
            .arg("rawvideo")
            .arg("-pix_fmt")
            .arg("rgba")
            .arg("-s")
            .arg(format!("{}x{}", width, height))
            .arg("-framerate")
            .arg(format!("{:.6}", fps))
            .arg("-i")
            .arg("-");

        let has_audio = audio.is_some();
        if let Some((audio_path, _)) = &audio {
            let start_sec = config.start_frame as f64 / fps as f64;
            let dur_sec = total as f64 / fps as f64;
            cmd.arg("-ss")
                .arg(format!("{:.6}", start_sec))
                .arg("-t")
                .arg(format!("{:.6}", dur_sec))
                .arg("-i")
                .arg(audio_path);
        }

        cmd.arg("-map").arg("0:v:0");
        if has_audio {
            cmd.arg("-map").arg("1:a:0");
        }

        match config.format {
            ExportFormat::Gif => {
                let pad_prefix = if width % 2 == 1 || height % 2 == 1 {
                    "pad=ceil(iw/2)*2:ceil(ih/2)*2,"
                } else {
                    ""
                };
                cmd.arg("-vf").arg(format!(
                    "{}split[s0][s1];[s0]palettegen=stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3",
                    pad_prefix
                ));
                cmd.arg("-loop").arg("0");
            }
            ExportFormat::Mp4H264 => {
                if width % 2 == 1 || height % 2 == 1 {
                    cmd.arg("-vf").arg("pad=ceil(iw/2)*2:ceil(ih/2)*2");
                }
                cmd.arg("-c:v")
                    .arg("libx264")
                    .arg("-crf")
                    .arg("18")
                    .arg("-preset")
                    .arg("medium")
                    .arg("-pix_fmt")
                    .arg("yuv420p");

                if has_audio {
                    cmd.arg("-c:a").arg("aac").arg("-b:a").arg("192k");
                }
            }
            ExportFormat::Mp4H265 => {
                if width % 2 == 1 || height % 2 == 1 {
                    cmd.arg("-vf").arg("pad=ceil(iw/2)*2:ceil(ih/2)*2");
                }
                cmd.arg("-c:v")
                    .arg("libx265")
                    .arg("-crf")
                    .arg("20")
                    .arg("-preset")
                    .arg("medium")
                    .arg("-pix_fmt")
                    .arg("yuv420p");

                if has_audio {
                    cmd.arg("-c:a").arg("aac").arg("-b:a").arg("192k");
                }
            }
            ExportFormat::MovProRes => {
                if width % 2 == 1 || height % 2 == 1 {
                    cmd.arg("-vf").arg("pad=ceil(iw/2)*2:ceil(ih/2)*2");
                }
                cmd.arg("-c:v")
                    .arg("prores_ks")
                    .arg("-profile:v")
                    .arg("3")
                    .arg("-pix_fmt")
                    .arg("yuv422p10le");

                if has_audio {
                    cmd.arg("-c:a").arg("pcm_s16le");
                }
            }
            _ => {}
        }

        // No `-shortest`: the audio is already limited to the exported range, and
        // a clip whose audio ends early must keep the rest of its picture.
        cmd.arg(&partial.path);
        let counter = encoded_frames.expect("video export has an encoder counter");
        Some(VideoEncoder::spawn(&mut cmd, counter).map_err(|e| {
            format!("Failed to spawn FFmpeg: {e}. Ensure FFmpeg is installed and accessible.")
        })?)
    } else {
        None
    };

    if !is_video {
        if let Some((audio_path, _)) = &audio {
            let companion_audio = config.output_dir.join(format!("{}.wav", config.filename));
            let _ = fs::copy(audio_path, companion_audio);
        }
    }
    let mut images = (!is_video).then(|| ImageWriter::new(config.format, width as usize * height as usize * 4));

    let mut ahead = ReadAhead::default();
    for frame_idx in config.start_frame..=config.end_frame {
        if cancelled() {
            return Err(CANCELLED.into());
        }

        let needs_render = first.is_none();
        if needs_render {
            timing.enter(Stage::Rendering);
        }
        if config.params.panogif {
            ahead.before(sequence.as_ref(), frame_idx, config.end_frame + 1);
        } else {
            sequence.prefetch_around(frame_idx, config.params.temporal_window as usize + 2);
        }
        let out_fb = first.take().or_else(|| render_frame_cancellable(
            frame_idx, sequence.as_ref(), &config.params, &mut scratch, Some(cancel_flag),
        )).ok_or_else(|| format!("Failed to render frame {frame_idx}"))?;

        if needs_render {
            timing.advance(Stage::Rendering);
            timing.frame_ready();
        }
        timing.enter(Stage::Writing);
        timing.viewer().offer(Stage::Writing, FOOTAGE, || {
            let image = Color::of_rgba(out_fb.width as usize, out_fb.height as usize, out_fb.as_rgba8())?;
            Some(Scene::Finished { image, frame: frame_idx })
        });
        if let Some(encoder) = &mut ffmpeg_child {
            if (out_fb.width, out_fb.height) != (width, height) {
                return Err(format!("Canvas dimensions changed at frame {frame_idx}. Export each shot separately or use a BA solver."));
            }
            if let Err(e) = encoder.write_frame(out_fb.as_rgba8()) {
                return Err(encoder.explain(&e));
            }
        } else if let Some(images) = &mut images {
            let name = format!("{}_{:05}.{}", config.filename, frame_idx, config.format.extension());
            images.write(out_fb, config.output_dir.join(name), frame_idx)?;
        }

        timing.advance(Stage::Writing);
        report.written += 1;
        report.send(false, None);
    }

    if let Some(images) = images {
        images.finish()?;
    }
    if let Some(encoder) = ffmpeg_child {
        let pixels = (f64::from(width) * f64::from(height) / 921_600.0).max(0.1);
        let seconds_per_frame = match config.format {
            ExportFormat::Gif | ExportFormat::Mp4H265 => 0.015,
            _ => 0.0045,
        };
        encoder.finish(timing, cancel_flag, total, seconds_per_frame * pixels)?;
    }
    partial.map_or(Ok(()), PartialFile::commit)
}

type ImageJob = (FrameBuffer, PathBuf, usize);

/// Compresses pictures on a few threads of its own, while the next frame is
/// drawn. `write` waits when they are all busy, which bounds the memory.
struct ImageWriter {
    jobs: Option<Sender<ImageJob>>,
    workers: Vec<thread::JoinHandle<()>>,
    failure: Arc<Mutex<Option<String>>>,
}

impl ImageWriter {
    fn new(format: ExportFormat, frame_bytes: usize) -> Self {
        const MEMORY: usize = 512 << 20;
        let cores = thread::available_parallelism().map_or(1, usize::from);
        let threads = (MEMORY / frame_bytes.max(1)).clamp(1, (cores / 2).clamp(1, 6));
        let (jobs, queue) = crossbeam_channel::bounded::<ImageJob>(0);
        let failure = Arc::new(Mutex::new(None));
        let workers = (0..threads).map(|_| {
            let (queue, failure) = (queue.clone(), Arc::clone(&failure));
            thread::spawn(move || {
                crate::priority::lower_current_thread_priority();
                for (picture, path, index) in queue {
                    if let Err(e) = save_frame_to_disk(&picture, &path, format) {
                        failure.lock().unwrap().get_or_insert(format!("Failed to save frame {index}: {e}"));
                    }
                }
            })
        }).collect();
        Self { jobs: Some(jobs), workers, failure }
    }

    fn check(&self) -> Result<(), String> {
        self.failure.lock().unwrap().clone().map_or(Ok(()), Err)
    }

    fn write(&mut self, picture: FrameBuffer, path: PathBuf, index: usize) -> Result<(), String> {
        self.check()?;
        let jobs = self.jobs.as_ref().expect("open until it is finished");
        jobs.send((picture, path, index)).map_err(|_| "The image writer stopped".to_string())
    }

    /// Wait for the pictures that are still being written.
    fn finish(mut self) -> Result<(), String> {
        self.jobs = None;
        for worker in self.workers.drain(..) {
            worker.join().map_err(|_| "The image writer hit an internal error")?;
        }
        self.check()
    }
}

impl Drop for ImageWriter {
    fn drop(&mut self) {
        self.jobs = None;
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

struct VideoEncoder {
    child: Child,
    encoded_frames: Arc<AtomicUsize>,
    progress_reader: Option<thread::JoinHandle<()>>,
    error_reader: Option<thread::JoinHandle<io::Result<Vec<u8>>>>,
}

impl VideoEncoder {
    fn spawn(command: &mut Command, encoded_frames: Arc<AtomicUsize>) -> io::Result<Self> {
        let mut child = command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
        let stdout = child.stdout.take().expect("FFmpeg progress uses stdout");
        let mut stderr = child.stderr.take().expect("FFmpeg diagnostics use stderr");
        let counter = Arc::clone(&encoded_frames);
        let progress_reader = thread::spawn(move || read_encoder_progress(BufReader::new(stdout), &counter));
        let error_reader = thread::spawn(move || {
            let mut diagnostics = Vec::new();
            stderr.read_to_end(&mut diagnostics)?;
            Ok(diagnostics)
        });
        Ok(Self { child, encoded_frames, progress_reader: Some(progress_reader), error_reader: Some(error_reader) })
    }

    fn write_frame(&mut self, rgba: &[u8]) -> io::Result<()> {
        self.child.stdin.as_mut().expect("encoder stdin remains open until finalizing").write_all(rgba)
    }

    /// Why FFmpeg stopped taking frames, in its own words if it left any.
    fn explain(&mut self, error: &io::Error) -> String {
        drop(self.child.stdin.take());
        // It is on its way out. Do not wait for one that is stuck.
        for _ in 0..50 {
            if !matches!(self.child.try_wait(), Ok(None)) {
                break;
            }
            thread::sleep(Duration::from_millis(40));
        }
        let _ = self.child.kill();
        match self.diagnostics() {
            said if said.is_empty() => format!("FFmpeg stopped taking frames ({error})"),
            said => format!("FFmpeg encoding failed: {said}"),
        }
    }

    fn diagnostics(&mut self) -> String {
        let bytes = self.error_reader.take().and_then(|reader| reader.join().ok())
            .and_then(Result::ok).unwrap_or_default();
        String::from_utf8_lossy(&bytes).trim().to_string()
    }

    fn finish(mut self, timing: &Progress, cancel: &AtomicBool, total: usize, seconds_per_frame: f64) -> Result<(), String> {
        let already_encoded = self.encoded_frames.load(Ordering::Relaxed).min(total);
        let queued = total - already_encoded;
        // Include one unit for closing the container after its last frame.
        let units = queued + 1;
        let seed = seconds_per_frame.max(0.09 / units as f64);
        timing.replan(PhasePlan::new(Stage::Finalizing, units, seed));
        timing.enter(Stage::Finalizing);
        drop(self.child.stdin.take());
        loop {
            if cancel.load(Ordering::Relaxed) {
                return Err("Export cancelled by user".into());
            }
            let encoded = self.encoded_frames.load(Ordering::Relaxed).min(total);
            timing.set(Stage::Finalizing, encoded.saturating_sub(already_encoded), queued + 1);
            match self.child.try_wait() {
                Ok(Some(status)) if status.success() => {
                    if let Some(reader) = self.progress_reader.take() {
                        let _ = reader.join();
                    }
                    let encoded = self.encoded_frames.load(Ordering::Relaxed);
                    if encoded < total {
                        return Err(format!("FFmpeg encoded only {encoded} of {total} frames"));
                    }
                    timing.set(Stage::Finalizing, queued + 1, queued + 1);
                    return Ok(());
                }
                Ok(Some(status)) => {
                    return Err(format!("FFmpeg encoding failed ({status}): {}", self.diagnostics()));
                }
                Ok(None) => thread::sleep(Duration::from_millis(40)),
                Err(error) => return Err(format!("Failed to wait for FFmpeg: {error}")),
            }
        }
    }
}

impl Drop for VideoEncoder {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(reader) = self.progress_reader.take() {
            let _ = reader.join();
        }
        if let Some(reader) = self.error_reader.take() {
            let _ = reader.join();
        }
    }
}

fn read_encoder_progress(input: impl BufRead, encoded_frames: &AtomicUsize) {
    for line in input.lines().map_while(Result::ok) {
        if let Some(frame) = line.strip_prefix("frame=").and_then(|value| value.trim().parse().ok()) {
            encoded_frames.fetch_max(frame, Ordering::Relaxed);
        }
    }
}

pub fn save_frame_to_disk(fb: &FrameBuffer, path: &Path, format: ExportFormat) -> Result<(), String> {
    let format = match format {
        ExportFormat::PngSequence => image::ImageFormat::Png,
        ExportFormat::JpegSequence => image::ImageFormat::Jpeg,
        ExportFormat::TiffSequence => image::ImageFormat::Tiff,
        _ => return Err(format!("{} is not an image format", format.label())),
    };
    save_as(fb, path, format)
}

/// Save a single frame buffer to an image file, in the format its name asks for.
pub fn save_image_to_disk(fb: &FrameBuffer, path: &Path) -> Result<(), String> {
    use image::ImageFormat::*;
    match image::ImageFormat::from_path(path) {
        Ok(format @ (Jpeg | Tiff | Bmp | OpenExr | WebP | Png)) => save_as(fb, path, format),
        _ => Err(format!("{} does not end in the name of an image format, such as .png or .tif", path.display())),
    }
}

fn save_as(fb: &FrameBuffer, path: &Path, format: image::ImageFormat) -> Result<(), String> {
    use image::ExtendedColorType::{Rgb8, Rgba32F, Rgba8};
    let save = |bytes: &[u8], color| image::save_buffer_with_format(path, bytes, fb.width, fb.height, color, format);
    match format {
        // Has no alpha.
        image::ImageFormat::Jpeg => {
            let rgb: Vec<u8> = fb.data.as_chunks::<4>().0.iter().flat_map(|&[r, g, b, _]| [r, g, b]).collect();
            save(&rgb, Rgb8)
        }
        // Only holds floating point numbers.
        image::ImageFormat::OpenExr => {
            let floats: Vec<u8> = fb.data.iter().flat_map(|&v| (f32::from(v) / 255.0).to_ne_bytes()).collect();
            save(&floats, Rgba32F)
        }
        _ => save(&fb.data, Rgba8),
    }.map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ffmpeg_encoded_frame_counts_monotonically() {
        let frames = AtomicUsize::new(0);
        let log = b"frame= 5\nout_time_us=100000\nprogress=continue\nframe=3\nframe=N/A\n";
        read_encoder_progress(&log[..], &frames);
        assert_eq!(frames.load(Ordering::Relaxed), 5);
        let log = b"frame=17\nprogress=end\n";
        read_encoder_progress(&log[..], &frames);
        assert_eq!(frames.load(Ordering::Relaxed), 17);
    }

    fn folder(name: &str) -> PathBuf {
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let folder = std::env::temp_dir().join(format!("restframe-{name}-{}-{stamp}", std::process::id()));
        fs::create_dir(&folder).unwrap();
        folder
    }

    fn demo(frames: usize) -> Arc<MediaSequence> {
        Arc::new(MediaSequence::Demo(super::super::sequence::ImageSequence::synthetic_demo(96, 64, frames)))
    }

    fn config(output_dir: &Path, format: ExportFormat, frames: std::ops::RangeInclusive<usize>) -> ExportConfig {
        ExportConfig {
            output_dir: output_dir.into(),
            filename: "shot".into(),
            format,
            retain_audio: false,
            start_frame: *frames.start(),
            end_frame: *frames.end(),
            params: GuiParams { panogif: false, rotation_degrees: 5.0, ..GuiParams::default() },
        }
    }

    fn last_event(handle: &ExportHandle) -> ExportProgress {
        loop {
            let event = handle.progress_rx.recv_timeout(Duration::from_secs(60)).unwrap();
            if event.is_complete {
                return event;
            }
        }
    }

    #[test]
    fn pictures_written_side_by_side_are_the_ones_that_were_drawn() {
        let (folder, source) = (folder("pictures"), demo(12));
        // Up to the end, and no further.
        let config = config(&folder, ExportFormat::PngSequence, 3..=usize::MAX);
        let params = config.params;
        let event = last_event(&start_export(Arc::clone(&source), config).unwrap());
        assert_eq!((event.error, event.current, event.total), (None, 9, 9));
        assert_eq!(fs::read_dir(&folder).unwrap().count(), 9);
        let mut scratch = PipelineScratch::default();
        for index in 3..12 {
            let drawn = render_frame_cancellable(index, source.as_ref(), &params, &mut scratch, None).unwrap();
            let written = image::open(folder.join(format!("shot_{index:05}.png"))).unwrap().to_rgba8();
            assert!(written.into_raw() == drawn.data, "frame {index}");
        }
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn an_export_reuses_what_the_preview_worked_out() {
        let (folder, source) = (folder("shared"), demo(12));
        let mut config = config(&folder, ExportFormat::PngSequence, 0..=usize::MAX);
        config.params = GuiParams::default();
        config.params.pano.solver = crate::solver::TrackSolver::KltRotationBa;
        config.params.pano.crop_subject = true;
        let params = config.params;
        let setup = Arc::<SharedSetup>::default();
        let mut preview = PipelineScratch::default();
        preview.shared = Some(Arc::clone(&setup));
        render_frame_cancellable(2, source.as_ref(), &params, &mut preview, None).unwrap();
        let handle = start_export_shared(Arc::clone(&source), config, setup).unwrap();
        assert_eq!(last_event(&handle).error, None);
        for phase in handle.timing.snapshot().unwrap().phases {
            assert_eq!(phase.skipped, phase.stage.setup(), "{:?}", phase.stage);
        }
        let mut alone = PipelineScratch::default();
        for index in 0..12 {
            let drawn = render_frame_cancellable(index, source.as_ref(), &params, &mut alone, None).unwrap();
            let written = image::open(folder.join(format!("shot_{index:05}.png"))).unwrap().to_rgba8();
            assert!(written.into_raw() == drawn.data, "frame {index}");
        }
        fs::remove_dir_all(folder).unwrap();
    }

    fn cropped(output_dir: &Path, format: ExportFormat, source: &Arc<MediaSequence>, area: crate::ofx::OfxRectI) -> (ExportConfig, FrameBuffer) {
        let mut config = config(output_dir, format, 0..=usize::MAX);
        config.params = GuiParams::default();
        config.params.pano.full_canvas = true;
        config.params.pano.solver = crate::solver::TrackSolver::KltRotationBa;
        let whole = render_frame_cancellable(5, source.as_ref(), &config.params, &mut PipelineScratch::default(), None).unwrap();
        config.params.pano.crop = super::super::options::CropArea::new(area, (whole.width as usize, whole.height as usize));
        assert!(config.params.pano.crop.is_some());
        (config, whole)
    }

    #[test]
    fn a_crop_made_by_hand_is_what_gets_exported() {
        let (folder, source) = (folder("cropped"), demo(12));
        let area = crate::ofx::OfxRectI { x1: 9, y1: 7, x2: 73, y2: 45 };
        let (config, whole) = cropped(&folder, ExportFormat::PngSequence, &source, area);
        assert_eq!(last_event(&start_export(source, config).unwrap()).error, None);
        let written = image::open(folder.join("shot_00005.png")).unwrap().to_rgba8();
        assert_eq!(written.dimensions(), (64, 38));
        for (x, y, pixel) in written.enumerate_pixels() {
            let at = ((y as usize + 7) * whole.width as usize + x as usize + 9) * 4;
            assert_eq!(pixel.0, whole.data[at..at + 4], "{x}, {y}");
        }
        assert_eq!(fs::read_dir(&folder).unwrap().count(), 12);
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    #[ignore = "requires FFmpeg on PATH"]
    fn a_cropped_video_has_the_size_that_was_chosen() {
        let (folder, source) = (folder("cropped-video"), demo(12));
        for format in [ExportFormat::Gif, ExportFormat::Mp4H264, ExportFormat::Mp4H265, ExportFormat::MovProRes] {
            // An odd size grows by a pixel, instead of getting a black line.
            let area = crate::ofx::OfxRectI { x1: 9, y1: 7, x2: 72, y2: 45 };
            let (config, _) = cropped(&folder, format, &source, area);
            assert_eq!(last_event(&start_export(Arc::clone(&source), config).unwrap()).error, None);
            let probe = Command::new("ffprobe")
                .args(["-v", "error", "-count_frames", "-show_entries", "stream=width,height,nb_read_frames", "-of", "csv=p=0"])
                .arg(folder.join(format!("shot.{}", format.extension()))).output().unwrap();
            assert_eq!(String::from_utf8_lossy(&probe.stdout).trim(), "64,38,12", "{format:?}");
        }
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn an_export_that_cannot_work_says_why() {
        let folder = folder("errors");
        let source = demo(12);
        let backwards = ExportConfig { end_frame: 2, ..config(&folder, ExportFormat::PngSequence, 8..=11) };
        assert!(start_export(Arc::clone(&source), backwards).is_err());
        let beyond = start_export(Arc::clone(&source), config(&folder, ExportFormat::PngSequence, 12..=20)).unwrap();
        assert!(last_event(&beyond).error.unwrap().contains("12 frames"));
        // A folder where the first picture should go.
        fs::create_dir(folder.join("shot_00000.png")).unwrap();
        let blocked = start_export(source, config(&folder, ExportFormat::PngSequence, 0..=11)).unwrap();
        assert!(last_event(&blocked).error.unwrap().contains("Failed to save frame 0"));
        blocked.wait();
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn every_image_format_can_be_written_and_read_back() {
        let folder = folder("formats");
        let picture = FrameBuffer::from_rgba8_vec(3, 2, (0..24).map(|i| if i % 4 == 3 { 255 } else { i * 10 }).collect());
        for extension in ["png", "tif", "tiff", "bmp", "webp", "exr"] {
            let path = folder.join(format!("picture.{extension}"));
            save_image_to_disk(&picture, &path).unwrap();
            assert_eq!(image::open(&path).unwrap().to_rgba8().into_raw(), picture.data, "{extension}");
        }
        save_image_to_disk(&picture, &folder.join("picture.jpg")).unwrap();
        assert!(save_image_to_disk(&picture, &folder.join("picture.gif")).is_err());
        assert!(save_image_to_disk(&picture, &folder.join("picture")).is_err());
        fs::remove_dir_all(folder).unwrap();
    }

    /// Asks for the end of a video while FFmpeg is still unpacking its start.
    #[test]
    #[ignore = "requires FFmpeg on PATH"]
    fn an_export_waits_for_frames_that_are_still_being_unpacked() {
        use super::super::video::VideoSequence;
        let folder = folder("unpacking");
        let video = folder.join("source.mp4");
        // Every frame lasts twice as long in the second half.
        let made = Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=1280x720:r=30:d=10"])
            .args(["-vf", "setpts='if(lt(N,150),N,2*N-150)/30/TB'", "-pix_fmt", "yuv420p", "-preset", "ultrafast"])
            .args(crate::engine::ffmpeg::FrameSync::Variable.args())
            .arg(&video).status().unwrap();
        assert!(made.success());
        let open = |fps| Arc::new(MediaSequence::Video(VideoSequence::open_at(&video, fps).unwrap()));

        let source = open(None);
        let claimed = source.frame_count();
        let handle = start_export(Arc::clone(&source), config(&folder, ExportFormat::PngSequence, claimed - 2..=claimed - 1)).unwrap();
        let event = last_event(&handle);
        assert_eq!(event.error, None);
        let count = source.frame_count();
        println!("The container claims {claimed} frames. There are {count}");
        assert!(count > claimed + 100, "{claimed} claimed, {count} found");
        // Reaching the claimed end stands for reaching the real one.
        assert_eq!(event.current, count - claimed + 2);
        handle.wait();

        let slow = open(Some(5.0));
        assert!(slow.wait_for(None, &Progress::default(), &|| false));
        assert_eq!(slow.fps(), 5.0);
        assert!(slow.frame_count().abs_diff(count / 6) <= 2, "{} frames", slow.frame_count());
        assert!(!open(None).wait_for(Some(claimed - 1), &Progress::default(), &|| true));
        fs::remove_dir_all(folder).unwrap();
    }

    /// Every frame of the clip is a little brighter than the last, so a picture
    /// tells when it was taken.
    #[test]
    #[ignore = "requires FFmpeg on PATH"]
    fn another_rate_keeps_the_picture_in_time() {
        let folder = folder("rate");
        let clip = folder.join("clip.mkv");
        let made = Command::new("ffmpeg")
            .args(["-loglevel", "error", "-f", "lavfi", "-i", "color=black:s=64x64:r=30:d=3,format=gray,geq=lum=N*2", "-c:v", "ffv1"])
            .arg(&clip)
            .status()
            .unwrap();
        assert!(made.success());
        for (fps, frames) in [(24.0, 72), (60.0, 180)] {
            let mut video = super::super::video::VideoSequence::open_at(&clip, Some(fps)).unwrap();
            video.finish_extraction(&|_| Ok(())).unwrap();
            assert_eq!(video.frame_count(), frames);
            for i in 0..frames {
                let taken = f32::from(video.get_or_load(i).unwrap().data[0]) / 2.0 / 30.0;
                let shown = i as f32 / fps;
                assert!((taken - shown).abs() < 0.021, "at {fps} fps, {shown} s shows what was at {taken} s");
            }
        }
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    #[ignore = "requires FFmpeg on PATH"]
    fn the_reason_ffmpeg_stopped_is_reported() {
        let folder = folder("reason");
        let mut command = Command::new("ffmpeg");
        command.args(["-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "64x64", "-i", "-", "-c:v", "no_such_codec"])
            .arg(folder.join("out.mp4"));
        let mut encoder = VideoEncoder::spawn(&mut command, Arc::default()).unwrap();
        let error = (0..10_000).find_map(|_| encoder.write_frame(&[0; 64 * 64 * 4]).err()).expect("FFmpeg gives up");
        let reason = encoder.explain(&error);
        assert!(reason.contains("no_such_codec"), "{reason}");
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    #[ignore = "requires FFmpeg on PATH"]
    fn completes_video_exports_with_reported_encoder_frames() {
        use super::super::sequence::ImageSequence;

        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let folder = std::env::temp_dir().join(format!("restframe-encoder-test-{}-{stamp}", std::process::id()));
        fs::create_dir(&folder).unwrap();
        let total = 36;
        let sequence = Arc::new(MediaSequence::Demo(ImageSequence::synthetic_demo(96, 64, total)));
        for format in [ExportFormat::Gif, ExportFormat::Mp4H264] {
            let file = folder.join(format!("progress.{}", format.extension()));
            let handle = start_export(Arc::clone(&sequence), ExportConfig {
                output_dir: folder.clone(),
                filename: "progress".into(),
                format,
                retain_audio: false,
                start_frame: 0,
                end_frame: total - 1,
                params: GuiParams { panogif: false, rotation_degrees: 0.0, ..GuiParams::default() },
            }).unwrap();
            loop {
                let event = handle.progress_rx.recv_timeout(Duration::from_secs(30)).unwrap();
                assert!(event.error.is_none(), "{:?}", event.error);
                if event.is_complete {
                    assert_eq!(event.current, total);
                    break;
                }
            }
            assert_eq!(handle.encoded_frames(), Some(total));
            assert!(fs::metadata(&file).unwrap().len() > 0);
            let run = handle.timing.snapshot().unwrap();
            assert!(run.success);
            let finalized = run.phases.iter().find(|phase| phase.stage == Stage::Finalizing).unwrap();
            assert!(finalized.done > 0);
            assert_eq!(finalized.done, finalized.total);
            fs::remove_file(file).unwrap();
        }
        fs::remove_dir(folder).unwrap();
    }
}
