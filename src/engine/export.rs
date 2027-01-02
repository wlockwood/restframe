//! Batch export worker for saving processed videos and image sequences with retained audio.

use crate::progress::{PhasePlan, Progress, Stage};
use crate::viewer::{Color, Scene, FOOTAGE};
use super::timing::{export_phases, render_plan, unpack_seconds, Workload};

use std::collections::HashSet;
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, Sender};

use super::leftovers::{self, Unfinished, PARTIAL_MARK};
use super::batch::path_key;
use super::ffmpeg::{hardware_encoder, Hardware, HardwareEncoder, VideoCodec};
use super::gif::{self, GifWriter, PaletteBuilder};
use super::ordered::FramePicker;
use super::pipeline::{
    render_frame_cancellable, render_frame_ref, FrameBuffer, FrameSource, GuiParams,
    PipelineScratch, RenderedFrame, SubjectCrop,
};
use super::sequence::MediaSequence;
use super::shared::SharedSetup;
use super::webp::WebpWriter;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[cfg_attr(feature = "gui", derive(serde::Serialize, serde::Deserialize))]
pub enum ExportFormat {
    Mp4H264,
    Mp4H265,
    Mp4Av1,
    Webp,
    MovProRes,
    Gif,
    PngSequence,
    JpegSequence,
    TiffSequence,
}

impl ExportFormat {
    pub fn is_video(&self) -> bool {
        matches!(
            self,
            Self::Mp4H264 | Self::Mp4H265 | Self::Mp4Av1 | Self::Webp | Self::MovProRes | Self::Gif
        )
    }

    pub fn supports_audio(&self) -> bool {
        !matches!(self, Self::Gif | Self::Webp)
    }

    pub fn supports_alpha(&self) -> bool {
        matches!(self, Self::Gif | Self::Webp | Self::PngSequence | Self::TiffSequence)
    }

    pub fn supports_quality(&self) -> bool {
        !matches!(self, Self::PngSequence | Self::TiffSequence)
    }

    pub fn supports_speed(&self) -> bool {
        matches!(self, Self::Mp4H264 | Self::Mp4H265 | Self::Mp4Av1 | Self::Webp)
    }

    /// The FFmpeg encoder this needs, if any.
    pub fn encoder_name(&self) -> Option<&'static str> {
        match self {
            Self::Mp4H264 => Some("libx264"),
            Self::Mp4H265 => Some("libx265"),
            Self::Mp4Av1 => Some("libsvtav1"),
            Self::Webp => Some("libwebp_anim"),
            Self::MovProRes => Some("prores_ks"),
            Self::Gif | Self::PngSequence | Self::JpegSequence | Self::TiffSequence => None,
        }
    }

    pub fn uses_yuv420p_pipe(&self) -> bool {
        matches!(self, Self::Mp4H264 | Self::Mp4H265 | Self::Mp4Av1)
    }

    pub fn uses_rgb24_pipe(&self) -> bool {
        matches!(self, Self::MovProRes)
    }

    fn video_codec(self) -> Option<VideoCodec> {
        match self {
            Self::Mp4H264 => Some(VideoCodec::H264),
            Self::Mp4H265 => Some(VideoCodec::H265),
            Self::Mp4Av1 => Some(VideoCodec::Av1),
            _ => None,
        }
    }

    pub fn is_available(&self) -> bool {
        if self.encoder_name().is_none_or(super::ffmpeg::has_encoder) {
            return true;
        }
        self.video_codec().is_some_and(|codec| hardware_encoder(codec).is_some())
    }

    pub fn extension(&self) -> &'static str {
        match self {
            Self::Mp4H264 | Self::Mp4H265 | Self::Mp4Av1 => "mp4",
            Self::Webp => "webp",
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
            Self::Mp4Av1 => "MP4 Video (AV1 / AAC Audio)",
            Self::Webp => "Animated WebP (.webp)",
            Self::MovProRes => "QuickTime MOV (ProRes 422 / PCM Audio)",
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
            "mp4-av1" | "av1" => Some(Self::Mp4Av1),
            "webp" | "animated-webp" => Some(Self::Webp),
            "mov" | "prores" | "mov-prores" => Some(Self::MovProRes),
            "gif" => Some(Self::Gif),
            "png" | "png-sequence" => Some(Self::PngSequence),
            "jpg" | "jpeg" | "jpeg-sequence" => Some(Self::JpegSequence),
            "tiff" | "tif" | "tiff-sequence" => Some(Self::TiffSequence),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[cfg_attr(feature = "gui", derive(serde::Serialize, serde::Deserialize))]
pub enum ExportQuality {
    Compact,
    #[default]
    Balanced,
    High,
}

impl ExportQuality {
    pub fn label(self) -> &'static str {
        match self {
            Self::Compact => "Compact",
            Self::Balanced => "Balanced",
            Self::High => "High",
        }
    }

    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "compact" | "small" | "low" => Some(Self::Compact),
            "balanced" | "medium" | "default" => Some(Self::Balanced),
            "high" | "best" => Some(Self::High),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[cfg_attr(feature = "gui", derive(serde::Serialize, serde::Deserialize))]
pub enum ExportSpeed {
    Fast,
    #[default]
    Balanced,
    Small,
}

impl ExportSpeed {
    pub fn label(self) -> &'static str {
        match self {
            Self::Fast => "Fast",
            Self::Balanced => "Balanced",
            Self::Small => "Smallest",
        }
    }

    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "fast" => Some(Self::Fast),
            "balanced" | "medium" | "default" => Some(Self::Balanced),
            "small" | "smallest" | "slow" => Some(Self::Small),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[cfg_attr(feature = "gui", derive(serde::Serialize, serde::Deserialize))]
pub enum MaxResolution {
    #[default]
    Original,
    Px3840,
    Px1920,
    Px1280,
    Px720,
}

impl MaxResolution {
    pub fn limit(self) -> Option<u32> {
        match self {
            Self::Original => None,
            Self::Px3840 => Some(3840),
            Self::Px1920 => Some(1920),
            Self::Px1280 => Some(1280),
            Self::Px720 => Some(720),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Original => "Original",
            Self::Px3840 => "3840 px (4K)",
            Self::Px1920 => "1920 px (1080p)",
            Self::Px1280 => "1280 px (720p)",
            Self::Px720 => "720 px (Small)",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Original => "Original",
            Self::Px3840 => "3840 px",
            Self::Px1920 => "1920 px",
            Self::Px1280 => "1280 px",
            Self::Px720 => "720 px",
        }
    }

    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "original" | "full" | "none" | "0" => Some(Self::Original),
            "3840" | "4k" | "uhd" => Some(Self::Px3840),
            "1920" | "1080" | "1080p" | "fhd" => Some(Self::Px1920),
            "1280" | "720p" | "hd" => Some(Self::Px1280),
            "720" | "small" => Some(Self::Px720),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[cfg_attr(feature = "gui", derive(serde::Serialize, serde::Deserialize))]
pub enum FrameRateCap {
    #[default]
    Original,
    Fps30,
    Fps24,
    Fps15,
    Fps12,
}

impl FrameRateCap {
    pub fn limit(self) -> Option<f32> {
        match self {
            Self::Original => None,
            Self::Fps30 => Some(30.0),
            Self::Fps24 => Some(24.0),
            Self::Fps15 => Some(15.0),
            Self::Fps12 => Some(12.0),
        }
    }

    pub fn effective(self, source_fps: f32) -> f32 {
        match self.limit() {
            Some(cap) if source_fps > cap => cap,
            _ => source_fps,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Original => "Original",
            Self::Fps30 => "30 fps",
            Self::Fps24 => "24 fps",
            Self::Fps15 => "15 fps",
            Self::Fps12 => "12 fps",
        }
    }

    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "original" | "source" | "none" | "0" => Some(Self::Original),
            "30" | "30fps" => Some(Self::Fps30),
            "24" | "24fps" => Some(Self::Fps24),
            "15" | "15fps" => Some(Self::Fps15),
            "12" | "12fps" => Some(Self::Fps12),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[cfg_attr(feature = "gui", derive(serde::Serialize, serde::Deserialize))]
pub struct ExportOptions {
    #[cfg_attr(feature = "gui", serde(default))]
    pub quality: ExportQuality,
    #[cfg_attr(feature = "gui", serde(default))]
    pub speed: ExportSpeed,
    #[cfg_attr(feature = "gui", serde(default))]
    pub max_edge: MaxResolution,
    #[cfg_attr(feature = "gui", serde(default))]
    pub fps_cap: FrameRateCap,
}

impl ExportOptions {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Short summary for collapsed section headers.
    pub fn summary(&self) -> String {
        let mut parts = Vec::new();
        if self.quality != ExportQuality::Balanced {
            parts.push(self.quality.label());
        }
        if self.speed != ExportSpeed::Balanced {
            parts.push(self.speed.label());
        }
        if self.max_edge != MaxResolution::Original {
            parts.push(self.max_edge.short_label());
        }
        if self.fps_cap != FrameRateCap::Original {
            parts.push(self.fps_cap.label());
        }
        if parts.is_empty() {
            "Balanced".to_string()
        } else {
            parts.join(" · ")
        }
    }

    /// Target output dimensions after applying `max_edge`. Never upscales.
    pub fn scaled_dimensions(&self, width: u32, height: u32, even: bool) -> (u32, u32) {
        let Some(limit) = self.max_edge.limit() else {
            return (width, height);
        };
        let longest = width.max(height);
        if limit == 0 || longest == 0 || longest <= limit {
            return (width, height);
        }
        let scale = f64::from(limit) / f64::from(longest);
        let round_dim = |side: u32| {
            let scaled = (f64::from(side) * scale).round().max(1.0) as u32;
            if even && limit >= 2 {
                ((scaled + 1) & !1).clamp(2, limit & !1)
            } else {
                scaled.clamp(1, limit)
            }
        };
        (round_dim(width), round_dim(height))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExportConfig {
    pub output_dir: PathBuf,
    pub filename: String,
    pub format: ExportFormat,
    pub retain_audio: bool,
    pub start_frame: usize,
    /// Inclusive. Anything past the end, such as `usize::MAX`, stands for the end.
    pub end_frame: usize,
    pub params: GuiParams,
    pub options: ExportOptions,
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
    file: Unfinished,
    target: PathBuf,
}

impl PartialFile {
    fn new(config: &ExportConfig) -> Self {
        let extension = config.format.extension();
        let name = format!("{}{PARTIAL_MARK}{}.{extension}", config.filename, std::process::id());
        Self {
            file: Unfinished::new(config.output_dir.join(name)),
            target: config.output_dir.join(format!("{}.{extension}", config.filename)),
        }
    }

    fn commit(self) -> Result<(), String> {
        let path = self.file.finished();
        rename_with_retry(&path, &self.target).map_err(|e| format!(
            "The export finished but could not be saved as {} ({e}). It is at {}",
            self.target.display(), path.display(),
        ))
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

/// Fails if one of `targets` is a file that `sequence` is made from.
pub fn refuse_to_replace_source(sequence: &MediaSequence, targets: impl IntoIterator<Item = PathBuf>) -> Result<(), String> {
    // Only what is there can be a source, and usually nothing is.
    let mut existing = targets.into_iter().filter(|target| target.exists()).peekable();
    if existing.peek().is_none() {
        return Ok(());
    }
    let sources: HashSet<String> = sequence.files().iter().map(|path| path_key(path)).collect();
    existing.find(|target| sources.contains(&path_key(target))).map_or(Ok(()), |target| Err(format!(
        "The result would replace {}, which it is made from. Choose another name or folder", target.display(),
    )))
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
    let end = config.end_frame.min(sequence.frame_count().saturating_sub(1));
    let target = |name: String| config.output_dir.join(format!("{name}.{}", config.format.extension()));
    if config.format.is_video() {
        refuse_to_replace_source(&sequence, std::iter::once(target(config.filename.clone())))?;
    } else {
        refuse_to_replace_source(&sequence, (config.start_frame..=end).map(|n| target(format!("{}_{n:05}", config.filename))))?;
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
        sample: false,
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
    sample: bool,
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

/// The hardware encoder to use, or `None` for the software encoder. Some copies
/// of FFmpeg have no software encoder, and then any speed needs the hardware.
fn pick_hardware(
    speed: ExportSpeed, software: bool, (width, height): (u32, u32), find: impl FnOnce() -> Option<Hardware>,
) -> Result<Option<Hardware>, String> {
    if software && speed == ExportSpeed::Small {
        return Ok(None);
    }
    let found = find();
    let fits = found.filter(|hw| hw.encoder.supports_dimensions(width, height));
    match (found, fits) {
        (Some(hw), None) if !software => Err(format!(
            "Your copy of FFmpeg can only make this format with {}, which does not take {width} × {height} px. Update FFmpeg, or choose another format or size",
            hw.encoder.name(),
        )),
        _ => Ok(fits),
    }
}

/// Encode a silent sample in isolation. Keep the directory alive through decoding.
#[cfg(feature = "gui")]
pub fn export_sample(
    sequence: &Arc<MediaSequence>,
    mut config: ExportConfig,
    setup: Arc<SharedSetup>,
    cancel: &Arc<AtomicBool>,
) -> Result<(tempfile::TempDir, f32), String> {
    let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
    config.output_dir = dir.path().to_owned();
    config.filename = "sample".into();
    config.retain_audio = false;
    if config.start_frame > config.end_frame {
        return Err("Empty sample range".into());
    }
    let timing = Arc::new(Progress::new(export_plan(sequence, &config)));
    let counter = config.format.is_video().then(|| Arc::new(AtomicUsize::new(0)));
    let fps = config.output_fps(sequence.fps());
    let mut report = Report {
        sample: true, sender: crossbeam_channel::unbounded().0,
        started: Instant::now(), written: 0, total: 0,
    };
    export_frames(sequence, config, cancel, &mut report, &timing, counter, Some(setup))?;
    Ok((dir, fps))
}

impl ExportConfig {
    fn output_fps(&self, fps: f32) -> f32 {
        match self.format {
            ExportFormat::Gif => self.options.fps_cap.effective(fps).min(gif::MAX_FPS),
            _ if self.format.is_video() => self.options.fps_cap.effective(fps),
            _ => fps,
        }
    }
}

/// A file that is deleted however the export ends.
struct TemporaryFile(PathBuf);

impl Drop for TemporaryFile {
    fn drop(&mut self) {
        let _ = leftovers::delete(&self.0);
    }
}

/// Where the sound of a source can be read from, if it has any. The demo clip
/// only has it in memory, so it is written out for as long as the guard lives.
fn audio_file(sequence: &MediaSequence) -> Result<Option<(PathBuf, Option<TemporaryFile>)>, String> {
    let Some(audio) = sequence.audio_info() else { return Ok(None) };
    if let Some(path) = &audio.wav_path {
        return Ok(Some((path.clone(), None)));
    }
    let Some(bytes) = &audio.wav_bytes else { return Ok(None) };
    let file = TemporaryFile(leftovers::temp_path(leftovers::AUDIO, ".wav"));
    fs::write(&file.0, bytes.as_ref()).map_err(|e| format!("Could not unpack the sound ({e})"))?;
    Ok(Some((file.0.clone(), Some(file))))
}

/// Copy a WAV file, or only `cut`, which is where to start and how much to
/// take in seconds.
fn save_sound(from: &Path, to: &Path, cut: Option<(f64, f64)>) -> io::Result<()> {
    use std::io::{Seek, SeekFrom};
    let Some((start, length)) = cut else { return fs::copy(from, to).map(|_| ()) };
    let bad = || io::Error::new(io::ErrorKind::InvalidData, "the sound is not a WAV file");
    let mut input = BufReader::new(fs::File::open(from)?);
    let mut riff = [0; 12];
    input.read_exact(&mut riff)?;
    if &riff[..4] != b"RIFF" || &riff[8..] != b"WAVE" {
        return Err(bad());
    }
    let mut format = Vec::new();
    let held = loop {
        let mut chunk = [0; 8];
        input.read_exact(&mut chunk)?;
        let size = u32::from_le_bytes(chunk[4..].try_into().unwrap());
        match &chunk[..4] {
            b"data" => break u64::from(size),
            b"fmt " => {
                input.by_ref().take(u64::from(size)).read_to_end(&mut format)?;
                input.seek_relative(i64::from(size & 1))?;
            }
            _ => input.seek_relative(i64::from(size) + i64::from(size & 1))?,
        }
    };
    if format.len() < 16 {
        return Err(bad());
    }
    let rate = u32::from_le_bytes(format[4..8].try_into().unwrap());
    let block = u64::from(u16::from_le_bytes(format[12..14].try_into().unwrap()));
    let bytes = |seconds: f64| (seconds * f64::from(rate)).round() as u64 * block;
    let skip = bytes(start).min(held);
    let taken = bytes(length).min(held - skip) as u32;
    input.seek(SeekFrom::Current(skip as i64))?;
    let mut output = io::BufWriter::new(fs::File::create(to)?);
    output.write_all(b"RIFF")?;
    output.write_all(&(20 + format.len() as u32 + taken).to_le_bytes())?;
    output.write_all(b"WAVEfmt ")?;
    output.write_all(&(format.len() as u32).to_le_bytes())?;
    output.write_all(&format)?;
    output.write_all(b"data")?;
    output.write_all(&taken.to_le_bytes())?;
    io::copy(&mut input.take(u64::from(taken)), &mut output)?;
    output.flush()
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
    // Trying out the GPU takes a moment, so do it while the camera is tracked.
    if let Some(codec) = config.format.video_codec().filter(|_| config.options.speed != ExportSpeed::Small) {
        thread::spawn(move || hardware_encoder(codec));
    }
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
    // A panogif has one canvas for all pictures. Find this out before the work, not after it.
    if let MediaSequence::ImageSeq(images) = sequence.as_ref() {
        if config.params.panogif {
            check_same_size(&images.file_paths[config.start_frame..=config.end_frame])?;
        }
    }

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
            if stats.is_360 {
                eprintln!("{}. {}", stats.closure.summary(), if stats.wrapped_360 {
                    if stats.closure.verified() { "Laps wrapped." } else { "Manual wrap may show misalignment." }
                } else { "Laps not wrapped." });
            }
            if stats.unsupported > 0 {
                eprintln!("Panogif has {} frames without a reliable pose. These frames show the accumulated background.", stats.unsupported);
            }
            if matches!(
                config.params.pano.projection,
                crate::panogif::Projection::Cylindrical
                    | crate::panogif::Projection::Stacked360
                    | crate::panogif::Projection::LittlePlanet
            ) && stats.projection == crate::panogif::Projection::Planar {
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
    let first_serial = if first.is_some() { scratch.canvas_serial } else { 0 };
    timing.enter(Stage::Writing);
    let (width,height) = first.as_ref().map_or_else(
        || (sequence.width(),sequence.height()), |fb| (fb.width,fb.height));
    let fps = sequence.fps();

    let full_total = report.total;
    let (out_w, out_h) = config.options.scaled_dimensions(width, height, is_video);
    let scaled = (out_w, out_h) != (width, height);
    let is_animation = matches!(config.format, ExportFormat::Gif | ExportFormat::Webp);
    let out_fps = config.output_fps(fps);
    let cap_fps = is_video && out_fps < fps - 0.05;
    // Limit after loop selection and count output frames, including decimation.
    let mut picker = FramePicker::new(fps, out_fps);
    if report.sample {
        let span = if cap_fps { picker.source_of(29).saturating_add(1) } else { 30 };
        report.total = full_total.min(span);
        config.end_frame = config.start_frame + report.total - 1;
    }
    let total = report.total;

    if is_video && !config.format.is_available() {
        let encoder = config.format.encoder_name().unwrap_or("required encoder");
        return Err(format!(
            "Your copy of FFmpeg does not include the {encoder} encoder. Update FFmpeg or choose H.265 / H.264."
        ));
    }

    if config.format == ExportFormat::Mp4Av1 && (out_w < 64 || out_h < 64) {
        return Err(format!(
            "MP4 (AV1) requires dimensions of at least 64 × 64 px (got {out_w} × {out_h} px). Choose H.264 or H.265 for very small crops."
        ));
    }

    // Images get the sound in a file beside them. GIF and WebP cannot have any.
    let audio = (config.retain_audio && config.format.supports_audio()).then(|| audio_file(sequence)).transpose()?.flatten();

    // Declared before the encoder, which has to close the file first.
    let pipe_yuv420p = is_video && config.format.uses_yuv420p_pipe();
    let pipe_rgb24 = is_video && config.format.uses_rgb24_pipe();
    let (pipe_w, pipe_h) = if pipe_yuv420p {
        if scaled { (out_w, out_h) } else { ((width + 1) & !1, (height + 1) & !1) }
    } else if scaled {
        (out_w, out_h)
    } else {
        (width, height)
    };
    let pipe_pix_fmt = if pipe_yuv420p {
        "yuv420p"
    } else if pipe_rgb24 {
        "rgb24"
    } else {
        "rgba"
    };
    let pipe_frame_bytes = if pipe_yuv420p {
        (pipe_w as usize) * (pipe_h as usize) * 3 / 2
    } else if pipe_rgb24 {
        (pipe_w as usize) * (pipe_h as usize) * 3
    } else {
        (pipe_w as usize) * (pipe_h as usize) * 4
    };
    const BT709_TAGS: &[&str] = &[
        "-colorspace", "bt709",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-color_range", "tv",
    ];

    let partial = is_video.then(|| PartialFile::new(&config));
    let mut ffmpeg_child = if let Some(partial) = partial.as_ref().filter(|_| !is_animation) {
        let mut cmd = Command::new("ffmpeg");
        crate::priority::configure_background_command(&mut cmd);
        cmd.args(["-y", "-nostats", "-loglevel", "error", "-progress", "pipe:1"])
            .arg("-f")
            .arg("rawvideo")
            .arg("-pix_fmt")
            .arg(pipe_pix_fmt)
            .arg("-s")
            .arg(format!("{}x{}", pipe_w, pipe_h))
            .arg("-framerate")
            .arg(format!("{:.6}", if cap_fps { out_fps } else { fps }))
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

        let mut vf_parts: Vec<String> = Vec::new();
        // Frame rate decimation happens pre-render via FramePicker; scaling
        // happens in Rust before piping; YUV420P packing black-pads odd dims.
        if !pipe_yuv420p && !scaled && (width % 2 == 1 || height % 2 == 1) {
            vf_parts.push("pad=ceil(iw/2)*2:ceil(ih/2)*2".into());
        }

        let options = config.options;
        let software = config.format.encoder_name().is_none_or(super::ffmpeg::has_encoder);
        let hardware = match config.format.video_codec() {
            Some(codec) => pick_hardware(options.speed, software, (pipe_w, pipe_h), || hardware_encoder(codec))?,
            None => None,
        };
        let push_hw_args = |cmd: &mut Command, hw: Hardware, q: ExportQuality, s: ExportSpeed| {
            let fast = s == ExportSpeed::Fast;
            cmd.args(["-c:v", hw.encoder.name()]);
            match hw.encoder {
                HardwareEncoder::H264Nvenc => {
                    // With B-frames, one step higher still looks better than before, in a smaller file.
                    let cq = match (q, hw.extra.is_empty()) {
                        (ExportQuality::High, true) => "19",
                        (ExportQuality::High, false) => "20",
                        (ExportQuality::Balanced, true) => "22",
                        (ExportQuality::Balanced, false) => "23",
                        (ExportQuality::Compact, true) => "26",
                        (ExportQuality::Compact, false) => "27",
                    };
                    cmd.args(["-preset", if fast { "p1" } else { "p4" }, "-rc", "vbr", "-cq", cq, "-b:v", "0", "-g", "240", "-profile:v", "high", "-pix_fmt", "yuv420p"]);
                }
                HardwareEncoder::HevcNvenc => {
                    let cq = match q { ExportQuality::High => "21", ExportQuality::Balanced => "24", ExportQuality::Compact => "28" };
                    cmd.args(["-preset", if fast { "p1" } else { "p4" }, "-rc", "vbr", "-cq", cq, "-b:v", "0", "-g", "240", "-tag:v", "hvc1", "-pix_fmt", "yuv420p"]);
                }
                HardwareEncoder::Av1Nvenc => {
                    let cq = match q { ExportQuality::High => "26", ExportQuality::Balanced => "30", ExportQuality::Compact => "34" };
                    cmd.args(["-preset", if fast { "p1" } else { "p4" }, "-rc", "vbr", "-cq", cq, "-b:v", "0", "-g", "240", "-pix_fmt", "yuv420p"]);
                }
                HardwareEncoder::H264Qsv => {
                    let cq = match q { ExportQuality::High => "19", ExportQuality::Balanced => "22", ExportQuality::Compact => "26" };
                    cmd.args(["-preset", if fast { "veryfast" } else { "medium" }, "-global_quality", cq, "-g", "240", "-pix_fmt", "nv12"]);
                }
                HardwareEncoder::HevcQsv => {
                    let cq = match q { ExportQuality::High => "21", ExportQuality::Balanced => "24", ExportQuality::Compact => "28" };
                    cmd.args(["-preset", if fast { "veryfast" } else { "medium" }, "-global_quality", cq, "-g", "240", "-tag:v", "hvc1", "-pix_fmt", "nv12"]);
                }
                HardwareEncoder::Av1Qsv => {
                    let cq = match q { ExportQuality::High => "26", ExportQuality::Balanced => "30", ExportQuality::Compact => "34" };
                    cmd.args(["-preset", if fast { "veryfast" } else { "medium" }, "-global_quality", cq, "-g", "240", "-pix_fmt", "nv12"]);
                }
                HardwareEncoder::H264Amf => {
                    let qp = match q { ExportQuality::High => "19", ExportQuality::Balanced => "22", ExportQuality::Compact => "26" };
                    cmd.args(["-quality", if fast { "speed" } else { "balanced" }, "-rc", "cqp", "-qp_i", qp, "-qp_p", qp, "-g", "240", "-pix_fmt", "yuv420p"]);
                }
                HardwareEncoder::H264VideoToolbox => {
                    let qv = match q { ExportQuality::High => "72", ExportQuality::Balanced => "62", ExportQuality::Compact => "50" };
                    cmd.args(["-q:v", qv, "-g", "240", "-pix_fmt", "yuv420p"]);
                }
                HardwareEncoder::HevcVideoToolbox => {
                    let qv = match q { ExportQuality::High => "72", ExportQuality::Balanced => "62", ExportQuality::Compact => "50" };
                    cmd.args(["-q:v", qv, "-g", "240", "-tag:v", "hvc1", "-pix_fmt", "yuv420p"]);
                }
            }
            cmd.args(hw.extra).args(BT709_TAGS).arg("-movflags").arg("+faststart");
        };

        match config.format {
            ExportFormat::Mp4H264 => {
                if !vf_parts.is_empty() {
                    cmd.arg("-vf").arg(vf_parts.join(","));
                }
                if let Some(hw) = hardware {
                    push_hw_args(&mut cmd, hw, options.quality, options.speed);
                } else {
                    let crf = match options.quality {
                        ExportQuality::High => "18",
                        ExportQuality::Balanced => "21",
                        ExportQuality::Compact => "25",
                    };
                    let preset = match options.speed {
                        ExportSpeed::Fast => "fast",
                        ExportSpeed::Balanced => "medium",
                        ExportSpeed::Small => "slow",
                    };
                    cmd.args(["-c:v", "libx264", "-crf", crf, "-preset", preset, "-pix_fmt", "yuv420p"])
                        .args(BT709_TAGS)
                        .args(["-movflags", "+faststart"]);
                }

                if has_audio {
                    cmd.arg("-c:a").arg("aac").arg("-b:a").arg("192k");
                }
            }
            ExportFormat::Mp4H265 => {
                if !vf_parts.is_empty() {
                    cmd.arg("-vf").arg(vf_parts.join(","));
                }
                if let Some(hw) = hardware {
                    push_hw_args(&mut cmd, hw, options.quality, options.speed);
                } else {
                    let crf = match options.quality {
                        ExportQuality::High => "20",
                        ExportQuality::Balanced => "23",
                        ExportQuality::Compact => "27",
                    };
                    let preset = match options.speed {
                        ExportSpeed::Fast => "fast",
                        ExportSpeed::Balanced => "medium",
                        ExportSpeed::Small => "slow",
                    };
                    cmd.args([
                        "-c:v", "libx265", "-crf", crf, "-preset", preset,
                        "-tag:v", "hvc1", "-pix_fmt", "yuv420p",
                    ])
                    .args(BT709_TAGS)
                    .args(["-movflags", "+faststart"]);
                }

                if has_audio {
                    cmd.arg("-c:a").arg("aac").arg("-b:a").arg("192k");
                }
            }
            ExportFormat::Mp4Av1 => {
                cmd.env("SVT_LOG", "1");
                if !vf_parts.is_empty() {
                    cmd.arg("-vf").arg(vf_parts.join(","));
                }
                if let Some(hw) = hardware {
                    push_hw_args(&mut cmd, hw, options.quality, options.speed);
                } else {
                    let crf = match options.quality {
                        ExportQuality::High => "28",
                        ExportQuality::Balanced => "32",
                        ExportQuality::Compact => "36",
                    };
                    let preset = match options.speed {
                        ExportSpeed::Fast => "10",
                        ExportSpeed::Balanced => "8",
                        ExportSpeed::Small => "6",
                    };
                    // Long GOP avoids wasting keyframes on mostly-static panogif loops.
                    cmd.args([
                        "-c:v", "libsvtav1", "-crf", crf, "-preset", preset, "-g", "240",
                        "-pix_fmt", "yuv420p",
                    ])
                    .args(BT709_TAGS)
                    .args(["-movflags", "+faststart"]);
                }

                if has_audio {
                    cmd.arg("-c:a").arg("aac").arg("-b:a").arg("192k");
                }
            }
            ExportFormat::MovProRes => {
                // FFmpeg would use the BT.601 colours of old TVs, which players
                // take for BT.709. Reds then turn orange.
                vf_parts.push("scale=out_color_matrix=bt709:out_range=tv".into());
                if !vf_parts.is_empty() {
                    cmd.arg("-vf").arg(vf_parts.join(","));
                }
                let profile = match options.quality {
                    ExportQuality::High => "3",
                    ExportQuality::Balanced => "2",
                    ExportQuality::Compact => "1",
                };
                cmd.args(["-c:v", "prores_ks", "-profile:v", profile, "-pix_fmt", "yuv422p10le"]).args(BT709_TAGS);

                if has_audio {
                    cmd.arg("-c:a").arg("pcm_s16le");
                }
            }
            _ => {}
        }

        // No `-shortest`: the audio is already limited to the exported range, and
        // a clip whose audio ends early must keep the rest of its picture.
        cmd.arg(partial.file.path());
        let counter = encoded_frames.clone().expect("video export has an encoder counter");
        Some(VideoEncoder::spawn(&mut cmd, counter, pipe_frame_bytes).map_err(|e| {
            format!("Failed to spawn FFmpeg: {e}. Ensure FFmpeg is installed and accessible.")
        })?)
    } else {
        None
    };

    if !is_video {
        if let Some((audio_path, _)) = &audio {
            let companion_audio = config.output_dir.join(format!("{}.wav", config.filename));
            let whole = config.start_frame == 0 && config.end_frame + 1 == count;
            let cut = (!whole).then(|| (config.start_frame as f64 / f64::from(fps), total as f64 / f64::from(fps)));
            save_sound(audio_path, &companion_audio, cut)
                .map_err(|e| format!("Could not save the sound as {} ({e})", companion_audio.display()))?;
        }
    }
    let mut images = (!is_video).then(|| {
        ImageWriter::new(config.format, config.options.quality, out_w as usize * out_h as usize * 4)
    });

    let frame_step = if cap_fps {
        (f64::from(fps) / f64::from(out_fps)).max(1.0)
    } else {
        1.0
    };
    let async_ahead = (config.params.panogif && config.start_frame < config.end_frame).then(|| {
        AsyncReadAhead::spawn(
            Arc::clone(sequence),
            config.start_frame,
            total,
            frame_step,
            Arc::clone(cancel_flag),
        )
    });
    let mut resize_scratch = FrameBuffer::new(0, 0);
    let mut has_scaled_master = false;
    let mut yuv_master = Vec::new();
    let mut has_yuv_master = false;
    let mut last_packed_serial: Option<u64> = None;
    let mut animation = match (&partial, &encoded_frames) {
        (Some(partial), Some(counter)) if is_animation => {
            let (path, size, counter) = (partial.file.path(), (out_w, out_h), Arc::clone(counter));
            Some(if config.format == ExportFormat::Gif {
                let mut palette = PaletteBuilder::new(config.options.quality);
                // Use the same global palette even for a short sample.
                let samples = gif::SAMPLES.min(full_total);
                for sample in 1..=samples {
                    let index = config.start_frame + sample * full_total / samples - 1;
                    let frame = render_frame_ref(index, sequence.as_ref(), &config.params, &mut scratch, Some(cancel_flag))
                        .ok_or_else(|| format!("Failed to render frame {index}"))?;
                    palette.add(&frame);
                }
                Animation::Gif(Box::new(GifWriter::new(path, size, out_fps, palette.build(), counter)?))
            } else {
                let opaque = config.params.panogif && config.params.panogif_bg_mode != 2;
                Animation::Webp(WebpWriter::new(path, size, out_fps, (config.options.quality, config.options.speed), opaque, counter)?)
            })
        }
        _ => None,
    };
    for frame_idx in config.start_frame..=config.end_frame {
        if cancelled() {
            return Err(CANCELLED.into());
        }

        let rel_idx = frame_idx - config.start_frame;
        let keep = !is_video || !cap_fps || picker.takes(rel_idx);
        if !keep {
            timing.advance(Stage::Rendering);
            timing.advance(Stage::Writing);
            report.written += 1;
            report.send(false, None);
            continue;
        }

        let needs_render = first.is_none();
        if needs_render {
            timing.enter(Stage::Rendering);
        }
        if let Some(ahead) = &async_ahead {
            ahead.advance(frame_idx);
        } else if !config.params.panogif {
            sequence.prefetch_around(frame_idx, config.params.temporal_window as usize + 2);
        }
        let used_first = first.is_some();
        let out_fb = match first.take() {
            Some(fb) => RenderedFrame::Owned(fb),
            None => render_frame_ref(
                frame_idx, sequence.as_ref(), &config.params, &mut scratch, Some(cancel_flag),
            ).ok_or_else(|| format!("Failed to render frame {frame_idx}"))?,
        };

        if needs_render {
            timing.advance(Stage::Rendering);
            timing.frame_ready();
        }
        timing.viewer().offer(Stage::Writing, FOOTAGE, || {
            let image = Color::of_rgba(out_fb.width as usize, out_fb.height as usize, out_fb.as_rgba8())?;
            Some(Scene::Finished { image, frame: frame_idx })
        });
        if let Some(animation) = &mut animation {
            if (out_fb.width, out_fb.height) != (width, height) {
                return Err(canvas_changed(frame_idx));
            }
            let frame: &FrameBuffer = if scaled {
                resize_rgba8_into(&out_fb, out_w, out_h, &mut resize_scratch);
                &resize_scratch
            } else {
                &out_fb
            };
            timing.enter(Stage::Writing);
            animation.push(frame, || if cancelled() { Err(CANCELLED.into()) } else { Ok(()) })?;
            timing.enter(Stage::Writing);
        } else if let Some(encoder) = &mut ffmpeg_child {
            if (out_fb.width, out_fb.height) != (width, height) {
                return Err(canvas_changed(frame_idx));
            }
            let mut buf = match encoder.take_buffer(pipe_frame_bytes, cancel_flag, || timing.enter(Stage::Writing)) {
                Ok(Some(buf)) => buf,
                Ok(None) => return Err(CANCELLED.into()),
                Err(e) => return Err(encoder.explain(&e)),
            };
            let incremental_dirty = out_fb
                .serial()
                .zip(out_fb.dirty())
                .filter(|(serial, _)| *serial > 0 && last_packed_serial == Some(serial.saturating_sub(1)))
                .map(|(_, rects)| rects);
            let src_fb: &FrameBuffer = if scaled {
                if let Some(dirty_rects) = incremental_dirty.filter(|_| has_scaled_master) {
                    for &rect in dirty_rects {
                        let mapped = map_dirty_to_scaled(rect, (out_fb.width, out_fb.height), (out_w, out_h));
                        resize_rgba8_region(&out_fb, out_w, out_h, &mut resize_scratch, mapped);
                    }
                } else {
                    resize_rgba8_into(&out_fb, out_w, out_h, &mut resize_scratch);
                    has_scaled_master = true;
                }
                &resize_scratch
            } else {
                &out_fb
            };
            if pipe_yuv420p {
                if let Some(dirty_rects) = incremental_dirty.filter(|_| has_yuv_master) {
                    for &rect in dirty_rects {
                        let yuv_rect = if scaled {
                            map_dirty_to_scaled(rect, (out_fb.width, out_fb.height), (out_w, out_h))
                        } else {
                            rect
                        };
                        rgba_to_yuv420p_region(src_fb, pipe_w, pipe_h, &mut yuv_master, yuv_rect);
                    }
                } else {
                    rgba_to_yuv420p(src_fb, pipe_w, pipe_h, &mut yuv_master);
                    has_yuv_master = true;
                }
                buf.copy_from_slice(&yuv_master);
            } else if pipe_rgb24 {
                rgba_to_rgb24(src_fb, &mut buf);
            } else {
                buf.copy_from_slice(src_fb.as_rgba8());
            }
            last_packed_serial = if let Some(serial) = out_fb.serial() {
                Some(serial)
            } else if used_first && first_serial > 0 && first_serial == scratch.canvas_serial {
                Some(first_serial)
            } else {
                None
            };
            timing.enter(Stage::Writing);
            if let Err(e) = encoder.submit_buffer(buf) {
                return Err(encoder.explain(&e));
            }
        } else if let Some(images) = &mut images {
            timing.enter(Stage::Writing);
            let name = format!("{}_{:05}.{}", config.filename, frame_idx, config.format.extension());
            let frame = if scaled { resize_rgba8(&out_fb, out_w, out_h) } else { out_fb.into_owned() };
            images.write(frame, config.output_dir.join(name), frame_idx)?;
        }

        timing.advance(Stage::Writing);
        report.written += 1;
        report.send(false, None);
    }

    drop(async_ahead);
    if let Some(images) = images {
        images.finish()?;
    }
    let pixels = (f64::from(out_w) * f64::from(out_h) / 921_600.0).max(0.1);
    if let Some((animation, counter)) = animation.zip(encoded_frames) {
        let expected = picker.count(total);
        let finalizing = Finalizing::start(timing, &counter, expected, 0.002 * pixels);
        animation.finish(|| {
            finalizing.update();
            if cancelled() { Err(CANCELLED.into()) } else { Ok(()) }
        })?;
        let encoded = counter.load(Ordering::Relaxed);
        if encoded != expected {
            return Err(format!("Only {encoded} of {expected} frames were encoded"));
        }
        finalizing.complete();
    }
    if let Some(encoder) = ffmpeg_child {
        let seconds_per_frame = match config.format {
            ExportFormat::Mp4H265 | ExportFormat::Mp4Av1 => 0.012,
            _ => 0.0045,
        };
        let expected_encoded = if cap_fps { picker.count(total) } else { total };
        encoder.finish(timing, cancel_flag, expected_encoded, false, seconds_per_frame * pixels)?;
    }
    partial.map_or(Ok(()), PartialFile::commit)
}

/// Fails if the pictures differ in size. One that cannot be read is left for
/// rendering to report.
fn check_same_size(files: &[PathBuf]) -> Result<(), String> {
    let mut first = None;
    for file in files {
        let Ok((width, height)) = image::image_dimensions(file) else { continue };
        let &mut (first_file, w, h) = first.get_or_insert((file, width, height));
        if (width, height) != (w, h) {
            return Err(format!(
                "All pictures must be the same size. {} is {width} × {height} px, but {} is {w} × {h} px",
                file.display(), first_file.display(),
            ));
        }
    }
    Ok(())
}

fn canvas_changed(frame: usize) -> String {
    format!("Canvas dimensions changed at frame {frame}. Export each shot separately or use a BA solver.")
}

/// Formats that are encoded in parallel here instead of by a single FFmpeg.
enum Animation {
    Gif(Box<GifWriter>),
    Webp(WebpWriter),
}

impl Animation {
    fn push(&mut self, frame: &FrameBuffer, waiting: impl FnMut() -> Result<(), String>) -> Result<(), String> {
        match self {
            Self::Gif(gif) => gif.push(frame),
            Self::Webp(webp) => webp.push(frame, waiting),
        }
    }

    fn finish(self, waiting: impl FnMut() -> Result<(), String>) -> Result<(), String> {
        match self {
            Self::Gif(gif) => gif.finish(waiting),
            Self::Webp(webp) => webp.finish(waiting),
        }
    }
}

/// The progress of the frames that are still being encoded after the last one
/// was drawn.
struct Finalizing<'a> {
    timing: &'a Progress,
    encoded: &'a AtomicUsize,
    already: usize,
    expected: usize,
}

impl<'a> Finalizing<'a> {
    fn start(timing: &'a Progress, encoded: &'a AtomicUsize, expected: usize, seconds_per_frame: f64) -> Self {
        let already = encoded.load(Ordering::Relaxed).min(expected);
        let this = Self { timing, encoded, already, expected };
        // Include one unit for closing the container after its last frame.
        let units = this.units();
        timing.replan(PhasePlan::new(Stage::Finalizing, units, seconds_per_frame.max(0.09 / units as f64)));
        timing.enter(Stage::Finalizing);
        this
    }

    fn units(&self) -> usize {
        self.expected - self.already + 1
    }

    fn update(&self) {
        let encoded = self.encoded.load(Ordering::Relaxed).min(self.expected);
        self.timing.set(Stage::Finalizing, encoded.saturating_sub(self.already), self.units());
    }

    fn complete(&self) {
        self.timing.set(Stage::Finalizing, self.units(), self.units());
    }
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
    fn new(format: ExportFormat, quality: ExportQuality, frame_bytes: usize) -> Self {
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
                    if let Err(e) = save_frame_with_quality(&picture, &path, format, quality) {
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

/// Decodes upcoming source frames on a low-priority background thread so PNG
/// decoding overlaps with rendering and encoding.
struct AsyncReadAhead {
    cursor: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    wake: Option<Sender<()>>,
    worker: Option<thread::JoinHandle<()>>,
}

impl AsyncReadAhead {
    const AHEAD: usize = 8;
    const BATCH: usize = 4;

    fn spawn(
        sequence: Arc<MediaSequence>,
        start_frame: usize,
        total: usize,
        step: f64,
        cancel: Arc<AtomicBool>,
    ) -> Self {
        let cursor = Arc::new(AtomicUsize::new(start_frame));
        let stop = Arc::new(AtomicBool::new(false));
        let (wake_tx, wake_rx) = crossbeam_channel::bounded::<()>(1);
        let thread_cursor = Arc::clone(&cursor);
        let thread_stop = Arc::clone(&stop);
        let end_exclusive = start_frame.saturating_add(total);
        let decimated = step > 1.0 + 1e-6;
        let worker = thread::spawn(move || {
            crate::priority::lower_current_thread_priority();
            if decimated {
                let mut next_pick = 1usize;
                let mut batch = Vec::with_capacity(Self::BATCH);
                let pick_frame = |k: usize| start_frame.saturating_add((k as f64 * step).round() as usize);
                loop {
                    if thread_stop.load(Ordering::Relaxed) || cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    let current = thread_cursor.load(Ordering::Relaxed);
                    let mut in_flight = 0usize;
                    batch.clear();
                    while next_pick < total && batch.len() < Self::BATCH {
                        let idx = pick_frame(next_pick);
                        if idx >= end_exclusive {
                            next_pick = total;
                            break;
                        }
                        if idx <= current {
                            next_pick += 1;
                            continue;
                        }
                        if in_flight >= Self::AHEAD {
                            break;
                        }
                        batch.push(idx);
                        next_pick += 1;
                        in_flight += 1;
                    }
                    if !batch.is_empty() {
                        sequence.prefetch_indices(&batch);
                        continue;
                    }
                    if next_pick >= total || pick_frame(next_pick) >= end_exclusive {
                        break;
                    }
                    let _ = wake_rx.recv_timeout(Duration::from_millis(50));
                }
            } else {
                let mut prefetched_through = start_frame.saturating_add(1);
                loop {
                    if thread_stop.load(Ordering::Relaxed) || cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    let current = thread_cursor.load(Ordering::Relaxed);
                    let target = current.saturating_add(1 + Self::AHEAD).min(end_exclusive);
                    if prefetched_through < target {
                        let next = prefetched_through.max(current.saturating_add(1));
                        let batch_end = next.saturating_add(Self::BATCH).min(target);
                        if next < batch_end {
                            sequence.prefetch(next..batch_end);
                            prefetched_through = batch_end;
                            continue;
                        }
                        prefetched_through = target;
                    }
                    if prefetched_through >= end_exclusive {
                        break;
                    }
                    let _ = wake_rx.recv_timeout(Duration::from_millis(50));
                }
            }
        });
        Self {
            cursor,
            stop,
            wake: Some(wake_tx),
            worker: Some(worker),
        }
    }

    fn advance(&self, frame_idx: usize) {
        self.cursor.store(frame_idx, Ordering::Relaxed);
        if let Some(wake) = &self.wake {
            let _ = wake.try_send(());
        }
    }
}

impl Drop for AsyncReadAhead {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.wake = None;
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

struct VideoEncoder {
    child: Child,
    encoded_frames: Arc<AtomicUsize>,
    jobs: Option<Sender<Vec<u8>>>,
    recycle_rx: Receiver<Vec<u8>>,
    allocated: usize,
    pool_limit: usize,
    writer_done: Arc<AtomicBool>,
    writer_error: Arc<Mutex<Option<io::Error>>>,
    writer: Option<thread::JoinHandle<()>>,
    progress_reader: Option<thread::JoinHandle<()>>,
    error_reader: Option<thread::JoinHandle<io::Result<Vec<u8>>>>,
}

#[cfg(windows)]
fn create_large_pipe(buffer_bytes: u32) -> io::Result<(Stdio, fs::File)> {
    use std::os::windows::io::{FromRawHandle, OwnedHandle};
    use std::ptr;

    #[repr(C)]
    struct SecurityAttributes {
        n_length: u32,
        lp_security_descriptor: *mut std::ffi::c_void,
        b_inherit_handle: i32,
    }

    const HANDLE_FLAG_INHERIT: u32 = 0x0000_0001;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreatePipe(
            h_read_pipe: *mut *mut std::ffi::c_void,
            h_write_pipe: *mut *mut std::ffi::c_void,
            lp_pipe_attributes: *const SecurityAttributes,
            n_size: u32,
        ) -> i32;
        fn SetHandleInformation(
            h_object: *mut std::ffi::c_void,
            dw_mask: u32,
            dw_flags: u32,
        ) -> i32;
    }

    let sa = SecurityAttributes {
        n_length: std::mem::size_of::<SecurityAttributes>() as u32,
        lp_security_descriptor: ptr::null_mut(),
        b_inherit_handle: 1,
    };
    let mut read_raw: *mut std::ffi::c_void = ptr::null_mut();
    let mut write_raw: *mut std::ffi::c_void = ptr::null_mut();
    // SAFETY: valid out pointers and initialized SECURITY_ATTRIBUTES.
    let ok = unsafe { CreatePipe(&mut read_raw, &mut write_raw, &sa, buffer_bytes) };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: CreatePipe returned two uniquely owned valid handles.
    let (read_handle, write_handle) = unsafe {
        (
            OwnedHandle::from_raw_handle(read_raw),
            OwnedHandle::from_raw_handle(write_raw),
        )
    };
    // Prevent the child process from inheriting the write end so dropping it sends EOF.
    // SAFETY: write_raw is a valid open handle owned by write_handle.
    let ok = unsafe { SetHandleInformation(write_raw, HANDLE_FLAG_INHERIT, 0) };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok((Stdio::from(read_handle), fs::File::from(write_handle)))
}

impl VideoEncoder {
    fn spawn(
        command: &mut Command,
        encoded_frames: Arc<AtomicUsize>,
        frame_bytes: usize,
    ) -> io::Result<Self> {
        #[cfg(windows)]
        let custom_pipe = {
            let pipe_bytes = frame_bytes.clamp(256 * 1024, 2 * 1024 * 1024) as u32;
            create_large_pipe(pipe_bytes).ok()
        };
        #[cfg(not(windows))]
        let custom_pipe: Option<(Stdio, fs::File)> = None;

        let (stdin_stdio, custom_writer) = match custom_pipe {
            Some((r, w)) => (r, Some(w)),
            None => (Stdio::piped(), None),
        };
        let spawned = command.stdin(stdin_stdio).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn();
        // Release the parent's copy of any custom pipe read handle stored on `command`
        // so stdin writes see BrokenPipe as soon as the child exits, even if the caller
        // keeps `command` alive.
        command.stdin(Stdio::null());
        let mut child = spawned?;
        let mut stdin: Box<dyn Write + Send> = match custom_writer {
            Some(w) => Box::new(w),
            None => Box::new(child.stdin.take().expect("FFmpeg input uses stdin")),
        };
        let stdout = child.stdout.take().expect("FFmpeg progress uses stdout");
        let mut stderr = child.stderr.take().expect("FFmpeg diagnostics use stderr");
        // Deep enough to go on drawing while the GPU encoder starts.
        let pool_limit = ((256 << 20) / frame_bytes.max(1)).clamp(2, 32);
        let (jobs_tx, jobs_rx) = crossbeam_channel::bounded::<Vec<u8>>(pool_limit);
        let (recycle_tx, recycle_rx) = crossbeam_channel::bounded::<Vec<u8>>(pool_limit);
        let writer_done = Arc::new(AtomicBool::new(false));
        let writer_error = Arc::new(Mutex::new(None));
        let thread_done = Arc::clone(&writer_done);
        let thread_error = Arc::clone(&writer_error);
        let writer = thread::spawn(move || {
            crate::priority::lower_current_thread_priority();
            for buf in jobs_rx {
                if let Err(e) = stdin.write_all(&buf) {
                    *thread_error.lock().unwrap() = Some(e);
                    break;
                }
                let _ = recycle_tx.send(buf);
            }
            drop(stdin);
            thread_done.store(true, Ordering::Release);
        });
        let counter = Arc::clone(&encoded_frames);
        let progress_reader = thread::spawn(move || {
            crate::priority::lower_current_thread_priority();
            read_encoder_progress(BufReader::new(stdout), &counter);
        });
        let error_reader = thread::spawn(move || {
            crate::priority::lower_current_thread_priority();
            let mut diagnostics = Vec::new();
            stderr.read_to_end(&mut diagnostics)?;
            Ok(diagnostics)
        });
        Ok(Self {
            child,
            encoded_frames,
            jobs: Some(jobs_tx),
            recycle_rx,
            allocated: 0,
            pool_limit,
            writer_done,
            writer_error,
            writer: Some(writer),
            progress_reader: Some(progress_reader),
            error_reader: Some(error_reader),
        })
    }

    fn take_writer_error(&self) -> Option<io::Error> {
        self.writer_error.lock().unwrap().take()
    }

    /// Borrow a recycled frame buffer from the bounded pool, waiting if all
    /// in-flight buffers are currently busy inside the writer thread.
    fn take_buffer(
        &mut self,
        len: usize,
        cancel: &AtomicBool,
        on_wait: impl FnOnce(),
    ) -> io::Result<Option<Vec<u8>>> {
        if let Some(err) = self.take_writer_error() {
            return Err(err);
        }
        if let Ok(mut buf) = self.recycle_rx.try_recv() {
            buf.resize(len, 0);
            return Ok(Some(buf));
        }
        if self.allocated < self.pool_limit {
            self.allocated += 1;
            return Ok(Some(vec![0u8; len]));
        }
        on_wait();
        loop {
            if let Some(err) = self.take_writer_error() {
                return Err(err);
            }
            if cancel.load(Ordering::Relaxed) {
                return Ok(None);
            }
            match self.recycle_rx.recv_timeout(Duration::from_millis(50)) {
                Ok(mut buf) => {
                    buf.resize(len, 0);
                    return Ok(Some(buf));
                }
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => {}
                Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                    return Err(self.take_writer_error().unwrap_or_else(|| {
                        io::Error::new(io::ErrorKind::BrokenPipe, "FFmpeg writer stopped")
                    }));
                }
            }
        }
    }

    fn submit_buffer(&mut self, buf: Vec<u8>) -> io::Result<()> {
        if let Some(err) = self.take_writer_error() {
            return Err(err);
        }
        let jobs = self
            .jobs
            .as_ref()
            .ok_or_else(|| io::Error::new(io::ErrorKind::BrokenPipe, "encoder closed"))?;
        jobs.send(buf).map_err(|_| {
            self.take_writer_error().unwrap_or_else(|| {
                io::Error::new(io::ErrorKind::BrokenPipe, "FFmpeg writer stopped")
            })
        })
    }

    #[cfg(test)]
    fn write_frame(&mut self, rgba: &[u8]) -> io::Result<()> {
        let cancel = AtomicBool::new(false);
        let mut buf = self
            .take_buffer(rgba.len(), &cancel, || {})?
            .expect("never cancelled");
        buf.copy_from_slice(rgba);
        self.submit_buffer(buf)
    }

    /// Why FFmpeg stopped taking frames, in its own words if it left any.
    fn explain(&mut self, error: &io::Error) -> String {
        self.jobs = None;
        let _ = self.child.kill();
        if let Some(writer) = self.writer.take() {
            let _ = writer.join();
        }
        for _ in 0..50 {
            if !matches!(self.child.try_wait(), Ok(None)) {
                break;
            }
            thread::sleep(Duration::from_millis(40));
        }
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

    fn finish(
        mut self,
        timing: &Progress,
        cancel: &AtomicBool,
        expected: usize,
        cap_fps: bool,
        seconds_per_frame: f64,
    ) -> Result<(), String> {
        let encoded_frames = Arc::clone(&self.encoded_frames);
        let finalizing = Finalizing::start(timing, &encoded_frames, expected, seconds_per_frame);
        self.jobs = None;
        while !self.writer_done.load(Ordering::Acquire) {
            if cancel.load(Ordering::Relaxed) {
                let _ = self.child.kill();
                return Err("Export cancelled by user".into());
            }
            finalizing.update();
            thread::sleep(Duration::from_millis(40));
        }
        if let Some(writer) = self.writer.take() {
            let _ = writer.join();
        }
        if let Some(err) = self.take_writer_error() {
            return Err(self.explain(&err));
        }
        loop {
            if cancel.load(Ordering::Relaxed) {
                return Err("Export cancelled by user".into());
            }
            finalizing.update();
            match self.child.try_wait() {
                Ok(Some(status)) if status.success() => {
                    if let Some(reader) = self.progress_reader.take() {
                        let _ = reader.join();
                    }
                    let encoded = self.encoded_frames.load(Ordering::Relaxed);
                    // FFmpeg's `fps=` filter can drop one boundary frame from rounding.
                    if encoded + usize::from(cap_fps) < expected {
                        return Err(format!("FFmpeg encoded only {encoded} of {expected} frames"));
                    }
                    finalizing.complete();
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
        self.jobs = None;
        let _ = self.child.kill();
        if let Some(writer) = self.writer.take() {
            let _ = writer.join();
        }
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
    save_frame_with_quality(fb, path, format, ExportQuality::Balanced)
}

pub fn save_frame_with_quality(
    fb: &FrameBuffer,
    path: &Path,
    format: ExportFormat,
    quality: ExportQuality,
) -> Result<(), String> {
    let img_format = match format {
        ExportFormat::PngSequence => image::ImageFormat::Png,
        ExportFormat::JpegSequence => image::ImageFormat::Jpeg,
        ExportFormat::TiffSequence => image::ImageFormat::Tiff,
        _ => return Err(format!("{} is not an image format", format.label())),
    };
    if img_format == image::ImageFormat::Jpeg {
        let q = match quality {
            ExportQuality::High => 94,
            ExportQuality::Balanced => 85,
            ExportQuality::Compact => 72,
        };
        return save_jpeg_with_quality(fb, path, q);
    }
    save_as(fb, path, img_format)
}

fn save_jpeg_with_quality(fb: &FrameBuffer, path: &Path, quality: u8) -> Result<(), String> {
    let rgb: Vec<u8> = fb.data.as_chunks::<4>().0.iter().flat_map(|&[r, g, b, _]| [r, g, b]).collect();
    let file = fs::File::create(path).map_err(|e| e.to_string())?;
    let mut writer = io::BufWriter::new(file);
    let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut writer, quality);
    encoder.encode(&rgb, fb.width, fb.height, image::ExtendedColorType::Rgb8).map_err(|e| e.to_string())
}

/// Convert an RGBA8 buffer to packed `rgb24` in parallel (for opaque ProRes pipes).
fn rgba_to_rgb24(src: &FrameBuffer, dst: &mut Vec<u8>) {
    use rayon::prelude::*;
    let (w, h) = (src.width as usize, src.height as usize);
    dst.resize(w * h * 3, 0);
    let src_pixels = src.data.as_chunks::<4>().0;
    dst.par_chunks_exact_mut(w * 3)
        .zip(src_pixels.par_chunks_exact(w))
        .for_each(|(out_row, in_row)| {
            for (out_px, &[r, g, b, _]) in out_row.as_chunks_mut::<3>().0.iter_mut().zip(in_row) {
                *out_px = [r, g, b];
            }
        });
}

/// Convert an RGBA8 buffer to limited-range BT.709 `yuv420p` in parallel,
/// black-padding the extra column/row when the source has odd dimensions.
fn rgba_to_yuv420p(src: &FrameBuffer, enc_w: u32, enc_h: u32, dst: &mut Vec<u8>) {
    rgba_to_yuv420p_region(
        src,
        enc_w,
        enc_h,
        dst,
        crate::ofx::OfxRectI { x1: 0, y1: 0, x2: enc_w as i32, y2: enc_h as i32 },
    );
}

/// Like [`rgba_to_yuv420p`], but only converts the 2×2-aligned region covering `region`.
fn rgba_to_yuv420p_region(
    src: &FrameBuffer,
    enc_w: u32,
    enc_h: u32,
    dst: &mut Vec<u8>,
    region: crate::ofx::OfxRectI,
) {
    use rayon::prelude::*;
    debug_assert!(enc_w >= 2 && enc_h >= 2 && enc_w.is_multiple_of(2) && enc_h.is_multiple_of(2));
    debug_assert!(enc_w >= src.width && enc_h >= src.height);
    let (sw, sh) = (src.width as usize, src.height as usize);
    let (ew, eh) = (enc_w as usize, enc_h as usize);
    let cw = ew / 2;
    let ch = eh / 2;
    let y_len = ew * eh;
    let uv_len = cw * ch;
    dst.resize(y_len + uv_len * 2, 0);

    let x0 = (region.x1.max(0) as usize) & !1;
    let y0 = (region.y1.max(0) as usize) & !1;
    let x1 = ((region.x2.max(0) as usize).saturating_add(1) & !1).min(ew);
    let y1 = ((region.y2.max(0) as usize).saturating_add(1) & !1).min(eh);
    if x1 <= x0 || y1 <= y0 {
        return;
    }
    let span = x1 - x0;
    let (cx0, cx1, cy0, cy1) = (x0 / 2, x1 / 2, y0 / 2, y1 / 2);

    let (y_plane, uv_planes) = dst.split_at_mut(y_len);
    let (u_plane, v_plane) = uv_planes.split_at_mut(uv_len);
    // Nothing here needs more than 16 bits, so that compilers can use as many
    // SIMD lanes as possible.
    fn luma(out: &mut [u8], row: &[[u8; 4]]) {
        for (out, &[r, g, b, _]) in out.iter_mut().zip(row) {
            *out = ((47 * u16::from(r) + 157 * u16::from(g) + 16 * u16::from(b) + 128) >> 8) as u8 + 16;
        }
    }
    fn chroma(u: &mut [u8], v: &mut [u8], top: &[[u8; 4]], bottom: &[[u8; 4]]) {
        let pairs = top.as_chunks::<2>().0.iter().zip(bottom.as_chunks::<2>().0);
        for ((u, v), ([a, b], [c, d])) in u.iter_mut().zip(v).zip(pairs) {
            let mean = |i: usize| ((u16::from(a[i]) + u16::from(b[i]) + u16::from(c[i]) + u16::from(d[i]) + 2) >> 2) as i16;
            let (r, g, b) = (mean(0), mean(1), mean(2));
            *u = (((-26 * r - 86 * g + 112 * b + 128) >> 8) + 128) as u8;
            *v = (((112 * r - 102 * g - 10 * b + 128) >> 8) + 128) as u8;
        }
    }

    let rows = src.data.as_chunks::<4>().0;
    let black = vec![[0u8; 4]; span];
    y_plane[y0 * ew..y1 * ew]
        .par_chunks_exact_mut(ew * 2)
        .zip(u_plane[cy0 * cw..cy1 * cw].par_chunks_exact_mut(cw))
        .zip(v_plane[cy0 * cw..cy1 * cw].par_chunks_exact_mut(cw))
        .enumerate()
        .for_each_init(|| (Vec::new(), Vec::new()), |(top, bottom), (pair, ((y_pair, u_row), v_row))| {
            // A slice of row `y` over `[x0..x1]`, padded with black if past the source edge.
            fn padded_slice<'a>(
                rows: &'a [[u8; 4]],
                y: usize,
                (sw, sh, x0, x1): (usize, usize, usize, usize),
                black: &'a [[u8; 4]],
                spare: &'a mut Vec<[u8; 4]>,
            ) -> &'a [[u8; 4]] {
                if y >= sh || x0 >= sw {
                    return black;
                }
                if x1 <= sw {
                    return &rows[y * sw + x0..y * sw + x1];
                }
                spare.clear();
                spare.extend_from_slice(&rows[y * sw + x0..y * sw + sw]);
                spare.resize(x1 - x0, [0; 4]);
                spare
            }
            let row_y = y0 + pair * 2;
            let top = padded_slice(rows, row_y, (sw, sh, x0, x1), &black, top);
            let bottom = padded_slice(rows, row_y + 1, (sw, sh, x0, x1), &black, bottom);
            let (y_top, y_bottom) = y_pair.split_at_mut(ew);
            luma(&mut y_top[x0..x1], top);
            luma(&mut y_bottom[x0..x1], bottom);
            chroma(&mut u_row[cx0..cx1], &mut v_row[cx0..cx1], top, bottom);
        });
}

/// Map a source-space dirty rectangle into destination scaled coordinates with ±1 px padding.
fn map_dirty_to_scaled(
    rect: crate::ofx::OfxRectI,
    (src_w, src_h): (u32, u32),
    (dst_w, dst_h): (u32, u32),
) -> crate::ofx::OfxRectI {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return crate::ofx::OfxRectI { x1: 0, y1: 0, x2: dst_w as i32, y2: dst_h as i32 };
    }
    let sx = f64::from(dst_w) / f64::from(src_w);
    let sy = f64::from(dst_h) / f64::from(src_h);
    crate::ofx::OfxRectI {
        x1: ((f64::from(rect.x1) * sx).floor() as i32 - 1).clamp(0, dst_w as i32),
        y1: ((f64::from(rect.y1) * sy).floor() as i32 - 1).clamp(0, dst_h as i32),
        x2: ((f64::from(rect.x2) * sx).ceil() as i32 + 1).clamp(0, dst_w as i32),
        y2: ((f64::from(rect.y2) * sy).ceil() as i32 + 1).clamp(0, dst_h as i32),
    }
}

fn resize_rgba8_into(src: &FrameBuffer, dst_w: u32, dst_h: u32, dst: &mut FrameBuffer) {
    let (src_w, src_h) = (src.width as usize, src.height as usize);
    let (dw, dh) = (dst_w as usize, dst_h as usize);
    if src_w == 0 || src_h == 0 || dw == 0 || dh == 0 {
        dst.width = src.width;
        dst.height = src.height;
        dst.data.resize(src.data.len(), 0);
        dst.data.copy_from_slice(&src.data);
        return;
    }
    dst.width = dst_w;
    dst.height = dst_h;
    dst.data.resize(dw * dh * 4, 0);
    resize_rgba8_region(
        src,
        dst_w,
        dst_h,
        dst,
        crate::ofx::OfxRectI { x1: 0, y1: 0, x2: dst_w as i32, y2: dst_h as i32 },
    );
}

fn resize_rgba8_region(
    src: &FrameBuffer,
    dst_w: u32,
    dst_h: u32,
    dst: &mut FrameBuffer,
    dst_region: crate::ofx::OfxRectI,
) {
    use rayon::prelude::*;
    let (src_w, src_h) = (src.width as usize, src.height as usize);
    let (dw, dh) = (dst_w as usize, dst_h as usize);
    if src_w == 0 || src_h == 0 || dw == 0 || dh == 0 {
        return;
    }
    let dx0 = dst_region.x1.max(0) as usize;
    let dy0 = dst_region.y1.max(0) as usize;
    let dx1 = (dst_region.x2.max(0) as usize).min(dw);
    let dy1 = (dst_region.y2.max(0) as usize).min(dh);
    if dx1 <= dx0 || dy1 <= dy0 {
        return;
    }
    debug_assert_eq!((dst.width, dst.height), (dst_w, dst_h));

    if src_w == dw && src_h == dh {
        let src_data = &src.data;
        let row_bytes = (dx1 - dx0) * 4;
        dst.data[dy0 * dw * 4..dy1 * dw * 4]
            .par_chunks_mut(dw * 4)
            .enumerate()
            .for_each(|(row_off, row)| {
                let y = dy0 + row_off;
                let s = (y * src_w + dx0) * 4;
                let d = dx0 * 4;
                row[d..d + row_bytes].copy_from_slice(&src_data[s..s + row_bytes]);
            });
        return;
    }

    let src_data = &src.data;
    if dw < src_w || dh < src_h {
        let scale_x = src_w as f64 / dw as f64;
        let scale_y = src_h as f64 / dh as f64;
        dst.data[dy0 * dw * 4..dy1 * dw * 4]
            .par_chunks_mut(dw * 4)
            .enumerate()
            .for_each(|(row_off, row)| {
                let dy = dy0 + row_off;
                let sy0 = (dy as f64 * scale_y).max(0.0);
                let sy1 = ((dy + 1) as f64 * scale_y).min(src_h as f64);
                let iy0 = sy0.floor() as usize;
                let iy1 = (sy1.ceil() as usize).min(src_h);
                for dx in dx0..dx1 {
                    let sx0 = (dx as f64 * scale_x).max(0.0);
                    let sx1 = ((dx + 1) as f64 * scale_x).min(src_w as f64);
                    let ix0 = sx0.floor() as usize;
                    let ix1 = (sx1.ceil() as usize).min(src_w);
                    let mut acc = [0.0f32; 4];
                    let mut w_sum = 0.0f32;
                    for sy in iy0..iy1 {
                        let wy = ((sy as f64 + 1.0).min(sy1) - (sy as f64).max(sy0)).max(0.0) as f32;
                        let r_off = sy * src_w * 4;
                        for sx in ix0..ix1 {
                            let wx = ((sx as f64 + 1.0).min(sx1) - (sx as f64).max(sx0)).max(0.0) as f32;
                            let w = wx * wy;
                            let o = r_off + sx * 4;
                            acc[0] += f32::from(src_data[o]) * w;
                            acc[1] += f32::from(src_data[o + 1]) * w;
                            acc[2] += f32::from(src_data[o + 2]) * w;
                            acc[3] += f32::from(src_data[o + 3]) * w;
                            w_sum += w;
                        }
                    }
                    let inv = if w_sum > 0.0 { 1.0 / w_sum } else { 0.0 };
                    let out_o = dx * 4;
                    row[out_o] = (acc[0] * inv + 0.5).clamp(0.0, 255.0) as u8;
                    row[out_o + 1] = (acc[1] * inv + 0.5).clamp(0.0, 255.0) as u8;
                    row[out_o + 2] = (acc[2] * inv + 0.5).clamp(0.0, 255.0) as u8;
                    row[out_o + 3] = (acc[3] * inv + 0.5).clamp(0.0, 255.0) as u8;
                }
            });
    } else {
        dst.data[dy0 * dw * 4..dy1 * dw * 4]
            .par_chunks_mut(dw * 4)
            .enumerate()
            .for_each(|(row_off, row)| {
                let dy = dy0 + row_off;
                let sy = ((dy as f64 + 0.5) * src_h as f64 / dh as f64 - 0.5).clamp(0.0, (src_h - 1) as f64);
                let y0 = sy.floor() as usize;
                let y1 = (y0 + 1).min(src_h - 1);
                let wy = (sy - y0 as f64) as f32;
                let iwy = 1.0 - wy;
                for dx in dx0..dx1 {
                    let sx = ((dx as f64 + 0.5) * src_w as f64 / dw as f64 - 0.5).clamp(0.0, (src_w - 1) as f64);
                    let x0 = sx.floor() as usize;
                    let x1 = (x0 + 1).min(src_w - 1);
                    let wx = (sx - x0 as f64) as f32;
                    let iwx = 1.0 - wx;
                    let (o00, o10, o01, o11) = (
                        (y0 * src_w + x0) * 4,
                        (y0 * src_w + x1) * 4,
                        (y1 * src_w + x0) * 4,
                        (y1 * src_w + x1) * 4,
                    );
                    let (w00, w10, w01, w11) = (iwx * iwy, wx * iwy, iwx * wy, wx * wy);
                    let out_o = dx * 4;
                    for c in 0..4 {
                        let v = f32::from(src_data[o00 + c]) * w00
                            + f32::from(src_data[o10 + c]) * w10
                            + f32::from(src_data[o01 + c]) * w01
                            + f32::from(src_data[o11 + c]) * w11;
                        row[out_o + c] = (v + 0.5).clamp(0.0, 255.0) as u8;
                    }
                }
            });
    }
}

fn resize_rgba8(fb: &FrameBuffer, dst_w: u32, dst_h: u32) -> FrameBuffer {
    let mut out = FrameBuffer::new(0, 0);
    resize_rgba8_into(fb, dst_w, dst_h, &mut out);
    out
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
            options: ExportOptions::default(),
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
    fn an_export_never_replaces_its_source() {
        let folder = folder("itself");
        let names: Vec<_> = (0..4).map(|n| folder.join(format!("shot_{n:05}.png"))).collect();
        for name in &names {
            image::RgbaImage::from_pixel(32, 32, image::Rgba([90, 90, 90, 255])).save(name).unwrap();
        }
        let before = fs::read(&names[0]).unwrap();
        let source = Arc::new(MediaSequence::ImageSeq(super::super::sequence::ImageSequence::from_directory(&folder).unwrap()));
        let error = |config| start_export(Arc::clone(&source), config).err();
        assert!(error(config(&folder, ExportFormat::PngSequence, 0..=usize::MAX)).unwrap().contains("shot_00000.png"));
        // The same folder by another name.
        let roundabout = folder.join("..").join(folder.file_name().unwrap());
        assert!(error(config(&roundabout, ExportFormat::PngSequence, 2..=3)).unwrap().contains("shot_00002.png"));
        if cfg!(windows) {
            let other_case = ExportConfig { filename: "SHOT".into(), ..config(&folder, ExportFormat::PngSequence, 0..=3) };
            assert!(error(other_case).is_some());
        }
        assert_eq!(fs::read(&names[0]).unwrap(), before);
        for okay in [config(&folder, ExportFormat::JpegSequence, 0..=3), config(&folder.join("new"), ExportFormat::PngSequence, 0..=3)] {
            assert_eq!(last_event(&start_export(Arc::clone(&source), okay).unwrap()).error, None);
        }
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn hardware_stands_in_for_a_missing_software_encoder() {
        let nvenc = Hardware { encoder: HardwareEncoder::H264Nvenc, extra: &[] };
        let pick = |speed, software, size| pick_hardware(speed, software, size, || Some(nvenc));
        assert_eq!(pick(ExportSpeed::Small, true, (1280, 720)), Ok(None));
        assert_eq!(pick(ExportSpeed::Small, false, (1280, 720)), Ok(Some(nvenc)));
        assert_eq!(pick(ExportSpeed::Balanced, true, (128, 128)), Ok(None));
        assert!(pick(ExportSpeed::Balanced, false, (128, 128)).is_err());
    }

    #[test]
    fn the_sound_of_pictures_covers_the_exported_frames_or_fails() {
        let (folder, source) = (folder("sound"), demo(48));
        let config = ExportConfig { retain_audio: true, ..config(&folder, ExportFormat::PngSequence, 12..=23) };
        assert_eq!(last_event(&start_export(Arc::clone(&source), config.clone()).unwrap()).error, None);
        let whole = source.audio_info().unwrap().wav_bytes.clone().unwrap();
        let sound = fs::read(folder.join("shot.wav")).unwrap();
        // Half a second from half a second on, with 4 bytes for each of 48000 samples.
        assert_eq!(sound[44..], whole[44 + 96_000..44 + 192_000]);
        fs::remove_file(folder.join("shot.wav")).unwrap();
        fs::create_dir(folder.join("shot.wav")).unwrap();
        assert!(last_event(&start_export(source, config).unwrap()).error.unwrap().contains("sound"));
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_picture_of_another_size_stops_a_panogif_before_any_work() {
        let (folder, output) = (folder("sizes"), folder("sizes-out"));
        for (n, (width, height)) in [(160, 96), (160, 96), (96, 160)].into_iter().enumerate() {
            let picture = image::RgbaImage::from_fn(width, height, |x, y| {
                let l = (y * width + x).wrapping_mul(2654435761).to_be_bytes()[0];
                image::Rgba([l, l, l, 255])
            });
            picture.save(folder.join(format!("{n}.png"))).unwrap();
        }
        let source = Arc::new(MediaSequence::ImageSeq(super::super::sequence::ImageSequence::from_directory(&folder).unwrap()));
        let mut params = GuiParams { panogif: true, ..GuiParams::default() };
        params.pano.solver = crate::solver::TrackSolver::KltRotationBa;
        params.pano.canvas = crate::panogif::CanvasMode::Medoid;
        let export = |frames| {
            let config = ExportConfig { params, ..config(&output, ExportFormat::PngSequence, frames) };
            last_event(&start_export(Arc::clone(&source), config).unwrap()).error
        };
        let error = export(0..=2).unwrap();
        assert!(error.contains("same size") && error.contains("2.png"), "{error}");
        assert_eq!(fs::read_dir(&output).unwrap().count(), 0);
        // The odd one is not in the way when it is not exported.
        assert_eq!(export(0..=1), None);
        fs::remove_dir_all(folder).unwrap();
        fs::remove_dir_all(output).unwrap();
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
            assert_eq!(phase.reused, phase.stage.setup(), "{:?}", phase.stage);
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
        for format in [
            ExportFormat::Gif,
            ExportFormat::Mp4H264,
            ExportFormat::Mp4H265,
            ExportFormat::MovProRes,
        ] {
            if !format.is_available() {
                continue;
            }
            // An odd size grows by a pixel, instead of getting a black line.
            let area = crate::ofx::OfxRectI { x1: 9, y1: 7, x2: 72, y2: 45 };
            let (config, _) = cropped(&folder, format, &source, area);
            assert_eq!(last_event(&start_export(Arc::clone(&source), config).unwrap()).error, None, "{format:?}");
            let probe = Command::new("ffprobe")
                .args(["-v", "error", "-count_frames", "-show_entries", "stream=width,height,nb_read_frames", "-of", "csv=p=0"])
                .arg(folder.join(format!("shot.{}", format.extension()))).output().unwrap();
            let got = String::from_utf8_lossy(&probe.stdout).trim().to_string();
            assert_eq!(got, "64,38,12", "{format:?}");
        }
        // SVT-AV1 requires at least 64x64.
        if ExportFormat::Mp4Av1.is_available() {
            let tiny = crate::ofx::OfxRectI { x1: 9, y1: 7, x2: 72, y2: 45 };
            let (tiny_cfg, _) = cropped(&folder, ExportFormat::Mp4Av1, &source, tiny);
            assert!(last_event(&start_export(Arc::clone(&source), tiny_cfg).unwrap()).error.unwrap().contains("64 × 64"));

            let av1_area = crate::ofx::OfxRectI { x1: 9, y1: 0, x2: 72, y2: 64 };
            let (av1_cfg, _) = cropped(&folder, ExportFormat::Mp4Av1, &source, av1_area);
            assert_eq!(last_event(&start_export(Arc::clone(&source), av1_cfg).unwrap()).error, None, "Mp4Av1");
            let probe = Command::new("ffprobe")
                .args(["-v", "error", "-count_frames", "-show_entries", "stream=width,height,nb_read_frames", "-of", "csv=p=0"])
                .arg(folder.join("shot.mp4")).output().unwrap();
            assert_eq!(String::from_utf8_lossy(&probe.stdout).trim(), "64,64,12", "Mp4Av1");
        }
        fs::remove_dir_all(folder).unwrap();
    }

    /// FFprobe cannot read animated WebP.
    #[test]
    #[ignore = "requires FFmpeg on PATH"]
    fn a_webp_made_of_pieces_shows_every_frame_in_time() {
        use image::AnimationDecoder;
        let (folder, source) = (folder("webp"), demo(33));
        let area = crate::ofx::OfxRectI { x1: 9, y1: 7, x2: 72, y2: 45 };
        for transparent in [false, true] {
            // The last piece has a single frame, which libwebp does not animate.
            let (mut config, _) = cropped(&folder, ExportFormat::Webp, &source, area);
            config.params.panogif_bg_mode = if transparent { 2 } else { 0 };
            config.params.pano.full_canvas = false;
            let params = config.params;
            assert_eq!(last_event(&start_export(Arc::clone(&source), config).unwrap()).error, None);
            let file = io::BufReader::new(fs::File::open(folder.join("shot.webp")).unwrap());
            let decoder = image::codecs::webp::WebPDecoder::new(file).unwrap();
            let shown = decoder.into_frames().collect_frames().unwrap();
            let mut scratch = PipelineScratch::default();
            let (mut time, mut next) = (0.0, 0);
            for picture in &shown {
                let (numerator, denominator) = picture.delay().numer_denom_ms();
                time += f64::from(numerator) / f64::from(denominator);
                // Frames that look the same may have been combined.
                while next < 33 && (next as f64 + 0.5) * 1000.0 / f64::from(source.fps()) < time {
                    let drawn = render_frame_cancellable(next, source.as_ref(), &params, &mut scratch, None).unwrap();
                    assert_eq!(picture.buffer().dimensions(), (drawn.width, drawn.height));
                    let error: u64 = drawn.data.as_chunks::<4>().0.iter().zip(picture.buffer().as_raw().as_chunks::<4>().0)
                        .map(|(a, b)| (0..3).map(|c| {
                            let over_black = |p: &[u8; 4]| i64::from(p[c]) * i64::from(p[3]) / 255;
                            (over_black(a) - over_black(b)).unsigned_abs()
                        }).sum::<u64>()).sum();
                    let error = error as f64 / (drawn.data.len() * 3 / 4) as f64;
                    assert!(error < 12.0, "transparent {transparent}, frame {next}: off by {error}");
                    next += 1;
                }
            }
            assert_eq!(next, 33);
            assert!((time - 33_000.0 / f64::from(source.fps())).abs() < 1.0, "{time} ms");
        }
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    #[ignore = "requires FFmpeg on PATH"]
    fn a_cancelled_animation_leaves_nothing_behind() {
        let folder = folder("cancelled");
        let source = Arc::new(MediaSequence::Demo(super::super::sequence::ImageSequence::synthetic_demo(320, 180, 90)));
        for format in [ExportFormat::Gif, ExportFormat::Webp] {
            let mut config = config(&folder, format, 0..=usize::MAX);
            config.params = GuiParams::default();
            config.params.pano.solver = crate::solver::TrackSolver::KltRotationBa;
            let handle = start_export(Arc::clone(&source), config).unwrap();
            let begun = handle.progress_rx.iter().find(|event| event.current >= 20 || event.is_complete).unwrap();
            assert!(!begun.is_complete, "{format:?}: {:?}", begun.error);
            handle.cancel();
            let started = Instant::now();
            assert_eq!(last_event(&handle).error.as_deref(), Some("Export cancelled by user"), "{format:?}");
            handle.wait();
            assert!(started.elapsed() < Duration::from_secs(5), "{format:?} took {:?}", started.elapsed());
            assert_eq!(fs::read_dir(&folder).unwrap().count(), 0, "{format:?}");
        }
        fs::remove_dir_all(folder).unwrap();
    }

    /// Players expect BT.709, and FFmpeg uses BT.601 unless it is told.
    #[test]
    #[ignore = "requires FFmpeg on PATH"]
    fn prores_keeps_its_colors() {
        let folder = folder("prores");
        let red = folder.join("red.png");
        let picture = FrameBuffer::from_rgba8_vec(64, 64, [230, 20, 10, 255].repeat(64 * 64));
        save_image_to_disk(&picture, &red).unwrap();
        let source = Arc::new(MediaSequence::ImageSeq(super::super::sequence::ImageSequence::from_files(vec![red]).unwrap()));
        let mut config = config(&folder, ExportFormat::MovProRes, 0..=0);
        config.params.rotation_degrees = 0.0;
        assert_eq!(last_event(&start_export(source, config).unwrap()).error, None);
        let read = Command::new("ffmpeg").args(["-v", "error", "-i"]).arg(folder.join("shot.mov"))
            .args(["-vf", "scale=in_color_matrix=bt709:in_range=tv,format=rgb24", "-f", "rawvideo", "-"]).output().unwrap();
        let middle = (32 * 64 + 32) * 3;
        for (got, expected) in read.stdout[middle..middle + 3].iter().zip([230u8, 20, 10]) {
            assert!(got.abs_diff(expected) <= 4, "{:?}", &read.stdout[middle..middle + 3]);
        }
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    #[ignore = "requires FFmpeg on PATH"]
    fn output_options_scale_and_cap_frame_rate() {
        let (folder, source) = (folder("options-video"), Arc::new(MediaSequence::Demo(
            super::super::sequence::ImageSequence::synthetic_demo(320, 180, 24),
        )));
        let mut cfg = config(&folder, ExportFormat::Mp4H264, 0..=23);
        cfg.options = ExportOptions {
            quality: ExportQuality::Compact,
            speed: ExportSpeed::Fast,
            max_edge: MaxResolution::Px720,
            fps_cap: FrameRateCap::Fps12,
        };
        assert_eq!(last_event(&start_export(Arc::clone(&source), cfg).unwrap()).error, None);
        let probe = Command::new("ffprobe")
            .args(["-v", "error", "-count_frames", "-show_entries", "stream=width,height,nb_read_frames", "-of", "csv=p=0"])
            .arg(folder.join("shot.mp4")).output().unwrap();
        let text = String::from_utf8_lossy(&probe.stdout);
        let parts: Vec<usize> = text.trim().split(',').filter_map(|p| p.parse().ok()).collect();
        assert_eq!(parts[0], 320);
        assert_eq!(parts[1], 180);
        assert!((11..=13).contains(&parts[2]), "got {text}");

        // Image sequence downscaling with an explicit max edge (synthetic 1280x720 -> 720x405).
        let big = Arc::new(MediaSequence::Demo(
            super::super::sequence::ImageSequence::synthetic_demo(1280, 720, 2),
        ));
        let mut img_cfg = config(&folder, ExportFormat::JpegSequence, 0..=1);
        img_cfg.options.max_edge = MaxResolution::Px720;
        img_cfg.options.quality = ExportQuality::Compact;
        assert_eq!(last_event(&start_export(big, img_cfg).unwrap()).error, None);
        let written = image::open(folder.join("shot_00000.jpg")).unwrap();
        assert_eq!((written.width(), written.height()), (720, 405));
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
        let mut encoder = VideoEncoder::spawn(&mut command, Arc::default(), 64 * 64 * 4).unwrap();
        let error = (0..10_000).find_map(|_| {
            encoder.write_frame(&[0; 64 * 64 * 4]).err()
        }).expect("FFmpeg gives up");
        let reason = encoder.explain(&error);
        assert!(reason.contains("no_such_codec"), "{reason}");
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn rgba_to_yuv420p_matches_bt709_and_pads_odd_dims() {
        let solid = |r: u8, g: u8, b: u8| {
            let fb = FrameBuffer::from_rgba8_vec(4, 4, [r, g, b, 255].repeat(16));
            let mut out = Vec::new();
            rgba_to_yuv420p(&fb, 4, 4, &mut out);
            assert_eq!(out.len(), 4 * 4 + 2 * 2 + 2 * 2);
            (out[0], out[16], out[20])
        };
        assert_eq!(solid(0, 0, 0), (16, 128, 128));
        assert_eq!(solid(255, 255, 255), (235, 128, 128));
        for g in [0u8, 17, 64, 128, 192, 255] {
            let (_, u, v) = solid(g, g, g);
            assert_eq!((u, v), (128, 128), "grey {g} chroma drift");
        }
        let (_, red_u, red_v) = solid(255, 0, 0);
        assert!(red_v > 220 && red_u < 115, "red ({red_u}, {red_v})");
        let (_, blue_u, blue_v) = solid(0, 0, 255);
        assert!(blue_u > 220 && blue_v < 120, "blue ({blue_u}, {blue_v})");

        // Odd source 3x3 padded to 4x4 with black border.
        let odd = FrameBuffer::from_rgba8_vec(3, 3, [255, 255, 255, 255].repeat(9));
        let mut out = Vec::new();
        rgba_to_yuv420p(&odd, 4, 4, &mut out);
        assert_eq!(out.len(), 24);
        assert_eq!(out[0], 235);
        assert_eq!(out[3], 16); // padded right column
        assert_eq!(out[12], 16); // padded bottom row
        assert_eq!(out[15], 16); // padded corner
    }

    #[test]
    fn resize_rgba8_into_downscales_with_area_averaging_and_reuses_buffer() {
        // 4x2 checkerboard: top-left 2x2 is black/white average = 128, right 2x2 is red (255,0,0)
        let mut data = Vec::with_capacity(4 * 2 * 4);
        for y in 0..2 {
            for x in 0..4 {
                if x < 2 {
                    let v = if (x + y) % 2 == 0 { 0 } else { 255 };
                    data.extend_from_slice(&[v, v, v, 255]);
                } else {
                    data.extend_from_slice(&[255, 0, 0, 255]);
                }
            }
        }
        let src = FrameBuffer::from_rgba8_vec(4, 2, data);
        let mut dst = FrameBuffer::new(0, 0);
        resize_rgba8_into(&src, 2, 1, &mut dst);
        assert_eq!((dst.width, dst.height), (2, 1));
        assert_eq!(&dst.data[0..4], &[128, 128, 128, 255]);
        assert_eq!(&dst.data[4..8], &[255, 0, 0, 255]);
        let ptr = dst.data.as_ptr();
        resize_rgba8_into(&src, 2, 1, &mut dst);
        assert_eq!(dst.data.as_ptr(), ptr);
    }

    #[test]
    #[ignore = "requires FFmpeg on PATH"]
    fn completes_hw_sized_h264_and_h265_exports() {
        use super::super::sequence::ImageSequence;
        let folder = folder("hw-sized");
        let total = 24;
        let sequence = Arc::new(MediaSequence::Demo(ImageSequence::synthetic_demo(320, 256, total)));
        for (name, format) in [("hw_h264", ExportFormat::Mp4H264), ("hw_h265", ExportFormat::Mp4H265)] {
            if !format.is_available() {
                continue;
            }
            let handle = start_export(Arc::clone(&sequence), ExportConfig {
                output_dir: folder.clone(),
                filename: name.into(),
                format,
                retain_audio: false,
                start_frame: 0,
                end_frame: total - 1,
                params: GuiParams { panogif: false, rotation_degrees: 0.0, ..GuiParams::default() },
                options: ExportOptions::default(),
            }).unwrap();
            let event = last_event(&handle);
            assert!(event.error.is_none(), "{format:?}: {:?}", event.error);
            assert_eq!(event.current, total, "{format:?}");
            assert_eq!(handle.encoded_frames(), Some(total), "{format:?}");
            let file = folder.join(format!("{name}.{}", format.extension()));
            assert!(fs::metadata(&file).unwrap().len() > 0, "{format:?}");
            handle.wait();
        }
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
                options: ExportOptions::default(),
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

    #[test]
    fn rgba_to_yuv420p_region_matches_full_conversion_including_odd_dims() {
        let mut a = FrameBuffer::from_rgba8_vec(19, 13, (0..19 * 13 * 4).map(|i| (i * 37 % 256) as u8).collect());
        let mut yuv = Vec::new();
        rgba_to_yuv420p(&a, 20, 14, &mut yuv);

        let dirty = crate::ofx::OfxRectI { x1: 3, y1: 5, x2: 19, y2: 13 };
        for y in dirty.y1..dirty.y2 {
            for x in dirty.x1..dirty.x2 {
                let o = ((y * 19 + x) * 4) as usize;
                a.data[o] = a.data[o].wrapping_add(73);
                a.data[o + 1] = a.data[o + 1].wrapping_add(29);
                a.data[o + 2] = a.data[o + 2].wrapping_add(111);
            }
        }
        rgba_to_yuv420p_region(&a, 20, 14, &mut yuv, dirty);

        let mut full = Vec::new();
        rgba_to_yuv420p(&a, 20, 14, &mut full);
        assert_eq!(yuv, full);
    }

    #[test]
    fn resize_rgba8_region_matches_full_resize() {
        let mut src = FrameBuffer::from_rgba8_vec(20, 14, (0..20 * 14 * 4).map(|i| (i * 53 % 256) as u8).collect());
        let mut dst = FrameBuffer::new(0, 0);
        resize_rgba8_into(&src, 9, 6, &mut dst);

        let dirty = crate::ofx::OfxRectI { x1: 5, y1: 3, x2: 16, y2: 11 };
        for y in dirty.y1..dirty.y2 {
            for x in dirty.x1..dirty.x2 {
                let o = ((y * 20 + x) * 4) as usize;
                src.data[o] = src.data[o].wrapping_add(97);
                src.data[o + 1] = src.data[o + 1].wrapping_add(41);
            }
        }
        let mapped = map_dirty_to_scaled(dirty, (20, 14), (9, 6));
        resize_rgba8_region(&src, 9, 6, &mut dst, mapped);

        let mut full = FrameBuffer::new(0, 0);
        resize_rgba8_into(&src, 9, 6, &mut full);
        assert_eq!(dst.data, full.data);
    }

    #[test]
    fn rgba_to_rgb24_strips_alpha() {
        let src = FrameBuffer::from_rgba8_vec(3, 2, vec![
            1, 2, 3, 4,   5, 6, 7, 8,   9, 10, 11, 12,
            13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
        ]);
        let mut out = Vec::new();
        rgba_to_rgb24(&src, &mut out);
        assert_eq!(out, vec![
            1, 2, 3, 5, 6, 7, 9, 10, 11,
            13, 14, 15, 17, 18, 19, 21, 22, 23,
        ]);
    }

    #[cfg(windows)]
    #[test]
    fn large_windows_pipe_transfers_data_and_signals_eof() {
        let (read_stdio, mut writer) = create_large_pipe(256 * 1024).unwrap();
        let mut child = Command::new("findstr")
            .arg("restframe")
            .stdin(read_stdio)
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let mut stdout = child.stdout.take().unwrap();
        let payload = b"restframe-large-pipe-ok\r\n";
        writer.write_all(payload).unwrap();
        drop(writer);
        let mut got = Vec::new();
        stdout.read_to_end(&mut got).unwrap();
        let status = child.wait().unwrap();
        assert!(status.success());
        assert_eq!(got, payload);
    }

    #[test]
    #[ignore = "requires FFmpeg on PATH"]
    fn fps_capped_panogif_export_uses_pre_render_decimation_and_dirty_rects() {
        use super::super::sequence::ImageSequence;
        let folder = folder("fps-cap-panogif");
        let source = Arc::new(MediaSequence::Demo(ImageSequence::synthetic_demo(160, 120, 24)));
        for full_canvas in [false, true] {
            let mut params = GuiParams { panogif: true, ..GuiParams::default() };
            params.pano.solver = crate::solver::TrackSolver::KltRotationBa;
            params.pano.canvas = crate::panogif::CanvasMode::Medoid;
            params.pano.full_canvas = full_canvas;
            let cfg = ExportConfig {
                output_dir: folder.clone(),
                filename: format!("cap_{full_canvas}"),
                format: ExportFormat::Mp4H264,
                retain_audio: false,
                start_frame: 0,
                end_frame: 23,
                params,
                options: ExportOptions {
                    fps_cap: FrameRateCap::Fps12,
                    ..ExportOptions::default()
                },
            };
            let handle = start_export(Arc::clone(&source), cfg).unwrap();
            let event = last_event(&handle);
            assert_eq!(event.error, None, "full_canvas={full_canvas}");
            assert_eq!(handle.encoded_frames(), Some(12), "full_canvas={full_canvas}");
            let file = folder.join(format!("cap_{full_canvas}.mp4"));
            assert!(fs::metadata(&file).unwrap().len() > 0);
            handle.wait();
        }
        fs::remove_dir_all(folder).unwrap();
    }
}
