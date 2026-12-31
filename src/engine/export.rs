//! Batch export worker for saving processed videos and image sequences with retained audio.

use crate::progress::{PhasePlan, Progress, Stage};
use super::timing::{megapixel_ratio, render_plan};

use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, Sender};

use super::pipeline::{
    render_frame_cancellable, FrameBuffer, GuiParams, PipelineScratch, SubjectCrop,
};
use super::sequence::MediaSequence;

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
pub(super) const PARTIAL_MARK: &str = ".teffy-partial-";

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
    if !config.output_dir.exists() {
        fs::create_dir_all(&config.output_dir)
            .map_err(|e| format!("Failed to create output directory: {}", e))?;
    }

    let cancel_flag_thread = Arc::clone(&cancel_flag);
    let (tx, rx) = crossbeam_channel::unbounded();

    let timing = Arc::new(Progress::new(export_plan(&sequence, &config)));
    let worker_timing = Arc::clone(&timing);
    let encoded_frames = config.format.is_video().then(|| Arc::new(AtomicUsize::new(0)));
    let worker_frames = encoded_frames.clone();
    let worker = thread::spawn(move || {
        crate::priority::lower_current_thread_priority();
        let success = run_export(sequence, config, cancel_flag_thread, tx, &worker_timing, worker_frames);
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
    let frames = config.end_frame.saturating_sub(config.start_frame) + 1;
    let mut plan = render_plan(&config.params, sequence, config.start_frame, frames);
    let pixels = megapixel_ratio(sequence);
    let write_seconds = match config.format {
        ExportFormat::PngSequence => 0.0045,
        ExportFormat::Mp4H264 => 0.0035,
        ExportFormat::Gif => 0.030,
        ExportFormat::Mp4H265 => 0.030,
        _ => 0.015,
    };
    plan.push(PhasePlan::new(Stage::Writing, frames, write_seconds * pixels));
    if config.format.is_video() {
        let extra = match config.format {
            ExportFormat::Gif => 0.015 * pixels,
            ExportFormat::Mp4H265 => 0.006 * pixels,
            _ => 0.001 * pixels,
        };
        plan.push(PhasePlan::new(Stage::Finalizing, 0, 0.090 + frames as f64 * extra));
    }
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
    let success = run_export(sequence, config, cancel_flag, progress_tx, &timing, encoded_frames);
    timing.finish(success);
}

fn run_export(
    sequence: Arc<MediaSequence>,
    mut config: ExportConfig,
    cancel_flag: Arc<AtomicBool>,
    progress_tx: Sender<ExportProgress>,
    timing: &Arc<Progress>,
    encoded_frames: Option<Arc<AtomicUsize>>,
) -> bool {
    let mut total = (config.end_frame.saturating_sub(config.start_frame) + 1).max(1);
    let mut scratch = PipelineScratch::default();
    scratch.progress = Arc::clone(timing);
    timing.enter(Stage::Rendering);
    let start_time = Instant::now();
    let mut processed = 0;

    let is_video = config.format.is_video();
    let mut first = if config.params.panogif {
        let Some(mut frame) = render_frame_cancellable(config.start_frame, sequence.as_ref(),
            &config.params, &mut scratch, Some(&cancel_flag)) else {
            let _ = progress_tx.send(ExportProgress {
                current: 0, total, fps: 0.0, is_complete: true,
                error: Some(if cancel_flag.load(Ordering::Relaxed) {
                    "Export cancelled by user".into()
                } else { "Could not build the panorama".into() }),
            });
            return false;
        };
        timing.advance(Stage::Rendering);
        if config.params.pano.trim_loop {
            let fps = sequence.fps();
            let found = scratch.find_loop(sequence.as_ref(), &config.params,
                config.start_frame..=config.end_frame, fps,
                &|| cancel_flag.load(Ordering::Relaxed));
            match found {
                Some(found) => {
                    eprintln!("Trim for loop: {}.", found.describe(fps));
                    let moved = found.first != config.start_frame;
                    config.start_frame = found.first;
                    config.end_frame = found.last;
                    total = found.frames();
                    // The first frame was already rendered once to size the panorama.
                    for (stage, frames) in [(Stage::Rendering, total + usize::from(moved)), (Stage::Writing, total)] {
                        if let Some(phase) = export_plan(&sequence, &config).into_iter().find(|p| p.stage == stage) {
                            timing.replan(PhasePlan { total: frames, ..phase });
                        }
                    }
                    if moved {
                        timing.enter(Stage::Rendering);
                        // A failure here is reported by the loop below.
                        if let Some(next) = render_frame_cancellable(found.first, sequence.as_ref(),
                            &config.params, &mut scratch, Some(&cancel_flag)) {
                            frame = next;
                            timing.advance(Stage::Rendering);
                        }
                    }
                }
                None if !cancel_flag.load(Ordering::Relaxed) => eprintln!(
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

    let mut temp_audio_file: Option<PathBuf> = None;
    let audio_source_path: Option<PathBuf> = if let Some(audio_info) = sequence.audio_info() {
        if let Some(p) = audio_info.wav_path.as_ref().or(audio_info.copy_path.as_ref()) {
            Some(p.clone())
        } else if let Some(bytes) = &audio_info.wav_bytes {
            let tmp = std::env::temp_dir().join(format!("teffy_exp_audio_{}_{}.wav", std::process::id(), config.start_frame));
            if fs::write(&tmp, bytes.as_ref()).is_ok() {
                temp_audio_file = Some(tmp.clone());
                Some(tmp)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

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

        let has_audio = config.retain_audio && audio_source_path.is_some() && config.format != ExportFormat::Gif;
        if has_audio {
            if let Some(audio_path) = &audio_source_path {
                let start_sec = config.start_frame as f64 / fps as f64;
                let dur_sec = total as f64 / fps as f64;
                cmd.arg("-ss")
                    .arg(format!("{:.6}", start_sec))
                    .arg("-t")
                    .arg(format!("{:.6}", dur_sec))
                    .arg("-i")
                    .arg(audio_path);
            }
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
        match VideoEncoder::spawn(&mut cmd, counter) {
            Ok(child) => Some(child),
            Err(e) => {
                if let Some(p) = temp_audio_file {
                    let _ = fs::remove_file(p);
                }
                let _ = progress_tx.send(ExportProgress {
                    current: 0,
                    total,
                    fps: 0.0,
                    is_complete: true,
                    error: Some(format!("Failed to spawn FFmpeg: {}. Ensure FFmpeg is installed and accessible.", e)),
                });
                return false;
            }
        }
    } else {
        None
    };

    if !is_video && config.retain_audio {
        if let Some(audio_path) = &audio_source_path {
            let companion_audio = config.output_dir.join(format!("{}.wav", config.filename));
            let _ = fs::copy(audio_path, companion_audio);
        }
    }

    for frame_idx in config.start_frame..=config.end_frame {
        if cancel_flag.load(Ordering::Relaxed) {
            drop(ffmpeg_child.take());
            let _ = progress_tx.send(ExportProgress {
                current: processed,
                total,
                fps: 0.0,
                is_complete: true,
                error: Some("Export cancelled by user".to_string()),
            });
            return false;
        }

        let needs_render = first.is_none();
        if needs_render {
            timing.enter(Stage::Rendering);
        }
        if !config.params.panogif {
            sequence.prefetch_around(frame_idx, config.params.temporal_window as usize + 2);
        }
        let render_res = first.take().or_else(|| render_frame_cancellable(
            frame_idx, sequence.as_ref(), &config.params, &mut scratch, Some(&cancel_flag),
        ));

        let Some(out_fb) = render_res else {
            drop(ffmpeg_child.take());
            let _ = progress_tx.send(ExportProgress {
                current: processed,
                total,
                fps: 0.0,
                is_complete: true,
                error: Some(if cancel_flag.load(Ordering::Relaxed) {
                    "Export cancelled by user".into()
                } else {
                    format!("Failed to render frame {}", frame_idx)
                }),
            });
            return false;
        };

        if needs_render {
            timing.advance(Stage::Rendering);
            timing.frame_ready();
        }
        timing.enter(Stage::Writing);
        if let Some(child) = &mut ffmpeg_child {
            if (out_fb.width, out_fb.height) != (width, height) {
                let _ = progress_tx.send(ExportProgress {
                    current: processed, total, fps: 0.0, is_complete: true,
                    error: Some(format!("Canvas dimensions changed at frame {frame_idx}. Export each shot separately or use a BA solver.")),
                });
                return false;
            }
            if let Err(e) = child.write_frame(out_fb.as_rgba8()) {
                let _ = progress_tx.send(ExportProgress {
                    current: processed,
                    total,
                    fps: 0.0,
                    is_complete: true,
                    error: Some(format!("FFmpeg pipe write failed: {}", e)),
                });
                return false;
            }
        } else {
            let file_name = format!(
                "{}_{:05}.{}",
                config.filename,
                frame_idx,
                config.format.extension()
            );
            let out_path = config.output_dir.join(file_name);

            if let Err(e) = save_frame_to_disk(&out_fb, &out_path, config.format) {
                let _ = progress_tx.send(ExportProgress {
                    current: processed,
                    total,
                    fps: 0.0,
                    is_complete: true,
                    error: Some(format!("Failed to save frame {}: {}", frame_idx, e)),
                });
                return false;
            }
        }

        timing.advance(Stage::Writing);
        processed += 1;
        let elapsed = start_time.elapsed().as_secs_f32();
        let fps = if elapsed > 0.0 {
            processed as f32 / elapsed
        } else {
            0.0
        };

        let _ = progress_tx.send(ExportProgress {
            current: processed,
            total,
            fps,
            is_complete: false,
            error: None,
        });
    }

    let encoder_result = ffmpeg_child.map(|encoder| {
        let pixels = (f64::from(width) * f64::from(height) / 921_600.0).max(0.1);
        let seconds_per_frame = match config.format {
            ExportFormat::Gif | ExportFormat::Mp4H265 => 0.015,
            _ => 0.0045,
        };
        encoder.finish(timing, &cancel_flag, total, seconds_per_frame * pixels)
    }).map(|result| result.and_then(|()| partial.map_or(Ok(()), PartialFile::commit)));

    if let Some(p) = temp_audio_file {
        let _ = fs::remove_file(p);
    }

    if let Some(Err(error)) = encoder_result {
        timing.finish(false);
        let _ = progress_tx.send(ExportProgress {
            current: processed,
            total,
            fps: 0.0,
            is_complete: true,
            error: Some(error),
        });
        return false;
    }

    let elapsed = start_time.elapsed().as_secs_f32();
    let final_fps = if elapsed > 0.0 {
        processed as f32 / elapsed
    } else {
        0.0
    };

    timing.finish(true);
    let _ = progress_tx.send(ExportProgress {
        current: processed,
        total,
        fps: final_fps,
        is_complete: true,
        error: None,
    });
    true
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
                    let bytes = self.error_reader.take().and_then(|reader| reader.join().ok())
                        .and_then(Result::ok).unwrap_or_default();
                    let message = String::from_utf8_lossy(&bytes);
                    return Err(format!("FFmpeg encoding failed ({status}): {}", message.trim()));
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
    let rgba8 = fb.to_rgba8();
    let img = image::RgbaImage::from_raw(fb.width, fb.height, rgba8)
        .ok_or_else(|| "Failed to create image buffer".to_string())?;

    match format {
        ExportFormat::PngSequence => {
            img.save_with_format(path, image::ImageFormat::Png)
                .map_err(|e| e.to_string())?;
        }
        ExportFormat::JpegSequence => {
            let rgb = image::DynamicImage::ImageRgba8(img).to_rgb8();
            rgb.save_with_format(path, image::ImageFormat::Jpeg)
                .map_err(|e| e.to_string())?;
        }
        ExportFormat::TiffSequence => {
            img.save_with_format(path, image::ImageFormat::Tiff)
                .map_err(|e| e.to_string())?;
        }
        _ => {}
    }

    Ok(())
}

/// Save a single frame buffer to an arbitrary image file path (PNG, TIFF, JPEG, etc.).
pub fn save_image_to_disk(fb: &FrameBuffer, path: &Path) -> Result<(), String> {
    let rgba8 = fb.to_rgba8();
    let img = image::RgbaImage::from_raw(fb.width, fb.height, rgba8)
        .ok_or_else(|| "Failed to create image buffer".to_string())?;

    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("png").to_ascii_lowercase();
    match ext.as_str() {
        "jpg" | "jpeg" => {
            let rgb = image::DynamicImage::ImageRgba8(img).to_rgb8();
            rgb.save_with_format(path, image::ImageFormat::Jpeg)
                .map_err(|e| e.to_string())?;
        }
        "tif" | "tiff" => {
            img.save_with_format(path, image::ImageFormat::Tiff)
                .map_err(|e| e.to_string())?;
        }
        "bmp" => {
            img.save_with_format(path, image::ImageFormat::Bmp)
                .map_err(|e| e.to_string())?;
        }
        "exr" => {
            img.save_with_format(path, image::ImageFormat::OpenExr)
                .map_err(|e| e.to_string())?;
        }
        "webp" => {
            img.save_with_format(path, image::ImageFormat::WebP)
                .map_err(|e| e.to_string())?;
        }
        _ => {
            img.save_with_format(path, image::ImageFormat::Png)
                .map_err(|e| e.to_string())?;
        }
    }

    Ok(())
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

    #[test]
    #[ignore = "requires FFmpeg on PATH"]
    fn completes_video_exports_with_reported_encoder_frames() {
        use super::super::sequence::ImageSequence;

        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let folder = std::env::temp_dir().join(format!("teffy-encoder-test-{}-{stamp}", std::process::id()));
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
