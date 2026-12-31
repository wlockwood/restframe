//! Batch export worker for saving processed videos and image sequences with retained audio.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use crossbeam_channel::{Receiver, Sender};

use super::pipeline::{render_frame_cancellable, FrameBuffer, GuiParams, PipelineScratch};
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
}

impl ExportHandle {
    pub fn cancel(&self) {
        self.cancel_flag.store(true, Ordering::Relaxed);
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

    thread::spawn(move || {
        crate::priority::lower_current_thread_priority();
        run_export_thread(sequence, config, cancel_flag_thread, tx);
    });

    Ok(ExportHandle {
        cancel_flag,
        progress_rx: rx,
    })
}

pub fn run_export_thread(
    sequence: Arc<MediaSequence>,
    config: ExportConfig,
    cancel_flag: Arc<AtomicBool>,
    progress_tx: Sender<ExportProgress>,
) {
    let total = (config.end_frame.saturating_sub(config.start_frame) + 1).max(1);
    let mut scratch = PipelineScratch::default();
    let start_time = Instant::now();
    let mut processed = 0;

    let is_video = config.format.is_video();
    let mut first = if config.params.panogif {
        let Some(frame) = render_frame_cancellable(config.start_frame, sequence.as_ref(),
            &config.params, &mut scratch, Some(&cancel_flag)) else {
            let _ = progress_tx.send(ExportProgress {
                current: 0, total, fps: 0.0, is_complete: true,
                error: Some(if cancel_flag.load(Ordering::Relaxed) {
                    "Export cancelled by user".into()
                } else { "Could not build the panorama".into() }),
            });
            return;
        };
        if let Some(stats) = scratch.panogif_stats() {
            if stats.unsupported > 0 {
                eprintln!("Panogif has {} frames without a reliable pose. These frames show the accumulated background.", stats.unsupported);
            }
            if config.params.pano.projection == crate::panogif::Projection::Cylindrical &&
                stats.projection == crate::panogif::Projection::Planar {
                eprintln!("Rotation fit unavailable. Using planar projection.");
            }
        }
        Some(frame)
    } else { None };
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

    let mut ffmpeg_child = if is_video {
        let out_file = config
            .output_dir
            .join(format!("{}.{}", config.filename, config.format.extension()));

        let mut cmd = Command::new("ffmpeg");
        crate::priority::configure_background_command(&mut cmd);
        cmd.arg("-y")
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

        cmd.arg("-shortest");
        cmd.arg(&out_file);
        cmd.stdin(Stdio::piped());
        cmd.stdout(Stdio::null());
        cmd.stderr(Stdio::piped());

        match cmd.spawn() {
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
                return;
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
            if let Some(mut child) = ffmpeg_child {
                let _ = child.kill();
            }
            let _ = progress_tx.send(ExportProgress {
                current: processed,
                total,
                fps: 0.0,
                is_complete: true,
                error: Some("Export cancelled by user".to_string()),
            });
            return;
        }

        if !config.params.panogif {
            sequence.prefetch_around(frame_idx, config.params.temporal_window as usize + 2);
        }
        let render_res = first.take().or_else(|| render_frame_cancellable(
            frame_idx, sequence.as_ref(), &config.params, &mut scratch, Some(&cancel_flag),
        ));

        let Some(out_fb) = render_res else {
            if let Some(mut child) = ffmpeg_child {
                let _ = child.kill();
            }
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
            return;
        };

        if let Some(child) = &mut ffmpeg_child {
            if (out_fb.width, out_fb.height) != (width, height) {
                let _ = child.kill();
                let _ = child.wait();
                let _ = progress_tx.send(ExportProgress {
                    current: processed, total, fps: 0.0, is_complete: true,
                    error: Some(format!("Canvas dimensions changed at frame {frame_idx}. Export each shot separately or use a BA solver.")),
                });
                return;
            }
            if let Some(stdin) = child.stdin.as_mut() {
                if let Err(e) = stdin.write_all(out_fb.as_rgba8()) {
                    let _ = progress_tx.send(ExportProgress {
                        current: processed,
                        total,
                        fps: 0.0,
                        is_complete: true,
                        error: Some(format!("FFmpeg pipe write failed: {}", e)),
                    });
                    return;
                }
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
                return;
            }
        }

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

    if let Some(mut child) = ffmpeg_child {
        drop(child.stdin.take());
        match child.wait_with_output() {
            Ok(output) => {
                if !output.status.success() {
                    let err_msg = String::from_utf8_lossy(&output.stderr);
                    let _ = progress_tx.send(ExportProgress {
                        current: processed,
                        total,
                        fps: 0.0,
                        is_complete: true,
                        error: Some(format!("FFmpeg encoding failed: {}", err_msg)),
                    });
                    return;
                }
            }
            Err(e) => {
                let _ = progress_tx.send(ExportProgress {
                    current: processed,
                    total,
                    fps: 0.0,
                    is_complete: true,
                    error: Some(format!("Failed to wait for FFmpeg: {}", e)),
                });
                return;
            }
        }
    }

    if let Some(p) = temp_audio_file {
        let _ = fs::remove_file(p);
    }

    let elapsed = start_time.elapsed().as_secs_f32();
    let final_fps = if elapsed > 0.0 {
        processed as f32 / elapsed
    } else {
        0.0
    };

    let _ = progress_tx.send(ExportProgress {
        current: processed,
        total,
        fps: final_fps,
        is_complete: true,
        error: None,
    });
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
