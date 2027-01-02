//! Loop the decoded output of a temporary, silent export.
use crate::tips::WithTip;
use eframe::egui;
use image::{AnimationDecoder, DynamicImage};
use restframe::engine::{
    export::{export_sample, ExportConfig, ExportFormat},
    sequence::{natural_cmp, MediaSequence},
    shared::SharedSetup,
};
use std::{
    io::BufReader,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

struct Clip {
    frames: Vec<egui::ColorImage>,
    fps: f32,
}

fn encode(
    seq: Arc<MediaSequence>,
    setup: Arc<SharedSetup>,
    config: ExportConfig,
    cancel: &Arc<AtomicBool>,
) -> Result<Clip, String> {
    let format = config.format;
    let (dir, fps) = export_sample(&seq, config, setup, cancel)?;
    if cancel.load(Ordering::Relaxed) {
        return Err("Cancelled".into());
    }
    let mut frames = Vec::new();
    let mut push = |image: DynamicImage| -> Result<(), String> {
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
        // Scale after decoding. Cap the playback buffer at 120 MiB.
        let image = if image.width().max(image.height()) > 1024 {
            image.thumbnail(1024, 1024)
        } else {
            image
        }
        .into_rgba8();
        frames.push(egui::ColorImage::from_rgba_unmultiplied(
            [image.width() as usize, image.height() as usize],
            &image,
        ));
        Ok(())
    };
    let file = dir.path().join(format!("sample.{}", format.extension()));
    if matches!(format, ExportFormat::Gif | ExportFormat::Webp) {
        let input = BufReader::new(std::fs::File::open(file).map_err(|e| e.to_string())?);
        let animation = if format == ExportFormat::Gif {
            image::codecs::gif::GifDecoder::new(input)
                .map_err(|e| e.to_string())?
                .into_frames()
        } else {
            image::codecs::webp::WebPDecoder::new(input)
                .map_err(|e| e.to_string())?
                .into_frames()
        };
        for frame in animation {
            push(DynamicImage::ImageRgba8(
                frame.map_err(|e| e.to_string())?.into_buffer(),
            ))?;
        }
    } else {
        let extension = if format.is_video() {
            let mut cmd = std::process::Command::new("ffmpeg");
            restframe::priority::configure_background_command(&mut cmd);
            let output = cmd
                .current_dir(dir.path())
                .args(["-nostdin", "-v", "error", "-i"])
                .arg(file)
                .args([
                    "-vf",
                    "scale='min(1024,iw)':'min(1024,ih)':force_original_aspect_ratio=decrease",
                    "-frames:v",
                    "30",
                    "decoded%05d.png",
                ])
                .output()
                .map_err(|e| e.to_string())?;
            if !output.status.success() {
                return Err(String::from_utf8_lossy(&output.stderr).into_owned());
            }
            "png"
        } else {
            format.extension()
        };
        let mut files: Vec<_> = dir
            .path()
            .read_dir()
            .map_err(|e| e.to_string())?
            .map(|entry| entry.map(|e| e.path()))
            .collect::<Result<_, _>>()
            .map_err(|e| e.to_string())?;
        files.sort_by(|a, b| natural_cmp(&a.to_string_lossy(), &b.to_string_lossy()));
        for path in files
            .iter()
            .filter(|p| p.extension().is_some_and(|e| e == extension))
        {
            push(image::open(path).map_err(|e| e.to_string())?)?;
        }
    }
    if frames.is_empty() {
        return Err("No frames decoded".into());
    }
    Ok(Clip { frames, fps })
}

struct Job {
    cancel: Arc<AtomicBool>,
    worker: JoinHandle<Result<Clip, String>>,
}

pub(crate) struct Preview {
    pub enabled: bool,
    request: Option<(ExportConfig, Instant)>,
    job: Option<Job>,
    result: Option<Result<Clip, String>>,
    texture: Option<(usize, egui::TextureHandle)>,
    paused: Option<usize>,
    offset: usize,
}

impl Drop for Preview {
    fn drop(&mut self) {
        self.clear();
    }
}

impl Preview {
    pub fn new() -> Self {
        Self {
            enabled: true,
            request: None,
            job: None,
            result: None,
            texture: None,
            paused: None,
            offset: 0,
        }
    }

    pub fn clear(&mut self) {
        if let Some(job) = &self.job {
            job.cancel.store(true, Ordering::Relaxed);
            if job.worker.is_finished() {
                self.job = None;
            }
        }
        self.paused = None;
        self.offset = 0;
        self.request = None;
        self.result = None;
        self.texture = None;
    }

    pub fn update(
        &mut self,
        ctx: &egui::Context,
        seq: &Arc<MediaSequence>,
        setup: &Arc<SharedSetup>,
        config: ExportConfig,
    ) {
        if self.request.as_ref().map(|r| &r.0) != Some(&config) {
            self.clear();
            self.request = Some((config.clone(), Instant::now()));
        }
        if self.job.as_ref().is_some_and(|j| j.worker.is_finished()) {
            let job = self.job.take().unwrap();
            if !job.cancel.load(Ordering::Relaxed) {
                self.result = Some(
                    job.worker
                        .join()
                        .unwrap_or_else(|_| Err("Preview worker stopped".into())),
                );
                self.request = Some((config, Instant::now()));
                return;
            }
        }
        if self.result.is_some() {
            return;
        }
        ctx.request_repaint_after(Duration::from_millis(60));
        if self.job.is_some()
            || self.request.as_ref().unwrap().1.elapsed() < Duration::from_millis(400)
        {
            return;
        }
        let (seq, setup) = (seq.clone(), setup.clone());
        let cancel = Arc::new(AtomicBool::new(false));
        let flag = cancel.clone();
        self.job = Some(Job {
            cancel,
            worker: std::thread::spawn(move || {
                restframe::priority::lower_current_thread_priority();
                encode(seq, setup, config, &flag)
            }),
        });
    }

    pub fn status(&self) -> String {
        match &self.result {
            None => "Preparing sample…".into(),
            Some(Err(reason)) => format!("Preview unavailable — {reason}"),
            Some(Ok(clip)) => format!("{} frames · {:.1} fps", clip.frames.len(), clip.fps),
        }
    }

    pub fn position(&self) -> Option<(usize, usize)> {
        let clip = self.result.as_ref()?.as_ref().ok()?;
        let t = self.request.as_ref()?.1.elapsed().as_secs_f64() * f64::from(clip.fps);
        let count = clip.frames.len();
        Some((
            self.paused.unwrap_or((self.offset + t as usize) % count),
            count,
        ))
    }

    pub fn seek(&mut self, index: usize) {
        self.paused = Some(index);
    }

    pub fn toggle(&mut self) {
        if let Some(index) = self.paused.take() {
            self.offset = index;
            self.request.as_mut().unwrap().1 = Instant::now();
        } else if let Some((index, _)) = self.position() {
            self.seek(index);
        }
    }

    pub fn timeline(&mut self, ui: &mut egui::Ui) {
        let Some((mut index, count)) = self.position() else {
            return;
        };
        ui.horizontal(|ui| {
            ui.strong("Silent preview");
            if count > 1 {
                if ui
                    .button(if self.paused.is_some() {
                        "▶ Play"
                    } else {
                        "⏸ Pause"
                    })
                    .tip("Play or pause the encoded sample with Space.")
                    .clicked()
                {
                    self.toggle();
                }
                ui.spacing_mut().slider_width = (ui.available_width() - 90.0).max(60.0);
                if ui
                    .add(egui::Slider::new(&mut index, 0..=count - 1).show_value(false))
                    .tip("Drag to pause and inspect a frame, or use the arrow keys.")
                    .changed()
                {
                    self.seek(index);
                }
            }
            ui.monospace(format!("{} / {count}", index + 1));
        });
        ui.add_space(6.0);
    }

    pub fn frame(&mut self, ctx: &egui::Context) -> Option<&egui::TextureHandle> {
        let (index, count) = self.position()?;
        let clip = self.result.as_ref()?.as_ref().ok()?;
        if count > 1 && self.paused.is_none() {
            let t = self.request.as_ref()?.1.elapsed().as_secs_f64() * f64::from(clip.fps);
            ctx.request_repaint_after(Duration::from_secs_f64(
                (1.0 - t.fract()) / f64::from(clip.fps),
            ));
        }
        if self.texture.as_ref().map(|t| t.0) != Some(index) {
            self.texture = Some((
                index,
                ctx.load_texture(
                    "Encoded preview",
                    clip.frames[index].clone(),
                    Default::default(),
                ),
            ));
        }
        self.texture.as_ref().map(|(_, tex)| tex)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use restframe::engine::{
        export::{ExportQuality, ExportSpeed, FrameRateCap},
        sequence::ImageSequence,
    };

    fn sample(format: ExportFormat, end: usize, quality: ExportQuality) -> Clip {
        let seq = Arc::new(MediaSequence::Demo(ImageSequence::synthetic_demo(
            128,
            80,
            end + 1,
        )));
        let mut config = ExportConfig {
            output_dir: Default::default(),
            filename: String::new(),
            retain_audio: false,
            format,
            start_frame: 2,
            end_frame: end,
            params: Default::default(),
            options: Default::default(),
        };
        config.params.panogif = false;
        config.options.quality = quality;
        config.options.speed = ExportSpeed::Small;
        config.options.fps_cap = FrameRateCap::Fps12;
        encode(seq, Arc::default(), config, &Arc::default()).unwrap()
    }

    #[test]
    fn preview_decodes_the_selected_quality_and_range() {
        let low = sample(ExportFormat::JpegSequence, 4, ExportQuality::Compact);
        let high = sample(ExportFormat::JpegSequence, 4, ExportQuality::High);
        assert_eq!(low.frames.len(), 3);
        assert_ne!(low.frames[0].pixels, high.frames[0].pixels);
        for format in [ExportFormat::Gif, ExportFormat::Webp] {
            let clip = sample(format, 65, ExportQuality::Balanced);
            assert_eq!(clip.frames.len(), 30);
            assert_eq!(clip.fps, 12.0);
            assert_ne!(clip.frames[0].pixels, clip.frames[29].pixels);
        }
    }

    #[test]
    #[ignore = "requires FFmpeg with video encoders"]
    fn preview_movies() {
        for format in [
            ExportFormat::Mp4H264,
            ExportFormat::Mp4H265,
            ExportFormat::MovProRes,
            ExportFormat::Mp4Av1,
        ] {
            let clip = sample(format, 8, ExportQuality::Balanced);
            assert_eq!(clip.frames.len(), 4, "{format:?}");
        }
    }
}
