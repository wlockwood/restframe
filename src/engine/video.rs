//! Video container inspection, audio extraction, and frame decoding via FFmpeg.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use super::pipeline::{FrameBuffer, FrameSource};

#[derive(Clone, Debug)]
pub struct AudioInfo {
    pub codec: String,
    pub sample_rate: u32,
    pub channels: u32,
    pub copy_path: Option<PathBuf>,
    pub wav_path: Option<PathBuf>,
    pub wav_bytes: Option<Arc<Vec<u8>>>,
}

#[derive(Clone, Debug)]
pub struct VideoMetadata {
    pub path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub fps: f32,
    #[allow(dead_code)]
    pub duration_secs: f64,
    pub frame_count: usize,
    pub audio: Option<AudioInfo>,
}

pub struct VideoSequence {
    pub metadata: VideoMetadata,
    pub temp_dir: PathBuf,
    cache: Mutex<HashMap<usize, Arc<FrameBuffer>>>,
    lru_order: Mutex<Vec<usize>>,
    max_cached_frames: usize,
    extraction_done: Arc<AtomicBool>,
    child_proc: Arc<Mutex<Option<std::process::Child>>>,
}

impl VideoSequence {
    /// Probe and open a video file, extracting audio and initializing background frame extraction.
    pub fn open(video_path: &Path) -> Result<Self, String> {
        let meta = probe_video(video_path)?;

        let session_id = format!(
            "teffy_vid_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis()
        );
        let temp_dir = std::env::temp_dir().join(session_id);
        fs::create_dir_all(&temp_dir)
            .map_err(|e| format!("Failed to create temp directory for video: {}", e))?;

        let audio = extract_audio(video_path, &temp_dir);
        let fps = meta.fps;
        let mut full_meta = meta;
        full_meta.audio = audio;

        let extraction_done = Arc::new(AtomicBool::new(false));
        let extraction_flag = Arc::clone(&extraction_done);
        let child_proc: Arc<Mutex<Option<std::process::Child>>> = Arc::new(Mutex::new(None));
        let child_for_thread = Arc::clone(&child_proc);
        let temp_dir_clone = temp_dir.clone();
        let video_path_buf = video_path.to_path_buf();

        // Spawn background frame extraction with constant framerate (CFR)
        thread::spawn(move || {
            let out_pattern = temp_dir_clone.join("frame_%06d.png");
            let spawned = Command::new("ffmpeg")
                .arg("-y")
                .arg("-i")
                .arg(&video_path_buf)
                .arg("-r")
                .arg(format!("{:.6}", fps))
                .arg("-vsync")
                .arg("cfr")
                .arg("-f")
                .arg("image2")
                .arg(&out_pattern)
                .spawn();

            if let Ok(child) = spawned {
                if let Ok(mut lock) = child_for_thread.lock() {
                    *lock = Some(child);
                }
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    let mut lock = child_for_thread.lock().unwrap();
                    if let Some(c) = lock.as_mut() {
                        match c.try_wait() {
                            Ok(Some(_status)) => break,
                            Ok(None) => {}
                            Err(_) => break,
                        }
                    } else {
                        break;
                    }
                }
            }
            extraction_flag.store(true, Ordering::Relaxed);
        });

        // Wait up to 2 seconds or until the first frame is ready
        let first_frame_path = temp_dir.join("frame_000001.png");
        let start = std::time::Instant::now();
        while !first_frame_path.exists()
            && !extraction_done.load(Ordering::Relaxed)
            && start.elapsed().as_secs_f32() < 2.0
        {
            std::thread::sleep(std::time::Duration::from_millis(50));
        }

        if !first_frame_path.exists() && extraction_done.load(Ordering::Relaxed) {
            let _ = fs::remove_dir_all(&temp_dir);
            return Err("FFmpeg failed to extract video frames. Ensure FFmpeg is installed and media is valid.".to_string());
        }

        let mut cache = HashMap::new();
        let mut lru = Vec::new();

        if let Some(first_fb) = Self::load_frame_file(&first_frame_path) {
            cache.insert(0, Arc::new(first_fb));
            lru.push(0);
        }

        Ok(Self {
            metadata: full_meta,
            temp_dir,
            cache: Mutex::new(cache),
            lru_order: Mutex::new(lru),
            max_cached_frames: 256,
            extraction_done,
            child_proc,
        })
    }

    pub fn frame_count(&self) -> usize {
        self.metadata.frame_count
    }

    pub fn is_extraction_done(&self) -> bool {
        self.extraction_done.load(Ordering::Relaxed)
    }

    pub fn extracted_frame_count(&self) -> usize {
        if self.is_extraction_done() {
            return self.frame_count();
        }
        let Ok(entries) = fs::read_dir(&self.temp_dir) else {
            return 0;
        };
        entries
            .flatten()
            .filter(|e| {
                e.file_name()
                    .to_str()
                    .map(|s| s.starts_with("frame_") && s.ends_with(".png"))
                    .unwrap_or(false)
            })
            .count()
    }

    #[allow(dead_code)]
    pub fn cached_count(&self) -> usize {
        self.cache.lock().unwrap().len()
    }

    fn frame_path(&self, index: usize) -> PathBuf {
        self.temp_dir.join(format!("frame_{:06}.png", index + 1))
    }

    fn load_frame_file(path: &Path) -> Option<FrameBuffer> {
        if !path.exists() {
            return None;
        }
        let img = image::open(path).ok()?.to_rgba8();
        let (w, h) = img.dimensions();
        Some(FrameBuffer::from_rgba8(w, h, &img))
    }

    /// Retrieve a frame from cache or read the extracted frame from disk.
    pub fn get_or_load(&self, index: usize) -> Option<Arc<FrameBuffer>> {
        if index >= self.frame_count() {
            return None;
        }

        {
            let cache = self.cache.lock().unwrap();
            if let Some(fb) = cache.get(&index) {
                let mut lru = self.lru_order.lock().unwrap();
                if let Some(pos) = lru.iter().position(|&x| x == index) {
                    lru.remove(pos);
                }
                lru.push(index);
                return Some(Arc::clone(fb));
            }
        }

        let frame_p = self.frame_path(index);

        if !frame_p.exists() && !self.extraction_done.load(Ordering::Relaxed) {
            let start = std::time::Instant::now();
            while !frame_p.exists()
                && !self.extraction_done.load(Ordering::Relaxed)
                && start.elapsed().as_millis() < 800
            {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        }

        let fb = Self::load_frame_file(&frame_p)?;
        let arc_fb = Arc::new(fb);

        {
            let mut cache = self.cache.lock().unwrap();
            let mut lru = self.lru_order.lock().unwrap();

            if cache.len() >= self.max_cached_frames && !lru.is_empty() {
                let evict_idx = lru.remove(0);
                cache.remove(&evict_idx);
            }

            cache.insert(index, Arc::clone(&arc_fb));
            lru.push(index);
        }

        Some(arc_fb)
    }

    pub fn prefetch_around(&self, center: usize, radius: usize) {
        use rayon::prelude::*;
        let total = self.frame_count();
        let start = center.saturating_sub(radius);
        let end = (center + radius).min(total.saturating_sub(1));

        (start..=end).into_par_iter().for_each(|idx| {
            let already_cached = { self.cache.lock().unwrap().contains_key(&idx) };
            if !already_cached {
                let _ = self.get_or_load(idx);
            }
        });
    }
}

impl Drop for VideoSequence {
    fn drop(&mut self) {
        if let Ok(mut lock) = self.child_proc.lock() {
            if let Some(mut c) = lock.take() {
                let _ = c.kill();
                let _ = c.wait();
            }
        }
        let _ = fs::remove_dir_all(&self.temp_dir);
    }
}

impl FrameSource for VideoSequence {
    fn source_len(&self) -> usize {
        VideoSequence::frame_count(self)
    }

    fn get_frame(&self, index: isize) -> Option<Arc<FrameBuffer>> {
        if index < 0 || index as usize >= self.frame_count() {
            None
        } else {
            self.get_or_load(index as usize)
        }
    }
}

/// Probe video file parameters with ffprobe.
pub fn probe_video(path: &Path) -> Result<VideoMetadata, String> {
    let output = Command::new("ffprobe")
        .arg("-v")
        .arg("error")
        .arg("-select_streams")
        .arg("v:0")
        .arg("-show_entries")
        .arg("stream=width,height,r_frame_rate,nb_frames,duration")
        .arg("-show_entries")
        .arg("format=duration")
        .arg("-of")
        .arg("default=noprint_wrappers=1")
        .arg(path)
        .output()
        .map_err(|e| format!("Failed to run ffprobe: {}. Please ensure FFmpeg is on PATH.", e))?;

    if !output.status.success() {
        return Err(format!(
            "ffprobe failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }

    let out_str = String::from_utf8_lossy(&output.stdout);
    let mut width = 0u32;
    let mut height = 0u32;
    let mut fps = 24.0f32;
    let mut duration = 0.0f64;
    let mut nb_frames = 0usize;

    for line in out_str.lines() {
        let parts: Vec<&str> = line.split('=').collect();
        if parts.len() == 2 {
            let k = parts[0].trim();
            let v = parts[1].trim();
            match k {
                "width" => width = v.parse().unwrap_or(0),
                "height" => height = v.parse().unwrap_or(0),
                "r_frame_rate" => {
                    let rate_parts: Vec<&str> = v.split('/').collect();
                    if rate_parts.len() == 2 {
                        let num: f32 = rate_parts[0].parse().unwrap_or(24.0);
                        let den: f32 = rate_parts[1].parse().unwrap_or(1.0);
                        if den > 0.0 {
                            fps = num / den;
                        }
                    } else if let Ok(val) = v.parse() {
                        fps = val;
                    }
                }
                "duration" => {
                    if let Ok(d) = v.parse::<f64>() {
                        if d > duration {
                            duration = d;
                        }
                    }
                }
                "nb_frames" => nb_frames = v.parse().unwrap_or(0),
                _ => {}
            }
        }
    }

    if width == 0 || height == 0 {
        return Err("Failed to parse video dimensions from ffprobe".to_string());
    }

    if nb_frames == 0 {
        nb_frames = (duration * fps as f64).round() as usize;
    }
    if nb_frames == 0 {
        nb_frames = 1;
    }

    Ok(VideoMetadata {
        path: path.to_path_buf(),
        width,
        height,
        fps,
        duration_secs: duration,
        frame_count: nb_frames,
        audio: None,
    })
}

/// Extract lossless copy and preview WAV of audio stream from video.
pub fn extract_audio(video_path: &Path, temp_dir: &Path) -> Option<AudioInfo> {
    let wav_path = temp_dir.join("preview.wav");
    let wav_res = Command::new("ffmpeg")
        .arg("-y")
        .arg("-i")
        .arg(video_path)
        .arg("-vn")
        .arg("-ar")
        .arg("48000")
        .arg("-ac")
        .arg("2")
        .arg("-c:a")
        .arg("pcm_s16le")
        .arg(&wav_path)
        .output();

    let has_wav = wav_res.map(|r| r.status.success()).unwrap_or(false)
        && wav_path.exists()
        && fs::metadata(&wav_path).map(|m| m.len() > 100).unwrap_or(false);

    if !has_wav {
        return None;
    }

    let wav_bytes = fs::read(&wav_path).ok().map(Arc::new);

    let mut codec = "pcm_s16le".to_string();
    let mut sample_rate = 48000u32;
    let mut channels = 2u32;

    if let Ok(probe_out) = Command::new("ffprobe")
        .arg("-v")
        .arg("error")
        .arg("-select_streams")
        .arg("a:0")
        .arg("-show_entries")
        .arg("stream=codec_name,sample_rate,channels")
        .arg("-of")
        .arg("default=noprint_wrappers=1")
        .arg(video_path)
        .output()
    {
        if probe_out.status.success() {
            let out_str = String::from_utf8_lossy(&probe_out.stdout);
            for line in out_str.lines() {
                let parts: Vec<&str> = line.split('=').collect();
                if parts.len() == 2 {
                    match parts[0].trim() {
                        "codec_name" => codec = parts[1].trim().to_string(),
                        "sample_rate" => sample_rate = parts[1].trim().parse().unwrap_or(48000),
                        "channels" => channels = parts[1].trim().parse().unwrap_or(2),
                        _ => {}
                    }
                }
            }
        }
    }

    let copy_ext = match codec.as_str() {
        "aac" => "aac",
        "mp3" => "mp3",
        "opus" => "opus",
        "flac" => "flac",
        "pcm_s16le" | "pcm_s24le" => "wav",
        _ => "m4a",
    };
    let copy_path = temp_dir.join(format!("audio_copy.{}", copy_ext));
    let _ = Command::new("ffmpeg")
        .arg("-y")
        .arg("-i")
        .arg(video_path)
        .arg("-vn")
        .arg("-c:a")
        .arg("copy")
        .arg(&copy_path)
        .output();

    Some(AudioInfo {
        codec,
        sample_rate,
        channels,
        copy_path: if copy_path.exists() {
            Some(copy_path)
        } else {
            None
        },
        wav_path: Some(wav_path),
        wav_bytes,
    })
}
