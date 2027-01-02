//! Unified media sequence and video container management.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use super::pipeline::{FrameBuffer, FrameSource, TrackFrame};
use super::video::{cached_frame_budget, AudioInfo, LruCache, VideoSequence};
use crate::progress::Progress;
use image::metadata::Orientation;
use image::ImageDecoder;

/// Natural string comparison for filenames with embedded numbers (e.g. `img_2.png` < `img_10.png`).
pub fn natural_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    let mut a_chars = a.chars().peekable();
    let mut b_chars = b.chars().peekable();

    while let (Some(&ca), Some(&cb)) = (a_chars.peek(), b_chars.peek()) {
        if ca.is_ascii_digit() && cb.is_ascii_digit() {
            let mut num_a: u64 = 0;
            while let Some(&c) = a_chars.peek() {
                if let Some(d) = c.to_digit(10) {
                    num_a = num_a.saturating_mul(10).saturating_add(d as u64);
                    a_chars.next();
                } else {
                    break;
                }
            }
            let mut num_b: u64 = 0;
            while let Some(&c) = b_chars.peek() {
                if let Some(d) = c.to_digit(10) {
                    num_b = num_b.saturating_mul(10).saturating_add(d as u64);
                    b_chars.next();
                } else {
                    break;
                }
            }
            match num_a.cmp(&num_b) {
                std::cmp::Ordering::Equal => continue,
                ord => return ord,
            }
        } else {
            match ca.to_ascii_lowercase().cmp(&cb.to_ascii_lowercase()) {
                std::cmp::Ordering::Equal => {
                    a_chars.next();
                    b_chars.next();
                }
                ord => return ord,
            }
        }
    }

    // Whatever is left over decides, and then the spelling, so that only equal
    // names compare as equal. Sorting needs the order to be a total one.
    match (a_chars.peek(), b_chars.peek()) {
        (None, Some(_)) => std::cmp::Ordering::Less,
        (Some(_), None) => std::cmp::Ordering::Greater,
        _ => a.cmp(b),
    }
}

/// Image sequence loaded from a directory, explicit list of files, or generated synthetically.
pub struct ImageSequence {
    pub folder_name: String,
    pub file_paths: Vec<PathBuf>,
    pub width: u32,
    pub height: u32,
    pub fps: f32,
    pub audio: Option<AudioInfo>,
    cache: Mutex<LruCache<FrameBuffer>>,
    max_cached_frames: usize,
    pub is_synthetic: bool,
    /// That of the first picture, for all of them. A camera that is tilted far
    /// changes its mind in the middle of a burst, and the scene must not turn.
    orientation: Orientation,
}

impl ImageSequence {
    /// Scan a directory for image files and sort them naturally.
    pub fn from_directory(dir: &Path) -> Option<Self> {
        let mut entries = Vec::new();
        let valid_extensions = ["png", "jpg", "jpeg", "tiff", "tif", "webp", "bmp", "exr"];

        if let Ok(read_dir) = fs::read_dir(dir) {
            for entry in read_dir.flatten() {
                let path = entry.path();
                if path.is_file() {
                    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                        if valid_extensions.contains(&ext.to_ascii_lowercase().as_str()) {
                            entries.push(path);
                        }
                    }
                }
            }
        }

        if entries.is_empty() {
            return None;
        }

        entries.sort_by(|a, b| {
            let name_a = a.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let name_b = b.file_name().and_then(|n| n.to_str()).unwrap_or("");
            natural_cmp(name_a, name_b)
        });

        Self::from_files(entries)
    }

    /// Create an ImageSequence from an explicit list of file paths.
    pub fn from_files(file_paths: Vec<PathBuf>) -> Option<Self> {
        if file_paths.is_empty() {
            return None;
        }

        // Verify and load the first frame to determine dimensions
        let orientation = Self::orientation_of(&file_paths[0]);
        let first_frame = Self::load_file_from_disk(&file_paths[0], orientation)?;
        let (w, h) = (first_frame.width, first_frame.height);

        let max_cached_frames = cached_frame_budget(w, h);
        let mut cache = LruCache::new(max_cached_frames);
        cache.insert(0, Arc::new(first_frame));

        let folder_name = file_paths[0]
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("Sequence")
            .to_string();

        Some(Self {
            folder_name,
            file_paths,
            width: w,
            height: h,
            fps: 24.0,
            audio: None,
            cache: Mutex::new(cache),
            max_cached_frames,
            is_synthetic: false,
            orientation,
        })
    }

    /// Create a synthetic moving procedural sequence for instant testing without external files.
    pub fn synthetic_demo(width: u32, height: u32, frame_count: usize) -> Self {
        let max_cached_frames = cached_frame_budget(width, height);
        let mut cache = LruCache::new(max_cached_frames);

        for i in 0..frame_count.min(32).min(max_cached_frames) {
            let fb = generate_synthetic_frame(width, height, i);
            cache.insert(i, Arc::new(fb));
        }

        let duration_secs = frame_count as f32 / 24.0;
        let audio = Some(generate_synthetic_audio(duration_secs));

        Self {
            folder_name: "Demo Sequence (Synthetic)".to_string(),
            file_paths: (0..frame_count)
                .map(|i| PathBuf::from(format!("demo_frame_{:04}.png", i)))
                .collect(),
            width,
            height,
            fps: 24.0,
            audio,
            cache: Mutex::new(cache),
            max_cached_frames,
            is_synthetic: true,
            orientation: Orientation::NoTransforms,
        }
    }

    pub fn frame_count(&self) -> usize {
        self.file_paths.len()
    }

    #[allow(dead_code)]
    pub fn cached_count(&self) -> usize {
        self.cache.lock().unwrap().len()
    }

    /// How a picture has to be turned to be upright.
    fn orientation_of(path: &Path) -> Orientation {
        image::ImageReader::open(path).ok()
            .and_then(|reader| reader.into_decoder().ok()?.orientation().ok())
            .unwrap_or(Orientation::NoTransforms)
    }

    fn load_file_from_disk(path: &Path, orientation: Orientation) -> Option<FrameBuffer> {
        let mut img = image::open(path).ok()?;
        img.apply_orientation(orientation);
        let img = img.to_rgba8();
        let (w, h) = img.dimensions();
        Some(FrameBuffer::from_rgba8_vec(w, h, img.into_raw()))
    }

    pub fn get_or_load(&self, index: usize) -> Option<Arc<FrameBuffer>> {
        if index >= self.frame_count() {
            return None;
        }

        {
            let mut cache = self.cache.lock().unwrap();
            if let Some(fb) = cache.get(index) {
                return Some(fb);
            }
        }

        let fb = if self.is_synthetic {
            generate_synthetic_frame(self.width, self.height, index)
        } else {
            Self::load_file_from_disk(&self.file_paths[index], self.orientation)?
        };

        let arc_fb = Arc::new(fb);

        {
            let mut cache = self.cache.lock().unwrap();
            cache.insert(index, Arc::clone(&arc_fb));
        }

        Some(arc_fb)
    }

    pub fn prefetch_around(&self, center: usize, radius: usize) {
        let capped_radius = radius.min(self.max_cached_frames.saturating_sub(2) / 2);
        self.prefetch_range(center.saturating_sub(capped_radius)..center + capped_radius + 1);
    }

    /// Decode these frames in parallel.
    pub fn prefetch_range(&self, frames: std::ops::Range<usize>) {
        use rayon::prelude::*;
        let missing: Vec<usize> = {
            let cache = self.cache.lock().unwrap();
            (frames.start..frames.end.min(self.frame_count())).filter(|&index| !cache.contains_key(index)).collect()
        };
        missing.into_par_iter().for_each(|index| {
            let _ = self.get_or_load(index);
        });
    }

    /// Decode these specific frame indices in parallel.
    pub fn prefetch_indices(&self, indices: &[usize]) {
        use rayon::prelude::*;
        let count = self.frame_count();
        let missing: Vec<usize> = {
            let cache = self.cache.lock().unwrap();
            indices
                .iter()
                .copied()
                .filter(|&index| index < count && !cache.contains_key(index))
                .collect()
        };
        missing.into_par_iter().for_each(|index| {
            let _ = self.get_or_load(index);
        });
    }
}

/// Unified media source representation supporting image folders, video files, and synthetic demos.
pub enum MediaSequence {
    ImageSeq(ImageSequence),
    Video(VideoSequence),
    Demo(ImageSequence),
}

impl MediaSequence {
    pub fn name(&self) -> &str {
        match self {
            Self::ImageSeq(s) | Self::Demo(s) => &s.folder_name,
            Self::Video(v) => v
                .metadata
                .path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("Video"),
        }
    }

    pub fn width(&self) -> u32 {
        match self {
            Self::ImageSeq(s) | Self::Demo(s) => s.width,
            Self::Video(v) => v.metadata.width,
        }
    }

    pub fn height(&self) -> u32 {
        match self {
            Self::ImageSeq(s) | Self::Demo(s) => s.height,
            Self::Video(v) => v.metadata.height,
        }
    }

    pub fn fps(&self) -> f32 {
        match self {
            Self::ImageSeq(s) | Self::Demo(s) => s.fps,
            Self::Video(v) => v.metadata.fps,
        }
    }

    pub fn frame_count(&self) -> usize {
        match self {
            Self::ImageSeq(s) | Self::Demo(s) => s.frame_count(),
            Self::Video(v) => v.frame_count(),
        }
    }

    #[allow(dead_code)]
    pub fn cached_count(&self) -> usize {
        match self {
            Self::ImageSeq(s) | Self::Demo(s) => s.cached_count(),
            Self::Video(v) => v.cached_count(),
        }
    }

    pub fn audio_info(&self) -> Option<&AudioInfo> {
        match self {
            Self::Video(v) => v.metadata.audio.as_ref(),
            Self::Demo(d) => d.audio.as_ref(),
            Self::ImageSeq(s) => s.audio.as_ref(),
        }
    }

    /// The files this is made from.
    pub(super) fn files(&self) -> &[PathBuf] {
        match self {
            Self::ImageSeq(s) => &s.file_paths,
            Self::Video(v) => std::slice::from_ref(&v.metadata.path),
            Self::Demo(_) => &[],
        }
    }

    pub fn extraction_status(&self) -> Option<(usize, usize, bool)> {
        match self {
            Self::Video(v) => Some((v.extracted_frame_count(), v.frame_count(), v.is_extraction_done())),
            _ => None,
        }
    }

    pub fn get_or_load(&self, index: usize) -> Option<Arc<FrameBuffer>> {
        match self {
            Self::ImageSeq(s) | Self::Demo(s) => s.get_or_load(index),
            Self::Video(v) => v.get_or_load(index),
        }
    }

    pub fn prefetch_around(&self, center: usize, radius: usize) {
        match self {
            Self::ImageSeq(s) | Self::Demo(s) => s.prefetch_around(center, radius),
            Self::Video(v) => v.prefetch_around(center, radius),
        }
    }
}

impl FrameSource for MediaSequence {
    fn source_len(&self) -> usize {
        MediaSequence::frame_count(self)
    }

    fn fps(&self) -> f32 {
        MediaSequence::fps(self)
    }

    /// Only video has a tracking copy; image sequences and the demo generator
    /// fall through to full-resolution frames.
    fn get_track_frame(&self, index: isize) -> Option<Arc<TrackFrame>> {
        match self {
            Self::Video(v) => v.get_track_frame(index),
            _ => None,
        }
    }

    fn get_frame(&self, index: isize) -> Option<Arc<FrameBuffer>> {
        if index < 0 || index as usize >= self.frame_count() {
            None
        } else {
            self.get_or_load(index as usize)
        }
    }

    fn wait_for(&self, index: Option<usize>, progress: &Progress, cancelled: &dyn Fn() -> bool) -> bool {
        match self {
            Self::Video(v) => v.wait_for(index, progress, cancelled),
            _ => true,
        }
    }

    fn prefetch(&self, frames: std::ops::Range<usize>) {
        match self {
            Self::ImageSeq(s) | Self::Demo(s) => s.prefetch_range(frames),
            Self::Video(v) => v.prefetch_range(frames),
        }
    }

    fn prefetch_indices(&self, indices: &[usize]) {
        match self {
            Self::ImageSeq(s) | Self::Demo(s) => s.prefetch_indices(indices),
            Self::Video(v) => v.prefetch_indices(indices),
        }
    }
}

fn generate_synthetic_frame(w: u32, h: u32, frame_idx: usize) -> FrameBuffer {
    let mut fb = FrameBuffer::new(w, h);
    let t = frame_idx as f64;
    let ox = (t * 0.08).sin() * 25.0 + (t * 0.03).cos() * 15.0;
    let oy = (t * 0.06).cos() * 20.0 + (t * 0.02).sin() * 10.0;
    let rot = (t * 0.02).sin() * 0.04;

    let (cos_r, sin_r) = (rot.cos(), rot.sin());
    let cx = w as f64 * 0.5;
    let cy = h as f64 * 0.5;

    for y in 0..h as usize {
        for x in 0..w as usize {
            let dx = x as f64 - cx;
            let dy = y as f64 - cy;
            let rx = (dx * cos_r - dy * sin_r) + cx + ox;
            let ry = (dx * sin_r + dy * cos_r) + cy + oy;

            let v1 = (rx * 0.035).sin() * (ry * 0.035).cos();
            let v2 = ((rx + ry) * 0.015).sin();
            let v3 = ((rx - 1.5 * ry) * 0.05).cos();
            let val = ((0.5 + 0.25 * v1 + 0.15 * v2 + 0.10 * v3) as f32).clamp(0.0, 1.0);

            let o = (y * w as usize + x) * 4;
            let r = val;
            let g = (val * 0.85 + 0.1 * ((rx * 0.02).sin() as f32)).clamp(0.0, 1.0);
            let b = (1.0 - val * 0.75).clamp(0.0, 1.0);
            fb.data[o] = (r * 255.0 + 0.5) as u8;
            fb.data[o + 1] = (g * 255.0 + 0.5) as u8;
            fb.data[o + 2] = (b * 255.0 + 0.5) as u8;
            fb.data[o + 3] = 255;
        }
    }

    fb
}

/// Synthesize a clean 48kHz stereo WAV soundtrack for procedural sequences.
pub fn generate_synthetic_audio(duration_secs: f32) -> AudioInfo {
    let sample_rate = 48000u32;
    let channels = 2u16;
    let bits_per_sample = 16u16;
    let total_samples = (duration_secs * sample_rate as f32) as usize;
    let bytes_per_sample = 2usize;
    let data_len = total_samples * channels as usize * bytes_per_sample;

    let mut wav_bytes = Vec::with_capacity(44 + data_len);
    wav_bytes.extend_from_slice(b"RIFF");
    wav_bytes.extend_from_slice(&((36 + data_len) as u32).to_le_bytes());
    wav_bytes.extend_from_slice(b"WAVE");
    wav_bytes.extend_from_slice(b"fmt ");
    wav_bytes.extend_from_slice(&16u32.to_le_bytes());
    wav_bytes.extend_from_slice(&1u16.to_le_bytes());
    wav_bytes.extend_from_slice(&channels.to_le_bytes());
    wav_bytes.extend_from_slice(&sample_rate.to_le_bytes());
    let byte_rate = sample_rate * channels as u32 * (bits_per_sample as u32 / 8);
    wav_bytes.extend_from_slice(&byte_rate.to_le_bytes());
    let block_align = channels * (bits_per_sample / 8);
    wav_bytes.extend_from_slice(&block_align.to_le_bytes());
    wav_bytes.extend_from_slice(&bits_per_sample.to_le_bytes());
    wav_bytes.extend_from_slice(b"data");
    wav_bytes.extend_from_slice(&(data_len as u32).to_le_bytes());

    for i in 0..total_samples {
        let t = i as f32 / sample_rate as f32;
        let f1 = 220.0;
        let f2 = 277.18;
        let f3 = 329.63;
        let s1 = (2.0 * std::f32::consts::PI * f1 * t).sin();
        let s2 = (2.0 * std::f32::consts::PI * f2 * t).sin();
        let s3 = (2.0 * std::f32::consts::PI * f3 * t).sin();
        let env = (1.0 - (t * 1.5).fract()).powf(2.5) * 0.4 + 0.6;
        let val_l = (s1 * 0.4 + s2 * 0.35 + s3 * 0.25) * env * 0.35;
        let val_r = (s1 * 0.3 + s2 * 0.4 + s3 * 0.3) * env * 0.35;

        let sample_l = (val_l.clamp(-1.0, 1.0) * 32767.0) as i16;
        let sample_r = (val_r.clamp(-1.0, 1.0) * 32767.0) as i16;

        wav_bytes.extend_from_slice(&sample_l.to_le_bytes());
        wav_bytes.extend_from_slice(&sample_r.to_le_bytes());
    }

    AudioInfo {
        codec: "pcm_s16le".to_string(),
        sample_rate,
        channels: channels as u32,
        wav_path: None,
        wav_bytes: Some(Arc::new(wav_bytes)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cmp::Ordering;

    #[test]
    fn names_sort_the_way_people_count() {
        let sorted = ["a", "a1", "a1b", "a2", "a10", "a10b", "b01", "b1", "b1c"];
        for (i, a) in sorted.iter().enumerate() {
            for (j, b) in sorted.iter().enumerate() {
                assert_eq!(natural_cmp(a, b), i.cmp(&j), "{a} and {b}");
            }
        }
        // By length alone, the longer spelling of a smaller name came last.
        assert_eq!(natural_cmp("x0001", "x1a"), Ordering::Less);
    }

    #[test]
    fn photos_are_turned_upright_together() {
        use image::ImageEncoder;
        let folder = std::env::temp_dir().join(format!("restframe-upright-{}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        // Wider than high as stored, and dark on the left.
        let stored = image::RgbImage::from_fn(64, 32, |x, _| image::Rgb([if x < 32 { 10 } else { 240 }; 3]));
        // EXIF with one tag: 6 is a quarter turn to the right, 1 is none.
        for (name, tag) in [("a.jpg", 6u8), ("b.jpg", 1)] {
            let mut encoder = image::codecs::jpeg::JpegEncoder::new(fs::File::create(folder.join(name)).unwrap());
            let exif = [b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0".as_slice(), &[tag, 0, 0, 0, 0, 0, 0, 0]].concat();
            encoder.set_exif_metadata(exif).unwrap();
            encoder.write_image(&stored, 64, 32, image::ExtendedColorType::Rgb8).unwrap();
        }
        let sequence = ImageSequence::from_directory(&folder).unwrap();
        assert_eq!((sequence.width, sequence.height), (32, 64));
        for index in 0..2 {
            let frame = sequence.get_or_load(index).unwrap();
            assert_eq!((frame.width, frame.height), (32, 64));
            assert!(frame.data[0] < 60 && frame.data[frame.data.len() - 4] > 200);
        }
        fs::remove_dir_all(folder).unwrap();
    }
}
