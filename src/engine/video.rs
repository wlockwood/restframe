//! Video container inspection, audio extraction, and frame decoding via FFmpeg.

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use super::pipeline::{FrameBuffer, FrameSource, TrackFrame};
use crate::progress::{Progress, Stage};
use super::ffmpeg::FrameSync;
use super::leftovers;
use crate::viewer::{Grey, Scene, FOOTAGE};

#[derive(Clone, Debug)]
pub struct AudioInfo {
    pub codec: String,
    pub sample_rate: u32,
    pub channels: u32,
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

/// Longer-edge size the tracking copy targets, matching the aligner's own.
const TRACK_ALIGN_SIZE: usize = 480;

/// Maximum WAV file size kept fully resident in RAM (64 MB). Larger tracks
/// stream from disk via `AudioInfo::wav_path`.
const MAX_IN_MEMORY_WAV_BYTES: u64 = 64 * 1024 * 1024;

/// Single-mutex bounded LRU cache to prevent duplicate order entries and
/// over-budget growth under concurrent Rayon prefetching.
pub(super) struct LruCache<T> {
    map: HashMap<usize, Arc<T>>,
    order: VecDeque<usize>,
    max_entries: usize,
}

impl<T> LruCache<T> {
    pub(super) fn new(max_entries: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            max_entries: max_entries.max(1),
        }
    }

    pub(super) fn get(&mut self, key: usize) -> Option<Arc<T>> {
        let val = Arc::clone(self.map.get(&key)?);
        self.touch(key);
        Some(val)
    }

    pub(super) fn contains_key(&self, key: usize) -> bool {
        self.map.contains_key(&key)
    }

    pub(super) fn len(&self) -> usize {
        self.map.len()
    }

    fn touch(&mut self, key: usize) {
        if let Some(pos) = self.order.iter().position(|&k| k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(key);
    }

    pub(super) fn insert(&mut self, key: usize, val: Arc<T>) {
        if let Some(slot) = self.map.get_mut(&key) {
            *slot = val;
            self.touch(key);
            return;
        }
        while self.map.len() >= self.max_entries {
            if let Some(evict) = self.order.pop_front() {
                self.map.remove(&evict);
            } else {
                break;
            }
        }
        self.map.insert(key, val);
        self.order.push_back(key);
    }
}

use crate::priority::configure_background_command;

pub struct VideoSequence {
    pub metadata: VideoMetadata,
    pub temp_dir: PathBuf,
    cache: Mutex<LruCache<FrameBuffer>>,
    max_cached_frames: usize,
    /// Solving-resolution copies. Small enough that most of a clip stays
    /// resident, which is what stops each pass over the camera path re-decoding
    /// the whole thing.
    track_cache: Mutex<LruCache<TrackFrame>>,
    extraction_done: Arc<AtomicBool>,
    /// How many frames there really are. Set before `extraction_done`.
    extracted: Arc<AtomicUsize>,
    /// Why FFmpeg stopped early. Set before `extraction_done`.
    extraction_error: Arc<Mutex<Option<String>>>,
    child_proc: Arc<Mutex<Option<std::process::Child>>>,
}

impl VideoSequence {
    /// Probe and open a video file, extracting audio and initializing background frame extraction.
    pub fn open(video_path: &Path) -> Result<Self, String> {
        Self::open_at(video_path, None)
    }

    /// Like [`open`](Self::open), but drop or repeat frames to reach `fps`. The
    /// video keeps its speed and length.
    pub fn open_at(video_path: &Path, fps: Option<f32>) -> Result<Self, String> {
        let mut meta = probe_video(video_path)?;
        if let Some(fps) = fps {
            meta.fps = fps;
            meta.frame_count = ((meta.duration_secs * f64::from(fps)).round() as usize).max(1);
        }

        let temp_dir = leftovers::temp_path(leftovers::VIDEO, "");
        fs::create_dir_all(&temp_dir)
            .map_err(|e| format!("Failed to create temp directory for video: {}", e))?;

        let audio = {
            let (video, folder) = (video_path.to_path_buf(), temp_dir.clone());
            thread::spawn(move || extract_audio(&video, &folder))
        };
        // `-r` shifts the picture against the sound when it changes the rate. The
        // filter picks the nearest frames.
        let resample = fps.map(|fps| format!("fps={fps:.6},")).unwrap_or_default();
        let fps = meta.fps;
        let mut full_meta = meta;

        // Solve the camera path at exactly the resolution level 0 would have
        // decimated to, so the tracking signal is unchanged and only the decode
        // shrinks. `full_meta.width` / `height` are display-oriented (rotation
        // applied) to match ffmpeg's auto-rotated frame output.
        let decim = crate::motion::align_decimation(
            full_meta.width as usize,
            full_meta.height as usize,
            TRACK_ALIGN_SIZE,
        );
        let track_w = (full_meta.width as usize / decim).max(16);
        let track_h = (full_meta.height as usize / decim).max(16);

        let extraction_done = Arc::new(AtomicBool::new(false));
        let extraction_flag = Arc::clone(&extraction_done);
        let extracted = Arc::new(AtomicUsize::new(0));
        let extracted_slot = Arc::clone(&extracted);
        let extraction_error = Arc::new(Mutex::new(None));
        let error_slot = Arc::clone(&extraction_error);
        let child_proc: Arc<Mutex<Option<std::process::Child>>> = Arc::new(Mutex::new(None));
        let child_for_thread = Arc::clone(&child_proc);
        let temp_dir_clone = temp_dir.clone();
        let video_path_buf = video_path.to_path_buf();

        // Spawn background frame extraction with constant framerate (CFR)
        thread::spawn(move || {
            crate::priority::lower_current_thread_priority();
            let out_pattern = temp_dir_clone.join("frame_%06d.png");
            let track_pattern = temp_dir_clone.join("track_%06d.pgm");
            // One decode, two outputs: lossless fast-compressed delivery frames
            // (`-compression_level 1`), and uncompressed P5 greyscale PGM frames
            // at solving resolution (zero zlib encode/decode overhead).
            let sync = FrameSync::Constant.args();
            let mut cmd = Command::new("ffmpeg");
            configure_background_command(&mut cmd);
            let spawned = cmd
                .args(["-y", "-nostdin", "-nostats", "-loglevel", "error"])
                .arg("-i")
                .arg(&video_path_buf)
                .arg("-vf")
                .arg(format!("{resample}null"))
                .arg("-r")
                .arg(format!("{:.6}", fps))
                .args(sync)
                .arg("-compression_level")
                .arg("1")
                .arg("-f")
                .arg("image2")
                .arg(&out_pattern)
                .arg("-vf")
                .arg(format!("{resample}scale={track_w}:-1,format=gray"))
                .arg("-r")
                .arg(format!("{:.6}", fps))
                .args(sync)
                .arg("-f")
                .arg("image2")
                .arg(&track_pattern)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .spawn();

            let mut failure = None;
            if let Ok(mut child) = spawned {
                let diagnostics = child.stderr.take().map(|mut pipe| {
                    thread::spawn(move || {
                        let mut text = Vec::new();
                        let _ = pipe.read_to_end(&mut text);
                        text
                    })
                });
                if let Ok(mut lock) = child_for_thread.lock() {
                    *lock = Some(child);
                }
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    let mut lock = child_for_thread.lock().unwrap();
                    if let Some(c) = lock.as_mut() {
                        match c.try_wait() {
                            Ok(Some(status)) => {
                                failure = (!status.success()).then(|| status.to_string());
                                break;
                            }
                            Ok(None) => {}
                            Err(e) => {
                                failure = Some(e.to_string());
                                break;
                            }
                        }
                    } else {
                        break;
                    }
                }
                let text = diagnostics.and_then(|reader| reader.join().ok()).unwrap_or_default();
                if let Some(reason) = &mut failure {
                    let text = String::from_utf8_lossy(&text);
                    // A damaged file repeats itself; the last lines say why FFmpeg gave up.
                    let mut tail: Vec<_> = text.lines().rev().take(3).collect();
                    tail.reverse();
                    *reason = format!("{reason}: {}", tail.join(" "));
                }
            } else if let Err(e) = spawned {
                failure = Some(format!("could not start FFmpeg: {e}"));
            }
            *error_slot.lock().unwrap() = failure;
            extracted_slot.store(count_extracted(&temp_dir_clone), Ordering::Relaxed);
            extraction_flag.store(true, Ordering::Release);
        });

        // Wait up to 2 seconds or until the first frame is ready
        let first_frame_path = temp_dir.join("frame_000001.png");
        let start = std::time::Instant::now();
        while !first_frame_path.exists()
            && !extraction_done.load(Ordering::Relaxed)
            && start.elapsed().as_secs_f32() < 2.0
        {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        full_meta.audio = audio.join().unwrap_or_default();

        if extraction_done.load(Ordering::Acquire) && !first_frame_path.exists() {
            let _ = leftovers::delete(&temp_dir);
            let reason = extraction_error.lock().unwrap().take().unwrap_or_else(|| "no frames found".into());
            return Err(format!("FFmpeg could not extract any frames ({reason})"));
        }

        let first_fb = Self::load_frame_file(&first_frame_path);
        if let Some(ref fb) = first_fb {
            full_meta.width = fb.width;
            full_meta.height = fb.height;
        }
        let max_cached_frames = cached_frame_budget(full_meta.width, full_meta.height);
        let mut cache = LruCache::new(max_cached_frames);
        if let Some(fb) = first_fb {
            cache.insert(0, Arc::new(fb));
        }

        // 4 bytes a pixel instead of 16, at a fraction of the resolution, so
        // the smaller byte budget still holds far more of them.
        let max_cached_track = cached_track_budget(track_w as u32, track_h as u32);

        Ok(Self {
            metadata: full_meta,
            temp_dir,
            cache: Mutex::new(cache),
            max_cached_frames,
            track_cache: Mutex::new(LruCache::new(max_cached_track)),
            extraction_done,
            extracted,
            extraction_error,
            child_proc,
        })
    }

    /// Wait for every frame to be on disk, then trust what was extracted over
    /// what the container claimed. Variable-rate clips rarely agree with
    /// ffprobe's count, and an unattended render should not guess.
    ///
    /// `check` gets the number of frames unpacked so far, and can stop the wait
    /// with a reason. Returns a warning when noticeably less was decoded than the
    /// container promises.
    pub fn finish_extraction(
        &mut self,
        check: &dyn Fn(usize) -> Result<(), String>,
    ) -> Result<Option<String>, String> {
        let mut unpacked = 0;
        while !self.extraction_done.load(Ordering::Acquire) {
            while self.frame_path(unpacked).exists() {
                unpacked += 1;
            }
            check(unpacked)?;
            thread::sleep(std::time::Duration::from_millis(50));
        }
        self.check_extraction()?;
        let count = self.frame_count();
        let (width, height) = image::image_dimensions(self.frame_path(0))
            .map_err(|e| format!("Could not read the first extracted frame: {e}"))?;
        self.metadata.width = width;
        self.metadata.height = height;
        self.metadata.frame_count = count;

        let decoded = count as f64 / f64::from(self.metadata.fps.max(0.001));
        let promised = self.metadata.duration_secs;
        Ok((promised - decoded > 1.0 && decoded < promised * 0.9).then(|| {
            format!("Only {decoded:.1} s of a {promised:.1} s source could be decoded")
        }))
    }

    /// Whether FFmpeg, once it has ended, unpacked the whole video.
    pub fn check_extraction(&self) -> Result<(), String> {
        if let Some(reason) = self.extraction_error.lock().unwrap().as_ref() {
            return Err(format!("FFmpeg could not decode the whole video ({reason})"));
        }
        if self.is_extraction_done() && self.extracted.load(Ordering::Relaxed) == 0 {
            return Err("FFmpeg extracted no frames".into());
        }
        Ok(())
    }

    /// The number of frames: what the container claims while they are being
    /// unpacked, and after that what was found.
    pub fn frame_count(&self) -> usize {
        if self.is_extraction_done() {
            let found = self.extracted.load(Ordering::Relaxed);
            if found > 0 {
                return found;
            }
        }
        self.metadata.frame_count
    }

    /// Whether a frame is whole. FFmpeg closes each file before it starts the
    /// next, so the last one is only known to be whole at the end.
    fn is_ready(&self, index: usize) -> bool {
        self.is_extraction_done()
            || (self.frame_path(index + 1).exists() && self.track_path(index + 1).exists())
    }

    /// Show the latest frame that FFmpeg has unpacked into `folder`, given how
    /// many there are.
    pub fn show_unpacking(progress: &Progress, folder: &Path, unpacked: usize, expected: usize) {
        progress.viewer().set_clip(expected);
        progress.viewer().offer(Stage::Decoding, FOOTAGE, || {
            // The newest may still be half written.
            let frame = unpacked.checked_sub(2)?;
            let path = folder.join(format!("track_{:06}.pgm", frame + 1));
            let image = Grey::of_track(&Self::load_track_file(&path, 0)?);
            Some(Scene::Frame { image, frame })
        });
    }

    pub fn is_extraction_done(&self) -> bool {
        self.extraction_done.load(Ordering::Acquire)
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

    fn track_path(&self, index: usize) -> PathBuf {
        self.temp_dir.join(format!("track_{:06}.pgm", index + 1))
    }

    /// Read a file that FFmpeg may not have finished, giving it `patience`.
    fn load_when_written<T>(&self, patience: std::time::Duration, load: impl Fn() -> Option<T>) -> Option<T> {
        let start = std::time::Instant::now();
        loop {
            // Asked first, so that a file which was finished since is still read.
            let last_try = self.is_extraction_done() || start.elapsed() >= patience;
            match load() {
                None if !last_try => thread::sleep(std::time::Duration::from_millis(15)),
                result => return result,
            }
        }
    }

    fn load_track_file(path: &Path, full_width: u32) -> Option<TrackFrame> {
        let bytes = fs::read(path).ok()?;
        let (w, h, luma) = parse_pgm_p5(&bytes)?;
        let scale = if w > 0 {
            full_width as f64 / w as f64
        } else {
            1.0
        };
        Some(TrackFrame {
            width: w,
            height: h,
            luma,
            scale,
        })
    }

    /// A solving-resolution frame, waiting for the extractor if it has not got
    /// there yet or if the PGM file is still being flushed.
    pub fn get_or_load_track(&self, index: usize) -> Option<Arc<TrackFrame>> {
        if index >= self.frame_count() {
            return None;
        }
        if let Ok(mut cache) = self.track_cache.lock() {
            if let Some(fb) = cache.get(index) {
                return Some(fb);
            }
        }

        let path = self.track_path(index);
        let patience = std::time::Duration::from_secs(2);
        let fb = Arc::new(self.load_when_written(patience, || Self::load_track_file(&path, self.metadata.width))?);

        {
            let mut cache = self.track_cache.lock().unwrap();
            cache.insert(index, Arc::clone(&fb));
        }
        Some(fb)
    }

    fn load_frame_file(path: &Path) -> Option<FrameBuffer> {
        use image::ImageDecoder;
        let file = fs::File::open(path).ok()?;
        let decoder = image::codecs::png::PngDecoder::new(std::io::BufReader::new(file)).ok()?;
        let (w, h) = decoder.dimensions();
        match decoder.color_type() {
            image::ColorType::Rgb8 => {
                let pixels = (w as usize).checked_mul(h as usize)?;
                let rgb_len = pixels.checked_mul(3)?;
                let rgba_len = pixels.checked_mul(4)?;
                let mut data = vec![0u8; rgba_len];
                decoder.read_image(&mut data[..rgb_len]).ok()?;
                // Expand RGB8 -> RGBA8 in-place backwards to avoid a second allocation.
                for i in (0..pixels).rev() {
                    let s = i * 3;
                    let d = i * 4;
                    let (r, g, b) = (data[s], data[s + 1], data[s + 2]);
                    data[d] = r;
                    data[d + 1] = g;
                    data[d + 2] = b;
                    data[d + 3] = 255;
                }
                Some(FrameBuffer::from_rgba8_vec(w, h, data))
            }
            image::ColorType::Rgba8 => {
                let rgba_len = (w as usize).checked_mul(h as usize)?.checked_mul(4)?;
                let mut data = vec![0u8; rgba_len];
                decoder.read_image(&mut data).ok()?;
                Some(FrameBuffer::from_rgba8_vec(w, h, data))
            }
            _ => {
                let img = image::DynamicImage::from_decoder(decoder).ok()?.to_rgba8();
                let (w, h) = img.dimensions();
                Some(FrameBuffer::from_rgba8_vec(w, h, img.into_raw()))
            }
        }
    }

    /// Retrieve a frame from cache or read the extracted frame from disk.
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

        let frame_p = self.frame_path(index);
        let patience = std::time::Duration::from_millis(800);
        let arc_fb = Arc::new(self.load_when_written(patience, || Self::load_frame_file(&frame_p))?);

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

    /// Decode these frames in parallel, except those that FFmpeg still has to write.
    pub fn prefetch_range(&self, frames: std::ops::Range<usize>) {
        use rayon::prelude::*;
        let missing: Vec<usize> = {
            let cache = self.cache.lock().unwrap();
            (frames.start..frames.end.min(self.frame_count())).filter(|&index| !cache.contains_key(index)).collect()
        };
        missing.into_par_iter().filter(|&index| self.is_ready(index)).for_each(|index| {
            let _ = self.get_or_load(index);
        });
    }

    /// Decode these specific frame indices in parallel, except those FFmpeg still has to write.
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
        missing.into_par_iter().filter(|&index| self.is_ready(index)).for_each(|index| {
            let _ = self.get_or_load(index);
        });
    }
}

/// Frames that have both their picture and their tracking copy.
fn count_extracted(folder: &Path) -> usize {
    (1..).take_while(|n| {
        folder.join(format!("frame_{n:06}.png")).exists() && folder.join(format!("track_{n:06}.pgm")).exists()
    }).count()
}

impl VideoSequence {
    /// Stop unpacking and delete the frames, even if other threads still hold
    /// this video. They cannot get any more frames from it.
    pub fn discard(&self) {
        if let Ok(mut lock) = self.child_proc.lock() {
            if let Some(mut c) = lock.take() {
                let _ = c.kill();
                let _ = c.wait();
            }
        }
        if let Err(e) = leftovers::delete(&self.temp_dir) {
            eprintln!("Could not delete {} ({e})", self.temp_dir.display());
        }
    }
}

impl Drop for VideoSequence {
    fn drop(&mut self) {
        self.discard();
    }
}

impl FrameSource for VideoSequence {
    fn source_len(&self) -> usize {
        VideoSequence::frame_count(self)
    }

    fn fps(&self) -> f32 {
        self.metadata.fps
    }

    fn get_track_frame(&self, index: isize) -> Option<Arc<TrackFrame>> {
        if index < 0 {
            return None;
        }
        self.get_or_load_track(index as usize)
    }

    fn get_frame(&self, index: isize) -> Option<Arc<FrameBuffer>> {
        if index < 0 || index as usize >= self.frame_count() {
            None
        } else {
            self.get_or_load(index as usize)
        }
    }

    fn wait_for(&self, index: Option<usize>, progress: &Progress, cancelled: &dyn Fn() -> bool) -> bool {
        let mut unpacked = 0;
        loop {
            if index.map_or_else(|| self.is_extraction_done(), |index| self.is_ready(index)) {
                return true;
            }
            if cancelled() {
                return false;
            }
            if index.is_none() {
                while self.frame_path(unpacked).exists() {
                    unpacked += 1;
                }
                let expected = self.frame_count().max(unpacked);
                progress.set(Stage::Decoding, unpacked, expected);
                Self::show_unpacking(progress, &self.temp_dir, unpacked, expected);
            }
            thread::sleep(std::time::Duration::from_millis(15));
        }
    }

    fn prefetch(&self, frames: std::ops::Range<usize>) {
        self.prefetch_range(frames);
    }

    fn prefetch_indices(&self, indices: &[usize]) {
        self.prefetch_indices(indices);
    }
}

/// Frames worth of RAM to keep decoded, given the video's resolution.
///
/// Decoded frames are `u8` RGBA (4 bytes/px), so one 1080x1920 frame is 7.9 MB
/// and one 720x1280 frame is 3.5 MB. Budgeting bytes rather than a fixed count
/// keeps memory predictable across resolutions while giving smaller clips more
/// cached history.
pub fn cached_frame_budget(width: u32, height: u32) -> usize {
    const BUDGET_BYTES: u64 = 1_500_000_000;
    const MIN_FRAMES: usize = 16;
    const MAX_FRAMES: usize = 512;

    let per_frame = (width as u64) * (height as u64) * 4;
    if per_frame == 0 {
        return MAX_FRAMES;
    }
    ((BUDGET_BYTES / per_frame) as usize).clamp(MIN_FRAMES, MAX_FRAMES)
}

/// How many 1-channel solving-resolution frames to keep within a 512 MB byte budget.
fn cached_track_budget(track_w: u32, track_h: u32) -> usize {
    const BUDGET_BYTES: u64 = 512_000_000;
    const MAX_FRAMES: usize = 4096;
    let per_frame = (track_w as u64) * (track_h as u64);
    if per_frame == 0 {
        return MAX_FRAMES;
    }
    ((BUDGET_BYTES / per_frame) as usize).clamp(16, MAX_FRAMES)
}

/// Parse a binary `P5` PGM (8-bit greyscale) image, returning `(width, height, pixels)`.
///
/// Safely rejects incomplete/truncated payloads so a concurrent reader never
/// accepts a half-written frame during live extraction.
fn parse_pgm_p5(bytes: &[u8]) -> Option<(u32, u32, Vec<u8>)> {
    let mut pos = 0usize;
    let mut next_token = || -> Option<&[u8]> {
        while pos < bytes.len() {
            let b = bytes[pos];
            if b.is_ascii_whitespace() {
                pos += 1;
            } else if b == b'#' {
                while pos < bytes.len() && bytes[pos] != b'\n' {
                    pos += 1;
                }
            } else {
                break;
            }
        }
        let start = pos;
        while pos < bytes.len() && !bytes[pos].is_ascii_whitespace() && bytes[pos] != b'#' {
            pos += 1;
        }
        (pos > start).then_some(&bytes[start..pos])
    };

    if next_token()? != b"P5" {
        return None;
    }
    let w: u32 = std::str::from_utf8(next_token()?).ok()?.parse().ok()?;
    let h: u32 = std::str::from_utf8(next_token()?).ok()?.parse().ok()?;
    let maxval: u32 = std::str::from_utf8(next_token()?).ok()?.parse().ok()?;
    if w == 0 || h == 0 || maxval == 0 || maxval > 255 {
        return None;
    }
    // Exactly one whitespace byte separates maxval from the raw raster payload.
    if pos >= bytes.len() || !bytes[pos].is_ascii_whitespace() {
        return None;
    }
    pos += 1;
    let expected = (w as usize).checked_mul(h as usize)?;
    if bytes.len() < pos + expected {
        return None;
    }
    Some((w, h, bytes[pos..pos + expected].to_vec()))
}

/// Swap coded dimensions when video metadata specifies a 90° or 270° display
/// rotation, matching ffmpeg's auto-rotation behavior on extracted frames.
fn apply_rotation(width: u32, height: u32, rotation_deg: f64) -> (u32, u32) {
    if !rotation_deg.is_finite() {
        return (width, height);
    }
    let rot = (rotation_deg.round() as i32).rem_euclid(360);
    if rot == 90 || rot == 270 {
        (height, width)
    } else {
        (width, height)
    }
}

/// The fastest rate phones and action cameras record at, with some slack.
const MAX_PLAUSIBLE_FPS: f32 = 480.5;

/// `30000/1001` or `25`, and zero for ffprobe's `0/0`.
fn parse_rate(text: &str) -> f32 {
    let (num, den) = text.split_once('/').unwrap_or((text, "1"));
    match (num.parse::<f32>(), den.parse::<f32>()) {
        (Ok(num), Ok(den)) if num > 0.0 && den > 0.0 => num / den,
        _ => 0.0,
    }
}

/// Parse `ffprobe -of default=noprint_wrappers=1` output into display-oriented
/// `(width, height, fps, duration, nb_frames)`.
fn parse_probe_output(out_str: &str) -> Result<(u32, u32, f32, f64, usize), String> {
    let mut width = 0u32;
    let mut height = 0u32;
    let mut fps = 0.0f32;
    let mut average_fps = 0.0f32;
    let mut duration = 0.0f64;
    let mut nb_frames = 0usize;
    let mut rotation = 0.0f64;

    for line in out_str.lines() {
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let k = k.trim();
        let v = v.trim();
        match k {
            "width" => width = v.parse().unwrap_or(0),
            "height" => height = v.parse().unwrap_or(0),
            "r_frame_rate" => fps = parse_rate(v),
            "avg_frame_rate" => average_fps = parse_rate(v),
            "duration" => {
                if let Ok(d) = v.parse::<f64>() {
                    if d > duration {
                        duration = d;
                    }
                }
            }
            "nb_frames" => nb_frames = v.parse().unwrap_or(0),
            "rotation" | "TAG:rotate" => {
                if let Ok(r) = v.parse::<f64>() {
                    if r.is_finite() {
                        rotation = r;
                    }
                }
            }
            _ => {}
        }
    }

    if width == 0 || height == 0 {
        return Err("Failed to parse video dimensions from ffprobe".to_string());
    }

    let (width, height) = apply_rotation(width, height, rotation);

    // Some WebM and screen recordings report their timebase, such as 1000/1,
    // as the frame rate. Extracting at that would write each frame many times.
    if (fps <= 0.0 || fps > MAX_PLAUSIBLE_FPS) && average_fps > 0.0 {
        fps = average_fps;
    }
    if fps <= 0.0 {
        fps = 24.0;
    }

    if nb_frames == 0 {
        nb_frames = (duration * fps as f64).round() as usize;
    }
    if nb_frames == 0 {
        nb_frames = 1;
    }

    Ok((width, height, fps, duration, nb_frames))
}

/// Probe video file parameters with ffprobe.
pub fn probe_video(path: &Path) -> Result<VideoMetadata, String> {
    let mut cmd = Command::new("ffprobe");
    configure_background_command(&mut cmd);
    let output = cmd
        .arg("-v")
        .arg("error")
        .arg("-select_streams")
        .arg("v:0")
        .arg("-show_entries")
        .arg("stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration")
        .arg("-show_entries")
        .arg("stream_side_data=rotation")
        .arg("-show_entries")
        .arg("stream_tags=rotate")
        .arg("-show_entries")
        .arg("format=duration")
        .arg("-of")
        .arg("default=noprint_wrappers=1")
        .arg(path)
        .output()
        .map_err(|e| format!("Failed to run ffprobe: {}. Please ensure FFmpeg is on PATH.", e))?;

    if !output.status.success() {
        let reason = String::from_utf8_lossy(&output.stderr);
        // The last line is the verdict: the path, then what is wrong with it.
        let verdict = reason.lines().rev().map(str::trim).find(|line| !line.is_empty()).unwrap_or("no reason given");
        let prefix = format!("{}: ", path.display());
        return Err(format!("FFmpeg cannot read this file ({})", verdict.strip_prefix(&prefix).unwrap_or(verdict)));
    }

    let out_str = String::from_utf8_lossy(&output.stdout);
    let (width, height, fps, duration, nb_frames) = parse_probe_output(&out_str)?;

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

/// Extract the audio of a video as a WAV, for the preview and for exports.
pub fn extract_audio(video_path: &Path, temp_dir: &Path) -> Option<AudioInfo> {
    let wav_path = temp_dir.join("preview.wav");
    let mut wav_cmd = Command::new("ffmpeg");
    configure_background_command(&mut wav_cmd);
    let wav_res = wav_cmd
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

    let wav_len = fs::metadata(&wav_path).map(|m| m.len()).unwrap_or(0);
    let has_wav = wav_res.map(|r| r.status.success()).unwrap_or(false)
        && wav_path.exists()
        && wav_len > 100;

    if !has_wav {
        return None;
    }

    let wav_bytes = if wav_len <= MAX_IN_MEMORY_WAV_BYTES {
        fs::read(&wav_path).ok().map(Arc::new)
    } else {
        None
    };

    let mut codec = "pcm_s16le".to_string();
    let mut sample_rate = 48000u32;
    let mut channels = 2u32;

    let mut probe_cmd = Command::new("ffprobe");
    configure_background_command(&mut probe_cmd);
    if let Ok(probe_out) = probe_cmd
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
                if let Some((k, v)) = line.split_once('=') {
                    match k.trim() {
                        "codec_name" => codec = v.trim().to_string(),
                        "sample_rate" => sample_rate = v.trim().parse().unwrap_or(48000),
                        "channels" => channels = v.trim().parse().unwrap_or(2),
                        _ => {}
                    }
                }
            }
        }
    }

    Some(AudioInfo {
        codec,
        sample_rate,
        channels,
        wav_path: Some(wav_path),
        wav_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cache_budget_is_bytes_not_frames() {
        // Decoded frames are RGBA8 (4 bytes/px).
        let small = cached_frame_budget(1080, 1920);
        let large = cached_frame_budget(3840, 2160);
        assert!(large < small, "a larger frame must get fewer slots");
        for (w, h, n) in [(1080u32, 1920u32, small), (3840, 2160, large)] {
            let bytes = (w as u64) * (h as u64) * 4 * n as u64;
            assert!(bytes <= 1_600_000_000, "{w}x{h} would hold {bytes} bytes");
        }
    }

    #[test]
    fn even_an_enormous_frame_keeps_a_working_set() {
        // The temporal window needs several frames resident at once, so the
        // budget floors rather than collapsing to one.
        assert!(cached_frame_budget(7680, 4320) >= 16);
        // And a tiny frame does not get an unbounded cache.
        assert!(cached_frame_budget(64, 64) <= 512);
    }

    #[test]
    fn parse_pgm_handles_comments_and_rejects_truncation() {
        let mut pgm = b"P5\n# generated by ffmpeg\n3 2\n255\n".to_vec();
        pgm.extend_from_slice(&[10, 20, 30, 40, 50, 60]);
        let (w, h, data) = parse_pgm_p5(&pgm).expect("valid P5 PGM");
        assert_eq!((w, h), (3, 2));
        assert_eq!(data, vec![10, 20, 30, 40, 50, 60]);

        // Truncated payload must return None.
        assert!(parse_pgm_p5(&pgm[..pgm.len() - 1]).is_none());
        // Wrong magic must return None.
        assert!(parse_pgm_p5(b"P6\n1 1\n255\n\x00\x00\x00").is_none());
    }

    #[test]
    fn a_degenerate_probe_does_not_divide_by_zero() {
        assert!(cached_frame_budget(0, 0) > 0);
    }

    #[test]
    fn rotation_swaps_coded_dimensions_for_quarter_turns() {
        assert_eq!(apply_rotation(1440, 1080, -90.0), (1080, 1440));
        assert_eq!(apply_rotation(1440, 1080, 90.0), (1080, 1440));
        assert_eq!(apply_rotation(1920, 1080, 270.0), (1080, 1920));
        assert_eq!(apply_rotation(1920, 1080, -270.0), (1080, 1920));
        assert_eq!(apply_rotation(1920, 1080, 0.0), (1920, 1080));
        assert_eq!(apply_rotation(1920, 1080, 180.0), (1920, 1080));
        assert_eq!(apply_rotation(1920, 1080, f64::NAN), (1920, 1080));
    }

    #[test]
    fn a_timebase_reported_as_the_rate_falls_back_to_the_average() {
        let probe = |rates: &str| {
            parse_probe_output(&format!("width=640\nheight=480\n{rates}\nduration=2.0")).unwrap()
        };
        let (_, _, fps, _, frames) = probe("r_frame_rate=1000/1\navg_frame_rate=30/1");
        assert_eq!((fps, frames), (30.0, 60));
        assert_eq!(probe("r_frame_rate=240/1\navg_frame_rate=30/1").2, 240.0);
        assert_eq!(probe("r_frame_rate=0/0\navg_frame_rate=0/0").2, 24.0);
    }

    #[test]
    fn parse_probe_handles_side_data_and_tag_rotation() {
        let side_data = "\
width=1440
height=1080
r_frame_rate=24000/1001
duration=15.043100
nb_frames=361
rotation=-90
duration=15.043100
";
        let (w, h, fps, dur, nb) = parse_probe_output(side_data).unwrap();
        assert_eq!((w, h, nb), (1080, 1440, 361));
        assert!((fps - 23.976).abs() < 0.01);
        assert!((dur - 15.0431).abs() < 1e-4);

        let tag_rotate = "\
width=1920
height=1080
r_frame_rate=30/1
duration=2.0
TAG:rotate=90
";
        let (w2, h2, _, _, nb2) = parse_probe_output(tag_rotate).unwrap();
        assert_eq!((w2, h2, nb2), (1080, 1920, 60));
    }

    #[test]
    fn lru_cache_enforces_capacity_and_deduplicates() {
        let mut cache = LruCache::new(3);
        cache.insert(1, Arc::new(10));
        cache.insert(2, Arc::new(20));
        cache.insert(3, Arc::new(30));
        assert_eq!(cache.len(), 3);

        // Duplicate insert must not evict or duplicate order entries.
        cache.insert(2, Arc::new(22));
        assert_eq!(cache.len(), 3);
        assert_eq!(cache.order.len(), 3);
        assert_eq!(*cache.get(2).unwrap(), 22);

        // Touch 1 so 3 becomes least recently used.
        assert_eq!(*cache.get(1).unwrap(), 10);

        cache.insert(4, Arc::new(40));
        assert_eq!(cache.len(), 3);
        assert!(!cache.contains_key(3));
        assert!(cache.contains_key(1));
        assert!(cache.contains_key(2));
        assert!(cache.contains_key(4));
    }

    #[test]
    fn load_frame_file_matches_image_open_for_rgb_rgba_and_gray() {
        let dir = std::env::temp_dir().join(format!("restframe-png-decode-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let rgb_path = dir.join("rgb.png");
        let rgb = image::RgbImage::from_fn(7, 5, |x, y| {
            image::Rgb([(x * 35) as u8, (y * 50) as u8, ((x + y) * 20) as u8])
        });
        rgb.save(&rgb_path).unwrap();

        let rgba_path = dir.join("rgba.png");
        let rgba = image::RgbaImage::from_fn(7, 5, |x, y| {
            image::Rgba([(x * 30) as u8, (y * 45) as u8, 123, (x * 40) as u8])
        });
        rgba.save(&rgba_path).unwrap();

        let gray_path = dir.join("gray.png");
        let gray = image::GrayImage::from_fn(7, 5, |x, y| image::Luma([(x * 25 + y * 30) as u8]));
        gray.save(&gray_path).unwrap();

        for path in [&rgb_path, &rgba_path, &gray_path] {
            let expected = image::open(path).unwrap().to_rgba8();
            let got = VideoSequence::load_frame_file(path).unwrap();
            assert_eq!((got.width, got.height), expected.dimensions(), "{path:?}");
            assert_eq!(got.data, expected.into_raw(), "{path:?}");
        }
        assert!(VideoSequence::load_frame_file(&dir.join("missing.png")).is_none());
        let _ = fs::remove_dir_all(&dir);
    }
}
