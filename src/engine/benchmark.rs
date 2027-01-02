//! Self-contained ~25–30 second hardware benchmark tailored to Restframe workloads.
//!
//! Measures CPU (KLT+BA tracking, Medoid clean-plate build, live composite render,
//! fast-PNG decode, optional FFmpeg H.264 encode), GPU/AI inference (if ML is built
//! and models are installed), Memory (streaming bandwidth and multi-frame bilinear
//! gather), and Disk (synced sequential write, sequential read, and temp-frame I/O
//! matching `VideoSequence`).

use std::fs::{self, File, OpenOptions};
use std::hint::black_box;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{ColorType, ImageEncoder, ImageFormat};
use rayon::prelude::*;

use crate::math::Mat3;
use crate::panogif::{
    CanvasMode, CleanPlate, Diagnostic, LiveCompositeMode, PlateFrame, ProjectedPlan, Projection,
    PANOGIF_BUDGET_CELLS,
};
use crate::photometric::TransferFn;
use crate::priority::configure_background_command;
use crate::progress::Progress;
use crate::solver::{self, CameraPath, TrackSolver};

use super::batch::free_bytes;
use super::leftovers::{self, BENCH};
use super::options::physical_cores;
use super::pipeline::{FrameBuffer, TrackFrame};

const HD_W: u32 = 1920;
const HD_H: u32 = 1080;
const HD_FRAME_COUNT: usize = 16;
const HD_PAN_PX: i32 = 40;
const TRACK_FRAME_COUNT: usize = 30;
const TRACK_W: u32 = 480;
const TRACK_H: u32 = 270;

const PAGE_BYTES: usize = 4096;
const CHUNK_PAGES: usize = 256; // 1 MiB
const CHUNK_BYTES: usize = PAGE_BYTES * CHUNK_PAGES;
const TRACK_FILE_BYTES: usize = 128 * 1024;
const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;

#[repr(C, align(4096))]
#[derive(Clone, Copy)]
struct Page([u8; PAGE_BYTES]);

/// Sector-aligned buffer suitable for both buffered and unbuffered (`FILE_FLAG_NO_BUFFERING`) I/O.
struct AlignedBuf {
    pages: Vec<Page>,
}

impl AlignedBuf {
    fn new(pages: usize) -> Self {
        Self {
            pages: vec![Page([0u8; PAGE_BYTES]); pages],
        }
    }

    fn as_slice(&self) -> &[u8] {
        // SAFETY: `Page` is `#[repr(C, align(4096))]` wrapping `[u8; 4096]` with no padding.
        unsafe {
            std::slice::from_raw_parts(self.pages.as_ptr().cast::<u8>(), self.pages.len() * PAGE_BYTES)
        }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `Page` is `#[repr(C, align(4096))]` wrapping `[u8; 4096]` with no padding.
        unsafe {
            std::slice::from_raw_parts_mut(
                self.pages.as_mut_ptr().cast::<u8>(),
                self.pages.len() * PAGE_BYTES,
            )
        }
    }

    fn fill_incompressible(&mut self, seed: u64) {
        let mut x = if seed == 0 { 0x9e37_79b9_7f4a_7c15 } else { seed };
        for word in self.as_mut_slice().chunks_exact_mut(8) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            word.copy_from_slice(&x.to_le_bytes());
        }
    }
}

struct TempBenchDir(PathBuf);

impl TempBenchDir {
    fn create() -> io::Result<Self> {
        let path = leftovers::temp_path(BENCH, "");
        fs::create_dir_all(&path)?;
        Ok(Self(path))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempBenchDir {
    fn drop(&mut self) {
        let _ = leftovers::delete(&self.0);
    }
}

#[derive(Clone, Copy, Debug)]
struct RamInfo {
    total_bytes: u64,
    available_bytes: u64,
}

#[cfg(windows)]
fn ram_info() -> Option<RamInfo> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    // SAFETY: `status.dw_length` is initialized to the struct size and outlives the call.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    (ok != 0 && status.ull_total_phys > 0).then_some(RamInfo {
        total_bytes: status.ull_total_phys,
        available_bytes: status.ull_avail_phys,
    })
}

#[cfg(target_os = "linux")]
fn ram_info() -> Option<RamInfo> {
    let text = fs::read_to_string("/proc/meminfo").ok()?;
    let parse_kb = |key: &str| {
        text.lines()
            .find_map(|line| line.strip_prefix(key))
            .and_then(|rest| rest.split_whitespace().next())
            .and_then(|num| num.parse::<u64>().ok())
            .map(|kb| kb * 1024)
    };
    let total = parse_kb("MemTotal:")?;
    let available = parse_kb("MemAvailable:").unwrap_or(0);
    Some(RamInfo {
        total_bytes: total,
        available_bytes: available,
    })
}

#[cfg(not(any(windows, target_os = "linux")))]
fn ram_info() -> Option<RamInfo> {
    None
}

fn ffmpeg_version_line() -> Option<String> {
    let mut cmd = Command::new("ffmpeg");
    configure_background_command(&mut cmd);
    let out = cmd.arg("-version").stdin(Stdio::null()).output().ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()
        .map(str::to_string)
}

#[derive(Default)]
struct BenchSummary {
    klt_fps: Option<f64>,
    plate_fps: Option<f64>,
    render_fps: Option<f64>,
    png_decode_fps: Option<f64>,
    h264_fps: Option<f64>,
    ml_detect_ms: Option<f64>,
    ml_match_ms: Option<f64>,
    ml_mask_ms: Option<f64>,
    ml_used_cpu: bool,
    ml_tracking_backend: Option<&'static str>,
    ml_mask_backend: Option<&'static str>,
    mem_gb_s: Option<f64>,
    gather_mtaps_s: Option<f64>,
    disk_write_mb_s: Option<f64>,
    disk_read_mb_s: Option<f64>,
    disk_read_unbuffered: bool,
    temp_free_bytes: Option<u64>,
    ram: Option<RamInfo>,
}

#[derive(Debug, PartialEq)]
struct ClipEstimate {
    total_secs: f64,
    components: Vec<(&'static str, f64)>,
}

fn estimate_clip_klt(s: &BenchSummary) -> Option<ClipEstimate> {
    let frames = 300.0;
    let mut components = Vec::new();
    components.push(("camera tracking (klt-ba)", frames / s.klt_fps?.max(0.01)));
    components.push(("clean plate (medoid)", frames / s.plate_fps?.max(0.01)));
    components.push(("panorama render", frames / s.render_fps?.max(0.01)));
    components.push(("PNG frame decode", frames / s.png_decode_fps?.max(0.01)));
    if let Some(write_mb_s) = s.disk_write_mb_s.filter(|v| *v > 0.1) {
        // ~2 MB per unpacked fast-compressed 1080p frame pair (PNG + PGM).
        components.push(("temp frame writes", (frames * 2.0) / write_mb_s));
    }
    if let Some(h264_fps) = s.h264_fps.filter(|v| *v > 0.01) {
        components.push(("H.264 encode", frames / h264_fps));
    }
    let total_secs = components.iter().map(|(_, t)| *t).sum();
    Some(ClipEstimate {
        total_secs,
        components,
    })
}

fn estimate_clip_ml(s: &BenchSummary) -> Option<ClipEstimate> {
    let (detect_ms, match_ms, mask_ms) = (s.ml_detect_ms?, s.ml_match_ms?, s.ml_mask_ms?);
    let frames = 300.0;
    let mut components = Vec::new();
    // ~34 keyframe pairs for a 300-frame clip (matching engine::timing's stride ~9).
    components.push(("AI tracking (ml-ba)", 34.0 * (detect_ms + match_ms) / 1000.0));
    components.push(("AI masking (MODNet)", frames * mask_ms / 1000.0));
    components.push(("clean plate (base)", frames / s.plate_fps?.max(0.01)));
    components.push(("panorama render", frames / s.render_fps?.max(0.01)));
    components.push(("PNG frame decode", frames / s.png_decode_fps?.max(0.01)));
    if let Some(write_mb_s) = s.disk_write_mb_s.filter(|v| *v > 0.1) {
        components.push(("temp frame writes", (frames * 2.0) / write_mb_s));
    }
    if let Some(h264_fps) = s.h264_fps.filter(|v| *v > 0.01) {
        components.push(("H.264 encode", frames / h264_fps));
    }
    let total_secs = components.iter().map(|(_, t)| *t).sum();
    Some(ClipEstimate {
        total_secs,
        components,
    })
}

fn bottleneck_notes(s: &BenchSummary, est: Option<&ClipEstimate>) -> Vec<String> {
    let mut notes = Vec::new();
    if let Some(est) = est {
        if let Some((name, secs)) = est
            .components
            .iter()
            .copied()
            .max_by(|a, b| a.1.total_cmp(&b.1))
        {
            if est.total_secs > 0.0 {
                let pct = 100.0 * secs / est.total_secs;
                notes.push(format!(
                    "Primary bottleneck on a 1080p clip: {name} (~{secs:.1} s, {pct:.0}% of estimate)."
                ));
            }
        }
    }
    if s.ml_used_cpu {
        notes.push(
            "AI models ran on CPU. Installing a GPU ONNX Runtime (CUDA/DirectML/QNN) or using klt-ba + medoid will be much faster."
                .to_string(),
        );
    }
    if let Some(write_mb_s) = s.disk_write_mb_s {
        if write_mb_s < 150.0 {
            notes.push(format!(
                "Temp drive sequential write is slow ({write_mb_s:.0} MB/s). Set TMP/TMPDIR to an SSD for faster video unpacking."
            ));
        }
    }
    if let Some(free) = s.temp_free_bytes {
        if free < 20 * GIB {
            let gb = free as f64 / GIB as f64;
            notes.push(format!(
                "Temp drive has only {gb:.1} GB free. Long or 4K videos can require tens of GB of unpacked frames."
            ));
        }
    }
    if let Some(ram) = s.ram {
        let total_gb = ram.total_bytes as f64 / GIB as f64;
        let avail_gb = ram.available_bytes as f64 / GIB as f64;
        if ram.total_bytes < 8 * GIB || ram.available_bytes < 4 * GIB {
            notes.push(format!(
                "Memory is tight ({avail_gb:.1} GB available / {total_gb:.1} GB total). Restframe budgets up to 1.5 GB frame cache + 512 MB track cache + 2 GB canvas."
            ));
        }
    }
    notes
}

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

/// Deterministic textured grayscale canvas with crisp multi-scale corners so KLT
/// populates every 8x6 grid cell reliably.
fn make_track_frames(count: usize, w: u32, h: u32) -> Vec<Option<Arc<TrackFrame>>> {
    let cw = (w as usize) + count * 8 + 64;
    let ch = (h as usize) + 64;
    let mut canvas = vec![0u8; cw * ch];
    for y in 0..ch {
        for x in 0..cw {
            let coarse = hash_u32(((x / 24) as u32).wrapping_mul(73856093) ^ ((y / 24) as u32).wrapping_mul(19349663));
            let mid = hash_u32(((x / 8) as u32).wrapping_mul(83492791) ^ ((y / 8) as u32).wrapping_mul(2971215073));
            let fine = hash_u32((x as u32).wrapping_mul(2246822519) ^ (y as u32).wrapping_mul(3266489917));
            let grid = ((x % 24 == 0) || (y % 24 == 0)) as i32 * 50;
            let checker = (((x / 16) ^ (y / 16)) & 1) as i32 * 36;
            let val = 60
                + (coarse & 63) as i32
                + ((mid & 63) as i32 / 2)
                + ((fine & 31) as i32)
                + grid
                + checker;
            canvas[y * cw + x] = val.clamp(0, 255) as u8;
        }
    }

    (0..count)
        .map(|i| {
            let ox = 16 + i * 7;
            let oy = (32.0 + 8.0 * (i as f64 * 0.35).sin()).round() as usize;
            let mut luma = Vec::with_capacity((w * h) as usize);
            for y in 0..h as usize {
                let row = (oy + y) * cw + ox;
                luma.extend_from_slice(&canvas[row..row + w as usize]);
            }
            Some(Arc::new(TrackFrame {
                width: w,
                height: h,
                luma,
                scale: f64::from(HD_W) / f64::from(w),
            }))
        })
        .collect()
}

/// Deterministic 1080p RGBA8 frames panning horizontally across a rich procedural
/// scene, plus a contrasting moving foreground box so Medoid clean-plate work is real.
fn make_hd_frames(count: usize) -> (Vec<Arc<FrameBuffer>>, CameraPath) {
    let w = HD_W as usize;
    let h = HD_H as usize;
    let frames: Vec<Arc<FrameBuffer>> = (0..count)
        .into_par_iter()
        .map(|i| {
            let ox = i as i32 * HD_PAN_PX;
            let fg_x0 = 420 + (i as i32 * 70);
            let fg_y0 = 360;
            let mut data = vec![0u8; w * h * 4];
            for y in 0..h {
                let row = y * w * 4;
                let in_fg_y = (y as i32) >= fg_y0 && (y as i32) < fg_y0 + 320;
                for x in 0..w {
                    let o = row + x * 4;
                    if in_fg_y && (x as i32) >= fg_x0 && (x as i32) < fg_x0 + 220 {
                        let v = (((x + y) & 15) * 4) as u8;
                        data[o] = 215u8.saturating_sub(v);
                        data[o + 1] = 65 + v;
                        data[o + 2] = 45 + (v / 2);
                        data[o + 3] = 255;
                    } else {
                        let wx = x as i32 + ox;
                        let wy = y as i32;
                        let bx = (wx.div_euclid(64)) as u32;
                        let by = (wy.div_euclid(64)) as u32;
                        let tile = hash_u32(bx.wrapping_mul(73856093) ^ by.wrapping_mul(19349663));
                        let edge = ((wx.rem_euclid(64) < 3) || (wy.rem_euclid(64) < 3)) as u8 * 38;
                        let grad = ((wy * 90) / HD_H as i32) as u8;
                        let grain = hash_u32(
                            (wx as u32).wrapping_mul(2246822519)
                                ^ (wy as u32).wrapping_mul(3266489917),
                        );
                        let r = ((tile & 0x7f) as u8)
                            .saturating_add(grad / 2)
                            .saturating_add(edge)
                            .saturating_add((grain & 31) as u8);
                        let g = (((tile >> 7) & 0x7f) as u8)
                            .saturating_add(grad)
                            .saturating_add(edge)
                            .saturating_add(((grain >> 5) & 31) as u8);
                        let b = (((tile >> 14) & 0x7f) as u8)
                            .saturating_add(80u8.saturating_sub(grad / 2))
                            .saturating_add(edge)
                            .saturating_add(((grain >> 10) & 31) as u8);
                        data[o] = r;
                        data[o + 1] = g;
                        data[o + 2] = b;
                        data[o + 3] = 255;
                    }
                }
            }
            Arc::new(FrameBuffer::from_rgba8_vec(HD_W, HD_H, data))
        })
        .collect();

    let to_anchor = (0..count)
        .map(|i| Some(Mat3::translation(f64::from(i as i32 * HD_PAN_PX), 0.0)))
        .collect();
    let path = CameraPath::from_affine(to_anchor, (w, h));
    (frames, path)
}

fn flush() {
    let _ = io::stdout().flush();
}

fn run_disk_bench(
    dir: &Path,
    free: Option<u64>,
    max_seq_bytes: u64,
    frame_pairs: usize,
    cancel: &AtomicBool,
) -> Option<(f64, f64, bool, f64, f64, f64, f64)> {
    // Returns: (seq_write_mb_s, seq_read_mb_s, unbuffered, temp_write_files_s, temp_write_mb_s, temp_read_mb_s, cleanup_ms)
    let mut chunk = AlignedBuf::new(CHUNK_PAGES);
    chunk.fill_incompressible(0x517c_c1b7_2722_0a95);
    let data = chunk.as_slice();

    // Sequential write (synced)
    let seq_path = dir.join("seq.bin");
    let min_bytes = (64 * MIB).min(max_seq_bytes);
    let cap_bytes = free
        .map(|f| (f / 8).max(CHUNK_BYTES as u64))
        .unwrap_or(max_seq_bytes)
        .min(max_seq_bytes);
    let t_write = Instant::now();
    let mut written = 0u64;
    let write_budget = Duration::from_secs_f64(1.5);
    {
        let mut f = File::create(&seq_path).ok()?;
        while written < cap_bytes {
            if written >= min_bytes
                && (cancel.load(Ordering::Relaxed) || t_write.elapsed() >= write_budget)
            {
                break;
            }
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            f.write_all(data).ok()?;
            written += CHUNK_BYTES as u64;
        }
        f.sync_all().ok()?;
    }
    let write_secs = t_write.elapsed().as_secs_f64().max(1e-6);
    let seq_write_mb_s = (written as f64 / write_secs) / 1e6;

    // Sequential read (try unbuffered on Windows for realistic cold-read numbers)
    let mut rbuf = AlignedBuf::new(CHUNK_PAGES);
    let (seq_read_mb_s, unbuffered) = read_seq_file(&seq_path, &mut rbuf, written, cancel);
    let _ = fs::remove_file(&seq_path);

    if cancel.load(Ordering::Relaxed) {
        return None;
    }

    // Temp-frame file I/O matching VideoSequence (`frame_*.png` + `track_*.pgm`).
    let frames_dir = dir.join("frames");
    fs::create_dir_all(&frames_dir).ok()?;
    let track_slice = &data[..TRACK_FILE_BYTES];
    let t_fw = Instant::now();
    let mut pairs_written = 0usize;
    let fw_budget = Duration::from_secs_f64(1.8);
    let mut last_file = None;
    for i in 1..=frame_pairs {
        if pairs_written >= 16.min(frame_pairs)
            && (cancel.load(Ordering::Relaxed) || t_fw.elapsed() >= fw_budget)
        {
            break;
        }
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let png = frames_dir.join(format!("frame_{i:06}.png"));
        let pgm = frames_dir.join(format!("track_{i:06}.pgm"));
        let mut f_png = File::create(&png).ok()?;
        f_png.write_all(data).ok()?;
        let mut f_pgm = File::create(&pgm).ok()?;
        f_pgm.write_all(track_slice).ok()?;
        last_file = Some(f_png);
        pairs_written += 1;
    }
    if let Some(f) = last_file {
        let _ = f.sync_all();
    }
    let fw_secs = t_fw.elapsed().as_secs_f64().max(1e-6);
    let total_temp_bytes = pairs_written as u64 * (CHUNK_BYTES as u64 + TRACK_FILE_BYTES as u64);
    let temp_write_files_s = (pairs_written as f64 * 2.0) / fw_secs;
    let temp_write_mb_s = (total_temp_bytes as f64 / fw_secs) / 1e6;

    // Parallel read back of frame_*.png files (note: typically OS-cached after write).
    let png_paths: Vec<PathBuf> = (1..=pairs_written)
        .map(|i| frames_dir.join(format!("frame_{i:06}.png")))
        .collect();
    let t_fr = Instant::now();
    let bytes_read: u64 = png_paths
        .par_iter()
        .map(|p| fs::read(p).map(|b| black_box(b.len()) as u64).unwrap_or(0))
        .sum();
    let fr_secs = t_fr.elapsed().as_secs_f64().max(1e-6);
    let temp_read_mb_s = (bytes_read as f64 / fr_secs) / 1e6;

    let t_clean = Instant::now();
    let _ = leftovers::delete(&frames_dir);
    let cleanup_ms = t_clean.elapsed().as_secs_f64() * 1e3;

    Some((
        seq_write_mb_s,
        seq_read_mb_s,
        unbuffered,
        temp_write_files_s,
        temp_write_mb_s,
        temp_read_mb_s,
        cleanup_ms,
    ))
}

fn read_seq_file(path: &Path, buf: &mut AlignedBuf, file_bytes: u64, cancel: &AtomicBool) -> (f64, bool) {
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
        if let Ok(mut f) = OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_NO_BUFFERING)
            .open(path)
        {
            if let Some(mb_s) = timed_seq_read(&mut f, path, buf, file_bytes, true, cancel) {
                return (mb_s, true);
            }
        }
    }
    if let Ok(mut f) = File::open(path) {
        if let Some(mb_s) = timed_seq_read(&mut f, path, buf, file_bytes, false, cancel) {
            return (mb_s, false);
        }
    }
    (0.0, false)
}

fn timed_seq_read(
    first: &mut File,
    path: &Path,
    buf: &mut AlignedBuf,
    expected_bytes: u64,
    unbuffered: bool,
    cancel: &AtomicBool,
) -> Option<f64> {
    let raw = buf.as_mut_slice();
    let budget = Duration::from_secs_f64(1.5);
    let start = Instant::now();
    let mut total = 0u64;
    let mut passes = 0usize;
    while passes < 8 {
        if passes >= 1 && (cancel.load(Ordering::Relaxed) || start.elapsed() >= budget) {
            break;
        }
        let mut handle;
        let reader: &mut File = if passes == 0 {
            first
        } else {
            let mut opts = OpenOptions::new();
            opts.read(true);
            #[cfg(windows)]
            if unbuffered {
                use std::os::windows::fs::OpenOptionsExt;
                opts.custom_flags(0x2000_0000);
            }
            handle = opts.open(path).ok()?;
            &mut handle
        };
        #[cfg(not(windows))]
        let _ = unbuffered;

        let mut pass_bytes = 0u64;
        loop {
            match reader.read(raw) {
                Ok(0) => break,
                Ok(n) => {
                    black_box(raw[0]);
                    pass_bytes += n as u64;
                    total += n as u64;
                }
                Err(_) => return None,
            }
        }
        if pass_bytes == 0 && expected_bytes > 0 {
            return None;
        }
        passes += 1;
    }
    let secs = start.elapsed().as_secs_f64().max(1e-6);
    Some((total as f64 / secs) / 1e6)
}

fn run_h264_bench(
    dir: &Path,
    hd_frames: &[Arc<FrameBuffer>],
    cancel: &AtomicBool,
) -> Option<(f64, usize)> {
    let out_path = dir.join("bench_h264.mp4");
    let mut cmd = Command::new("ffmpeg");
    configure_background_command(&mut cmd);
    let mut child = cmd
        .args([
            "-y",
            "-nostats",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            &format!("{HD_W}x{HD_H}"),
            "-framerate",
            "30",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(&out_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;

    let mut stdin = child.stdin.take()?;
    let start = Instant::now();
    let budget = Duration::from_secs_f64(2.0);
    let mut sent = 0usize;
    for i in 0..180 {
        if sent >= 24 && (cancel.load(Ordering::Relaxed) || start.elapsed() >= budget) {
            break;
        }
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let frame = &hd_frames[i % hd_frames.len()];
        if stdin.write_all(frame.as_rgba8()).is_err() {
            break;
        }
        sent += 1;
    }
    drop(stdin);
    let status = child.wait().ok()?;
    let secs = start.elapsed().as_secs_f64().max(1e-6);
    let _ = fs::remove_file(&out_path);
    if !status.success() || sent == 0 {
        return None;
    }
    Some((sent as f64 / secs, sent))
}

/// Run the full Restframe system benchmark (~25–30 seconds).
/// Returns `false` if cancelled before completion.
pub fn run(cancel: &AtomicBool) -> bool {
    let total_start = Instant::now();
    let mut summary = BenchSummary::default();
    let temp_dir = std::env::temp_dir();
    let temp_free = free_bytes(&temp_dir);
    let ram = ram_info();
    let ffmpeg = ffmpeg_version_line();
    summary.temp_free_bytes = temp_free;
    summary.ram = ram;

    let logical = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let physical = physical_cores();
    let workers = rayon::current_num_threads();

    println!("Restframe System Benchmark");
    if cfg!(debug_assertions) {
        println!("Note: debug build detected; run with --release for accurate numbers.");
    }
    println!();
    println!("System");
    println!(
        "  OS / Arch       {} / {}",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    println!("  CPU cores       {physical} physical, {logical} logical ({workers} rayon workers)");
    match ram {
        Some(r) => println!(
            "  RAM             {:.1} GB total, {:.1} GB available",
            r.total_bytes as f64 / GIB as f64,
            r.available_bytes as f64 / GIB as f64
        ),
        None => println!("  RAM             unavailable"),
    }
    match temp_free {
        Some(free) => println!(
            "  Temp dir        {} ({:.1} GB free)",
            temp_dir.display(),
            free as f64 / GIB as f64
        ),
        None => println!("  Temp dir        {}", temp_dir.display()),
    }
    match &ffmpeg {
        Some(ver) => println!("  FFmpeg          {ver}"),
        None => println!("  FFmpeg          not found on PATH"),
    }
    flush();

    let bench_dir = TempBenchDir::create();

    // --- Section 1: CPU ---
    println!("\nCPU");
    flush();

    // 1. KLT + rotation BA tracking
    let track_frames = make_track_frames(TRACK_FRAME_COUNT, TRACK_W, TRACK_H);
    let klt_budget = Duration::from_secs_f64(2.5);
    let klt_start = Instant::now();
    let (mut klt_runs, mut klt_placed) = (0usize, 0usize);
    let is_cancelled = || cancel.load(Ordering::Relaxed);
    while klt_runs < 100 {
        if klt_runs >= 1 && (is_cancelled() || klt_start.elapsed() >= klt_budget) {
            break;
        }
        if is_cancelled() {
            return false;
        }
        if let Some(path) = solver::solve_camera_path(
            &track_frames,
            (HD_W as usize, HD_H as usize),
            TrackSolver::KltRotationBa,
            None,
            &is_cancelled,
            &Progress::new(Vec::new()),
        ) {
            klt_placed = path.to_anchor.iter().filter(|p| p.is_some()).count();
            klt_runs += 1;
        } else {
            break;
        }
    }
    if klt_runs > 0 {
        let secs = klt_start.elapsed().as_secs_f64().max(1e-6);
        let frames_done = (klt_runs * TRACK_FRAME_COUNT) as f64;
        let fps = frames_done / secs;
        summary.klt_fps = Some(fps);
        println!(
            "  Track (klt-ba, {TRACK_W}x{TRACK_H})    {fps:7.1} frames/s  ({:5.2} ms/frame, {klt_placed}/{TRACK_FRAME_COUNT} placed)",
            1e3 / fps
        );
    } else if is_cancelled() {
        return false;
    } else {
        println!("  Track (klt-ba, {TRACK_W}x{TRACK_H})    failed to converge");
    }
    flush();

    // Generate shared 1080p synthetic sequence once for CPU & Memory tests.
    let (hd_frames, hd_path) = make_hd_frames(HD_FRAME_COUNT);
    if is_cancelled() {
        return false;
    }

    // 2. Clean-plate build (1080p Medoid)
    let mut built_plate = None;
    if let Some(plan) = ProjectedPlan::new(
        &hd_path,
        hd_frames[0].rect(),
        Projection::Planar,
        PANOGIF_BUDGET_CELLS,
    ) {
        let plate_budget = Duration::from_secs_f64(2.0);
        let plate_start = Instant::now();
        let mut runs = 0usize;
        while runs < 100 {
            if runs >= 1 && (is_cancelled() || plate_start.elapsed() >= plate_budget) {
                break;
            }
            if is_cancelled() {
                return false;
            }
            let res: Result<Option<CleanPlate>, std::convert::Infallible> =
                CleanPlate::build_cancellable(
                    plan.clone(),
                    &hd_path,
                    CanvasMode::Medoid,
                    Some(TransferFn::Srgb),
                    &is_cancelled,
                    &mut |_, _| {},
                    |i| {
                        Ok(Some(PlateFrame {
                            pixels: Arc::clone(&hd_frames[i]),
                            matte: None,
                        }))
                    },
                );
            match res {
                Ok(Some(plate)) => {
                    built_plate = Some(plate);
                    runs += 1;
                }
                _ => break,
            }
        }
        if runs > 0 {
            let secs = plate_start.elapsed().as_secs_f64().max(1e-6);
            let fps = (runs * HD_FRAME_COUNT) as f64 / secs;
            summary.plate_fps = Some(fps);
            println!(
                "  Clean plate (medoid, 1080p) {fps:6.1} frames/s  ({:5.1} ms/frame)",
                1e3 / fps
            );
        }
    }
    flush();

    // 3. Panorama composite render
    if let Some(plate) = built_plate.take() {
        let (pw, ph) = (plate.plan.w, plate.plan.h);
        let mut out_fb = FrameBuffer::new(pw as u32, ph as u32);
        let render_budget = Duration::from_secs_f64(1.5);
        let render_start = Instant::now();
        let mut runs = 0usize;
        let last = HD_FRAME_COUNT - 1;
        while runs < 2000 {
            if runs >= 5 && (is_cancelled() || render_start.elapsed() >= render_budget) {
                break;
            }
            if is_cancelled() {
                return false;
            }
            let idx = runs % HD_FRAME_COUNT;
            let writer = out_fb.writer();
            plate.render(
                &writer,
                idx,
                last,
                Some(&hd_frames[idx].view()),
                &hd_path,
                LiveCompositeMode::FeatheredBox,
                Diagnostic::None,
                [0.0, 0.0, 0.0, 1.0],
                1.0,
            );
            runs += 1;
        }
        if runs > 0 {
            let secs = render_start.elapsed().as_secs_f64().max(1e-6);
            let fps = runs as f64 / secs;
            let mp_s = fps * (pw as f64 * ph as f64) / 1e6;
            summary.render_fps = Some(fps);
            println!(
                "  Render ({pw}x{ph})          {fps:6.1} frames/s  ({mp_s:6.1} MP/s)"
            );
        }
    }
    flush();

    // 4. 1080p PNG decode (fast-compressed like FFmpeg -compression_level 1)
    let png_buffers: Vec<Vec<u8>> = hd_frames
        .iter()
        .take(8)
        .par_bridge()
        .filter_map(|fb| {
            let mut buf = Vec::new();
            let enc = PngEncoder::new_with_quality(&mut buf, CompressionType::Fast, FilterType::Sub);
            enc.write_image(fb.as_rgba8(), HD_W, HD_H, ColorType::Rgba8.into())
                .ok()?;
            Some(buf)
        })
        .collect();
    if !png_buffers.is_empty() && !is_cancelled() {
        let avg_mb = png_buffers.iter().map(|b| b.len() as f64).sum::<f64>()
            / (png_buffers.len() as f64 * 1e6);
        let dec_budget = Duration::from_secs_f64(1.5);
        let dec_start = Instant::now();
        let mut batches = 0usize;
        while batches < 500 {
            if batches >= 1 && (is_cancelled() || dec_start.elapsed() >= dec_budget) {
                break;
            }
            if is_cancelled() {
                return false;
            }
            let decoded: usize = png_buffers
                .par_iter()
                .filter_map(|b| image::load_from_memory_with_format(b, ImageFormat::Png).ok())
                .map(|img| black_box(img.as_bytes().len()))
                .sum();
            black_box(decoded);
            batches += 1;
        }
        let secs = dec_start.elapsed().as_secs_f64().max(1e-6);
        let fps = (batches * png_buffers.len()) as f64 / secs;
        summary.png_decode_fps = Some(fps);
        println!(
            "  PNG decode (1080p, fast)    {fps:6.1} frames/s  (avg {avg_mb:.2} MB/frame)"
        );
    }
    flush();

    // 5. Optional FFmpeg H.264 encode
    if ffmpeg.is_some() && !is_cancelled() {
        if let Ok(ref dir) = bench_dir {
            match run_h264_bench(dir.path(), &hd_frames, cancel) {
                Some((fps, sent)) => {
                    summary.h264_fps = Some(fps);
                    println!(
                        "  H.264 encode (1080p, med)   {fps:6.1} frames/s  ({:.2}x realtime @ 30fps, {sent}f)",
                        fps / 30.0
                    );
                }
                None => println!("  H.264 encode (1080p, med)   failed"),
            }
        }
    } else if ffmpeg.is_none() {
        println!("  H.264 encode (1080p)        FFmpeg not found on PATH (skipped)");
    }
    flush();

    // --- Section 2: GPU / AI Inference ---
    println!("\nGPU / AI Inference");
    flush();
    #[cfg(feature = "ml")]
    {
        if is_cancelled() {
            return false;
        }
        let ml = crate::solver::ml::benchmark(cancel);
        for note in &ml.notes {
            println!("  Note: {note}");
        }
        if let Some(err) = ml.runtime_error {
            println!("  ONNX Runtime unavailable: {err}");
            println!("  Run \"restframe-cli --ml-download\" to install AI models and ONNX Runtime.");
        } else if ml.tracking.is_none() && ml.masking.is_none() {
            println!("  No AI models installed.");
            println!("  Run \"restframe-cli --ml-download\" to install AI models and ONNX Runtime.");
        } else {
            match ml.tracking {
                Some(Ok(t)) => {
                    summary.ml_detect_ms = Some(t.detect_ms);
                    summary.ml_match_ms = Some(t.match_ms);
                    summary.ml_used_cpu |= t.is_cpu;
                    summary.ml_tracking_backend = Some(t.backend);
                    let pairs_s = 1e3 / (t.detect_ms + t.match_ms).max(0.01);
                    println!(
                        "  Track ({}, {})",
                        t.model, t.backend
                    );
                    println!(
                        "    {:5.1} ms detect + {:5.1} ms match  ({pairs_s:.1} pairs/s, {} matches, {:.0} ms open)",
                        t.detect_ms, t.match_ms, t.matches, t.open_ms
                    );
                }
                Some(Err(err)) => println!("  Track (ML)                  failed: {err}"),
                None => println!("  Track (ML)                  not installed"),
            }
            match ml.masking {
                Some(Ok(m)) => {
                    summary.ml_mask_ms = Some(m.mask_ms);
                    summary.ml_used_cpu |= m.is_cpu;
                    summary.ml_mask_backend = Some(m.backend);
                    let fps = 1e3 / m.mask_ms.max(0.01);
                    println!(
                        "  Mask (modnet.onnx, {})",
                        m.backend
                    );
                    println!(
                        "    {:5.1} ms/frame  ({fps:.1} frames/s, {:.0} ms load+compile)",
                        m.mask_ms, m.open_ms
                    );
                }
                Some(Err(err)) => println!("  Mask (modnet.onnx)          failed: {err}"),
                None => println!("  Mask (modnet.onnx)          not installed"),
            }
        }
    }
    #[cfg(not(feature = "ml"))]
    {
        println!("  ML feature is disabled in this build (skipped)");
    }
    flush();

    if is_cancelled() {
        return false;
    }

    // --- Section 3: Memory ---
    println!("\nMemory");
    println!("  Budgets         1.5 GB frame cache, 512 MB track cache, up to 2 GB canvas");
    flush();

    // 1. Sustained streaming bandwidth (256 MiB working set)
    {
        const STREAM_BYTES: usize = 128 * 1024 * 1024;
        let src = vec![0x5au8; STREAM_BYTES];
        let mut dst = vec![0u8; STREAM_BYTES];
        let bw_budget = Duration::from_secs_f64(2.0);
        let bw_start = Instant::now();
        let mut passes = 0usize;
        while passes < 2000 {
            if passes >= 3 && (is_cancelled() || bw_start.elapsed() >= bw_budget) {
                break;
            }
            if is_cancelled() {
                return false;
            }
            dst.par_chunks_mut(CHUNK_BYTES)
                .zip(src.par_chunks(CHUNK_BYTES))
                .for_each(|(d, s)| d.copy_from_slice(s));
            black_box(dst[passes & (STREAM_BYTES - 1)]);
            passes += 1;
        }
        let secs = bw_start.elapsed().as_secs_f64().max(1e-6);
        let gb_s = (passes as f64 * 2.0 * STREAM_BYTES as f64) / secs / 1e9;
        summary.mem_gb_s = Some(gb_s);
        println!("  Streaming copy (256 MiB)    {gb_s:6.1} GB/s  ({passes} passes)");
    }
    flush();

    // 2. Multi-frame bilinear gather across 16 x 1080p frames (~127 MiB)
    {
        let mut out = FrameBuffer::new(HD_W, HD_H);
        let views: Vec<_> = hd_frames.iter().map(|f| f.view()).collect();
        let (w, h) = (HD_W as usize, HD_H as usize);
        let gather_budget = Duration::from_secs_f64(2.0);
        let gather_start = Instant::now();
        let mut passes = 0usize;
        while passes < 2000 {
            if passes >= 2 && (is_cancelled() || gather_start.elapsed() >= gather_budget) {
                break;
            }
            if is_cancelled() {
                return false;
            }
            let shift = (passes as f64 * 0.13) % 4.0;
            out.data
                .par_chunks_mut(w * 4)
                .enumerate()
                .for_each(|(y, row)| {
                    let sy = (y as f64 + 0.35 + shift * 0.25).clamp(1.0, (h - 2) as f64);
                    let row_tile = y / 16 + passes;
                    for x in 0..w {
                        let sx = (x as f64 + 0.45 + shift * 0.35).clamp(1.0, (w - 2) as f64);
                        let base = (x / 16 + row_tile) & 15;
                        let mut acc = [0.0f32; 4];
                        for k in 0..4 {
                            let c = views[(base + k) & 15].sample_bilinear(sx, sy);
                            acc[0] += c[0];
                            acc[1] += c[1];
                            acc[2] += c[2];
                            acc[3] += c[3];
                        }
                        let o = x * 4;
                        row[o] = (acc[0] * 63.75) as u8;
                        row[o + 1] = (acc[1] * 63.75) as u8;
                        row[o + 2] = (acc[2] * 63.75) as u8;
                        row[o + 3] = (acc[3] * 63.75) as u8;
                    }
                });
            black_box(out.data[passes & 63]);
            passes += 1;
        }
        let secs = gather_start.elapsed().as_secs_f64().max(1e-6);
        let fps = passes as f64 / secs;
        let mtaps_s = fps * (w as f64 * h as f64 * 4.0) / 1e6;
        summary.gather_mtaps_s = Some(mtaps_s);
        println!(
            "  Bilinear gather (16x1080p)  {mtaps_s:6.1} M taps/s  ({fps:.1} frames/s)"
        );
    }
    flush();

    if is_cancelled() {
        return false;
    }

    // --- Section 4: Disk ---
    println!("\nDisk ({})", temp_dir.display());
    flush();
    if temp_free.is_some_and(|free| free < 512 * MIB) {
        println!("  Skipped: less than 512 MiB free on temp drive.");
    } else if let Ok(dir) = bench_dir {
        match run_disk_bench(dir.path(), temp_free, 1024 * MIB, 64, cancel) {
            Some((
                seq_write_mb_s,
                seq_read_mb_s,
                unbuffered,
                temp_write_files_s,
                temp_write_mb_s,
                temp_read_mb_s,
                cleanup_ms,
            )) => {
                summary.disk_write_mb_s = Some(seq_write_mb_s);
                summary.disk_read_mb_s = Some(seq_read_mb_s);
                summary.disk_read_unbuffered = unbuffered;
                let read_label = if unbuffered {
                    "unbuffered"
                } else {
                    "OS-cached"
                };
                println!("  Sequential write (synced)   {seq_write_mb_s:6.0} MB/s");
                println!("  Sequential read ({read_label:<10}) {seq_read_mb_s:6.0} MB/s");
                println!(
                    "  Temp-frame write (PNG+PGM)  {temp_write_files_s:6.0} files/s  ({temp_write_mb_s:.0} MB/s)"
                );
                println!("  Temp-frame read (OS-cached) {temp_read_mb_s:6.0} MB/s");
                println!("  Temp-frame cleanup          {cleanup_ms:6.1} ms");
            }
            None if is_cancelled() => return false,
            None => println!("  Disk benchmark failed (I/O error in temp dir)."),
        }
    } else {
        println!("  Disk benchmark skipped: could not create temp directory.");
    }
    flush();

    // --- Section 5: Summary ---
    let elapsed = total_start.elapsed().as_secs_f64();
    println!("\nRestframe Summary (completed in {elapsed:.1} s)");
    let klt_est = estimate_clip_klt(&summary);
    let ml_est = estimate_clip_ml(&summary);
    if let Some(ref est) = klt_est {
        let h264_note = if summary.h264_fps.is_some() {
            ""
        } else {
            ", excl. H.264 encode"
        };
        println!(
            "  Est. 10s 1080p/30fps clip (klt-ba + medoid -> MP4): ~{:.1} s{h264_note}",
            est.total_secs
        );
    }
    if let Some(ref est) = ml_est {
        let h264_note = if summary.h264_fps.is_some() {
            ""
        } else {
            ", excl. H.264 encode"
        };
        let track_be = summary.ml_tracking_backend.unwrap_or("ML");
        let mask_be = summary.ml_mask_backend.unwrap_or("ML");
        println!(
            "  Est. 10s 1080p/30fps clip (ml-ba [{track_be}] + ml [{mask_be}] -> MP4): ~{:.1} s{h264_note}",
            est.total_secs
        );
    }
    let primary_est = ml_est.as_ref().or(klt_est.as_ref());
    for note in bottleneck_notes(&summary, primary_est) {
        println!("  - {note}");
    }
    println!("  (Estimates are rough projections from synthetic 1080p workloads; real footage varies.)");
    flush();
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_track_frames_solve_with_klt_ba() {
        let frames = make_track_frames(TRACK_FRAME_COUNT, TRACK_W, TRACK_H);
        let path = solver::solve_camera_path(
            &frames,
            (HD_W as usize, HD_H as usize),
            TrackSolver::KltRotationBa,
            None,
            &|| false,
            &Progress::new(Vec::new()),
        )
        .expect("synthetic frames should solve with KLT+BA");
        let placed = path.to_anchor.iter().filter(|p| p.is_some()).count();
        assert!(
            placed >= TRACK_FRAME_COUNT * 4 / 5,
            "expected most frames placed, got {placed}/{TRACK_FRAME_COUNT}"
        );
    }

    #[test]
    fn aligned_buffer_is_page_aligned_and_incompressible() {
        let mut buf = AlignedBuf::new(4);
        assert_eq!(buf.as_slice().as_ptr() as usize % PAGE_BYTES, 0);
        assert_eq!(buf.as_slice().len(), 4 * PAGE_BYTES);
        buf.fill_incompressible(42);
        let first = &buf.as_slice()[..64];
        let second = &buf.as_slice()[64..128];
        assert_ne!(first, second);
        assert!(first.iter().any(|&b| b != 0));
    }

    #[test]
    fn disk_benchmark_cleans_up_temp_dir() {
        let cancel = AtomicBool::new(false);
        let created_path = {
            let dir = TempBenchDir::create().expect("create temp bench dir");
            let path = dir.path().to_path_buf();
            let res = run_disk_bench(&path, None, 4 * MIB, 4, &cancel);
            assert!(res.is_some(), "small disk benchmark should succeed");
            assert!(!path.join("seq.bin").exists());
            assert!(!path.join("frames").exists());
            path
        };
        assert!(!created_path.exists(), "temp bench dir should be deleted on drop");
    }

    #[test]
    fn estimate_and_bottleneck_notes_flag_constraints() {
        let s = BenchSummary {
            klt_fps: Some(100.0),
            plate_fps: Some(20.0),
            render_fps: Some(30.0),
            png_decode_fps: Some(60.0),
            h264_fps: Some(30.0),
            ml_detect_ms: Some(120.0),
            ml_match_ms: Some(200.0),
            ml_mask_ms: Some(80.0),
            ml_used_cpu: true,
            disk_write_mb_s: Some(80.0),
            temp_free_bytes: Some(5 * GIB),
            ram: Some(RamInfo {
                total_bytes: 6 * GIB,
                available_bytes: 2 * GIB,
            }),
            ..BenchSummary::default()
        };
        let klt_est = estimate_clip_klt(&s).expect("klt estimate");
        assert!(klt_est.total_secs > 40.0);
        let ml_est = estimate_clip_ml(&s).expect("ml estimate");
        assert!(ml_est.total_secs > 60.0);
        let notes = bottleneck_notes(&s, Some(&ml_est));
        assert!(notes.iter().any(|n| n.contains("Primary bottleneck")));
        assert!(notes.iter().any(|n| n.contains("CPU")));
        assert!(notes.iter().any(|n| n.contains("SSD")));
        assert!(notes.iter().any(|n| n.contains("free")));
        assert!(notes.iter().any(|n| n.contains("Memory is tight")));
    }
}
