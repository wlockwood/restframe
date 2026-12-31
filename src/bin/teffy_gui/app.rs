use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crossbeam_channel::{Receiver, Sender};
use eframe::egui;
use rayon::prelude::*;

use teffy::engine::export::{start_export, ExportConfig, ExportFormat, ExportHandle, ExportProgress};
use teffy::engine::pipeline::{render_frame_cancellable, FrameBuffer, GuiParams, PanogifStats, PipelineScratch};
use teffy::tracking::TrackModel;
use teffy::engine::sequence::{ImageSequence, MediaSequence};
use teffy::engine::video::VideoSequence;
use teffy::params::{DebugView, FallbackFill, MotionMode, TransformMode};

/// Shortest gap between two audio restarts while scrubbing.
const AUDIO_SEEK_COALESCE: std::time::Duration = std::time::Duration::from_millis(120);

/// Hard RAM ceiling for the GUI preview cache (1.5 GB).
const RENDER_CACHE_BUDGET_BYTES: usize = 1_500_000_000;

/// Maximum width or height for GUI preview textures and cached preview images.
/// Full-resolution exports bypass this completely.
const MAX_PREVIEW_DIM: usize = 8192;

type CacheKey = (bool, DebugView, usize);

/// Compact 8-bit RGBA preview image stored in the GUI cache instead of a full
/// `f32` `FrameBuffer` (4× smaller, and never pins `VideoSequence` frames).
#[derive(Clone)]
struct CachedImage {
    width: usize,
    height: usize,
    rgba8: Arc<[u8]>,
}

impl CachedImage {
    fn byte_len(&self) -> usize {
        self.rgba8.len()
    }

    fn from_framebuffer(fb: &FrameBuffer, max_dim: usize) -> Self {
        let src_w = fb.width as usize;
        let src_h = fb.height as usize;
        if src_w == 0 || src_h == 0 {
            return Self {
                width: 0,
                height: 0,
                rgba8: Arc::from([]),
            };
        }
        if src_w <= max_dim && src_h <= max_dim {
            return Self {
                width: src_w,
                height: src_h,
                rgba8: Arc::from(fb.as_rgba8()),
            };
        }

        let scale = (max_dim as f64 / src_w as f64).min(max_dim as f64 / src_h as f64);
        let dst_w = ((src_w as f64 * scale).round() as usize).clamp(1, max_dim);
        let dst_h = ((src_h as f64 * scale).round() as usize).clamp(1, max_dim);

        let mut out = vec![0u8; dst_w * dst_h * 4];
        let src = &fb.data;
        out.par_chunks_mut(dst_w * 4)
            .enumerate()
            .for_each(|(dy, row)| {
                let sy = ((dy as f64 + 0.5) * src_h as f64 / dst_h as f64 - 0.5)
                    .clamp(0.0, (src_h - 1) as f64);
                let y0 = sy.floor() as usize;
                let y1 = (y0 + 1).min(src_h - 1);
                let wy = (sy - y0 as f64) as f32;
                let iwy = 1.0 - wy;

                for dx in 0..dst_w {
                    let sx = ((dx as f64 + 0.5) * src_w as f64 / dst_w as f64 - 0.5)
                        .clamp(0.0, (src_w - 1) as f64);
                    let x0 = sx.floor() as usize;
                    let x1 = (x0 + 1).min(src_w - 1);
                    let wx = (sx - x0 as f64) as f32;
                    let iwx = 1.0 - wx;

                    let o00 = (y0 * src_w + x0) * 4;
                    let o10 = (y0 * src_w + x1) * 4;
                    let o01 = (y1 * src_w + x0) * 4;
                    let o11 = (y1 * src_w + x1) * 4;

                    let w00 = iwx * iwy;
                    let w10 = wx * iwy;
                    let w01 = iwx * wy;
                    let w11 = wx * wy;

                    let out_o = dx * 4;
                    for c in 0..4 {
                        let v = src[o00 + c] as f32 * w00
                            + src[o10 + c] as f32 * w10
                            + src[o01 + c] as f32 * w01
                            + src[o11 + c] as f32 * w11;
                        row[out_o + c] = (v + 0.5).clamp(0.0, 255.0) as u8;
                    }
                }
            });

        Self {
            width: dst_w,
            height: dst_h,
            rgba8: Arc::from(out),
        }
    }
}

#[derive(Clone)]
struct CachedRenderEntry {
    output: CachedImage,
    original: Option<CachedImage>,
    panogif_stats: Option<PanogifStats>,
    render_time_ms: f32,
}

impl CachedRenderEntry {
    fn byte_len(&self) -> usize {
        self.output.byte_len() + self.original.as_ref().map_or(0, CachedImage::byte_len)
    }
}

/// Byte-budgeted LRU cache for rendered preview frames.
struct RenderCache {
    entries: HashMap<CacheKey, CachedRenderEntry>,
    lru: VecDeque<CacheKey>,
    total_bytes: usize,
    budget_bytes: usize,
}

impl RenderCache {
    fn new(budget_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            lru: VecDeque::new(),
            total_bytes: 0,
            budget_bytes: budget_bytes.max(1),
        }
    }

    fn get_and_touch(&mut self, key: &CacheKey) -> Option<&CachedRenderEntry> {
        if !self.entries.contains_key(key) {
            return None;
        }
        self.touch(*key);
        self.entries.get(key)
    }

    fn contains_key(&self, key: &CacheKey) -> bool {
        self.entries.contains_key(key)
    }

    fn count_for_view(&self, panogif: bool, debug: DebugView) -> usize {
        self.entries
            .keys()
            .filter(|(pano, view, _)| *pano == panogif && *view == debug)
            .count()
    }

    fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.lru.clear();
        self.total_bytes = 0;
    }

    fn would_exceed_budget(&self, incoming_bytes: usize) -> bool {
        self.total_bytes.saturating_add(incoming_bytes) > self.budget_bytes && !self.entries.is_empty()
    }

    fn estimated_entry_bytes(&self, panogif: bool, debug: DebugView) -> usize {
        self.entries
            .iter()
            .find(|((p, d, _), _)| *p == panogif && *d == debug)
            .map_or(0, |(_, entry)| entry.byte_len())
    }

    fn touch(&mut self, key: CacheKey) {
        if let Some(pos) = self.lru.iter().position(|k| *k == key) {
            self.lru.remove(pos);
        }
        self.lru.push_back(key);
    }

    /// Insert `entry` and evict least-recently-used entries until within budget.
    /// Returns `true` if any entry from the same `(panogif, debug)` view was evicted.
    fn insert(
        &mut self,
        key: CacheKey,
        entry: CachedRenderEntry,
        protected_key: Option<CacheKey>,
    ) -> bool {
        if let Some(prev) = self.entries.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(prev.byte_len());
            if let Some(pos) = self.lru.iter().position(|k| *k == key) {
                self.lru.remove(pos);
            }
        }

        self.total_bytes = self.total_bytes.saturating_add(entry.byte_len());
        self.entries.insert(key, entry);
        self.lru.push_back(key);

        let mut evicted_same_view = false;
        while self.total_bytes > self.budget_bytes && self.entries.len() > 1 {
            let candidate_pos = self
                .lru
                .iter()
                .position(|k| *k != key && Some(*k) != protected_key)
                .or_else(|| self.lru.iter().position(|k| *k != key));
            let Some(pos) = candidate_pos else {
                break;
            };
            let Some(evict_key) = self.lru.remove(pos) else {
                break;
            };
            if let Some(removed) = self.entries.remove(&evict_key) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.byte_len());
                if evict_key.0 == key.0 && evict_key.1 == key.1 {
                    evicted_same_view = true;
                }
            }
        }

        evicted_same_view
    }
}

/// Frame rate as an editor writes it: `23.98`, `25`, `59.94`.
fn format_fps(fps: f32) -> String {
    if (fps - fps.round()).abs() < 0.001 {
        format!("{:.0}", fps)
    } else {
        format!("{:.2}", fps)
    }
}

fn track_model_label(model: TrackModel) -> &'static str {
    match model {
        TrackModel::Raw => "Raw luma",
        TrackModel::LocalContrast => "Local contrast",
        TrackModel::GainBias => "Gain + bias",
        TrackModel::StaticPrior => "Static prior",
        TrackModel::Auto => "Auto",
    }
}

/// Open a folder in the platform's file manager.
fn reveal_in_file_manager(dir: &std::path::Path) {
    #[cfg(windows)]
    let cmd = ("explorer", vec![dir.to_path_buf()]);
    #[cfg(target_os = "macos")]
    let cmd = ("open", vec![dir.to_path_buf()]);
    #[cfg(all(unix, not(target_os = "macos")))]
    let cmd = ("xdg-open", vec![dir.to_path_buf()]);

    let _ = std::process::Command::new(cmd.0).args(cmd.1).spawn();
}

/// A collapsible pipeline stage with a numbered, colour-coded header.
///
/// The number is not decoration: stages run in this order, and a change in an
/// earlier one re-runs everything below it.
fn stage_section<R>(
    ui: &mut egui::Ui,
    index: u8,
    title: &str,
    tint: egui::Color32,
    default_open: bool,
    body: impl FnOnce(&mut egui::Ui) -> R,
) {
    let header = egui::RichText::new(format!("{}  {}", index, title))
        .strong()
        .color(tint);
    egui::CollapsingHeader::new(header)
        .id_salt(("stage", index))
        .default_open(default_open)
        .show(ui, |ui| {
            ui.add_space(2.0);
            body(ui);
            ui.add_space(2.0);
        });
}

/// A label/control row on a shared grid.
///
/// Every parameter row used to be its own `horizontal`, so no two controls
/// lined up vertically and the widest rows overflowed the panel.
fn param_row<R>(
    ui: &mut egui::Ui,
    label: &str,
    hover: &str,
    control: impl FnOnce(&mut egui::Ui) -> R,
) -> R {
    ui.label(label).on_hover_text(hover);
    let r = control(ui);
    ui.end_row();
    r
}

fn param_grid<R>(ui: &mut egui::Ui, salt: &str, body: impl FnOnce(&mut egui::Ui) -> R) -> R {
    egui::Grid::new(salt)
        .num_columns(2)
        .min_col_width(104.0)
        .spacing([10.0, 7.0])
        .show(ui, body)
        .inner
}

/// `HH:MM:SS:FF`, counted in whole frames.
///
/// The previous version printed `MM:SS:FF` with no hours field — so a
/// seventy-minute clip read "70:xx" — and derived the frame column from
/// `frame as f32 % fps`, which drifts against a fractional rate like 23.976.
/// Counting in integers against the nominal rate is what an NLE displays, and
/// it cannot drift.
fn format_timecode(frame: usize, fps: f32) -> String {
    let nominal = fps.round().max(1.0) as usize;
    let frames = frame % nominal;
    let total_secs = frame / nominal;
    let secs = total_secs % 60;
    let mins = (total_secs / 60) % 60;
    let hours = total_secs / 3600;
    format!("{:02}:{:02}:{:02}:{:02}", hours, mins, secs, frames)
}

/// One definition per colour role.
///
/// These used to be 35 inline `Color32::from_rgb` literals, which had drifted
/// into four near-identical ambers, two greens and two blues for what were
/// conceptually single roles. The stage colours were also re-declared as local
/// bindings inside the panel closure on every frame.
mod theme {
    use eframe::egui::Color32;

    /// Drives `Visuals::selection.bg_fill`, so it recolours every selectable
    /// label, radio, checkbox and combo box at once.
    pub const ACCENT: Color32 = Color32::from_rgb(90, 178, 232);

    pub const OK: Color32 = Color32::from_rgb(62, 207, 142);
    pub const WARN: Color32 = Color32::from_rgb(232, 163, 61);
    pub const DANGER: Color32 = Color32::from_rgb(232, 106, 166);

    pub const INK: Color32 = Color32::from_rgb(221, 228, 236);
    pub const INK_MID: Color32 = Color32::from_rgb(168, 180, 194);
    pub const INK_DIM: Color32 = Color32::from_rgb(124, 136, 152);

    pub const GROUND: Color32 = Color32::from_rgb(19, 21, 25);
    pub const PANEL: Color32 = Color32::from_rgb(24, 27, 32);
    pub const SURFACE: Color32 = Color32::from_rgb(33, 38, 47);
    pub const RULE: Color32 = Color32::from_rgb(42, 49, 59);

    /// Pipeline stage identity, in execution order.
    pub const STAGE_TRACK: Color32 = Color32::from_rgb(198, 138, 246);
    pub const STAGE_PANO: Color32 = WARN;
    pub const STAGE_GEOM: Color32 = ACCENT;
    pub const STAGE_RESOLVE: Color32 = OK;

    /// Timeline track bands.
    pub const TRACK_EMPTY: Color32 = Color32::from_rgb(30, 34, 41);
    pub const TRACK_DECODED: Color32 = Color32::from_rgb(44, 62, 82);
    pub const TRACK_CACHED: Color32 = OK;
    pub const PLAYHEAD: Color32 = Color32::from_rgb(255, 200, 60);
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ViewMode {
    Result,
    WipeSplit,
    SideBySide,
    Original,
    DebugFillMask,
    DebugTemporalDepth,
    DebugBorderOrigin,
}

impl ViewMode {
    /// The diagnostic pass the engine has to run for this view.
    ///
    /// The comparison modes (wipe, side-by-side, original) all read the
    /// ordinary render, so only the three debug views ask for anything.
    fn debug_view(self) -> DebugView {
        match self {
            ViewMode::DebugFillMask => DebugView::FillMask,
            ViewMode::DebugTemporalDepth => DebugView::TemporalDepth,
            ViewMode::DebugBorderOrigin => DebugView::BorderOrigin,
            _ => DebugView::Off,
        }
    }
}

struct RenderRequest {
    frame_idx: usize,
    params: GuiParams,
    sequence: Arc<MediaSequence>,
    cancel_token: Arc<AtomicBool>,
    /// Which loaded media this render belongs to. Bumped every time a sequence
    /// is opened, so a result computed from the previous one can be recognised
    /// and dropped instead of being cached under the new one's frame numbers.
    seq_gen: u64,
}

struct RenderSuccess {
    output: CachedImage,
    original: Option<CachedImage>,
    render_time_ms: f32,
    panogif_stats: Option<PanogifStats>,
}

struct RenderResponse {
    frame_idx: usize,
    params: GuiParams,
    result: Option<RenderSuccess>,
    seq_gen: u64,
}

struct AudioPlayer {
    _stream: Option<rodio::OutputStream>,
    stream_handle: Option<rodio::OutputStreamHandle>,
    sink: Option<rodio::Sink>,
    pub volume: f32,
    pub muted: bool,
}

impl AudioPlayer {
    pub fn new() -> Self {
        let (stream, handle) = match rodio::OutputStream::try_default() {
            Ok((s, h)) => (Some(s), Some(h)),
            Err(e) => {
                eprintln!("[AudioPlayer] Notice: Audio device will be initialized on first playback demand ({})", e);
                (None, None)
            }
        };
        Self {
            _stream: stream,
            stream_handle: handle,
            sink: None,
            volume: 1.0,
            muted: false,
        }
    }

    fn ensure_stream(&mut self) -> Option<rodio::OutputStreamHandle> {
        if self.stream_handle.is_none() {
            match rodio::OutputStream::try_default() {
                Ok((stream, handle)) => {
                    self._stream = Some(stream);
                    self.stream_handle = Some(handle);
                }
                Err(e) => {
                    eprintln!("[AudioPlayer] Error opening audio output device: {}", e);
                }
            }
        }
        self.stream_handle.clone()
    }

    /// Volume the sink should actually run at right now.
    fn effective_volume(&self) -> f32 {
        if self.muted {
            0.0
        } else {
            self.volume
        }
    }

    pub fn play(
        &mut self,
        audio_info: &teffy::engine::video::AudioInfo,
        start_secs: f32,
    ) -> Result<(), String> {
        self.stop();
        // Muting used to return early here, which meant unmuting later had no
        // sink to raise: mute, press play, unmute, and the take was silent from
        // then on. Start the sink at zero instead and let `set_muted` lift it.
        let Some(handle) = self.ensure_stream() else {
            return Err("No audio output device available.".to_string());
        };

        use rodio::Source;
        let start_dur = std::time::Duration::from_secs_f32(start_secs.max(0.0));
        let vol = self.effective_volume();

        // In-memory WAV wins when both are present. Building a sink from each
        // used to leave two playing at once, with only the second tracked.
        if let Some(bytes) = &audio_info.wav_bytes {
            let cursor = std::io::Cursor::new(bytes.as_ref().clone());
            let source = rodio::Decoder::new(cursor)
                .map_err(|e| format!("Could not decode the extracted audio: {}", e))?;
            let sink = rodio::Sink::try_new(&handle)
                .map_err(|e| format!("Could not open an audio sink: {}", e))?;
            sink.append(source.skip_duration(start_dur));
            sink.set_volume(vol);
            sink.play();
            self.sink = Some(sink);
            return Ok(());
        }

        if let Some(wav_p) = &audio_info.wav_path {
            let file = std::fs::File::open(wav_p)
                .map_err(|e| format!("Could not open {}: {}", wav_p.display(), e))?;
            let source = rodio::Decoder::new(std::io::BufReader::new(file))
                .map_err(|e| format!("Could not decode {}: {}", wav_p.display(), e))?;
            let sink = rodio::Sink::try_new(&handle)
                .map_err(|e| format!("Could not open an audio sink: {}", e))?;
            if start_secs > 0.005 {
                sink.append(source.skip_duration(start_dur));
            } else {
                sink.append(source);
            }
            sink.set_volume(vol);
            sink.play();
            self.sink = Some(sink);
        }

        Ok(())
    }

    pub fn stop(&mut self) {
        if let Some(sink) = self.sink.take() {
            sink.stop();
        }
    }

    pub fn set_volume(&mut self, volume: f32) {
        self.volume = volume.clamp(0.0, 1.0);
        let vol = self.effective_volume();
        if let Some(sink) = &self.sink {
            sink.set_volume(vol);
        }
    }

    pub fn set_muted(&mut self, muted: bool) {
        self.muted = muted;
        let vol = self.effective_volume();
        if let Some(sink) = &self.sink {
            sink.set_volume(vol);
        }
    }

    /// True while a sink exists and still has audio queued.
    fn is_active(&self) -> bool {
        self.sink.as_ref().is_some_and(|s| !s.empty())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NoticeKind {
    Error,
    Warning,
}

/// Something the user needs to be told about.
///
/// Failures used to go to `eprintln!` only — and on Windows there is not even a
/// console unless one is opened alongside the window, so opening a file that
/// could not be read simply did nothing visible.
struct Notice {
    kind: NoticeKind,
    message: String,
    /// Shown under the message in smaller type: what to actually do about it.
    remedy: Option<String>,
}

impl Notice {
    fn error(message: impl Into<String>) -> Self {
        Self { kind: NoticeKind::Error, message: message.into(), remedy: None }
    }

    fn warning(message: impl Into<String>) -> Self {
        Self { kind: NoticeKind::Warning, message: message.into(), remedy: None }
    }

    fn with_remedy(mut self, remedy: impl Into<String>) -> Self {
        self.remedy = Some(remedy.into());
        self
    }
}

pub struct TeffyGuiApp {
    sequence: Option<Arc<MediaSequence>>,
    current_frame: usize,
    params: GuiParams,
    view_mode: ViewMode,
    wipe_ratio: f32,
    /// Reveals the five expert parameters in the side panel.
    show_advanced: bool,

    // Master-clock playback synchronization
    is_playing: bool,
    playback_fps: f32,
    loop_playback: bool,
    playback_start_instant: Instant,
    playback_start_frame: usize,

    // Audio Engine
    audio_player: AudioPlayer,
    /// Seek position waiting to be applied to the audio sink, in seconds.
    ///
    /// Restarting audio means decoding the whole WAV again, and every arrow
    /// key press used to do exactly that — holding the key machine-gunned it.
    /// Seeks land here and are collapsed to at most one restart per
    /// [`AUDIO_SEEK_COALESCE`].
    pending_audio_seek: Option<f32>,
    last_audio_start: Instant,

    // Messaging
    /// Last title pushed to the window manager, so it is only sent on change.
    window_title: String,
    notice: Option<Notice>,
    /// Resolved once at startup. FFmpeg is required to open video, extract
    /// audio, and write every video export format.
    ffmpeg_available: bool,

    // Viewport transform.
    //
    // `zoom` is a multiple of the fit-to-viewport size, not of the source
    // pixels — see `fit_basis` for turning it into a real pixel scale.
    zoom: f32,
    pan: egui::Vec2,
    /// `(fit_width, image_width)` from the last painted frame, so the zoom
    /// controls can report and target true 1:1 instead of guessing.
    fit_basis: Option<(f32, f32)>,

    // Textures & Rendering
    result_texture: Option<egui::TextureHandle>,
    original_texture: Option<egui::TextureHandle>,
    /// Tracks which `(seq_gen, panogif, debug, frame_idx)` is currently uploaded
    /// to the GPU textures so repaints never re-upload unchanged frames.
    displayed_texture_key: Option<(u64, bool, DebugView, usize)>,
    last_render_time_ms: f32,
    /// Recent measured render times, newest last.
    ///
    /// The panel used to advertise per-stage costs derived from four hardcoded
    /// constants that ignored resolution, temporal window and span — while the
    /// real measurement sat a few pixels away in the HUD. One honest number
    /// beats four invented ones.
    render_time_samples: std::collections::VecDeque<f32>,
    panogif_stats: Option<PanogifStats>,

    // Byte-budgeted 8-bit preview cache in RAM.
    //
    // Keyed on the diagnostic view as well as the frame: switching between the
    // filled result and a debug overlay changes nothing upstream of the final
    // resolve, so the two must not evict each other.
    rendered_cache: RenderCache,
    /// Snapshot of the params the cache was filled under, with `debug`
    /// normalised out — see [`TeffyGuiApp::cache_scope`].
    rendered_cache_params: GuiParams,
    /// Incremented every time media is opened. Renders in flight when that
    /// happens belong to the old media and must not land in the new cache.
    seq_gen: u64,
    is_pre_rendering: bool,
    prerender_budget_reached: bool,

    // Worker channels & cancellation
    render_tx: Sender<RenderRequest>,
    render_rx: Receiver<RenderResponse>,
    is_rendering: bool,
    rendering_frame: Option<usize>,
    current_cancel_token: Arc<AtomicBool>,

    // Export UI state
    show_export_modal: bool,
    export_dir: PathBuf,
    export_filename: String,
    export_format: ExportFormat,
    export_retain_audio: bool,
    export_start: usize,
    export_end: usize,
    export_handle: Option<ExportHandle>,
    export_progress: Option<ExportProgress>,
}

impl TeffyGuiApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        Self::install_style(&cc.egui_ctx);

        let (req_tx, req_rx) = crossbeam_channel::unbounded::<RenderRequest>();
        let (resp_tx, resp_rx) = crossbeam_channel::unbounded::<RenderResponse>();

        std::thread::spawn(move || {
            teffy::priority::lower_current_thread_priority();
            let mut scratch = PipelineScratch::default();
            // Keyed on the generation rather than the file name: two files can
            // share a basename in different folders, and re-opening the same
            // file should still start from a clean camera path.
            let mut last_seq_gen = u64::MAX;
            while let Ok(req) = req_rx.recv() {
                let mut latest_req = req;
                while let Ok(newer) = req_rx.try_recv() {
                    latest_req.cancel_token.store(true, Ordering::Relaxed);
                    let _ = resp_tx.send(RenderResponse {
                        frame_idx: latest_req.frame_idx,
                        params: latest_req.params,
                        result: None,
                        seq_gen: latest_req.seq_gen,
                    });
                    latest_req = newer;
                }

                if latest_req.cancel_token.load(Ordering::Relaxed) {
                    let _ = resp_tx.send(RenderResponse {
                        frame_idx: latest_req.frame_idx,
                        params: latest_req.params,
                        result: None,
                        seq_gen: latest_req.seq_gen,
                    });
                    continue;
                }

                if latest_req.seq_gen != last_seq_gen {
                    // The trajectory, panorama, panogif canvas and exposure links
                    // are all indexed by frame number and belong to the media
                    // that produced them.
                    scratch = PipelineScratch::default();
                    last_seq_gen = latest_req.seq_gen;
                }

                let t0 = Instant::now();
                // Panogif builds its canvas from tracked links rather than the
                // temporal window, so prefetching neighbours wastes decode work
                // and evicts frames the canvas fold still needs.
                if !latest_req.params.panogif && latest_req.params.temporal_window > 0 {
                    latest_req.sequence.prefetch_around(
                        latest_req.frame_idx,
                        latest_req.params.temporal_window as usize + 2,
                    );
                }

                if latest_req.cancel_token.load(Ordering::Relaxed) {
                    let _ = resp_tx.send(RenderResponse {
                        frame_idx: latest_req.frame_idx,
                        params: latest_req.params,
                        result: None,
                        seq_gen: latest_req.seq_gen,
                    });
                    continue;
                }

                let mut success = None;
                if let Some(orig_fb) = latest_req.sequence.get_or_load(latest_req.frame_idx) {
                    if let Some(out_fb) = render_frame_cancellable(
                        latest_req.frame_idx,
                        latest_req.sequence.as_ref(),
                        &latest_req.params,
                        &mut scratch,
                        Some(&latest_req.cancel_token),
                    ) {
                        if !latest_req.cancel_token.load(Ordering::Relaxed) {
                            let panogif_stats = if latest_req.params.panogif {
                                scratch.panogif_stats()
                            } else {
                                None
                            };
                            let output = CachedImage::from_framebuffer(&out_fb, MAX_PREVIEW_DIM);
                            drop(out_fb);
                            let original = if latest_req.params.panogif {
                                None
                            } else {
                                Some(CachedImage::from_framebuffer(&orig_fb, MAX_PREVIEW_DIM))
                            };
                            drop(orig_fb);
                            let render_time_ms = t0.elapsed().as_secs_f32() * 1000.0;
                            success = Some(RenderSuccess {
                                output,
                                original,
                                render_time_ms,
                                panogif_stats,
                            });
                        }
                    }
                }

                let _ = resp_tx.send(RenderResponse {
                    frame_idx: latest_req.frame_idx,
                    params: latest_req.params,
                    result: success,
                    seq_gen: latest_req.seq_gen,
                });
            }
        });

        let ffmpeg_available = Self::probe_ffmpeg();

        let saved: Settings = cc
            .storage
            .and_then(|s| eframe::get_value::<Settings>(s, "teffy_settings"))
            .unwrap_or(Settings {
                export_retain_audio: true,
                playback_fps: 24.0,
                loop_playback: true,
                volume: 1.0,
                ..Default::default()
            });

        let demo_seq = Arc::new(MediaSequence::Demo(ImageSequence::synthetic_demo(960, 540, 60)));

        let default_params = GuiParams::default();
        let mut app = Self {
            sequence: Some(demo_seq),
            current_frame: 0,
            params: default_params,
            view_mode: ViewMode::Result,
            wipe_ratio: 0.5,
            show_advanced: saved.show_advanced,
            is_playing: false,
            playback_fps: if saved.playback_fps > 0.0 { saved.playback_fps } else { 24.0 },
            loop_playback: saved.loop_playback,
            playback_start_instant: Instant::now(),
            playback_start_frame: 0,
            audio_player: {
                let mut p = AudioPlayer::new();
                p.volume = saved.volume.clamp(0.0, 1.0);
                p.muted = saved.muted;
                p
            },
            pending_audio_seek: None,
            last_audio_start: Instant::now(),
            window_title: String::new(),
            notice: (!ffmpeg_available).then(|| {
                Notice::warning("FFmpeg was not found on PATH.").with_remedy(
                    "Opening video files and exporting to video formats are unavailable. \
                     Image sequences still work. Install FFmpeg and restart Teffy.",
                )
            }),
            ffmpeg_available,
            zoom: 1.0,
            pan: egui::Vec2::ZERO,
            fit_basis: None,
            result_texture: None,
            original_texture: None,
            displayed_texture_key: None,
            last_render_time_ms: 0.0,
            render_time_samples: std::collections::VecDeque::new(),
            panogif_stats: None,
            rendered_cache: RenderCache::new(RENDER_CACHE_BUDGET_BYTES),
            rendered_cache_params: default_params,
            seq_gen: 0,
            is_pre_rendering: false,
            prerender_budget_reached: false,
            render_tx: req_tx,
            render_rx: resp_rx,
            is_rendering: false,
            rendering_frame: None,
            current_cancel_token: Arc::new(AtomicBool::new(false)),
            show_export_modal: false,
            export_dir: saved.export_dir.unwrap_or_else(|| {
                std::env::current_dir().unwrap_or_default().join("output")
            }),
            export_filename: "teffy_fill".to_string(),
            export_format: ExportFormat::Mp4H264,
            export_retain_audio: saved.export_retain_audio,
            export_start: 0,
            // The demo clip is 60 frames; opening anything resets this anyway.
            export_end: 59,
            export_handle: None,
            export_progress: None,
        };

        // Startup lands on the demo clip, which wants the same tilt the Demo
        // button gives it — otherwise the app opens showing a fill that has
        // nothing to fill.
        app.params.rotation_degrees = 5.0;
        app.request_render();
        app
    }

    fn fit_view(&mut self) {
        self.zoom = 1.0;
        self.pan = egui::Vec2::ZERO;
    }

    fn record_render_time(&mut self, ms: f32) {
        self.render_time_samples.push_back(ms);
        while self.render_time_samples.len() > 16 {
            self.render_time_samples.pop_front();
        }
    }

    fn mean_render_ms(&self) -> Option<f32> {
        if self.render_time_samples.is_empty() {
            return None;
        }
        let sum: f32 = self.render_time_samples.iter().sum();
        Some(sum / self.render_time_samples.len() as f32)
    }

    /// "Last frame 410 ms · whole clip about 2m 03s at these settings".
    ///
    /// Built from what the engine actually did, so it tracks resolution,
    /// temporal window and span instead of pretending they don't matter.
    fn cost_summary(&self, total_frames: usize) -> String {
        let Some(mean) = self.mean_render_ms() else {
            return "Render a frame to see timings.".to_string();
        };
        let uncached = total_frames.saturating_sub(self.cached_count());
        let projected_s = mean * uncached as f32 / 1000.0;
        let projected = if projected_s < 1.0 {
            format!("{:.0} ms", projected_s * 1000.0)
        } else if projected_s < 90.0 {
            format!("{:.1}s", projected_s)
        } else {
            let mins = (projected_s / 60.0).floor() as u32;
            format!("{}m {:02.0}s", mins, projected_s % 60.0)
        };
        if uncached == 0 {
            format!("Last frame {:.0} ms · every frame is cached", mean)
        } else {
            format!(
                "Last frame {:.0} ms · {} remaining frames about {}",
                mean, uncached, projected
            )
        }
    }

    /// Show the image at true source-pixel scale.
    ///
    /// `zoom == 1.0` is the *fit* size, not 1:1, so this button used to be an
    /// exact duplicate of Fit.
    fn zoom_one_to_one(&mut self) {
        if let Some((fit_w, img_w)) = self.fit_basis {
            if fit_w > 0.0 {
                self.zoom = (img_w / fit_w).clamp(0.1, 10.0);
            }
        }
    }

    /// Scale of one source pixel on screen, as a percentage.
    fn pixel_scale_pct(&self) -> f32 {
        match self.fit_basis {
            Some((fit_w, img_w)) if img_w > 0.0 => fit_w * self.zoom / img_w * 100.0,
            _ => self.zoom * 100.0,
        }
    }

    /// Is FFmpeg on PATH?
    ///
    /// Checked once at startup rather than discovered when an open or an export
    /// fails, so the UI can say so up front and disable what will not work.
    fn probe_ffmpeg() -> bool {
        let mut cmd = std::process::Command::new("ffmpeg");
        cmd.arg("-version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            // Don't flash a console window on every launch.
            cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }
        cmd.status().map(|s| s.success()).unwrap_or(false)
    }

    fn report(&mut self, notice: Notice) {
        eprintln!("[Teffy] {}", notice.message);
        self.notice = Some(notice);
    }

    /// Move the playhead, keeping playback clock, audio and render in step.
    ///
    /// This block was duplicated at ten call sites — every transport button,
    /// every arrow key, the scrub track and the frame slider — and each copy
    /// called `start_audio()` directly.
    fn seek_to(&mut self, frame: usize) {
        let total = self.sequence.as_ref().map_or(0, |s| s.frame_count());
        if total == 0 {
            return;
        }
        let frame = frame.min(total - 1);
        if frame == self.current_frame {
            return;
        }
        self.current_frame = frame;
        self.prerender_budget_reached = false;
        if self.is_playing {
            self.playback_start_instant = Instant::now();
            self.playback_start_frame = frame;
            self.queue_audio_seek();
        }
        self.request_render();
    }

    /// Ask for the audio to be repositioned; the restart itself is coalesced.
    fn queue_audio_seek(&mut self) {
        self.pending_audio_seek = Some(self.current_frame as f32 / self.playback_fps);
    }

    /// Apply at most one audio restart per [`AUDIO_SEEK_COALESCE`] window.
    fn flush_audio_seek(&mut self) {
        if !self.is_playing {
            self.pending_audio_seek = None;
            return;
        }
        let Some(target) = self.pending_audio_seek else {
            return;
        };
        if self.audio_player.is_active() && self.last_audio_start.elapsed() < AUDIO_SEEK_COALESCE {
            // Leave it queued; a later frame will pick it up.
            return;
        }
        self.pending_audio_seek = None;
        self.last_audio_start = Instant::now();
        let Some(seq) = self.sequence.clone() else { return };
        let Some(audio) = seq.audio_info() else { return };
        if let Err(e) = self.audio_player.play(audio, target) {
            self.report(Notice::warning(format!("Audio playback stopped: {}", e)));
        }
    }

    /// Spacing, rounding, type scale and accent.
    ///
    /// The app previously ran on `Visuals::dark()` alone, which is why every
    /// widget carried stock egui-demo chrome. Most of the gain here is the
    /// accent: routing one colour through `selection.bg_fill` restyles every
    /// selectable label, radio, checkbox and combo box in one go.
    fn install_style(ctx: &egui::Context) {
        let mut style = (*ctx.style()).clone();
        let mut visuals = egui::Visuals::dark();

        visuals.panel_fill = theme::PANEL;
        visuals.window_fill = theme::PANEL;
        visuals.extreme_bg_color = theme::GROUND;
        visuals.faint_bg_color = theme::SURFACE;
        visuals.override_text_color = Some(theme::INK);
        visuals.hyperlink_color = theme::ACCENT;
        visuals.selection.bg_fill = theme::ACCENT.gamma_multiply(0.55);
        visuals.selection.stroke = egui::Stroke::new(1.0, theme::INK);
        visuals.window_stroke = egui::Stroke::new(1.0, theme::RULE);
        visuals.window_rounding = egui::Rounding::same(8.0);
        visuals.menu_rounding = egui::Rounding::same(6.0);
        visuals.window_shadow = egui::epaint::Shadow {
            offset: egui::vec2(0.0, 8.0),
            blur: 28.0,
            spread: 0.0,
            color: egui::Color32::from_black_alpha(140),
        };

        for widget in [
            &mut visuals.widgets.noninteractive,
            &mut visuals.widgets.inactive,
            &mut visuals.widgets.hovered,
            &mut visuals.widgets.active,
            &mut visuals.widgets.open,
        ] {
            widget.rounding = egui::Rounding::same(5.0);
        }
        visuals.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0, theme::RULE);
        visuals.widgets.inactive.bg_fill = theme::SURFACE;
        visuals.widgets.inactive.weak_bg_fill = theme::SURFACE;
        visuals.widgets.hovered.bg_stroke = egui::Stroke::new(1.0, theme::ACCENT.gamma_multiply(0.6));

        style.visuals = visuals;

        style.spacing.item_spacing = egui::vec2(8.0, 6.0);
        style.spacing.button_padding = egui::vec2(10.0, 5.0);
        style.spacing.slider_width = 150.0;
        // 18.0 by default, which put most of the app under the 24px minimum
        // recommended for pointer targets.
        style.spacing.interact_size.y = 24.0;
        style.spacing.indent = 16.0;
        style.spacing.window_margin = egui::Margin::same(12.0);

        use egui::{FontFamily::Proportional, FontId, TextStyle};
        style.text_styles.insert(TextStyle::Heading, FontId::new(19.0, Proportional));
        style.text_styles.insert(TextStyle::Body, FontId::new(13.5, Proportional));
        style.text_styles.insert(TextStyle::Button, FontId::new(13.5, Proportional));
        style.text_styles.insert(TextStyle::Small, FontId::new(11.5, Proportional));

        ctx.set_style(style);
    }

    /// The params with the diagnostic view normalised out.
    ///
    /// Everything upstream of the final resolve is identical between two
    /// renders that differ only in `debug`, so `debug` belongs in the cache
    /// *key*, not in the comparison that decides whether to throw the cache
    /// away. Without this, picking a diagnostic view discards every frame.
    fn cache_scope(mut params: GuiParams) -> GuiParams {
        params.debug = DebugView::Off;
        params.panogif = false;
        params
    }

    fn check_param_cache_invalidation(&mut self) {
        let scope = Self::cache_scope(self.params);
        if scope != self.rendered_cache_params {
            self.rendered_cache.clear();
            self.rendered_cache_params = scope;
            self.displayed_texture_key = None;
            self.prerender_budget_reached = false;
        }
    }

    /// Point `params.debug` at whatever the current view mode needs.
    ///
    /// This is the only writer. `debug` used to be set on a throwaway copy of
    /// the params inside each request builder, which meant `self.params.debug`
    /// stayed `Off` forever — so the response guard in `update_textures` threw
    /// every diagnostic render away, and on an already-cached frame nothing was
    /// even dispatched.
    fn sync_debug_view(&mut self) {
        self.params.debug = if self.params.panogif {
            DebugView::Off
        } else {
            self.view_mode.debug_view()
        };
    }

    /// Frames cached for the view currently on screen.
    ///
    /// The map holds every diagnostic view's renders side by side, so a bare
    /// `len()` would count frames the viewport cannot show.
    fn cached_count(&self) -> usize {
        self.rendered_cache
            .count_for_view(self.params.panogif, self.params.debug)
    }

    fn cache_key(&self, frame_idx: usize) -> CacheKey {
        (self.params.panogif, self.params.debug, frame_idx)
    }

    fn is_frame_cached(&self, frame_idx: usize) -> bool {
        self.rendered_cache
            .contains_key(&self.cache_key(frame_idx))
    }

    fn load_textures_from_cached(
        &mut self,
        ctx: &egui::Context,
        output: &CachedImage,
        original: Option<&CachedImage>,
    ) {
        let out_img =
            egui::ColorImage::from_rgba_unmultiplied([output.width, output.height], &output.rgba8);
        self.result_texture = Some(ctx.load_texture(
            "result_preview",
            out_img,
            egui::TextureOptions::LINEAR,
        ));

        self.original_texture = original.map(|orig| {
            let orig_img =
                egui::ColorImage::from_rgba_unmultiplied([orig.width, orig.height], &orig.rgba8);
            ctx.load_texture("orig_preview", orig_img, egui::TextureOptions::LINEAR)
        });
    }

    /// Reset everything that belongs to the media being replaced.
    ///
    /// The textures matter as much as the cache: they are only ever overwritten
    /// by a *successful* render, so leaving them up means the viewport goes on
    /// painting the previous clip until the new one manages to render — which
    /// reads exactly like the new file failed to open.
    fn begin_new_sequence(&mut self) {
        self.seq_gen = self.seq_gen.wrapping_add(1);
        self.rendered_cache.clear();
        self.result_texture = None;
        self.original_texture = None;
        self.displayed_texture_key = None;
        self.prerender_budget_reached = false;
        self.panogif_stats = None;
        self.last_render_time_ms = 0.0;
        // Any render still running is for the old media now.
        self.current_cancel_token.store(true, Ordering::SeqCst);
    }

    /// Throw away the accumulated panorama canvas and rebuild it.
    ///
    /// The worker rebuilds its `PipelineScratch` whenever `seq_gen` moves, and
    /// that scratch *is* the canvas — trajectory links, exposure chain and
    /// accumulator all live in it. Bumping the generation is therefore the
    /// re-fold; the cache has to go with it because every cached frame was
    /// composited against the canvas being discarded.
    ///
    /// Textures are deliberately left alone: unlike opening new media there is
    /// still something valid to look at until the first frame comes back.
    fn refold_canvas(&mut self) {
        self.seq_gen = self.seq_gen.wrapping_add(1);
        self.rendered_cache.clear();
        self.displayed_texture_key = None;
        self.is_pre_rendering = false;
        self.prerender_budget_reached = false;
        self.current_cancel_token.store(true, Ordering::SeqCst);
        self.is_rendering = false;
        self.rendering_frame = None;
        self.request_render();
    }

    fn request_render(&mut self) {
        self.sync_debug_view();
        self.check_param_cache_invalidation();
        if let Some(seq) = &self.sequence {
            // If already in rendered cache, display immediately without re-rendering!
            if self.is_frame_cached(self.current_frame) {
                if !self.is_pre_rendering {
                    self.is_rendering = false;
                    self.rendering_frame = None;
                }
                return;
            }

            // Signal cancellation to any previous in-flight render
            self.current_cancel_token.store(true, Ordering::SeqCst);
            let cancel_token = Arc::new(AtomicBool::new(false));
            self.current_cancel_token = Arc::clone(&cancel_token);

            let req = RenderRequest {
                frame_idx: self.current_frame,
                params: self.params,
                sequence: Arc::clone(seq),
                cancel_token,
                seq_gen: self.seq_gen,
            };
            self.is_rendering = true;
            self.rendering_frame = Some(self.current_frame);
            let _ = self.render_tx.send(req);
        }
    }

    fn update_textures(&mut self, ctx: &egui::Context) {
        self.check_param_cache_invalidation();

        let cur_key = self.cache_key(self.current_frame);
        let desired_tex_key = (self.seq_gen, cur_key.0, cur_key.1, cur_key.2);

        // Only upload to the GPU when the displayed frame/view actually changed.
        if self.displayed_texture_key != Some(desired_tex_key) {
            if let Some(entry) = self.rendered_cache.get_and_touch(&cur_key).cloned() {
                self.last_render_time_ms = entry.render_time_ms;
                self.panogif_stats = entry.panogif_stats;
                self.load_textures_from_cached(ctx, &entry.output, entry.original.as_ref());
                self.displayed_texture_key = Some(desired_tex_key);
                if self.rendering_frame == Some(self.current_frame) {
                    self.is_rendering = false;
                    self.rendering_frame = None;
                }
            }
        } else if self.rendering_frame == Some(self.current_frame)
            && self.rendered_cache.contains_key(&cur_key)
        {
            self.is_rendering = false;
            self.rendering_frame = None;
        }

        while let Ok(resp) = self.render_rx.try_recv() {
            self.check_param_cache_invalidation();

            // Clear active rendering tracking if this response corresponds to the in-flight frame
            if self.rendering_frame == Some(resp.frame_idx) {
                self.is_rendering = false;
                self.rendering_frame = None;
            }

            // Drop anything computed from media that is no longer loaded. Without
            // this a render still in flight when a new video is opened lands in
            // the cache under the new video's frame index — and because
            // `request_render` skips frames already cached, that frame then
            // never re-renders and the viewport keeps showing the old clip.
            if resp.seq_gen != self.seq_gen {
                continue;
            }

            // Discard responses from cancelled in-flight renders with superseded parameters
            if resp.params != self.params {
                continue;
            }

            if let Some(success) = resp.result {
                let key = (resp.params.panogif, resp.params.debug, resp.frame_idx);
                let protected_key = Some(self.cache_key(self.current_frame));
                let entry = CachedRenderEntry {
                    output: success.output,
                    original: success.original,
                    panogif_stats: success.panogif_stats,
                    render_time_ms: success.render_time_ms,
                };
                let upload_now = resp.frame_idx == self.current_frame;
                if upload_now {
                    self.last_render_time_ms = entry.render_time_ms;
                    self.record_render_time(entry.render_time_ms);
                    self.panogif_stats = entry.panogif_stats;
                    self.load_textures_from_cached(ctx, &entry.output, entry.original.as_ref());
                    self.displayed_texture_key = Some((self.seq_gen, key.0, key.1, key.2));
                }

                let evicted_same_view = self.rendered_cache.insert(key, entry, protected_key);
                if self.is_pre_rendering && evicted_same_view {
                    self.is_pre_rendering = false;
                    self.prerender_budget_reached = true;
                    self.report(Notice::warning(
                        "RAM preview cache reached its 1.5 GB limit — remaining frames will render on demand.",
                    ));
                }
            }
            ctx.request_repaint();
        }
    }

    fn update_playback(&mut self) {
        if self.is_playing {
            if let Some(seq) = &self.sequence {
                let total = seq.frame_count();
                if total == 0 {
                    self.is_playing = false;
                    self.audio_player.stop();
                    return;
                }

                // Master-clock calculation: target frame is strictly derived from elapsed wall-clock time
                let elapsed_sec = self.playback_start_instant.elapsed().as_secs_f64();
                let target_frame = self.playback_start_frame + (elapsed_sec * self.playback_fps as f64).floor() as usize;

                if target_frame >= total {
                    if self.loop_playback {
                        self.current_frame = 0;
                        self.playback_start_frame = 0;
                        self.playback_start_instant = Instant::now();
                        self.queue_audio_seek();
                        // A wrap is a real cut, not a scrub, so it bypasses
                        // the coalescing window.
                        self.last_audio_start = Instant::now() - AUDIO_SEEK_COALESCE;
                        self.request_render();
                    } else {
                        self.current_frame = total.saturating_sub(1);
                        self.set_playing(false);
                        self.request_render();
                    }
                } else if target_frame != self.current_frame {
                    self.current_frame = target_frame;
                    self.request_render();
                }
            }
        }
    }

    /// Start or stop playback, keeping the master clock and audio together.
    fn set_playing(&mut self, playing: bool) {
        if self.is_playing == playing {
            return;
        }
        self.is_playing = playing;
        if playing {
            self.playback_start_instant = Instant::now();
            self.playback_start_frame = self.current_frame;
            self.queue_audio_seek();
            // Play begins immediately rather than waiting out the coalesce
            // window that only exists to throttle repeated scrubbing.
            self.last_audio_start = Instant::now() - AUDIO_SEEK_COALESCE;
            self.flush_audio_seek();
        } else {
            self.pending_audio_seek = None;
            self.audio_player.stop();
        }
    }

    /// Adopt a freshly opened sequence.
    ///
    /// The three loaders each carried their own copy of this, which is how the
    /// failure paths came to differ from one another.
    fn adopt_sequence(&mut self, seq: MediaSequence, fps: f32) {
        let count = seq.frame_count();
        self.playback_fps = fps;
        self.sequence = Some(Arc::new(seq));
        self.current_frame = 0;
        self.export_start = 0;
        self.export_end = count.saturating_sub(1);
        self.fit_view();
        self.fit_basis = None;
        self.set_playing(false);
        self.begin_new_sequence();
        self.is_pre_rendering = false;
        self.is_rendering = false;
        self.rendering_frame = None;
        self.notice = None;
        self.request_render();
    }

    /// Open a video file, reporting anything that goes wrong.
    fn load_video(&mut self, path: &std::path::Path) {
        match VideoSequence::open(path) {
            Ok(vid) => {
                let fps = vid.metadata.fps;
                // Export next to the source rather than into the process's
                // working directory, which for a GUI launched from a file
                // manager is anyone's guess.
                if let Some(parent) = path.parent() {
                    self.export_dir = parent.to_path_buf();
                }
                if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                    self.export_filename = format!("{}_teffy", stem);
                }
                self.adopt_sequence(MediaSequence::Video(vid), fps);
            }
            Err(e) => {
                let name = path.file_name().map_or_else(
                    || path.display().to_string(),
                    |n| n.to_string_lossy().into_owned(),
                );
                let notice = Notice::error(format!("Could not open {}: {}", name, e));
                self.report(if self.ffmpeg_available {
                    notice
                } else {
                    notice.with_remedy("FFmpeg is not on PATH, and video files cannot be read without it.")
                });
            }
        }
    }

    /// Open a folder of numbered images.
    fn load_image_sequence(&mut self, path: &std::path::Path) {
        match ImageSequence::from_directory(path) {
            Some(seq) => {
                let fps = seq.fps;
                self.export_dir = path.to_path_buf();
                self.adopt_sequence(MediaSequence::ImageSeq(seq), fps);
            }
            None => {
                // This branch previously did not exist at all: the `if let`
                // simply fell through and the previous clip stayed on screen.
                self.report(
                    Notice::error(format!("No image sequence found in {}.", path.display()))
                        .with_remedy(
                            "Teffy looks for numbered PNG, JPEG, TIFF or EXR files, \
                             such as shot_0001.png through shot_0240.png.",
                        ),
                );
            }
        }
    }

    fn open_video_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("Video files", &["mp4", "mov", "mkv", "avi", "webm", "m4v", "ts"])
            .pick_file()
        {
            self.load_video(&path);
        }
    }

    fn open_folder_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new().pick_folder() {
            self.load_image_sequence(&path);
        }
    }

    fn load_demo(&mut self) {
        let seq = ImageSequence::synthetic_demo(960, 540, 60);
        let fps = seq.fps;
        self.adopt_sequence(MediaSequence::Demo(seq), fps);
        // The demo exists to show the fill working, which needs a tilt to make
        // holes. Real footage starts level.
        self.params.rotation_degrees = 5.0;
        self.request_render();
    }

    /// Accept files dropped onto the window.
    ///
    /// A media tool with no drop target makes people go looking for a menu.
    fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        let Some(path) = dropped.into_iter().find_map(|f| f.path) else {
            return;
        };
        if path.is_dir() {
            self.load_image_sequence(&path);
        } else {
            self.load_video(&path);
        }
    }

    /// Dim overlay and prompt while files are held over the window.
    fn paint_drop_hint(&self, ctx: &egui::Context) {
        let hovering = ctx.input(|i| !i.raw.hovered_files.is_empty());
        if !hovering {
            return;
        }
        let screen = ctx.screen_rect();
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("drop_hint"),
        ));
        painter.rect_filled(screen, 0.0, egui::Color32::from_black_alpha(170));
        painter.text(
            screen.center(),
            egui::Align2::CENTER_CENTER,
            "Drop to open",
            egui::FontId::proportional(26.0),
            theme::INK,
        );
        painter.text(
            screen.center() + egui::vec2(0.0, 30.0),
            egui::Align2::CENTER_CENTER,
            "A video file, or a folder of numbered images",
            egui::FontId::proportional(13.0),
            theme::INK_DIM,
        );
    }

    /// Compare and diagnose selectors, floating over the top-left of the image.
    ///
    /// Split into two labelled clusters because they answer different
    /// questions: what does the result look like, and why does it look that
    /// way. Panogif renders in canvas space and has no second image to compare
    /// against, so the strip is hidden there.
    fn show_view_strip(&mut self, ui: &mut egui::Ui, rect: egui::Rect) {
        if self.params.panogif {
            return;
        }

        const COMPARE: [(ViewMode, &str, &str); 4] = [
            (ViewMode::Result, "Result", "The filled frame  (1)"),
            (ViewMode::Original, "Original", "The untouched source frame  (2)"),
            (ViewMode::WipeSplit, "Wipe", "Drag the divider across the image to compare  (3)"),
            (ViewMode::SideBySide, "Side by side", "Source and result as two panes  (4)"),
        ];
        const DIAGNOSE: [(ViewMode, &str, &str); 3] = [
            (ViewMode::DebugFillMask, "Fill mask", "Green where the border was filled, magenta where nothing reached  (5)"),
            (ViewMode::DebugTemporalDepth, "Depth", "How many frames contributed to each pixel: cool is few, warm is many  (6)"),
            (ViewMode::DebugBorderOrigin, "Origin", "Blue where a pixel came from a neighbouring frame, amber from the panorama  (7)"),
        ];

        let strip = egui::Rect::from_min_size(
            rect.left_top() + egui::vec2(12.0, 12.0),
            egui::vec2((rect.width() - 24.0).min(520.0), 34.0),
        );
        ui.painter_at(strip)
            .rect_filled(strip, 6.0, egui::Color32::from_black_alpha(175));

        let mut picked = None;
        ui.allocate_new_ui(
            egui::UiBuilder::new().max_rect(strip.shrink2(egui::vec2(8.0, 5.0))),
            |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    let mut cluster = |ui: &mut egui::Ui, label: &str, items: &[(ViewMode, &str, &str)]| {
                        ui.label(
                            egui::RichText::new(label)
                                .small()
                                .color(theme::INK_DIM),
                        );
                        for (mode, text, hover) in items {
                            if ui
                                .selectable_label(self.view_mode == *mode, *text)
                                .on_hover_text(*hover)
                                .clicked()
                            {
                                picked = Some(*mode);
                            }
                        }
                    };
                    cluster(ui, "Compare", &COMPARE);
                    ui.separator();
                    cluster(ui, "Diagnose", &DIAGNOSE);
                });
            },
        );

        if let Some(mode) = picked {
            if self.view_mode != mode {
                self.view_mode = mode;
                self.request_render();
            }
        }
    }

    /// The dismissible message strip at the top of the window.
    fn show_notice_bar(&mut self, ui: &mut egui::Ui) {
        let Some(notice) = &self.notice else { return };
        let (tint, label) = match notice.kind {
            NoticeKind::Error => (theme::DANGER, "Error"),
            NoticeKind::Warning => (theme::WARN, "Warning"),
        };
        let message = notice.message.clone();
        let remedy = notice.remedy.clone();
        let mut dismissed = false;

        egui::Frame::none()
            .fill(tint.gamma_multiply(0.16))
            .stroke(egui::Stroke::new(1.0, tint.gamma_multiply(0.5)))
            .rounding(egui::Rounding::same(5.0))
            .inner_margin(egui::Margin::symmetric(10.0, 7.0))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(label).strong().small().color(tint));
                    ui.vertical(|ui| {
                        ui.label(egui::RichText::new(&message).color(theme::INK));
                        if let Some(remedy) = &remedy {
                            ui.label(egui::RichText::new(remedy).small().color(theme::INK_MID));
                        }
                    });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::TOP), |ui| {
                        if ui
                            .small_button("✕")
                            .on_hover_text("Dismiss  (Esc)")
                            .clicked()
                        {
                            dismissed = true;
                        }
                    });
                });
            });
        ui.add_space(4.0);

        if dismissed {
            self.notice = None;
        }
    }
}

/// The slice of UI state worth carrying between launches.
///
/// Deliberately not the render parameters: those belong to the shot being
/// worked on, and silently reapplying the last session's rotation to new
/// footage would be worse than starting from the defaults.
#[derive(Default, serde::Deserialize, serde::Serialize)]
struct Settings {
    export_dir: Option<PathBuf>,
    export_retain_audio: bool,
    show_advanced: bool,
    playback_fps: f32,
    loop_playback: bool,
    volume: f32,
    muted: bool,
}

impl eframe::App for TeffyGuiApp {
    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        let settings = Settings {
            export_dir: Some(self.export_dir.clone()),
            export_retain_audio: self.export_retain_audio,
            show_advanced: self.show_advanced,
            playback_fps: self.playback_fps,
            loop_playback: self.loop_playback,
            volume: self.audio_player.volume,
            muted: self.audio_player.muted,
        };
        eframe::set_value(storage, "teffy_settings", &settings);
    }

    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.handle_dropped_files(ctx);

        // Keep the title on the open clip, so the taskbar entry is
        // identifiable when several are open.
        let title = match &self.sequence {
            Some(seq) => format!("{} — Teffy", seq.name()),
            None => "Teffy".to_string(),
        };
        if self.window_title != title {
            self.window_title = title.clone();
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(title));
        }

        // Global keyboard shortcuts.
        //
        // Input is read into plain values first and acted on afterwards, so
        // nothing reaches back into `ctx` while its input lock is held.
        if !ctx.wants_keyboard_input() {
            let total = self.sequence.as_ref().map_or(0, |s| s.frame_count());
            let last = total.saturating_sub(1);
            let mut seek: Option<usize> = None;
            let mut toggle_play = false;
            let mut toggle_mute = false;
            let mut fit_view = false;
            let mut one_to_one = false;
            let mut open_export = false;
            let mut pick_view: Option<ViewMode> = None;
            let mut dismiss = false;

            ctx.input(|i| {
                use egui::Key;
                let step = if i.modifiers.shift { 10 } else { 1 };

                toggle_play = i.key_pressed(Key::Space);
                toggle_mute = i.key_pressed(Key::M);
                fit_view = i.key_pressed(Key::F);
                dismiss = i.key_pressed(Key::Escape);
                one_to_one = i.modifiers.command && i.key_pressed(Key::Num1);
                open_export = i.modifiers.command && i.key_pressed(Key::E);

                if i.key_pressed(Key::ArrowLeft) || i.key_pressed(Key::Comma) {
                    seek = Some(self.current_frame.saturating_sub(step));
                }
                if i.key_pressed(Key::ArrowRight) || i.key_pressed(Key::Period) {
                    seek = Some((self.current_frame + step).min(last));
                }
                if i.key_pressed(Key::Home) {
                    seek = Some(0);
                }
                if i.key_pressed(Key::End) {
                    seek = Some(last);
                }

                // 1-7 select a view, matching the order they appear in the
                // viewport strip. Ctrl+1 is zoom, so it is excluded above.
                if !i.modifiers.command {
                    for (key, mode) in [
                        (Key::Num1, ViewMode::Result),
                        (Key::Num2, ViewMode::Original),
                        (Key::Num3, ViewMode::WipeSplit),
                        (Key::Num4, ViewMode::SideBySide),
                        (Key::Num5, ViewMode::DebugFillMask),
                        (Key::Num6, ViewMode::DebugTemporalDepth),
                        (Key::Num7, ViewMode::DebugBorderOrigin),
                    ] {
                        if i.key_pressed(key) {
                            pick_view = Some(mode);
                        }
                    }
                }
            });

            if dismiss {
                if self.show_export_modal {
                    self.show_export_modal = false;
                } else {
                    self.notice = None;
                }
            }
            if toggle_play {
                let now_playing = !self.is_playing;
                self.set_playing(now_playing);
            }
            if toggle_mute {
                let muted = !self.audio_player.muted;
                self.audio_player.set_muted(muted);
            }
            if let Some(frame) = seek {
                self.seek_to(frame);
            }
            if let Some(mode) = pick_view {
                if !self.params.panogif && self.view_mode != mode {
                    self.view_mode = mode;
                    self.request_render();
                }
            }
            if fit_view {
                self.fit_view();
            }
            if one_to_one {
                self.zoom_one_to_one();
            }
            if open_export && self.export_handle.is_none() {
                self.export_progress = None;
                self.show_export_modal = true;
            }
        }

        self.update_textures(ctx);
        self.update_playback();

        // Background pre-rendering processor: caches frames into RAM within the byte budget
        if self.is_pre_rendering && !self.is_rendering {
            self.sync_debug_view();
            self.check_param_cache_invalidation();
            let debug = self.params.debug;
            let panogif = self.params.panogif;
            let est = self.rendered_cache.estimated_entry_bytes(panogif, debug);
            if est > 0 && self.rendered_cache.would_exceed_budget(est) {
                self.is_pre_rendering = false;
                self.prerender_budget_reached = true;
                self.rendering_frame = None;
                self.report(Notice::warning(
                    "RAM preview cache reached its 1.5 GB limit — remaining frames will render on demand.",
                ));
            } else if let Some(seq) = &self.sequence {
                let total = seq.frame_count();
                let mut next_to_cache: Option<usize> = None;
                for i in 0..total {
                    let idx = (self.current_frame + i) % total;
                    if !self.rendered_cache.contains_key(&(panogif, debug, idx)) {
                        next_to_cache = Some(idx);
                        break;
                    }
                }

                if let Some(frame_idx) = next_to_cache {
                    let cancel_token = Arc::new(AtomicBool::new(false));
                    self.current_cancel_token = Arc::clone(&cancel_token);

                    let req = RenderRequest {
                        frame_idx,
                        params: self.params,
                        sequence: Arc::clone(seq),
                        cancel_token,
                        seq_gen: self.seq_gen,
                    };
                    self.is_rendering = true;
                    self.rendering_frame = Some(frame_idx);
                    let _ = self.render_tx.send(req);
                } else {
                    self.is_pre_rendering = false;
                    self.rendering_frame = None;
                }
            }
        }

        if self.is_playing || self.is_rendering || self.is_pre_rendering {
            ctx.request_repaint();
        }

        if let Some(seq) = &self.sequence {
            if let Some((_, _, is_done)) = seq.extraction_status() {
                if !is_done {
                    ctx.request_repaint_after(std::time::Duration::from_millis(200));
                }
            }
        }

        if let Some(handle) = &self.export_handle {
            while let Ok(progress) = handle.progress_rx.try_recv() {
                if progress.is_complete || progress.error.is_some() {
                    self.export_progress = Some(progress);
                    self.export_handle = None;
                    break;
                } else {
                    self.export_progress = Some(progress);
                }
            }
        }

        // Top Header Bar
        egui::TopBottomPanel::top("top_panel").show(ctx, |ui| {
            ui.add_space(4.0);
            self.show_notice_bar(ui);
            // Row 1: Mode Switcher & Media Info
            ui.horizontal(|ui| {
                ui.heading("Teffy");
                ui.separator();

                // Mode Tabs
                let is_fill = !self.params.panogif;
                if ui
                    .selectable_label(is_fill, egui::RichText::new("Border Fill Mode").strong())
                    .on_hover_text("Temporal Border Fill Mode:\nInfill missing borders and corners caused by leveling, rotation, stabilization, or zooming using SIMD temporal search.")
                    .clicked()
                {
                    if self.params.panogif {
                        self.params.panogif = false;
                        self.request_render();
                    }
                }

                let is_panogif = self.params.panogif;
                if ui
                    .selectable_label(is_panogif, egui::RichText::new("Progressive Panorama (Panogif)").strong())
                    .on_hover_text("Progressive Panorama (Panogif) Mode:\nUn-pan the camera shot into an expanding fixed-scene progressive panorama canvas as the video plays.")
                    .clicked()
                {
                    if !self.params.panogif {
                        self.params.panogif = true;
                        self.request_render();
                    }
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if let Some(seq) = &self.sequence {
                        let total = seq.frame_count();
                        let audio_tag = if let Some(audio) = seq.audio_info() {
                            format!(" • 🔊 {} ({}Hz, {}ch)", audio.codec.to_uppercase(), audio.sample_rate, audio.channels)
                        } else {
                            "".to_string()
                        };

                        // One meter, not two side by side. Decoding always
                        // finishes first, so it takes the slot while it runs;
                        // the cache meter takes over afterwards, and neither
                        // appears once there is nothing left to report.
                        let decoding = seq
                            .extraction_status()
                            .filter(|(_, _, done)| !done)
                            .map(|(extracted, total_v, _)| {
                                (extracted as f32 / total_v.max(1) as f32, format!("Decoding {}/{}", extracted, total_v))
                            });
                        let cached_renders = self.cached_count();
                        let caching = self.is_pre_rendering.then(|| {
                            (
                                cached_renders as f32 / total.max(1) as f32,
                                format!("Rendering {}/{}", cached_renders, total),
                            )
                        });

                        if let Some((pct, text)) = decoding.or(caching) {
                            ui.spinner();
                            ui.add(
                                egui::ProgressBar::new(pct)
                                    .text(text)
                                    .desired_width(160.0),
                            )
                            .on_hover_text(
                                "Frames are being prepared in the background. Scrubbing and playback stay responsive.",
                            );
                        } else if total > 0 && cached_renders == total {
                            ui.label(egui::RichText::new("✓ all frames cached").small().color(theme::OK))
                                .on_hover_text("Every frame is rendered and held in RAM, so playback is instant.");
                        }

                        ui.label(format!(
                            "{} • {}x{} @ {:.2}fps{}",
                            seq.name(),
                            seq.width(),
                            seq.height(),
                            seq.fps(),
                            audio_tag
                        ))
                        .on_hover_text("Sequence information: filename, dimensions, frame rate, and audio stream properties");
                    }
                });
            });

            ui.add_space(2.0);
            ui.separator();
            ui.add_space(2.0);

            // Row 2: Media and Export Actions Toolbar
            ui.horizontal(|ui| {
                let video_btn = ui
                    .add_enabled(self.ffmpeg_available, egui::Button::new("Open video…"))
                    .on_hover_text("Open a video file. Audio is extracted and frames decode in the background.");
                if !self.ffmpeg_available {
                    video_btn.clone().on_disabled_hover_text(
                        "Requires FFmpeg on PATH. Install it and restart Teffy.",
                    );
                }
                if video_btn.clicked() {
                    self.open_video_dialog();
                }

                if ui
                    .button("Open image sequence…")
                    .on_hover_text("Open a folder of numbered images (PNG, JPEG, TIFF, EXR)")
                    .clicked()
                {
                    self.open_folder_dialog();
                }

                if ui
                    .button("Demo footage")
                    .on_hover_text("Load the built-in synthetic clip with simulated pan and rotation")
                    .clicked()
                {
                    self.load_demo();
                }

                ui.separator();

                let export_btn_label = if self.params.panogif {
                    "Export Panogif Animation / Video..."
                } else {
                    "Export Reconstructed Video / Sequence..."
                };
                if ui
                    .button(export_btn_label)
                    .on_hover_text(if self.params.panogif {
                        "Export the full progressive panorama canvas animation to GIF or video"
                    } else {
                        "Open the batch export dialog to render the reconstructed sequence to video or image files"
                    })
                    .clicked()
                {
                    if self.export_handle.is_none() {
                        self.export_progress = None;
                    }
                    self.show_export_modal = true;
                }
            });
            ui.add_space(2.0);
        });

        // Bottom Timeline & Playback Panel
        egui::TopBottomPanel::bottom("bottom_panel").show(ctx, |ui| {
            ui.add_space(6.0);
            let seq_info = self.sequence.as_ref().map(|s| (s.frame_count(), s.audio_info().map(|a| a.codec.clone()), s.extraction_status()));
            if let Some((total, audio_codec, ext_status)) = seq_info {
                let max_frame = total.saturating_sub(1);

                if let Some((extracted, total_v, is_done)) = ext_status {
                    if !is_done {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            let pct = extracted as f32 / total_v.max(1) as f32;
                            ui.label(egui::RichText::new(format!("Background video decoding: {} / {} frames ready ({:.0}%) — you can scrub/play available frames immediately", extracted, total_v, pct * 100.0)).color(theme::WARN))
                                .on_hover_text("FFmpeg is decoding video frames in the background. Playback and scrubbing are fully responsive for decoded frames.");
                        });
                        ui.add_space(2.0);
                    }
                }

                ui.horizontal(|ui| {
                    // Every one of these used to stay enabled at the ends of
                    // the timeline and silently do nothing when clicked.
                    let at_start = self.current_frame == 0;
                    let at_end = self.current_frame >= max_frame;

                    if ui
                        .add_enabled(!at_start, egui::Button::new("⏮"))
                        .on_hover_text("Go to the first frame  (Home)")
                        .clicked()
                    {
                        self.seek_to(0);
                    }

                    if ui
                        .add_enabled(!at_start, egui::Button::new("◀"))
                        .on_hover_text("Step back one frame  (Left arrow, or Shift for ten)")
                        .clicked()
                    {
                        self.seek_to(self.current_frame.saturating_sub(1));
                    }

                    // Fixed width: the label alternates between two lengths, and
                    // letting it resize shunted every widget to its right.
                    let play_label = if self.is_playing { "⏸ Pause" } else { "▶ Play" };
                    if ui
                        .add_sized([80.0, 24.0], egui::Button::new(play_label))
                        .on_hover_text("Play or pause, with synchronised audio  (Space)")
                        .clicked()
                    {
                        let now_playing = !self.is_playing;
                        self.set_playing(now_playing);
                    }

                    if ui
                        .add_enabled(!at_end, egui::Button::new("▶"))
                        .on_hover_text("Step forward one frame  (Right arrow, or Shift for ten)")
                        .clicked()
                    {
                        self.seek_to(self.current_frame + 1);
                    }

                    if ui
                        .add_enabled(!at_end, egui::Button::new("⏭"))
                        .on_hover_text("Go to the last frame  (End)")
                        .clicked()
                    {
                        self.seek_to(max_frame);
                    }

                    ui.separator();
                    ui.checkbox(&mut self.loop_playback, "Loop")
                        .on_hover_text("Return to the first frame instead of stopping at the end");

                    ui.label("Rate:").on_hover_text("Preview playback rate");
                    let source_fps = self.sequence.as_ref().map(|s| s.fps());
                    egui::ComboBox::from_id_salt("fps_combo")
                        .selected_text(format_fps(self.playback_fps))
                        .width(96.0)
                        .show_ui(ui, |ui| {
                            // A 48 or 59.94 source used to leave the combo
                            // showing a rate matching no entry, which just
                            // reads as broken.
                            if let Some(fps) = source_fps {
                                ui.selectable_value(
                                    &mut self.playback_fps,
                                    fps,
                                    format!("Source ({})", format_fps(fps)),
                                )
                                .on_hover_text("Play at the rate the media was recorded at");
                                ui.separator();
                            }
                            for (rate, note) in [
                                (23.976_f32, "Cinema"),
                                (24.0, "Film"),
                                (25.0, "PAL"),
                                (29.97, "NTSC"),
                                (30.0, "Video"),
                                (50.0, "PAL high rate"),
                                (59.94, "NTSC high rate"),
                                (60.0, "High rate"),
                            ] {
                                ui.selectable_value(&mut self.playback_fps, rate, format_fps(rate))
                                    .on_hover_text(note);
                            }
                        });

                    // Audio controls if audio is present
                    if let Some(codec) = &audio_codec {
                        ui.separator();
                        let mute_label = if self.audio_player.muted { "🔇" } else { "🔊" };
                        if ui.button(mute_label).on_hover_text("Mute / Unmute audio playback").clicked() {
                            let new_m = !self.audio_player.muted;
                            self.audio_player.set_muted(new_m);
                        }
                        let mut vol = self.audio_player.volume;
                        let vol_pct = (vol * 100.0).round();
                        if ui
                            .add_sized([60.0, 18.0], egui::Slider::new(&mut vol, 0.0..=1.0).show_value(false))
                            .on_hover_text(format!("Audio Volume: {:.0}%", vol_pct))
                            .changed()
                        {
                            self.audio_player.set_volume(vol);
                        }
                        ui.label(format!("{} Audio", codec.to_uppercase()))
                            .on_hover_text("Detected audio stream codec in loaded video");
                    }

                    ui.separator();
                    ui.monospace(format_timecode(self.current_frame, self.playback_fps))
                        .on_hover_text("Timecode at the playhead (hours : minutes : seconds : frames)");
                    ui.monospace(format!("{} / {}", self.current_frame, max_frame))
                        .on_hover_text("Playhead frame and last frame of the sequence");

                    // Render status lives in the viewport HUD only. It used to
                    // be reported here, in the top bar, and in the HUD at once
                    // — three readouts of one fact, in near-identical wording
                    // and two different shades of the same amber.

                    ui.separator();
                    // Pre-render Button
                    let cached_renders = self.cached_count();
                    let cache_mb = self.rendered_cache.total_bytes() as f64 / (1024.0 * 1024.0);
                    let budget_mb = self.rendered_cache.budget_bytes() as f64 / (1024.0 * 1024.0);
                    if self.is_pre_rendering {
                        if ui
                            .button("⏹ Stop Cache")
                            .on_hover_text(format!(
                                "Stop background timeline pre-rendering ({:.0} / {:.0} MB used)",
                                cache_mb, budget_mb
                            ))
                            .clicked()
                        {
                            self.is_pre_rendering = false;
                            if self.rendering_frame != Some(self.current_frame) {
                                self.current_cancel_token.store(true, Ordering::SeqCst);
                                self.is_rendering = false;
                                self.rendering_frame = None;
                            }
                        }
                    } else if cached_renders < total {
                        let label = if self.prerender_budget_reached {
                            "Pre-render"
                        } else {
                            "Pre-render All"
                        };
                        let tip = if self.prerender_budget_reached {
                            format!(
                                "RAM preview cache is full ({:.0} / {:.0} MB). Click to cache forward from the playhead.",
                                cache_mb, budget_mb
                            )
                        } else {
                            format!(
                                "Pre-render frames into the RAM preview cache (up to {:.0} MB; {:.0} MB used).",
                                budget_mb, cache_mb
                            )
                        };
                        if ui.button(label).on_hover_text(tip).clicked() {
                            self.prerender_budget_reached = false;
                            self.is_pre_rendering = true;
                        }
                    } else {
                        ui.label(egui::RichText::new("✓ 100% Cached").color(theme::OK))
                            .on_hover_text(format!(
                                "All frames rendered in cache ({:.0} / {:.0} MB)",
                                cache_mb, budget_mb
                            ));
                    }
                });

                ui.add_space(3.0);

                // --- Visual Render Cache Track & Interactive Scrubber Bar ---
                // One track, not two. There used to be an 8px cache strip and,
                // two pixels below it, a plain slider scrubbing the same
                // playhead — two controls doing one job, the taller of them
                // still only 8px of drag target.
                let track_height = 26.0;
                let (track_rect, track_response) = ui.allocate_exact_size(
                    egui::vec2(ui.available_width(), track_height),
                    egui::Sense::click_and_drag(),
                );
                let track_response = track_response
                    .on_hover_cursor(egui::CursorIcon::ResizeHorizontal)
                    .on_hover_text("Click or drag to scrub. The bar below the track shows how much is decoded and how much is rendered into RAM.");

                // `interact_pointer_pos` keeps the drag alive past the ends of
                // the track; `hover_pos` used to abandon it.
                if let Some(pos) = track_response.interact_pointer_pos() {
                    if track_response.clicked() || track_response.dragged() {
                        let frac = ((pos.x - track_rect.left()) / track_rect.width().max(1.0)).clamp(0.0, 1.0);
                        self.seek_to((frac * max_frame as f32).round() as usize);
                    }
                }

                let painter = ui.painter_at(track_rect.expand(2.0));
                let bar = egui::Rect::from_min_size(
                    egui::pos2(track_rect.left(), track_rect.bottom() - 9.0),
                    egui::vec2(track_rect.width(), 7.0),
                );
                painter.rect_filled(bar, 2.0, theme::TRACK_EMPTY);

                if total > 0 {
                    if let Some((extracted, total_v, _)) = ext_status {
                        if total_v > 0 {
                            let dec_w = bar.width() * (extracted as f32 / total_v as f32).clamp(0.0, 1.0);
                            painter.rect_filled(
                                egui::Rect::from_min_size(bar.left_top(), egui::vec2(dec_w, bar.height())),
                                2.0,
                                theme::TRACK_DECODED,
                            );
                        }
                    }

                    // Cached frames, coalesced into runs so a full cache is one
                    // rectangle rather than several hundred.
                    let step_w = bar.width() / total as f32;
                    let mut span_start: Option<usize> = None;
                    let paint_span = |start: usize, end: usize| {
                        let x1 = bar.left() + start as f32 * step_w;
                        let x2 = bar.left() + end as f32 * step_w;
                        painter.rect_filled(
                            egui::Rect::from_min_max(
                                egui::pos2(x1, bar.top()),
                                egui::pos2(x2.max(x1 + 1.0), bar.bottom()),
                            ),
                            1.5,
                            theme::TRACK_CACHED,
                        );
                    };
                    for i in 0..total {
                        let is_cached = self.rendered_cache.contains_key(&self.cache_key(i));
                        match (is_cached, span_start) {
                            (true, None) => span_start = Some(i),
                            (false, Some(start)) => {
                                paint_span(start, i);
                                span_start = None;
                            }
                            _ => {}
                        }
                    }
                    if let Some(start) = span_start {
                        paint_span(start, total);
                    }

                    // Second ticks, so the track reads as time and not just as
                    // a proportion.
                    let secs_total = total as f32 / self.playback_fps.max(1.0);
                    if secs_total > 0.0 {
                        let tick_step = if secs_total > 240.0 {
                            60.0
                        } else if secs_total > 60.0 {
                            10.0
                        } else {
                            1.0
                        };
                        let mut t = tick_step;
                        while t < secs_total {
                            let x = track_rect.left() + (t / secs_total) * track_rect.width();
                            painter.line_segment(
                                [egui::pos2(x, track_rect.top() + 2.0), egui::pos2(x, track_rect.top() + 7.0)],
                                egui::Stroke::new(1.0, theme::RULE),
                            );
                            t += tick_step;
                        }
                    }

                    // Playhead: a real handle, not a hairline.
                    let cur_x = track_rect.left()
                        + (self.current_frame as f32 / max_frame.max(1) as f32) * track_rect.width();
                    painter.line_segment(
                        [egui::pos2(cur_x, track_rect.top()), egui::pos2(cur_x, track_rect.bottom())],
                        egui::Stroke::new(1.5, theme::PLAYHEAD),
                    );
                    let handle = egui::Rect::from_center_size(
                        egui::pos2(cur_x, track_rect.top() + 7.0),
                        egui::vec2(11.0, 14.0),
                    );
                    painter.rect(
                        handle,
                        2.0,
                        theme::PLAYHEAD,
                        egui::Stroke::new(1.0, theme::GROUND),
                    );
                }

                // The bands carry meaning that was previously only reachable by
                // hovering the track you had already stopped looking at.
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    for (i, (color, text)) in [
                        (theme::TRACK_DECODED, "decoded"),
                        (theme::TRACK_CACHED, "rendered"),
                        (theme::PLAYHEAD, "playhead"),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        if i > 0 {
                            ui.add_space(6.0);
                        }
                        let (r, _) = ui.allocate_exact_size(egui::vec2(9.0, 9.0), egui::Sense::hover());
                        ui.painter().rect_filled(r, 2.0, color);
                        ui.label(egui::RichText::new(text).small().color(theme::INK_DIM));
                    }
                });
            }
            ui.add_space(4.0);
        });

        // Right Parameter Controls Panel
        egui::SidePanel::right("params_panel")
            .resizable(true)
            .default_width(360.0)
            .min_width(320.0)
            .max_width(560.0)
            .show(ctx, |ui| {
                ui.add_space(6.0);
                let cost_line = self.cost_summary(
                    self.sequence.as_ref().map_or(1, |s| s.frame_count()).max(1),
                );
                egui::ScrollArea::vertical().show(ui, |ui| {
                    let mut changed = false;
                    let mut refold_requested = false;

                    // One measured line, at the top, replacing four fabricated
                    // per-stage estimates that were repeated into 41 tooltips.
                    ui.label(
                        egui::RichText::new(&cost_line)
                            .small()
                            .color(theme::INK_MID),
                    )
                    .on_hover_text(
                        "Measured from the last few renders, so it reflects the resolution, \
                         search window and span actually in use.",
                    );
                    ui.add_space(6.0);

                    let purple = theme::STAGE_TRACK;
                    let amber = theme::STAGE_PANO;
                    let blue = theme::STAGE_GEOM;
                    let green = theme::STAGE_RESOLVE;

                    // Five expert dials sit behind this. Their own tooltips are
                    // what gave them away as expert dials.
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut self.show_advanced, "Advanced controls")
                            .on_hover_text(
                                "Show ghost rejection, first-writer weight, temporal decay, \
                                 nearest-frame priority and the tracking model.",
                            );
                    });
                    let show_advanced = self.show_advanced;
                    ui.add_space(4.0);

                    if self.params.panogif {
                        // ==========================================
                        // PANOGIF STUDIO CONTROLS & DIAGNOSTICS
                        // ==========================================
                        ui.group(|ui| {
                            ui.horizontal(|ui| {
                                ui.label(egui::RichText::new("PROGRESSIVE PANORAMA STUDIO").strong().color(amber))
                                    .on_hover_text("PANOGIF PROGRESSIVE PANORAMA\n\n• Renders in stationary canvas space instead of frame space\n• The camera motion is inverted and stabilized into an expanding global canvas\n• The live video frame travels across the accumulated scenery\n• Earliest-writer persistence: each cell records the shot's first pass\n• Instantaneous scrubbing with zero re-decode overhead");
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    ui.label(egui::RichText::new("Canvas Space").small().strong().color(amber))
                                        .on_hover_text("Rendering in global fixed-scene canvas space rather than moving camera frame space.");
                                });
                            });
                            ui.label(
                                egui::RichText::new("Shot un-panner: scene stands still while the live frame drifts across an accumulated background.")
                                    .italics()
                                    .small()
                                    .color(theme::INK_MID),
                            );
                        });

                        ui.add_space(4.0);

                        // Motion Tracking Group
                        ui.group(|ui| {
                            ui.label(egui::RichText::new("Camera Motion Solver:").strong().color(purple));
                            ui.label(
                                egui::RichText::new("Solves camera trajectory across all frames to anchor the panoramic canvas.")
                                    .small()
                                    .color(theme::INK_MID),
                            );
                            ui.add_space(2.0);
                            ui.horizontal(|ui| {
                                changed |= ui
                                    .radio_value(&mut self.params.motion_mode, MotionMode::Hybrid, "Hybrid")
                                    .on_hover_text("Hybrid: Lucas-Kanade optical flow seeded with analytic estimate (recommended)")
                                    .changed();
                                changed |= ui
                                    .radio_value(&mut self.params.motion_mode, MotionMode::Estimated, "Estimated")
                                    .on_hover_text("Estimated: Pure optical flow tracking")
                                    .changed();
                                changed |= ui
                                    .radio_value(&mut self.params.motion_mode, MotionMode::Analytic, "Analytic")
                                    .on_hover_text("Analytic: Direct geometric transform without tracking")
                                    .changed();
                            });
                        });

                        ui.add_space(4.0);

                        // Photometric Exposure Group
                        ui.group(|ui| {
                            ui.label(egui::RichText::new("Photometric Alignment:").strong().color(amber));
                            changed |= ui
                                .checkbox(&mut self.params.panogif_exposure, "Match exposure across the canvas")
                                .on_hover_text("Measures linear-light channel gains between adjacent frames on their overlapping regions, normalizing all footage to the anchor frame's exposure. Prevents auto-exposure drift banding.")
                                .changed();
                        });

                        ui.add_space(4.0);

                        // Live Frame & Canvas Display Settings
                        ui.group(|ui| {
                            ui.label(egui::RichText::new("Canvas & Live View Options:").strong().color(blue));
                            changed |= ui
                                .checkbox(&mut self.params.panogif_show_live, "Composite Live Frame Window")
                                .on_hover_text("Show the current video frame drifting across the stationary panorama canvas (uncheck to view pure accumulated background)")
                                .changed();

                            ui.add_space(2.0);
                            ui.horizontal(|ui| {
                                ui.label("Background Fill:")
                                    .on_hover_text("Color or transparency used for areas of the global canvas not yet reached by camera motion");
                                changed |= ui
                                    .radio_value(&mut self.params.panogif_bg_mode, 0, "Black")
                                    .on_hover_text("Uncovered canvas areas filled with pure black")
                                    .changed();
                                changed |= ui
                                    .radio_value(&mut self.params.panogif_bg_mode, 1, "Charcoal")
                                    .on_hover_text("Uncovered canvas areas filled with dark charcoal")
                                    .changed();
                                changed |= ui
                                    .radio_value(&mut self.params.panogif_bg_mode, 2, "Transparent")
                                    .on_hover_text("Uncovered canvas areas left transparent (alpha = 0)")
                                    .changed();
                            });
                        });

                        ui.add_space(4.0);

                        // Real-time Canvas Status & Metrics HUD
                        if let Some(stats) = self.panogif_stats {
                            ui.group(|ui| {
                                ui.label(egui::RichText::new("Live Canvas Diagnostics").strong().color(green))
                                    .on_hover_text("Real-time metrics for progressive panorama canvas dimensions, memory consumption, scale factor, and scene accumulation");
                                ui.label(
                                    egui::RichText::new(format!("Dimensions: {} × {} px", stats.canvas_w, stats.canvas_h))
                                        .strong()
                                )
                                .on_hover_text("Total pixel width and height of the accumulated global panorama canvas");

                                let mb = stats.memory_bytes as f64 / (1024.0 * 1024.0);
                                ui.label(format!("Memory Usage: {:.1} MB / 2,048 MB (2 GB ceiling)", mb))
                                    .on_hover_text("RAM allocated for the global panorama accumulation canvas (bounded by 2 GB safety ceiling)");

                                if (stats.scale - 1.0).abs() > 1e-4 {
                                    ui.label(egui::RichText::new(format!("Scale: {:.1}% (fitted to 2GB budget)", stats.scale * 100.0)).color(amber))
                                        .on_hover_text("Resolution scale factor applied to fit within the 2 GB memory ceiling (100% = full native resolution)");
                                } else {
                                    ui.label("Scale: 100% (1:1 native source pixel scale)")
                                        .on_hover_text("Full 1:1 native source pixel scale maintained across canvas");
                                }

                                ui.label(format!("Tracked Run: Frames {} ..= {} (Anchor: {})", stats.run_lo, stats.run_hi, stats.anchor))
                                    .on_hover_text("Range of continuous frames linked by optical flow tracking without camera cuts");

                                let through_str = stats.through.map_or("None".to_string(), |t| format!("Frame {}", t));
                                ui.label(format!("Accumulated Through: {}", through_str))
                                    .on_hover_text("Latest video frame folded into the stationary canvas accumulator");

                                ui.add_space(2.0);
                                let cov_pct = (stats.coverage * 100.0).clamp(0.0, 100.0);
                                ui.add(egui::ProgressBar::new(stats.coverage as f32).text(format!("Scene Coverage: {:.1}%", cov_pct)))
                                    .on_hover_text(format!("{:.1}% of the swept panorama canvas has been visited and filled by footage", cov_pct));
                            });
                        }

                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            if ui.button("Re-fold canvas").on_hover_text("Discard the accumulated canvas and rebuild it from the current run. Use this after the tracking model or exposure settings change, or if the canvas has drifted.").clicked() {
                                refold_requested = true;
                            }
                            if ui
                                .button("Export…")
                                .on_hover_text("Open the export dialog, preset to animated GIF")
                                .clicked()
                            {
                                // The tooltip used to promise canvas presets and
                                // set none.
                                self.export_format = ExportFormat::Gif;
                                self.export_progress = None;
                                self.show_export_modal = true;
                            }
                        });
                    } else {
                        // Stages 1 and 2 are set-once-and-forget; 3 and 4 are
                        // the ones you iterate on, so only those start open.
                        // Everything used to render expanded at all times —
                        // about 1,400px of controls in a panel a third that
                        // tall at the minimum window size.
                        stage_section(ui, 1, "Motion tracking", purple, false, |ui| {
                            ui.label(
                                egui::RichText::new(
                                    "Solves the camera path between consecutive frames with pyramidal \
                                     Lucas-Kanade. The trajectory is cached for the whole session.",
                                )
                                .small()
                                .color(theme::INK_MID),
                            );

                            ui.add_space(3.0);
                            ui.horizontal(|ui| {
                                changed |= ui
                                    .radio_value(&mut self.params.motion_mode, MotionMode::Hybrid, "Hybrid")
                                    .on_hover_text("Hybrid: Seeds the Lucas-Kanade optical flow solver with the analytic transform, then refines it. Best accuracy and recommended default.")
                                    .changed();
                                changed |= ui
                                    .radio_value(&mut self.params.motion_mode, MotionMode::Estimated, "Estimated")
                                    .on_hover_text("Estimated: Pure optical flow tracking using multi-resolution pyramidal Lucas-Kanade without prior transform assumptions.")
                                    .changed();
                                changed |= ui
                                    .radio_value(&mut self.params.motion_mode, MotionMode::Analytic, "Analytic")
                                    .on_hover_text("Analytic: Strictly trust the geometry transform parameters without optical flow tracking. Best for exact stabilized camera keyframes.")
                                    .changed();
                            });
                        });

                        ui.add_space(4.0);

                        stage_section(ui, 2, "Panorama background", amber, false, |ui| {
                            ui.label(
                                egui::RichText::new(
                                    "Folds every frame in the span into one stationary background \
                                     canvas, reused across neighbouring frames in the run.",
                                )
                                .small()
                                .color(theme::INK_MID),
                            );

                            ui.add_space(3.0);
                            param_grid(ui, "stage2_grid", |ui| {
                                param_row(
                                    ui,
                                    "Span",
                                    "How many frames around the playhead are folded into the background canvas. Zero turns the panorama off.",
                                    |ui| {
                                        changed |= ui
                                            .add(
                                                egui::Slider::new(&mut self.params.pano_span, 0..=120)
                                                    .suffix(" frames"),
                                            )
                                            .changed();
                                    },
                                );

                                if show_advanced {
                                    param_row(
                                        ui,
                                        "Ghost rejection",
                                        "How far a sample's brightness may stray from the consensus before it is treated as something that moved through the shot rather than part of the scene. Lower is stricter.",
                                        |ui| {
                                            changed |= ui
                                                .add(egui::Slider::new(
                                                    &mut self.params.ghost_threshold,
                                                    0.01..=1.00,
                                                ))
                                                .changed();
                                        },
                                    );

                                    param_row(
                                        ui,
                                        "First writer",
                                        "0 averages every frame that saw a cell, which is quieter on noise. 1 keeps whichever frame got there first, which stays sharp but cannot vote out a passing object.",
                                        |ui| {
                                            changed |= ui
                                                .add(egui::Slider::new(
                                                    &mut self.params.pano_first_writer,
                                                    0.0..=1.0,
                                                ))
                                                .changed();
                                        },
                                    );
                                }
                            });
                        });

                        stage_section(ui, 3, "Geometry and search", blue, true, |ui| {
                            ui.label(
                                egui::RichText::new(
                                    "Applies the transform, works out which pixels are missing, \
                                     and gathers them from neighbouring frames.",
                                )
                                .small()
                                .color(theme::INK_MID),
                            );

                            ui.add_space(3.0);
                            ui.label(egui::RichText::new("Geometry").strong())
                                .on_hover_text("Choose whether rotation and translation are applied directly in Teffy or were applied upstream in your NLE");
                            ui.horizontal(|ui| {
                                changed |= ui
                                    .radio_value(&mut self.params.transform_mode, TransformMode::ApplyHere, "Apply Rotation Here")
                                    .on_hover_text("Teffy rotates and shifts the footage directly. Uncovered border holes are calculated analytically with mathematical precision.")
                                    .changed();
                                changed |= ui
                                    .radio_value(&mut self.params.transform_mode, TransformMode::PreTransformed, "Pre-Transformed")
                                    .on_hover_text("Footage was already rotated or stabilized upstream in an NLE/compositor. Border holes and black edges are detected automatically from image data.")
                                    .changed();
                            });

                            if self.params.transform_mode == TransformMode::ApplyHere {
                                param_grid(ui, "stage3_geom", |ui| {
                                    param_row(
                                        ui,
                                        "Rotation",
                                        "Counter-clockwise rotation. The corners this uncovers are what gets filled.",
                                        |ui| {
                                            ui.horizontal(|ui| {
                                                changed |= ui
                                                    .add(
                                                        egui::Slider::new(
                                                            &mut self.params.rotation_degrees,
                                                            -180.0..=180.0,
                                                        )
                                                        .suffix("°")
                                                        .step_by(0.1),
                                                    )
                                                    .changed();
                                                for (angle, label) in
                                                    [(-90.0, "-90"), (0.0, "0"), (90.0, "+90"), (180.0, "180")]
                                                {
                                                    if ui
                                                        .small_button(label)
                                                        .on_hover_text(format!("Set rotation to {}°", angle))
                                                        .clicked()
                                                    {
                                                        self.params.rotation_degrees = angle;
                                                        changed = true;
                                                    }
                                                }
                                            });
                                        },
                                    );

                                    param_row(
                                        ui,
                                        "Scale",
                                        "Zoom about the centre. Below 1.0 pulls the frame in and exposes border all the way round.",
                                        |ui| {
                                            ui.horizontal(|ui| {
                                                changed |= ui
                                                    .add(egui::Slider::new(&mut self.params.scale, 0.5..=2.0))
                                                    .changed();
                                                if ui.small_button("1.0").on_hover_text("Back to 100%").clicked() {
                                                    self.params.scale = 1.0;
                                                    changed = true;
                                                }
                                            });
                                        },
                                    );

                                    param_row(ui, "Pan X", "Horizontal shift, in pixels.", |ui| {
                                        changed |= ui
                                            .add(
                                                egui::Slider::new(&mut self.params.pan_x, -200.0..=200.0)
                                                    .suffix(" px"),
                                            )
                                            .changed();
                                    });
                                    param_row(ui, "Pan Y", "Vertical shift, in pixels.", |ui| {
                                        changed |= ui
                                            .add(
                                                egui::Slider::new(&mut self.params.pan_y, -200.0..=200.0)
                                                    .suffix(" px"),
                                            )
                                            .changed();
                                    });
                                });
                            }

                            ui.add_space(6.0);
                            ui.label(egui::RichText::new("Temporal search").strong());
                            param_grid(ui, "stage3_search", |ui| {
                                param_row(
                                    ui,
                                    "Window",
                                    "How far in time to look for a frame that saw the missing pixel. Reaching further fills bigger holes and costs more.",
                                    |ui| {
                                        changed |= ui
                                            .add(
                                                egui::Slider::new(&mut self.params.temporal_window, 0..=32)
                                                    .suffix(" frames"),
                                            )
                                            .changed();
                                    },
                                );
                            });

                            changed |= ui
                                .checkbox(&mut self.params.use_future, "Search forward in time too")
                                .on_hover_text("Look at T+1, T+2 … as well as T-1, T-2 …, which doubles the reach and fills border that is only revealed later in the shot.")
                                .changed();

                            changed |= ui
                                .checkbox(&mut self.params.match_exposure, "Match exposure")
                                .on_hover_text("Measure how each borrowed frame was exposed relative to this one, over the region they share and in linear light, then correct it before it fills the border.

Auto-exposure and auto-white-balance drift otherwise leave the border a different brightness and colour from the frame around it, which feathering the seam cannot fix. Also makes ghost rejection meaningful: that gate compares luma, and cannot otherwise tell an exposure change from a moving object.")
                                .changed();

                            if show_advanced {
                                param_grid(ui, "stage3_adv", |ui| {
                                    param_row(
                                        ui,
                                        "Tracking model",
                                        "What the motion solver assumes about brightness. Lucas-Kanade expects a pixel to keep its value between frames, and auto-exposure breaks that across the whole frame at once, so the solve chases the light instead of the scene.",
                                        |ui| {
                                            let before = self.params.track_model;
                                            egui::ComboBox::from_id_salt("track_model")
                                                .selected_text(track_model_label(self.params.track_model))
                                                .show_ui(ui, |ui| {
                                                    ui.selectable_value(&mut self.params.track_model, TrackModel::Auto, "Auto")
                                                        .on_hover_text("Solve the first few pairs with every model, score each on the original frames, and commit to the best supported. Four solves per probed pair, then nothing.");
                                                    ui.selectable_value(&mut self.params.track_model, TrackModel::Raw, "Raw luma")
                                                        .on_hover_text("The original behaviour. Fastest, and fine wherever exposure is steady.");
                                                    ui.selectable_value(&mut self.params.track_model, TrackModel::LocalContrast, "Local contrast")
                                                        .on_hover_text("Rewrites the tracking signal as local contrast, removing any gain constant over a small window - including light falling on one side of the scene only. Costs contrast in genuinely flat regions.");
                                                    ui.selectable_value(&mut self.params.track_model, TrackModel::GainBias, "Gain + bias")
                                                        .on_hover_text("Keeps the texture and fits a brightness change inside the solve. Better on clean flat footage; cannot describe a change that varies across the frame.");
                                                    ui.selectable_value(&mut self.params.track_model, TrackModel::StaticPrior, "Static prior")
                                                        .on_hover_text("Lets the panorama consensus decide which pixels get a vote, so moving objects do not steer the camera path. Needs a panorama to exist first.");
                                                });
                                            changed |= before != self.params.track_model;
                                        },
                                    );

                                    param_row(
                                        ui,
                                        "Decay",
                                        "How sharply the weight falls off with temporal distance. Around 0.70 favours the nearest frames and stays sharp; around 0.95 averages more of them and stays quiet.",
                                        |ui| {
                                            changed |= ui
                                                .add(egui::Slider::new(
                                                    &mut self.params.temporal_decay,
                                                    0.50..=1.00,
                                                ))
                                                .changed();
                                        },
                                    );
                                });
                            }
                        });

                        ui.add_space(4.0);

                        stage_section(ui, 4, "Composite and blend", green, true, |ui| {
                            ui.label(
                                egui::RichText::new(
                                    "The final resolve. Changes here re-blend the frame without \
                                     re-running anything above.",
                                )
                                .small()
                                .color(theme::INK_MID),
                            );

                            // View Mode moved to the viewport overlay: it is a
                            // viewport control, and burying the app's most-used
                            // selector below four stage groups meant scrolling
                            // to it every time.

                            ui.add_space(2.0);
                            param_grid(ui, "stage4_grid", |ui| {
                                if show_advanced {
                                    param_row(
                                        ui,
                                        "Nearest wins",
                                        "Who owns a border pixel when several frames saw it.\n\n1.0 = the temporally nearest frame that actually saw the pixel owns it outright, so the border is made of real pixels from one moment.\n0.0 = the whole search window is averaged: quieter on noisy footage, but it smears anything that moved or changed exposure between frames.\n\nA frame that only grazes a pixel with the edge of its own rectangle never owns it while a frame that saw it properly is still available, whatever this is set to.",
                                        |ui| {
                                            changed |= ui
                                                .add(egui::Slider::new(
                                                    &mut self.params.nearest_priority,
                                                    0.0..=1.0,
                                                ))
                                                .changed();
                                        },
                                    );
                                }

                                param_row(
                                    ui,
                                    "Border source",
                                    "0 takes the border from the nearest frame that saw it: sharper, and better through movement. 1 takes it from the panorama's vote: steadier, and better on a slow pan over a static scene.",
                                    |ui| {
                                        changed |= ui
                                            .add(egui::Slider::new(
                                                &mut self.params.border_source,
                                                0.0..=1.0,
                                            ))
                                            .changed();
                                    },
                                );

                                param_row(
                                    ui,
                                    "Feather",
                                    "Width of the soft transition where filled border meets original frame. Zero cuts hard.",
                                    |ui| {
                                        changed |= ui
                                            .add(
                                                egui::Slider::new(&mut self.params.feather, 0.0..=50.0)
                                                    .suffix(" px"),
                                            )
                                            .changed();
                                    },
                                );

                                param_row(
                                    ui,
                                    "Fallback",
                                    "What happens to border that no frame and no panorama ever reached.",
                                    |ui| {
                                        ui.vertical(|ui| {
                                            changed |= ui
                                                .radio_value(&mut self.params.fallback, FallbackFill::Diffuse, "Diffuse")
                                                .on_hover_text("Interpolates the surrounding content smoothly into what is left. Unlike Extend and Mirror it has no direction, so a deep hole goes soft instead of growing radial streaks. The default.")
                                                .changed();
                                            changed |= ui
                                                .radio_value(&mut self.params.fallback, FallbackFill::Extend, "Extend")
                                                .on_hover_text("Stretches the nearest valid border pixel outward. Every hole along a ray from the boundary gets the same pixel, so deep holes come out as radial streaks.")
                                                .changed();
                                            changed |= ui
                                                .radio_value(&mut self.params.fallback, FallbackFill::Mirror, "Mirror")
                                                .on_hover_text("Reflects the edge pixels back across the seam.")
                                                .changed();
                                            changed |= ui
                                                .radio_value(&mut self.params.fallback, FallbackFill::Transparent, "Transparent")
                                                .on_hover_text("Leaves it at zero alpha, for compositing downstream.")
                                                .changed();
                                        });
                                    },
                                );
                            });
                        });

                        ui.add_space(8.0);
                        if ui
                            .button("Reset parameters")
                            .on_hover_text("Return every processing parameter to its default. Does not touch the view or the loaded footage.")
                            .clicked()
                        {
                            // Preserve the mode: resetting parameters should not
                            // also throw the user out of Panogif.
                            let panogif = self.params.panogif;
                            self.params = GuiParams::default();
                            self.params.panogif = panogif;
                            changed = true;
                        }
                    }

                    if refold_requested {
                        self.refold_canvas();
                    } else if changed {
                        self.request_render();
                    }
                });
            });

        // Center Viewport Panel
        egui::CentralPanel::default().show(ctx, |ui| {
            let available_size = ui.available_size();
            if available_size.x <= 1.0 || available_size.y <= 1.0 {
                return;
            }

            let (rect, response) = ui.allocate_exact_size(available_size, egui::Sense::click_and_drag());

            // Primary-drag pans in every mode except the wipe, where it drives
            // the divider instead. Previously only middle and right dragged,
            // so the obvious gesture did nothing.
            let wipe_active = !self.params.panogif && self.view_mode == ViewMode::WipeSplit;
            let pan_with_primary = !wipe_active && response.dragged_by(egui::PointerButton::Primary);
            if pan_with_primary
                || response.dragged_by(egui::PointerButton::Middle)
                || response.dragged_by(egui::PointerButton::Secondary)
            {
                self.pan += response.drag_delta();
                ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
            }

            // Hover-gated: this read is of the global input state, so without
            // the guard, scrolling the parameter panel also zoomed the image.
            if response.hovered() {
                let scroll_delta = ui.input(|i| i.smooth_scroll_delta.y);
                if scroll_delta != 0.0 {
                    let factor = if scroll_delta > 0.0 { 1.1 } else { 0.9 };
                    let new_zoom = (self.zoom * factor).clamp(0.1, 10.0);
                    // Anchor the zoom under the cursor rather than the centre
                    // of the viewport, so the point being inspected stays put.
                    if let Some(cursor) = response.hover_pos() {
                        let focus = cursor - (rect.center() + self.pan);
                        self.pan -= focus * (new_zoom / self.zoom - 1.0);
                    }
                    self.zoom = new_zoom;
                }
            }

            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, 0.0, theme::GROUND);

            if let Some(tex) = &self.result_texture {
                let img_w = tex.size_vec2().x;
                let img_h = tex.size_vec2().y;

                let aspect = img_w / img_h.max(1.0);
                let fit_w = (rect.width() * 0.95).min(rect.height() * 0.95 * aspect);
                let fit_h = fit_w / aspect;
                self.fit_basis = Some((fit_w, img_w));

                let draw_w = fit_w * self.zoom;
                let draw_h = fit_h * self.zoom;
                let center = rect.center() + self.pan;
                let img_rect = egui::Rect::from_center_size(center, egui::vec2(draw_w, draw_h));

                if self.params.panogif {
                    // Panogif mode: always render the pure un-panned canvas image
                    painter.image(
                        tex.id(),
                        img_rect,
                        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                        egui::Color32::WHITE,
                    );
                } else {
                    match self.view_mode {
                        ViewMode::Result
                        | ViewMode::DebugFillMask
                        | ViewMode::DebugTemporalDepth
                        | ViewMode::DebugBorderOrigin => {
                            painter.image(tex.id(), img_rect, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), egui::Color32::WHITE);
                        }
                        ViewMode::Original => {
                            if let Some(orig_tex) = &self.original_texture {
                                painter.image(orig_tex.id(), img_rect, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), egui::Color32::WHITE);
                            }
                        }
                        ViewMode::SideBySide => {
                            // Height follows width. Halving the width while
                            // keeping the full height squashed both panes to
                            // roughly 0.48 of their real aspect — in the one
                            // mode whose whole job is judging the picture.
                            let gap = draw_w * 0.02;
                            let pane_w = (draw_w - gap) * 0.5;
                            let pane_h = pane_w / aspect;
                            let offset = (pane_w + gap) * 0.5;
                            let left_rect = egui::Rect::from_center_size(
                                egui::pos2(center.x - offset, center.y),
                                egui::vec2(pane_w, pane_h),
                            );
                            let right_rect = egui::Rect::from_center_size(
                                egui::pos2(center.x + offset, center.y),
                                egui::vec2(pane_w, pane_h),
                            );
                            let full_uv = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));

                            if let Some(orig_tex) = &self.original_texture {
                                painter.image(orig_tex.id(), left_rect, full_uv, egui::Color32::WHITE);
                            }
                            painter.image(tex.id(), right_rect, full_uv, egui::Color32::WHITE);

                            // Without captions there is no way to tell which
                            // side is which.
                            for (rect, caption) in [(left_rect, "Original"), (right_rect, "Filled")] {
                                let anchor = egui::pos2(rect.center().x, rect.bottom() + 13.0);
                                painter.text(
                                    anchor,
                                    egui::Align2::CENTER_CENTER,
                                    caption,
                                    egui::FontId::proportional(12.0),
                                    theme::INK_DIM,
                                );
                            }
                        }
                        ViewMode::WipeSplit => {
                            let wipe_x = img_rect.left() + img_rect.width() * self.wipe_ratio;

                            if let Some(orig_tex) = &self.original_texture {
                                let left_draw_rect = egui::Rect::from_min_max(img_rect.left_top(), egui::pos2(wipe_x, img_rect.bottom()));
                                let left_uv = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(self.wipe_ratio, 1.0));
                                painter.image(orig_tex.id(), left_draw_rect, left_uv, egui::Color32::WHITE);
                            }

                            let right_draw_rect = egui::Rect::from_min_max(egui::pos2(wipe_x, img_rect.top()), img_rect.right_bottom());
                            let right_uv = egui::Rect::from_min_max(egui::pos2(self.wipe_ratio, 0.0), egui::pos2(1.0, 1.0));
                            painter.image(tex.id(), right_draw_rect, right_uv, egui::Color32::WHITE);

                            painter.line_segment(
                                [egui::pos2(wipe_x, img_rect.top()), egui::pos2(wipe_x, img_rect.bottom())],
                                egui::Stroke::new(2.0, theme::PLAYHEAD),
                            );

                            // A visible grip, so the divider reads as draggable
                            // rather than as an artefact of the render.
                            let grip = egui::Rect::from_center_size(
                                egui::pos2(wipe_x, img_rect.center().y),
                                egui::vec2(11.0, 34.0),
                            );
                            painter.rect(
                                grip,
                                3.0,
                                theme::PLAYHEAD,
                                egui::Stroke::new(1.0, theme::GROUND),
                            );
                            for dy in [-5.0, 0.0, 5.0] {
                                painter.line_segment(
                                    [
                                        egui::pos2(grip.left() + 3.0, grip.center().y + dy),
                                        egui::pos2(grip.right() - 3.0, grip.center().y + dy),
                                    ],
                                    egui::Stroke::new(1.0, theme::GROUND),
                                );
                            }

                            // `interact_pointer_pos` with a clamp, so dragging
                            // past the edge of the image pins the wipe at 0 or
                            // 1 instead of abandoning the drag.
                            if response.dragged_by(egui::PointerButton::Primary) {
                                if let Some(pos) = response.interact_pointer_pos() {
                                    self.wipe_ratio = ((pos.x - img_rect.left())
                                        / img_rect.width().max(1.0))
                                    .clamp(0.0, 1.0);
                                }
                                ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
                            }
                        }
                    }
                }
            } else {
                // Was a single line of grey text that also stood in for a
                // failed open. Say what is happening and to what.
                let (headline, detail) = match &self.sequence {
                    Some(seq) => match seq.extraction_status() {
                        Some((done, total, false)) => (
                            format!("Decoding {}", seq.name()),
                            format!("{} of {} frames ready", done, total),
                        ),
                        _ => (
                            format!("Rendering {}", seq.name()),
                            format!("frame {}", self.current_frame),
                        ),
                    },
                    None => (
                        "No footage open".to_string(),
                        "Drop a video or a folder of images anywhere in this window".to_string(),
                    ),
                };
                painter.text(
                    rect.center() - egui::vec2(0.0, 12.0),
                    egui::Align2::CENTER_CENTER,
                    headline,
                    egui::FontId::proportional(18.0),
                    theme::INK_MID,
                );
                painter.text(
                    rect.center() + egui::vec2(0.0, 12.0),
                    egui::Align2::CENTER_CENTER,
                    detail,
                    egui::FontId::proportional(13.0),
                    theme::INK_DIM,
                );
            }

            self.show_view_strip(ui, rect);

            // Sized from the content rather than a fixed 150px, and painted on
            // a chip so it stays readable over a bright frame.
            let btn_rect = egui::Rect::from_min_size(
                rect.left_bottom() + egui::vec2(12.0, -44.0),
                egui::vec2(196.0, 32.0),
            );
            ui.painter_at(btn_rect)
                .rect_filled(btn_rect, 6.0, egui::Color32::from_black_alpha(170));
            ui.allocate_new_ui(egui::UiBuilder::new().max_rect(btn_rect.shrink2(egui::vec2(7.0, 4.0))), |ui| {
                ui.horizontal(|ui| {
                    if ui.button("Fit").on_hover_text("Fit the image to the viewport and recentre it  (F)").clicked() {
                        self.fit_view();
                    }
                    if ui
                        .add_enabled(self.fit_basis.is_some(), egui::Button::new("1:1"))
                        .on_hover_text("Show the image at true source-pixel scale  (Ctrl+1)")
                        .clicked()
                    {
                        self.zoom_one_to_one();
                    }
                    ui.label(
                        egui::RichText::new(format!("{:.0}%", self.pixel_scale_pct()))
                            .monospace()
                            .color(theme::INK_MID),
                    )
                    .on_hover_text("Scale of one source pixel on screen. Scroll to zoom toward the cursor; drag to pan.");
                });
            });

            // Viewport Render HUD Status Badge (Top-Right of viewport)
            let hud_rect = egui::Rect::from_min_size(
                rect.right_top() + egui::vec2(-260.0, 10.0),
                egui::vec2(250.0, 30.0),
            );
            let painter = ui.painter_at(hud_rect);
            painter.rect_filled(hud_rect, 6.0, egui::Color32::from_black_alpha(190));

            ui.allocate_new_ui(egui::UiBuilder::new().max_rect(hud_rect), |ui| {
                ui.horizontal(|ui| {
                    ui.add_space(8.0);
                    if self.is_pre_rendering {
                        ui.spinner();
                        let cached_n = self.cached_count();
                        let total_n = self.sequence.as_ref().map_or(1, |s| s.frame_count());
                        let active_f = self.rendering_frame.unwrap_or(self.current_frame);
                        ui.label(
                            egui::RichText::new(format!("Caching Frame #{} ({}/{})", active_f, cached_n, total_n))
                                .color(theme::ACCENT)
                                .strong()
                                .small(),
                        )
                        .on_hover_text("Background worker is pre-rendering timeline frames into RAM cache for real-time playback");
                    } else if self.is_rendering {
                        ui.spinner();
                        let active_f = self.rendering_frame.unwrap_or(self.current_frame);
                        ui.label(
                            egui::RichText::new(format!("Rendering Frame #{}...", active_f))
                                .color(theme::WARN)
                                .strong()
                                .small(),
                        )
                        .on_hover_text("Reconstructing current frame on worker thread");
                    } else if self.result_texture.is_some() {
                        ui.label(
                            egui::RichText::new(format!("✓ Render Complete ({:.1} ms)", self.last_render_time_ms))
                                .color(theme::OK)
                                .strong()
                                .small(),
                        )
                        .on_hover_text("Frame reconstruction complete and displayed in viewport");
                    } else {
                        ui.label(
                            egui::RichText::new("Awaiting Frame")
                                .color(theme::INK_DIM)
                                .small(),
                        )
                        .on_hover_text("Waiting for media sequence to load or frame to render");
                    }
                });
            });
        });

        // Batch Export Modal Dialog
        if self.show_export_modal {
            // egui 0.29 has no `Modal`, so the backdrop is painted by hand.
            // Without it the window looked modal but left everything behind it
            // live — you could open new media mid-export.
            let screen = ctx.screen_rect();
            ctx.layer_painter(egui::LayerId::new(
                egui::Order::Middle,
                egui::Id::new("export_scrim"),
            ))
            .rect_filled(screen, 0.0, egui::Color32::from_black_alpha(150));

            let mut open = true;
            egui::Window::new("Export")
                .collapsible(false)
                .resizable(false)
                .open(&mut open)
                .max_width(560.0)
                .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
                .show(ctx, |ui| {
                    ui.add_space(4.0);
                    if let Some(seq) = &self.sequence {
                        if self.params.panogif {
                            let label = match self.panogif_stats {
                                Some(stats) => format!(
                                    "Progressive panorama canvas — {} × {} px",
                                    stats.canvas_w, stats.canvas_h
                                ),
                                None => "Progressive panorama canvas".to_string(),
                            };
                            ui.label(egui::RichText::new(label).color(theme::WARN))
                                .on_hover_text("Renders in stationary canvas space across the swept scene.");
                        } else {
                            ui.label(
                                egui::RichText::new(format!(
                                    "Reconstructed video — {} × {} px",
                                    seq.width(),
                                    seq.height()
                                ))
                                .color(theme::ACCENT),
                            )
                            .on_hover_text("Every frame is exported with its borders filled, at the source resolution.");
                        }
                        ui.separator();

                        ui.horizontal(|ui| {
                            ui.label("Folder")
                                .on_hover_text("Where the exported files are written");
                            // A long path used to widen a non-resizable window
                            // past the edge of the screen.
                            let full = self.export_dir.to_string_lossy().to_string();
                            let shown = if full.chars().count() > 46 {
                                let tail: String = full
                                    .chars()
                                    .skip(full.chars().count().saturating_sub(42))
                                    .collect();
                                format!("…{}", tail)
                            } else {
                                full.clone()
                            };
                            ui.monospace(shown).on_hover_text(full);
                            if ui.button("Browse…").on_hover_text("Choose a destination folder").clicked() {
                                if let Some(p) = rfd::FileDialog::new().pick_folder() {
                                    self.export_dir = p;
                                }
                            }
                        });

                        ui.horizontal(|ui| {
                            ui.label("Filename:")
                                .on_hover_text("Base filename for exported video or image sequence prefix");
                            ui.text_edit_singleline(&mut self.export_filename)
                                .on_hover_text("Enter base filename for the export output");
                            ui.label("Format:")
                                .on_hover_text("Export container format and video/image codec");
                            egui::ComboBox::from_id_salt("export_fmt_combo")
                                .selected_text(self.export_format.label())
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(&mut self.export_format, ExportFormat::Gif, ExportFormat::Gif.label())
                                        .on_hover_text("High-quality animated GIF (.gif) with optimized differential palette — ideal for looping Panogif animations");
                                    ui.selectable_value(&mut self.export_format, ExportFormat::Mp4H264, ExportFormat::Mp4H264.label())
                                        .on_hover_text("MP4 container with H.264 video encoding and AAC audio — universally compatible");
                                    ui.selectable_value(&mut self.export_format, ExportFormat::Mp4H265, ExportFormat::Mp4H265.label())
                                        .on_hover_text("MP4 container with H.265/HEVC video encoding and AAC audio — high efficiency and smaller file size");
                                    ui.selectable_value(&mut self.export_format, ExportFormat::MovProRes, ExportFormat::MovProRes.label())
                                        .on_hover_text("QuickTime MOV with Apple ProRes 422 HQ and uncompressed PCM audio — editing/post-production master");
                                    ui.selectable_value(&mut self.export_format, ExportFormat::PngSequence, ExportFormat::PngSequence.label())
                                        .on_hover_text("Lossless 8-bit PNG image sequence (one image file per frame)");
                                    ui.selectable_value(&mut self.export_format, ExportFormat::JpegSequence, ExportFormat::JpegSequence.label())
                                        .on_hover_text("High-quality JPEG image sequence (one image file per frame)");
                                    ui.selectable_value(&mut self.export_format, ExportFormat::TiffSequence, ExportFormat::TiffSequence.label())
                                        .on_hover_text("Uncompressed 8-bit TIFF image sequence (one image file per frame)");
                                });
                        });

                        ui.horizontal(|ui| {
                            ui.checkbox(&mut self.export_retain_audio, "🔊 Retain Audio Track")
                                .on_hover_text("Preserve and multiplex original source audio into exported video file");
                            if let Some(audio) = seq.audio_info() {
                                ui.label(format!("({} audio found)", audio.codec.to_uppercase()))
                                    .on_hover_text("Audio track is present in source media and will be muxed into export");
                            } else {
                                ui.label("(No audio stream in source)")
                                    .on_hover_text("Source media has no audio stream");
                            }
                        });

                        let last = seq.frame_count().saturating_sub(1);
                        ui.horizontal(|ui| {
                            ui.label("Frames")
                                .on_hover_text("Inclusive range to render");
                            // Clamped against each other. They used to be two
                            // independent ranges, so start could exceed end.
                            ui.add(
                                egui::DragValue::new(&mut self.export_start)
                                    .range(0..=self.export_end.min(last)),
                            )
                            .on_hover_text("First frame");
                            ui.label("to");
                            ui.add(
                                egui::DragValue::new(&mut self.export_end)
                                    .range(self.export_start..=last),
                            )
                            .on_hover_text("Last frame, included");

                            let count = self.export_end.saturating_sub(self.export_start) + 1;
                            let secs = count as f32 / self.playback_fps.max(1.0);
                            ui.label(
                                egui::RichText::new(format!("{} frames · {:.1}s", count, secs))
                                    .small()
                                    .color(theme::INK_DIM),
                            );
                        });

                        ui.separator();

                        let running = self.export_handle.is_some();
                        let mut finished_ok = false;

                        if let Some(progress) = &self.export_progress {
                            if let Some(err) = &progress.error {
                                ui.colored_label(theme::DANGER, err);
                            } else if progress.is_complete {
                                // There was no success state at all: the button
                                // simply flipped back to "Start" with the bar
                                // sitting at 100%.
                                finished_ok = true;
                                ui.label(
                                    egui::RichText::new(format!(
                                        "Exported {} frames to {}",
                                        progress.total, self.export_filename
                                    ))
                                    .color(theme::OK),
                                );
                            } else {
                                let fraction = if progress.total > 0 {
                                    progress.current as f32 / progress.total as f32
                                } else {
                                    0.0
                                };
                                ui.add(egui::ProgressBar::new(fraction).show_percentage());
                                ui.label(
                                    egui::RichText::new(format!(
                                        "{} of {} frames · {:.1} fps",
                                        progress.current, progress.total, progress.fps
                                    ))
                                    .small()
                                    .color(theme::INK_MID),
                                );
                            }
                        }

                        ui.add_space(2.0);
                        ui.horizontal(|ui| {
                            if running {
                                if ui
                                    .button("Cancel")
                                    .on_hover_text("Stop the export where it is")
                                    .clicked()
                                {
                                    if let Some(h) = &self.export_handle {
                                        h.cancel();
                                    }
                                }
                            } else {
                                let ready = !self.export_filename.trim().is_empty();
                                if ui
                                    .add_enabled(ready, egui::Button::new("Export"))
                                    .on_hover_text("Render the selected range and write it out")
                                    .clicked()
                                {
                                    let config = ExportConfig {
                                        output_dir: self.export_dir.clone(),
                                        filename: self.export_filename.clone(),
                                        format: self.export_format,
                                        retain_audio: self.export_retain_audio,
                                        start_frame: self.export_start,
                                        end_frame: self.export_end,
                                        params: self.params,
                                    };
                                    match start_export(Arc::clone(seq), config) {
                                        Ok(handle) => {
                                            self.export_handle = Some(handle);
                                            self.export_progress = None;
                                        }
                                        Err(e) => {
                                            self.export_progress = Some(ExportProgress {
                                                current: 0,
                                                total: 0,
                                                fps: 0.0,
                                                is_complete: true,
                                                error: Some(e),
                                            });
                                        }
                                    }
                                }
                            }

                            if finished_ok
                                && ui
                                    .button("Show in folder")
                                    .on_hover_text("Open the destination folder")
                                    .clicked()
                            {
                                reveal_in_file_manager(&self.export_dir);
                            }

                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.button("Close").clicked() {
                                    self.show_export_modal = false;
                                }
                            });
                        });
                    } else {
                        ui.label("Nothing is open to export.");
                        if ui.button("Close").clicked() {
                            self.show_export_modal = false;
                        }
                    }
                    ui.add_space(4.0);
                });

            // Titlebar ✕ and Esc both close it now.
            if !open {
                self.show_export_modal = false;
            }
        }

        self.paint_drop_hint(ctx);
        self.flush_audio_seek();

        if self.is_playing || self.is_rendering || self.export_handle.is_some() {
            ctx.request_repaint();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_entry(bytes: usize) -> CachedRenderEntry {
        CachedRenderEntry {
            output: CachedImage {
                width: 1,
                height: 1,
                rgba8: Arc::from(vec![0u8; bytes]),
            },
            original: None,
            panogif_stats: None,
            render_time_ms: 1.0,
        }
    }

    #[test]
    fn render_cache_enforces_byte_budget_and_protects_current_frame() {
        let mut cache = RenderCache::new(250);
        let k0 = (false, DebugView::Off, 0);
        let k1 = (false, DebugView::Off, 1);
        let k2 = (false, DebugView::Off, 2);
        let k3 = (true, DebugView::Off, 0);

        assert!(!cache.insert(k0, dummy_entry(100), Some(k0)));
        assert!(!cache.insert(k1, dummy_entry(100), Some(k0)));
        assert_eq!(cache.total_bytes(), 200);
        assert!(cache.would_exceed_budget(100));

        // Inserting k2 exceeds 250 bytes; k0 is protected, so k1 must be evicted.
        assert!(cache.insert(k2, dummy_entry(100), Some(k0)));
        assert!(cache.contains_key(&k0));
        assert!(!cache.contains_key(&k1));
        assert!(cache.contains_key(&k2));
        assert_eq!(cache.total_bytes(), 200);

        // Replacing an existing key updates total_bytes without duplicating.
        assert!(!cache.insert(k2, dummy_entry(80), Some(k0)));
        assert_eq!(cache.total_bytes(), 180);

        // Cross-view eviction returns false for same-view flag when evicted key differs.
        assert!(!cache.insert(k3, dummy_entry(100), Some(k3)));
        assert_eq!(cache.total_bytes(), 180);
        assert!(!cache.contains_key(&k0));
        assert!(cache.contains_key(&k2));
        assert!(cache.contains_key(&k3));

        cache.clear();
        assert_eq!(cache.total_bytes(), 0);
        assert_eq!(cache.count_for_view(false, DebugView::Off), 0);
    }

    #[test]
    fn cached_image_preserves_small_and_downscales_oversized() {
        let small_fb = FrameBuffer::new(32, 24);
        let small = CachedImage::from_framebuffer(&small_fb, MAX_PREVIEW_DIM);
        assert_eq!((small.width, small.height), (32, 24));
        assert_eq!(small.byte_len(), 32 * 24 * 4);

        let big_fb = FrameBuffer::new(1000, 500);
        let down = CachedImage::from_framebuffer(&big_fb, 200);
        assert_eq!((down.width, down.height), (200, 100));
        assert_eq!(down.byte_len(), 200 * 100 * 4);
    }
}
