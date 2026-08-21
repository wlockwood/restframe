use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crossbeam_channel::{Receiver, Sender};
use eframe::egui;

use teffy::engine::export::{start_export, ExportConfig, ExportFormat, ExportHandle, ExportProgress};
use teffy::engine::pipeline::{render_frame_cancellable, FrameBuffer, GuiParams, PanogifStats, PipelineScratch};
use teffy::tracking::TrackModel;
use teffy::engine::sequence::{ImageSequence, MediaSequence};
use teffy::engine::video::VideoSequence;
use teffy::params::{DebugView, FallbackFill, MotionMode, TransformMode};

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
    output_fb: Arc<FrameBuffer>,
    original_fb: Arc<FrameBuffer>,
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

    pub fn play(&mut self, audio_info: &teffy::engine::video::AudioInfo, start_secs: f32) {
        self.stop();
        if self.muted {
            return;
        }
        let Some(handle) = self.ensure_stream() else {
            eprintln!("[AudioPlayer] No audio output device available");
            return;
        };

        use rodio::Source;
        let start_dur = std::time::Duration::from_secs_f32(start_secs.max(0.0));

        if let Some(bytes) = &audio_info.wav_bytes {
            let cursor = std::io::Cursor::new(bytes.as_ref().clone());
            match rodio::Decoder::new(cursor) {
                Ok(source) => {
                    match rodio::Sink::try_new(&handle) {
                        Ok(sink) => {
                            let skipped = source.skip_duration(start_dur);
                            sink.append(skipped);
                            sink.set_volume(self.volume);
                            sink.play();
                            self.sink = Some(sink);
                        }
                        Err(e) => eprintln!("[AudioPlayer] Failed to create audio sink: {}", e),
                    }
                }
                Err(e) => eprintln!("[AudioPlayer] Failed to decode audio buffer: {}", e),
            }
        }

        if let Some(wav_p) = &audio_info.wav_path {
            if let Ok(file) = std::fs::File::open(wav_p) {
                let reader = std::io::BufReader::new(file);
                if let Ok(source) = rodio::Decoder::new(reader) {
                    if let Ok(sink) = rodio::Sink::try_new(&handle) {
                        sink.set_volume(self.volume);
                        if start_secs > 0.005 {
                            sink.append(source.skip_duration(start_dur));
                        } else {
                            sink.append(source);
                        }
                        sink.play();
                        self.sink = Some(sink);
                    }
                }
            }
        }
    }

    pub fn stop(&mut self) {
        if let Some(sink) = self.sink.take() {
            sink.stop();
        }
    }

    pub fn set_volume(&mut self, volume: f32) {
        self.volume = volume.clamp(0.0, 1.0);
        if let Some(sink) = &self.sink {
            if !self.muted {
                sink.set_volume(self.volume);
            }
        }
    }

    pub fn set_muted(&mut self, muted: bool) {
        self.muted = muted;
        if let Some(sink) = &self.sink {
            if muted {
                sink.set_volume(0.0);
            } else {
                sink.set_volume(self.volume);
            }
        }
    }
}

pub struct TeffyGuiApp {
    sequence: Option<Arc<MediaSequence>>,
    current_frame: usize,
    params: GuiParams,
    view_mode: ViewMode,
    wipe_ratio: f32,

    // Master-clock playback synchronization
    is_playing: bool,
    playback_fps: f32,
    loop_playback: bool,
    playback_start_instant: Instant,
    playback_start_frame: usize,

    // Audio Engine
    audio_player: AudioPlayer,

    // Viewport transform
    zoom: f32,
    pan: egui::Vec2,

    // Textures & Rendering
    result_texture: Option<egui::TextureHandle>,
    original_texture: Option<egui::TextureHandle>,
    last_render_time_ms: f32,
    panogif_stats: Option<PanogifStats>,

    // Render Cache in RAM
    rendered_cache: std::collections::HashMap<
        usize,
        (
            Arc<FrameBuffer>,
            Arc<FrameBuffer>,
            Option<PanogifStats>,
            f32,
        ),
    >,
    rendered_cache_params: GuiParams,
    /// Incremented every time media is opened. Renders in flight when that
    /// happens belong to the old media and must not land in the new cache.
    seq_gen: u64,
    is_pre_rendering: bool,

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
        cc.egui_ctx.set_visuals(egui::Visuals::dark());

        let (req_tx, req_rx) = crossbeam_channel::unbounded::<RenderRequest>();
        let (resp_tx, resp_rx) = crossbeam_channel::unbounded::<RenderResponse>();

        std::thread::spawn(move || {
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
                latest_req.sequence.prefetch_around(
                    latest_req.frame_idx,
                    latest_req.params.temporal_window as usize + 2,
                );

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
                            let render_time_ms = t0.elapsed().as_secs_f32() * 1000.0;
                            success = Some(RenderSuccess {
                                output_fb: Arc::new(out_fb),
                                original_fb: orig_fb,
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

        let demo_seq = Arc::new(MediaSequence::Demo(ImageSequence::synthetic_demo(960, 540, 60)));

        let default_params = GuiParams::default();
        let mut app = Self {
            sequence: Some(demo_seq),
            current_frame: 0,
            params: default_params,
            view_mode: ViewMode::Result,
            wipe_ratio: 0.5,
            is_playing: false,
            playback_fps: 24.0,
            loop_playback: true,
            playback_start_instant: Instant::now(),
            playback_start_frame: 0,
            audio_player: AudioPlayer::new(),
            zoom: 1.0,
            pan: egui::Vec2::ZERO,
            result_texture: None,
            original_texture: None,
            last_render_time_ms: 0.0,
            panogif_stats: None,
            rendered_cache: std::collections::HashMap::new(),
            rendered_cache_params: default_params,
            seq_gen: 0,
            is_pre_rendering: false,
            render_tx: req_tx,
            render_rx: resp_rx,
            is_rendering: false,
            rendering_frame: None,
            current_cancel_token: Arc::new(AtomicBool::new(false)),
            show_export_modal: false,
            export_dir: std::env::current_dir().unwrap_or_default().join("output"),
            export_filename: "teffy_fill".to_string(),
            export_format: ExportFormat::Mp4H264,
            export_retain_audio: true,
            export_start: 0,
            export_end: 59,
            export_handle: None,
            export_progress: None,
        };

        app.request_render();
        app
    }

    fn check_param_cache_invalidation(&mut self) {
        if self.params != self.rendered_cache_params {
            self.rendered_cache.clear();
            self.rendered_cache_params = self.params;
        }
    }

    fn load_textures_from_fbs(
        &mut self,
        ctx: &egui::Context,
        out_fb: &FrameBuffer,
        orig_fb: &FrameBuffer,
    ) {
        let out_img = egui::ColorImage::from_rgba_unmultiplied(
            [out_fb.width as usize, out_fb.height as usize],
            &out_fb.to_rgba8(),
        );
        self.result_texture = Some(ctx.load_texture(
            "result_preview",
            out_img,
            egui::TextureOptions::LINEAR,
        ));

        let orig_img = egui::ColorImage::from_rgba_unmultiplied(
            [orig_fb.width as usize, orig_fb.height as usize],
            &orig_fb.to_rgba8(),
        );
        self.original_texture = Some(ctx.load_texture(
            "orig_preview",
            orig_img,
            egui::TextureOptions::LINEAR,
        ));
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
        self.panogif_stats = None;
        self.last_render_time_ms = 0.0;
        // Any render still running is for the old media now.
        self.current_cancel_token.store(true, Ordering::SeqCst);
    }

    fn request_render(&mut self) {
        self.check_param_cache_invalidation();
        if let Some(seq) = &self.sequence {
            // If already in rendered cache, display immediately without re-rendering!
            if self.rendered_cache.contains_key(&self.current_frame) {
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

            let mut params = self.params;
            params.debug = if self.params.panogif {
                DebugView::Off
            } else {
                match self.view_mode {
                    ViewMode::DebugFillMask => DebugView::FillMask,
                    ViewMode::DebugTemporalDepth => DebugView::TemporalDepth,
                    ViewMode::DebugBorderOrigin => DebugView::BorderOrigin,
                    _ => DebugView::Off,
                }
            };

            let req = RenderRequest {
                frame_idx: self.current_frame,
                params,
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

        // If current playhead frame is cached in RAM, show it immediately!
        if let Some((out_fb, orig_fb, stats, time_ms)) = self.rendered_cache.get(&self.current_frame).cloned() {
            self.last_render_time_ms = time_ms;
            self.panogif_stats = stats;
            self.load_textures_from_fbs(ctx, &out_fb, &orig_fb);
            if self.rendering_frame == Some(self.current_frame) {
                self.is_rendering = false;
                self.rendering_frame = None;
            }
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
                self.rendered_cache.insert(
                    resp.frame_idx,
                    (
                        success.output_fb.clone(),
                        success.original_fb.clone(),
                        success.panogif_stats,
                        success.render_time_ms,
                    ),
                );

                if resp.frame_idx == self.current_frame {
                    self.last_render_time_ms = success.render_time_ms;
                    self.panogif_stats = success.panogif_stats;
                    self.load_textures_from_fbs(ctx, &success.output_fb, &success.original_fb);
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
                        self.start_audio();
                        self.request_render();
                    } else {
                        self.current_frame = total.saturating_sub(1);
                        self.is_playing = false;
                        self.audio_player.stop();
                        self.request_render();
                    }
                } else if target_frame != self.current_frame {
                    self.current_frame = target_frame;
                    self.request_render();
                }
            }
        }
    }

    fn start_audio(&mut self) {
        if let Some(seq) = &self.sequence {
            if let Some(audio) = seq.audio_info() {
                let start_sec = self.current_frame as f32 / self.playback_fps;
                self.audio_player.play(audio, start_sec);
            }
        }
    }

    fn open_video_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("Video Files", &["mp4", "mov", "mkv", "avi", "webm", "m4v", "ts"])
            .pick_file()
        {
            match VideoSequence::open(&path) {
                Ok(vid) => {
                    let count = vid.frame_count();
                    self.playback_fps = vid.metadata.fps;
                    self.sequence = Some(Arc::new(MediaSequence::Video(vid)));
                    self.current_frame = 0;
                    self.export_end = count.saturating_sub(1);
                    self.zoom = 1.0;
                    self.pan = egui::Vec2::ZERO;
                    self.is_playing = false;
                    self.audio_player.stop();
                    self.begin_new_sequence();
                    self.is_pre_rendering = false;
                    self.is_rendering = false;
                    self.rendering_frame = None;
                    self.request_render();
                }
                Err(e) => {
                    eprintln!("Failed to open video: {}", e);
                }
            }
        }
    }

    fn open_folder_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new().pick_folder() {
            if let Some(seq) = ImageSequence::from_directory(&path) {
                let count = seq.frame_count();
                self.playback_fps = seq.fps;
                self.sequence = Some(Arc::new(MediaSequence::ImageSeq(seq)));
                self.current_frame = 0;
                self.export_end = count.saturating_sub(1);
                self.zoom = 1.0;
                self.pan = egui::Vec2::ZERO;
                self.is_playing = false;
                self.audio_player.stop();
                self.begin_new_sequence();
                self.is_pre_rendering = false;
                self.is_rendering = false;
                self.rendering_frame = None;
                self.request_render();
            }
        }
    }

    fn load_demo(&mut self) {
        let seq = ImageSequence::synthetic_demo(960, 540, 60);
        let count = seq.frame_count();
        self.playback_fps = seq.fps;
        self.sequence = Some(Arc::new(MediaSequence::Demo(seq)));
        self.current_frame = 0;
        self.export_end = count.saturating_sub(1);
        self.zoom = 1.0;
        self.pan = egui::Vec2::ZERO;
        self.is_playing = false;
        self.audio_player.stop();
        self.begin_new_sequence();
        self.is_pre_rendering = false;
        self.is_rendering = false;
        self.rendering_frame = None;
        self.request_render();
    }
}

impl eframe::App for TeffyGuiApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Global Keyboard Shortcuts
        if !ctx.wants_keyboard_input() {
            ctx.input(|i| {
                if i.key_pressed(egui::Key::Space) {
                    self.is_playing = !self.is_playing;
                    if self.is_playing {
                        self.playback_start_instant = Instant::now();
                        self.playback_start_frame = self.current_frame;
                        self.start_audio();
                    } else {
                        self.audio_player.stop();
                    }
                }
                if i.key_pressed(egui::Key::ArrowLeft) {
                    self.current_frame = self.current_frame.saturating_sub(1);
                    if self.is_playing {
                        self.playback_start_instant = Instant::now();
                        self.playback_start_frame = self.current_frame;
                        self.start_audio();
                    }
                    self.request_render();
                }
                if i.key_pressed(egui::Key::ArrowRight) {
                    if let Some(seq) = &self.sequence {
                        if self.current_frame + 1 < seq.frame_count() {
                            self.current_frame += 1;
                            if self.is_playing {
                                self.playback_start_instant = Instant::now();
                                self.playback_start_frame = self.current_frame;
                                self.start_audio();
                            }
                            self.request_render();
                        }
                    }
                }
                if i.key_pressed(egui::Key::Home) {
                    self.current_frame = 0;
                    if self.is_playing {
                        self.playback_start_instant = Instant::now();
                        self.playback_start_frame = self.current_frame;
                        self.start_audio();
                    }
                    self.request_render();
                }
                if i.key_pressed(egui::Key::End) {
                    if let Some(seq) = &self.sequence {
                        self.current_frame = seq.frame_count().saturating_sub(1);
                        if self.is_playing {
                            self.playback_start_instant = Instant::now();
                            self.playback_start_frame = self.current_frame;
                            self.start_audio();
                        }
                        self.request_render();
                    }
                }
                if i.key_pressed(egui::Key::M) {
                    let new_m = !self.audio_player.muted;
                    self.audio_player.set_muted(new_m);
                }
            });
        }

        self.update_textures(ctx);
        self.update_playback();

        // Background pre-rendering processor: caches frames into RAM for smooth playback
        if self.is_pre_rendering && !self.is_rendering {
            self.check_param_cache_invalidation();
            if let Some(seq) = &self.sequence {
                let total = seq.frame_count();
                let mut next_to_cache: Option<usize> = None;
                for i in 0..total {
                    let idx = (self.current_frame + i) % total;
                    if !self.rendered_cache.contains_key(&idx) {
                        next_to_cache = Some(idx);
                        break;
                    }
                }

                if let Some(frame_idx) = next_to_cache {
                    let cancel_token = Arc::new(AtomicBool::new(false));
                    self.current_cancel_token = Arc::clone(&cancel_token);
                    let mut params = self.params;
                    params.debug = if self.params.panogif {
                        DebugView::Off
                    } else {
                        match self.view_mode {
                            ViewMode::DebugFillMask => DebugView::FillMask,
                            ViewMode::DebugTemporalDepth => DebugView::TemporalDepth,
                            ViewMode::DebugBorderOrigin => DebugView::BorderOrigin,
                            _ => DebugView::Off,
                        }
                    };

                    let req = RenderRequest {
                        frame_idx,
                        params,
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
            // Row 1: Mode Switcher & Media Info
            ui.horizontal(|ui| {
                ui.heading("🎬 Teffy");
                ui.separator();

                // Mode Tabs
                let is_fill = !self.params.panogif;
                if ui
                    .selectable_label(is_fill, egui::RichText::new("🎯 Border Fill Mode").strong())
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
                    .selectable_label(is_panogif, egui::RichText::new("🎞 Progressive Panorama (Panogif)").strong())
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

                        // Render cache status badge
                        let cached_renders = self.rendered_cache.len();
                        if total > 0 {
                            if self.is_pre_rendering {
                                let pct = cached_renders as f32 / total as f32;
                                ui.add(
                                    egui::ProgressBar::new(pct)
                                        .text(format!("⚡ Caching Render: {}/{} ({:.0}%)", cached_renders, total, pct * 100.0))
                                        .desired_width(170.0),
                                )
                                .on_hover_text("Background render cache is processing frames for smooth real-time playback");
                                ui.spinner();
                            } else if cached_renders == total {
                                ui.label(egui::RichText::new(format!("✓ Render Cache 100% ({} frames ready)", total)).color(egui::Color32::from_rgb(46, 204, 113)))
                                    .on_hover_text("All timeline frames have been rendered and cached in RAM for real-time playback");
                            } else {
                                ui.label(egui::RichText::new(format!("⚡ Render Cache: {}/{}", cached_renders, total)).color(egui::Color32::from_rgb(180, 200, 220)))
                                    .on_hover_text("Number of rendered frames currently cached in RAM. Click 'Pre-render All' on the timeline to cache all frames.");
                            }
                        }

                        // Source decoding status badge
                        if let Some((extracted, total_v, is_done)) = seq.extraction_status() {
                            if !is_done {
                                let pct = extracted as f32 / total_v.max(1) as f32;
                                ui.add(
                                    egui::ProgressBar::new(pct)
                                        .text(format!("📥 Source Decode: {}/{} ({:.0}%)", extracted, total_v, pct * 100.0))
                                        .desired_width(150.0),
                                )
                                .on_hover_text("FFmpeg source video frame decoding progress.");
                                ui.spinner();
                            } else {
                                ui.label(egui::RichText::new(format!("✓ Source Decoded ({} frames)", total_v)).color(egui::Color32::from_rgb(100, 180, 240)))
                                    .on_hover_text("All source video frames are decoded in the RAM session cache");
                            }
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
                if ui
                    .button("🎞 Open Video File...")
                    .on_hover_text("Open a video file (.mp4, .mov, .mkv, .webm, etc.) with automatic audio extraction and background decoding")
                    .clicked()
                {
                    self.open_video_dialog();
                }

                if ui
                    .button("📁 Open Image Sequence...")
                    .on_hover_text("Open a directory containing a numbered image sequence (PNG, JPEG, TIFF)")
                    .clicked()
                {
                    self.open_folder_dialog();
                }

                if ui
                    .button("🧪 Demo Sequence")
                    .on_hover_text("Load a built-in synthetic animated test sequence with simulated camera pan and rotation")
                    .clicked()
                {
                    self.load_demo();
                }

                ui.separator();

                let export_btn_label = if self.params.panogif {
                    "💾 Export Panogif Animation / Video..."
                } else {
                    "💾 Export Reconstructed Video / Sequence..."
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
                            ui.label(egui::RichText::new(format!("⏳ Background video decoding: {} / {} frames ready ({:.0}%) — you can scrub/play available frames immediately", extracted, total_v, pct * 100.0)).color(egui::Color32::from_rgb(240, 190, 80)))
                                .on_hover_text("FFmpeg is decoding video frames in the background. Playback and scrubbing are fully responsive for decoded frames.");
                        });
                        ui.add_space(2.0);
                    }
                }

                ui.horizontal(|ui| {
                    if ui.button("⏮").on_hover_text("Jump to first frame (Frame 0)").clicked() {
                        self.current_frame = 0;
                        if self.is_playing {
                            self.playback_start_instant = Instant::now();
                            self.playback_start_frame = self.current_frame;
                            self.start_audio();
                        }
                        self.request_render();
                    }

                    if ui.button("◀").on_hover_text("Step back 1 frame (Left Arrow)").clicked() {
                        self.current_frame = self.current_frame.saturating_sub(1);
                        if self.is_playing {
                            self.playback_start_instant = Instant::now();
                            self.playback_start_frame = self.current_frame;
                            self.start_audio();
                        }
                        self.request_render();
                    }

                    let play_label = if self.is_playing { "⏸ Pause" } else { "▶ Play" };
                    if ui.button(play_label).on_hover_text("Play / Pause video with synchronized audio playback (Space)").clicked() {
                        self.is_playing = !self.is_playing;
                        if self.is_playing {
                            self.playback_start_instant = Instant::now();
                            self.playback_start_frame = self.current_frame;
                            self.start_audio();
                        } else {
                            self.audio_player.stop();
                        }
                    }

                    if ui.button("▶").on_hover_text("Step forward 1 frame (Right Arrow)").clicked()
                        && self.current_frame + 1 < total
                    {
                        self.current_frame += 1;
                        if self.is_playing {
                            self.playback_start_instant = Instant::now();
                            self.playback_start_frame = self.current_frame;
                            self.start_audio();
                        }
                        self.request_render();
                    }

                    if ui.button("⏭").on_hover_text("Jump to last frame").clicked() {
                        self.current_frame = max_frame;
                        if self.is_playing {
                            self.playback_start_instant = Instant::now();
                            self.playback_start_frame = self.current_frame;
                            self.start_audio();
                        }
                        self.request_render();
                    }

                    ui.separator();
                    ui.checkbox(&mut self.loop_playback, "🔁 Loop")
                        .on_hover_text("Loop playback continuously from the beginning when reaching the last frame");

                    ui.label("FPS:").on_hover_text("Playback preview frame rate");
                    egui::ComboBox::from_id_salt("fps_combo")
                        .selected_text(format!("{:.1}", self.playback_fps))
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut self.playback_fps, 23.976, "23.98")
                                .on_hover_text("23.976 frames per second (cinema standard)");
                            ui.selectable_value(&mut self.playback_fps, 24.0, "24")
                                .on_hover_text("24.0 frames per second (film standard)");
                            ui.selectable_value(&mut self.playback_fps, 25.0, "25")
                                .on_hover_text("25.0 frames per second (PAL / European broadcast)");
                            ui.selectable_value(&mut self.playback_fps, 29.97, "29.97")
                                .on_hover_text("29.97 frames per second (NTSC broadcast)");
                            ui.selectable_value(&mut self.playback_fps, 30.0, "30")
                                .on_hover_text("30.0 frames per second (standard video)");
                            ui.selectable_value(&mut self.playback_fps, 60.0, "60")
                                .on_hover_text("60.0 frames per second (high frame rate)");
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
                    let sec = self.current_frame as f32 / self.playback_fps;
                    let m = (sec / 60.0).floor() as u32;
                    let s = (sec % 60.0).floor() as u32;
                    let f = (self.current_frame as f32 % self.playback_fps) as u32;
                    ui.monospace(format!("TC: {:02}:{:02}:{:02}", m, s, f))
                        .on_hover_text("Current playback timecode (Minutes : Seconds : Frames)");
                    ui.label(format!("Frame {} / {}", self.current_frame, max_frame))
                        .on_hover_text("Current frame index / total frames in sequence");

                    ui.separator();
                    // Current Frame Render Status
                    if self.is_pre_rendering {
                        let active_f = self.rendering_frame.unwrap_or(self.current_frame);
                        let cached_n = self.rendered_cache.len();
                        ui.spinner();
                        ui.label(
                            egui::RichText::new(format!("Caching frame {} ({} / {})...", active_f, cached_n, total))
                                .color(egui::Color32::from_rgb(90, 180, 255)),
                        )
                        .on_hover_text("Pre-rendering timeline frames into RAM cache in background...");
                    } else if self.is_rendering {
                        let active_f = self.rendering_frame.unwrap_or(self.current_frame);
                        ui.spinner();
                        ui.label(
                            egui::RichText::new(format!("Rendering frame {}...", active_f))
                                .color(egui::Color32::from_rgb(250, 190, 80)),
                        )
                        .on_hover_text("Processing frame reconstruction on worker thread...");
                    } else if self.rendered_cache.contains_key(&self.current_frame) {
                        ui.label(
                            egui::RichText::new(format!("✓ Render Ready ({:.1} ms)", self.last_render_time_ms))
                                .color(egui::Color32::from_rgb(46, 204, 113)),
                        )
                        .on_hover_text("Current frame rendered and cached in RAM (instant zero-latency display)");
                    } else {
                        ui.label(format!("({:.1} ms)", self.last_render_time_ms))
                            .on_hover_text("Reconstruction engine render time for current frame in milliseconds");
                    }

                    ui.separator();
                    // Pre-render Button
                    let cached_renders = self.rendered_cache.len();
                    if self.is_pre_rendering {
                        if ui.button("⏹ Stop Cache").on_hover_text("Stop background timeline pre-rendering").clicked() {
                            self.is_pre_rendering = false;
                            if self.rendering_frame != Some(self.current_frame) {
                                self.current_cancel_token.store(true, Ordering::SeqCst);
                                self.is_rendering = false;
                                self.rendering_frame = None;
                            }
                        }
                    } else if cached_renders < total {
                        if ui.button("⚡ Pre-render All").on_hover_text("Pre-render all frames into RAM cache for 100% stutter-free real-time playback").clicked() {
                            self.is_pre_rendering = true;
                        }
                    } else {
                        ui.label(egui::RichText::new("✓ 100% Cached").color(egui::Color32::from_rgb(46, 204, 113)))
                            .on_hover_text("All frames rendered in cache");
                    }
                });

                ui.add_space(3.0);

                // --- Visual Render Cache Track & Interactive Scrubber Bar ---
                let track_height = 8.0;
                let (track_rect, track_response) = ui.allocate_exact_size(
                    egui::vec2(ui.available_width(), track_height),
                    egui::Sense::click_and_drag(),
                );
                let track_response = track_response.on_hover_text("Interactive timeline track: Green = cached in RAM for smooth playback, Blue = decoded source frames. Click or drag to scrub playhead.");

                if track_response.clicked() || track_response.dragged() {
                    if let Some(mouse_pos) = ui.input(|i| i.pointer.hover_pos()) {
                        let frac = ((mouse_pos.x - track_rect.left()) / track_rect.width()).clamp(0.0, 1.0);
                        let target = (frac * max_frame as f32).round() as usize;
                        if target != self.current_frame {
                            self.current_frame = target;
                            if self.is_playing {
                                self.playback_start_instant = Instant::now();
                                self.playback_start_frame = self.current_frame;
                                self.start_audio();
                            }
                            self.request_render();
                        }
                    }
                }

                let painter = ui.painter_at(track_rect);
                // Background track
                painter.rect_filled(track_rect, 2.0, egui::Color32::from_rgb(32, 32, 38));

                if total > 0 {
                    // Paint decoded source frame background
                    if let Some((extracted, total_v, _)) = ext_status {
                        if total_v > 0 {
                            let dec_w = track_rect.width() * (extracted as f32 / total_v as f32).clamp(0.0, 1.0);
                            let dec_rect = egui::Rect::from_min_size(track_rect.left_top(), egui::vec2(dec_w, track_height));
                            painter.rect_filled(dec_rect, 2.0, egui::Color32::from_rgb(40, 50, 65));
                        }
                    }

                    // Paint rendered cache green segments
                    let step_w = track_rect.width() / total as f32;
                    let mut span_start: Option<usize> = None;
                    for i in 0..total {
                        let is_cached = self.rendered_cache.contains_key(&i);
                        if is_cached && span_start.is_none() {
                            span_start = Some(i);
                        } else if !is_cached && span_start.is_some() {
                            let start = span_start.unwrap();
                            let x1 = track_rect.left() + start as f32 * step_w;
                            let x2 = track_rect.left() + i as f32 * step_w;
                            let cache_rect = egui::Rect::from_min_max(
                                egui::pos2(x1, track_rect.top()),
                                egui::pos2(x2.max(x1 + 1.0), track_rect.bottom()),
                            );
                            painter.rect_filled(cache_rect, 1.5, egui::Color32::from_rgb(46, 204, 113));
                            span_start = None;
                        }
                    }
                    if let Some(start) = span_start {
                        let x1 = track_rect.left() + start as f32 * step_w;
                        let x2 = track_rect.right();
                        let cache_rect = egui::Rect::from_min_max(
                            egui::pos2(x1, track_rect.top()),
                            egui::pos2(x2, track_rect.bottom()),
                        );
                        painter.rect_filled(cache_rect, 1.5, egui::Color32::from_rgb(46, 204, 113));
                    }

                    // Paint playhead line
                    let cur_x = track_rect.left() + (self.current_frame as f32 / max_frame.max(1) as f32) * track_rect.width();
                    painter.line_segment(
                        [egui::pos2(cur_x, track_rect.top() - 2.0), egui::pos2(cur_x, track_rect.bottom() + 2.0)],
                        egui::Stroke::new(2.5, egui::Color32::from_rgb(255, 200, 60)),
                    );
                }

                ui.add_space(2.0);

                let mut frame_slider = self.current_frame;
                if ui
                    .add(
                        egui::Slider::new(&mut frame_slider, 0..=max_frame)
                            .show_value(false)
                            .trailing_fill(true),
                    )
                    .on_hover_text(format!("Scrub timeline (Frame {} / {})", frame_slider, max_frame))
                    .changed()
                {
                    self.current_frame = frame_slider;
                    if self.is_playing {
                        self.playback_start_instant = Instant::now();
                        self.playback_start_frame = self.current_frame;
                        self.start_audio();
                    }
                    self.request_render();
                }
            }
            ui.add_space(4.0);
        });

        // Right Parameter Controls Panel
        egui::SidePanel::right("params_panel")
            .min_width(300.0)
            .show(ctx, |ui| {
                ui.add_space(6.0);
                egui::ScrollArea::vertical().show(ui, |ui| {
                    let mut changed = false;
                    let total_frames = self.sequence.as_ref().map_or(60, |s| s.frame_count()).max(1);

                    // Scaled estimates across entire video sequence
                    let stage1_total_s = (total_frames as f32 * 0.8 / 1000.0).max(0.01);
                    let stage1_full_est = if stage1_total_s < 1.0 {
                        format!("~{:.0} ms", stage1_total_s * 1000.0)
                    } else {
                        format!("~{:.1}s", stage1_total_s)
                    };

                    let stage2_total_s = (total_frames as f32 * 0.6 / 1000.0).max(0.01);
                    let stage2_full_est = if stage2_total_s < 1.0 {
                        format!("~{:.0} ms", stage2_total_s * 1000.0)
                    } else {
                        format!("~{:.1}s", stage2_total_s)
                    };

                    let stage3_total_s = (total_frames as f32 * 12.5 / 1000.0).max(0.01);
                    let stage3_full_est = if stage3_total_s < 1.0 {
                        format!("~{:.0} ms", stage3_total_s * 1000.0)
                    } else if stage3_total_s < 60.0 {
                        format!("~{:.1}s", stage3_total_s)
                    } else {
                        format!("~{:.1} min", stage3_total_s / 60.0)
                    };

                    let stage4_total_s = (total_frames as f32 * 0.8 / 1000.0).max(0.01);
                    let stage4_full_est = if stage4_total_s < 1.0 {
                        format!("~{:.0} ms", stage4_total_s * 1000.0)
                    } else {
                        format!("~{:.1}s", stage4_total_s)
                    };

                    let purple = egui::Color32::from_rgb(205, 130, 255);
                    let amber = egui::Color32::from_rgb(250, 185, 65);
                    let blue = egui::Color32::from_rgb(90, 180, 255);
                    let green = egui::Color32::from_rgb(70, 220, 130);

                    if self.params.panogif {
                        // ==========================================
                        // PANOGIF STUDIO CONTROLS & DIAGNOSTICS
                        // ==========================================
                        ui.group(|ui| {
                            ui.horizontal(|ui| {
                                ui.label(egui::RichText::new("🎞 PROGRESSIVE PANORAMA STUDIO").strong().color(amber))
                                    .on_hover_text("🎞 PANOGIF PROGRESSIVE PANORAMA\n\n• Renders in stationary canvas space instead of frame space\n• The camera motion is inverted and stabilized into an expanding global canvas\n• The live video frame travels across the accumulated scenery\n• Earliest-writer persistence: each cell records the shot's first pass\n• Instantaneous scrubbing with zero re-decode overhead");
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    ui.label(egui::RichText::new("📐 Canvas Space").small().strong().color(amber))
                                        .on_hover_text("Rendering in global fixed-scene canvas space rather than moving camera frame space.");
                                });
                            });
                            ui.label(
                                egui::RichText::new("Shot un-panner: scene stands still while the live frame drifts across an accumulated background.")
                                    .italics()
                                    .small()
                                    .color(egui::Color32::from_rgb(200, 200, 210)),
                            );

                            ui.add_space(4.0);
                            if ui.button("🎯 Switch to Border Fill Mode").on_hover_text("Return to standard temporal border inpainting and horizon leveling").clicked() {
                                self.params.panogif = false;
                                changed = true;
                            }
                        });

                        ui.add_space(4.0);

                        // Motion Tracking Group
                        ui.group(|ui| {
                            ui.label(egui::RichText::new("🎯 Camera Motion Solver:").strong().color(purple));
                            ui.label(
                                egui::RichText::new("Solves camera trajectory across all frames to anchor the panoramic canvas.")
                                    .small()
                                    .color(egui::Color32::from_rgb(160, 160, 170)),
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
                            ui.label(egui::RichText::new("✨ Photometric Alignment:").strong().color(amber));
                            changed |= ui
                                .checkbox(&mut self.params.panogif_exposure, "Match exposure across the canvas")
                                .on_hover_text("Measures linear-light channel gains between adjacent frames on their overlapping regions, normalizing all footage to the anchor frame's exposure. Prevents auto-exposure drift banding.")
                                .changed();
                        });

                        ui.add_space(4.0);

                        // Live Frame & Canvas Display Settings
                        ui.group(|ui| {
                            ui.label(egui::RichText::new("🖼 Canvas & Live View Options:").strong().color(blue));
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
                                ui.label(egui::RichText::new("📊 Live Canvas Diagnostics").strong().color(green))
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
                            if ui.button("🔄 Clear / Re-fold Canvas").on_hover_text("Clear canvas memory and re-fold footage from current run").clicked() {
                                self.params.panogif_exposure = !self.params.panogif_exposure;
                                self.params.panogif_exposure = !self.params.panogif_exposure;
                                changed = true;
                            }
                            if ui.button("💾 Export Panogif Video / GIF...").on_hover_text("Open export dialog with Panogif canvas presets").clicked() {
                                self.show_export_modal = true;
                            }
                        });
                    } else {
                        // Pipeline Overview & Latency Legend (Ordered 1 -> 4)
                        ui.group(|ui| {
                            ui.label(egui::RichText::new("⚙ RECONSTRUCTION PIPELINE").strong())
                                .on_hover_text(format!("Teffy Multi-Stage Pipeline (1–4 Execution Order):\nCurrently loaded: {} frames.\n\nChanges in earlier stages re-run subsequent stages, while changes in later stages execute instantly without invalidating upstream work.", total_frames));
                            ui.label(
                                egui::RichText::new(format!("Execution stages ordered 1 → 4 (scaled for {} frames):", total_frames))
                                    .small()
                                    .color(egui::Color32::from_rgb(160, 160, 170)),
                            );
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    egui::RichText::new("🎯 Stage 1")
                                        .small()
                                        .strong()
                                        .color(purple),
                                )
                                .on_hover_text(format!("Stage 1 (Tracking): Optical flow solver\n• Frame: ~50–80 ms solve\n• Full Video ({} frames): {}", total_frames, stage1_full_est));
                                ui.label(egui::RichText::new("•").small().color(egui::Color32::from_rgb(100, 100, 110)));
                                ui.label(
                                    egui::RichText::new("🌐 Stage 2")
                                        .small()
                                        .strong()
                                        .color(amber),
                                )
                                .on_hover_text(format!("Stage 2 (Panorama): Background multi-frame canvas\n• Frame: ~30–50 ms span\n• Full Video ({} frames): {}", total_frames, stage2_full_est));
                                ui.label(egui::RichText::new("•").small().color(egui::Color32::from_rgb(100, 100, 110)));
                                ui.label(
                                    egui::RichText::new("🚀 Stage 3")
                                        .small()
                                        .strong()
                                        .color(blue),
                                )
                                .on_hover_text(format!("Stage 3 (Accumulate): Geometry & SIMD temporal search\n• Frame: ~10–15 ms\n• Full Video ({} frames): {}", total_frames, stage3_full_est));
                                ui.label(egui::RichText::new("•").small().color(egui::Color32::from_rgb(100, 100, 110)));
                                ui.label(
                                    egui::RichText::new("⚡ Stage 4")
                                        .small()
                                        .strong()
                                        .color(green),
                                )
                                .on_hover_text(format!("Stage 4 (Resolve): Instant composite, feather, infill\n• Frame: < 1 ms (60+ FPS)\n• Full Video ({} frames): {}", total_frames, stage4_full_est));
                            });
                        });

                        ui.add_space(4.0);

                        // ==========================================
                        // STAGE 1: Camera Path Motion Tracking (~50-80 ms)
                        // ==========================================
                        ui.group(|ui| {
                            ui.horizontal(|ui| {
                                ui.label(egui::RichText::new("🎯 STAGE 1 — OPTICAL FLOW MOTION TRACKING").strong().color(purple))
                                    .on_hover_text(format!("🎯 STAGE 1: OPTICAL FLOW MOTION SOLVER\n\n• Estimated Render Time: ~50–80 ms per link solve\n• Full Video Tracking ({} frames): {}\n• Controls: Motion Mode (Hybrid / Estimated / Analytic).\n• How it works: Solves consecutive-frame affine camera motion across the video using multi-resolution pyramidal Lucas-Kanade. The camera trajectory is cached across the entire session.", total_frames, stage1_full_est));
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    ui.label(egui::RichText::new("🎯 ~50–80 ms").small().strong().color(purple))
                                        .on_hover_text(format!("Per-solve: ~50–80 ms\nFull video ({} frames): {}", total_frames, stage1_full_est));
                                });
                            });
                            ui.label(
                                egui::RichText::new(format!("Optical flow solver — full video trajectory: {}", stage1_full_est))
                                    .italics()
                                    .small()
                                    .color(egui::Color32::from_rgb(160, 160, 170)),
                            );

                            ui.add_space(3.0);
                            ui.horizontal(|ui| {
                                changed |= ui
                                    .radio_value(&mut self.params.motion_mode, MotionMode::Hybrid, "Hybrid")
                                    .on_hover_text(format!("Hybrid: Seeds the Lucas-Kanade optical flow solver with the analytic transform, then refines it. Best accuracy and recommended default.\n[Est. Cost: ~50–80 ms, {} for full video]", stage1_full_est))
                                    .changed();
                                changed |= ui
                                    .radio_value(&mut self.params.motion_mode, MotionMode::Estimated, "Estimated")
                                    .on_hover_text(format!("Estimated: Pure optical flow tracking using multi-resolution pyramidal Lucas-Kanade without prior transform assumptions.\n[Est. Cost: ~50–80 ms, {} for full video]", stage1_full_est))
                                    .changed();
                                changed |= ui
                                    .radio_value(&mut self.params.motion_mode, MotionMode::Analytic, "Analytic")
                                    .on_hover_text(format!("Analytic: Strictly trust the geometry transform parameters without optical flow tracking. Best for exact stabilized camera keyframes.\n[Est. Cost: ~50–80 ms, {} for full video]", stage1_full_est))
                                    .changed();
                            });
                        });

                        ui.add_space(4.0);

                        // ==========================================
                        // STAGE 2: Motion Panorama Background (~30-50 ms)
                        // ==========================================
                        ui.group(|ui| {
                            ui.horizontal(|ui| {
                                ui.label(egui::RichText::new("🌐 STAGE 2 — MOTION PANORAMA BACKGROUND").strong().color(amber))
                                    .on_hover_text(format!("🌐 STAGE 2: MOTION PANORAMA BACKGROUND CANVAS\n\n• Estimated Render Time: ~30–50 ms (Transient background canvas update)\n• Full Video Panorama Folding ({} frames): {}\n• Controls: Panorama Span (0–120 frames), Ghost Rejection Threshold.\n• How it works: Re-folds the multi-frame background panorama canvas across the selected temporal span using existing camera path links. Reused across all neighboring frames in the run.", total_frames, stage2_full_est));
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    ui.label(egui::RichText::new("🌐 ~30–50 ms").small().strong().color(amber))
                                        .on_hover_text(format!("Per-span: ~30–50 ms\nFull video ({} frames): {}", total_frames, stage2_full_est));
                                });
                            });
                            ui.label(
                                egui::RichText::new(format!("Global multi-frame panorama canvas — full video folding: {}", stage2_full_est))
                                    .italics()
                                    .small()
                                    .color(egui::Color32::from_rgb(160, 160, 170)),
                            );

                            ui.add_space(3.0);
                            ui.horizontal(|ui| {
                                ui.label("Panorama Span:")
                                    .on_hover_text(format!("Temporal span in frames composited into a stationary global panorama canvas\n[Est. Cost: ~30–50 ms / span, {} for full video]", stage2_full_est));
                                let resp = ui
                                    .add(egui::Slider::new(&mut self.params.pano_span, 0..=120).suffix(" frames"))
                                    .on_hover_text(format!("Number of frames around current time used to build the panorama background (0 disables panorama; higher values stitch wide persistent background scenery)\n[Est. Cost: ~30–50 ms / span, {} for full video]", stage2_full_est));
                                changed |= resp.changed();
                            });

                            ui.horizontal(|ui| {
                                ui.label("Ghost Rejection:")
                                    .on_hover_text(format!("Luminance deviation threshold to detect and discard transient moving foreground objects\n[Est. Cost: ~30–50 ms / span, {} for full video]", stage2_full_est));
                                let resp = ui
                                    .add(egui::Slider::new(&mut self.params.ghost_threshold, 0.01..=1.00))
                                    .on_hover_text(format!("Maximum allowed luma deviation (0.01 = strict rejection of moving objects; 1.00 = accept all temporal samples)\n[Est. Cost: ~30–50 ms / span, {} for full video]", stage2_full_est));
                                changed |= resp.changed();
                            });

                            ui.horizontal(|ui| {
                                ui.label("First-Writer Weight:")
                                    .on_hover_text(format!("Balance between first-writer persistence and consensus averaging in panorama cells (0.0 = pure consensus average, 1.0 = first writer wins completely)\n[Est. Cost: ~30–50 ms / span, {} for full video]", stage2_full_est));
                                let resp = ui
                                    .add(egui::Slider::new(&mut self.params.pano_first_writer, 0.0..=1.0).text("0=Consensus, 1=First-Writer"))
                                    .on_hover_text(format!("0.0 = Pure consensus average of all contributing frames\n1.0 = First writer wins completely (preserves the sharpest reference-adjacent pixels without averaging)\n[Est. Cost: ~30–50 ms / span, {} for full video]", stage2_full_est));
                                changed |= resp.changed();
                            });

                            ui.add_space(3.0);
                            ui.separator();
                            ui.horizontal(|ui| {
                                ui.label("Want full-scene un-panning?");
                                if ui.button("🎞 Switch to Panogif Mode").on_hover_text("Switch to Progressive Panorama (Panogif) Studio to render in full canvas space").clicked() {
                                    self.params.panogif = true;
                                    changed = true;
                                }
                            });
                        });

                        ui.add_space(4.0);

                        // ==========================================
                        // STAGE 3: Interactive Geometry & Temporal Search (~10-15 ms)
                        // ==========================================
                        ui.group(|ui| {
                            ui.horizontal(|ui| {
                                ui.label(egui::RichText::new("🚀 STAGE 3 — INTERACTIVE GEOMETRY & SEARCH").strong().color(blue))
                                    .on_hover_text(format!("🚀 STAGE 3: HOLE GEOMETRY & TEMPORAL ACCUMULATION\n\n• Estimated Render Time: ~10–15 ms per frame (Real-time / 30+ FPS)\n• Full Video Accumulation ({} frames): {}\n• Controls: Transform Mode, Rotation Angle, Scale Zoom, Pan X/Y, Presets, Temporal Search Window, Search Future Frames (T+k), Temporal Decay.\n• How it works: Runs fast SIMD pixel gathering across temporal candidate frames. Reuses pre-tracked camera motion trajectory and stitched panorama background without re-solving motion.", total_frames, stage3_full_est));
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    ui.label(egui::RichText::new("🚀 ~10–15 ms").small().strong().color(blue))
                                        .on_hover_text(format!("Per-frame: ~10–15 ms\nFull video ({} frames): {}", total_frames, stage3_full_est));
                                });
                            });
                            ui.label(
                                egui::RichText::new(format!("SIMD temporal search — full video render: {}", stage3_full_est))
                                    .italics()
                                    .small()
                                    .color(egui::Color32::from_rgb(160, 160, 170)),
                            );

                            ui.add_space(3.0);
                            ui.label(egui::RichText::new("📐 Geometry & Transform:").strong())
                                .on_hover_text("Choose whether rotation and translation are applied directly in Teffy or were applied upstream in your NLE");
                            ui.horizontal(|ui| {
                                changed |= ui
                                    .radio_value(&mut self.params.transform_mode, TransformMode::ApplyHere, "Apply Rotation Here")
                                    .on_hover_text(format!("Teffy rotates and shifts the footage directly. Uncovered border holes are calculated analytically with mathematical precision.\n[Est. Cost: ~10–15 ms/frame, {} for full video]", stage3_full_est))
                                    .changed();
                                changed |= ui
                                    .radio_value(&mut self.params.transform_mode, TransformMode::PreTransformed, "Pre-Transformed")
                                    .on_hover_text(format!("Footage was already rotated or stabilized upstream in an NLE/compositor. Border holes and black edges are detected automatically from image data.\n[Est. Cost: ~10–15 ms/frame, {} for full video]", stage3_full_est))
                                    .changed();
                            });

                            if self.params.transform_mode == TransformMode::ApplyHere {
                                ui.horizontal(|ui| {
                                    ui.label("Rotation:")
                                        .on_hover_text(format!("Counter-clockwise rotation angle applied to the frame in degrees\n[Est. Cost: ~10–15 ms/frame, {} for full video]", stage3_full_est));
                                    let resp = ui
                                        .add(egui::Slider::new(&mut self.params.rotation_degrees, -180.0..=180.0).suffix("°").step_by(0.1))
                                        .on_hover_text(format!("Rotate the frame in degrees (-180° to +180°). Uncovered corners will be filled from neighboring frames.\n[Est. Cost: ~10–15 ms/frame, {} for full video]", stage3_full_est));
                                    changed |= resp.changed();
                                });

                                ui.horizontal(|ui| {
                                    ui.label("Presets:")
                                        .on_hover_text(format!("Quick rotation angle presets\n[Est. Cost: ~10–15 ms/frame, {} for full video]", stage3_full_est));
                                    if ui.small_button("-90°").on_hover_text("Rotate 90° counter-clockwise (-90°)").clicked() {
                                        self.params.rotation_degrees = -90.0;
                                        changed = true;
                                    }
                                    if ui.small_button("0°").on_hover_text("Reset rotation to 0° (level horizon)").clicked() {
                                        self.params.rotation_degrees = 0.0;
                                        changed = true;
                                    }
                                    if ui.small_button("+90°").on_hover_text("Rotate 90° clockwise (+90°)").clicked() {
                                        self.params.rotation_degrees = 90.0;
                                        changed = true;
                                    }
                                    if ui.small_button("180° (Flip)").on_hover_text("Rotate 180° upside-down (invert frame)").clicked() {
                                        self.params.rotation_degrees = 180.0;
                                        changed = true;
                                    }
                                });

                                ui.horizontal(|ui| {
                                    ui.label("Scale:")
                                        .on_hover_text(format!("Uniform zoom/scale factor applied about the center pivot\n[Est. Cost: ~10–15 ms/frame, {} for full video]", stage3_full_est));
                                    let resp = ui
                                        .add(egui::Slider::new(&mut self.params.scale, 0.5..=2.0))
                                        .on_hover_text(format!("Scale factor (1.0 = 100% original size; values < 1.0 zoom out and reveal outer borders)\n[Est. Cost: ~10–15 ms/frame, {} for full video]", stage3_full_est));
                                    changed |= resp.changed();
                                    if ui.small_button("1.0").on_hover_text("Reset scale factor to 1.0 (100%)").clicked() {
                                        self.params.scale = 1.0;
                                        changed = true;
                                    }
                                });

                                ui.horizontal(|ui| {
                                    ui.label("Pan X:")
                                        .on_hover_text(format!("Horizontal image shift in pixels\n[Est. Cost: ~10–15 ms/frame, {} for full video]", stage3_full_est));
                                    let resp = ui
                                        .add(egui::Slider::new(&mut self.params.pan_x, -200.0..=200.0))
                                        .on_hover_text(format!("Translate image horizontally left/right in pixels (-200 to +200 px)\n[Est. Cost: ~10–15 ms/frame, {} for full video]", stage3_full_est));
                                    changed |= resp.changed();
                                });
                                ui.horizontal(|ui| {
                                    ui.label("Pan Y:")
                                        .on_hover_text(format!("Vertical image shift in pixels\n[Est. Cost: ~10–15 ms/frame, {} for full video]", stage3_full_est));
                                    let resp = ui
                                        .add(egui::Slider::new(&mut self.params.pan_y, -200.0..=200.0))
                                        .on_hover_text(format!("Translate image vertically up/down in pixels (-200 to +200 px)\n[Est. Cost: ~10–15 ms/frame, {} for full video]", stage3_full_est));
                                    changed |= resp.changed();
                                });
                            }

                            ui.add_space(3.0);
                            ui.label(egui::RichText::new("⏳ Temporal Frame Search:").strong())
                                .on_hover_text("Parameters controlling the search for donor border pixels across neighboring frames in time");
                            ui.horizontal(|ui| {
                                ui.label("Search Window:")
                                    .on_hover_text(format!("Maximum temporal distance in frames to search for border pixel donors\n[Est. Cost: ~10–15 ms/frame, {} for full video]", stage3_full_est));
                                let resp = ui
                                    .add(egui::Slider::new(&mut self.params.temporal_window, 0..=32).suffix(" frames"))
                                    .on_hover_text(format!("Temporal search radius in frames. Higher values reach further in time to fill large corner gaps, but increase render time.\n[Est. Cost: ~10–15 ms/frame, {} for full video]", stage3_full_est));
                                changed |= resp.changed();
                            });

                            ui.horizontal(|ui| {
                                ui.label("Tracking Model:").on_hover_text(
                                    "What the motion solver assumes about brightness. Lucas-Kanade expects a pixel to keep its value between frames, and auto-exposure breaks that across the whole frame at once, so the solve chases the light instead of the scene."
                                );
                                let before = self.params.track_model;
                                egui::ComboBox::from_id_salt("track_model")
                                    .selected_text(match self.params.track_model {
                                        TrackModel::Raw => "Raw luma",
                                        TrackModel::LocalContrast => "Local contrast",
                                        TrackModel::GainBias => "Gain + bias",
                                        TrackModel::StaticPrior => "Static prior",
                                        TrackModel::Auto => "Auto",
                                    })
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
                            });

                            changed |= ui
                                .checkbox(&mut self.params.match_exposure, "Match Exposure")
                                .on_hover_text("Measure how each borrowed frame was exposed relative to this one, over the region they share and in linear light, then correct it before it fills the border.

Auto-exposure and auto-white-balance drift otherwise leave the border a different brightness and colour from the frame around it, which feathering the seam cannot fix. Also makes ghost rejection meaningful: that gate compares luma, and cannot otherwise tell an exposure change from a moving object.")
                                .changed();

                            changed |= ui
                                .checkbox(&mut self.params.use_future, "Search Future Frames (T+k)")
                                .on_hover_text(format!("Search forward in time (T+1, T+2, ...) as well as backward (T-1, T-2, ...). Doubles search reach and fills borders revealed in later frames.\n[Est. Cost: ~10–15 ms/frame, {} for full video]", stage3_full_est))
                                .changed();

                            ui.horizontal(|ui| {
                                ui.label("Temporal Decay:")
                                    .on_hover_text(format!("Per-frame exponential weighting falloff for temporal pixel contributions\n[Est. Cost: ~10–15 ms/frame, {} for full video]", stage3_full_est));
                                let resp = ui
                                    .add(egui::Slider::new(&mut self.params.temporal_decay, 0.50..=1.00))
                                    .on_hover_text(format!("Recency weight falloff. Lower values (e.g. 0.70) favor the closest frames for maximum sharpness; higher values (e.g. 0.95) average more frames smoothly.\n[Est. Cost: ~10–15 ms/frame, {} for full video]", stage3_full_est));
                                changed |= resp.changed();
                            });
                        });

                        ui.add_space(4.0);

                        // ==========================================
                        // STAGE 4: Instant Composite & Blending (< 1 ms)
                        // ==========================================
                        ui.group(|ui| {
                            ui.horizontal(|ui| {
                                ui.label(egui::RichText::new("⚡ STAGE 4 — INSTANT COMPOSITE & BLEND").strong().color(green))
                                    .on_hover_text(format!("⚡ STAGE 4: RESOLVE & COLOR COMPOSITE\n\n• Estimated Render Time: < 1 ms per frame (Instant / 60+ FPS)\n• Full Video Resolve ({} frames): {}\n• Controls: View Mode, Border Source (Nearest vs Consensus), Feather Radius, Fallback Infill Mode, Wipe Split.\n• How it works: Selectively executes only the final pixel resolve and color blending pass. Reuses all pre-calculated hole geometry and temporal search accumulation with 0 ms re-computation.", total_frames, stage4_full_est));
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    ui.label(egui::RichText::new("⚡ < 1 ms").small().strong().color(green))
                                        .on_hover_text(format!("Per-frame: < 1 ms (60+ FPS)\nFull video ({} frames): {}", total_frames, stage4_full_est));
                                });
                            });
                            ui.label(
                                egui::RichText::new(format!("Sub-millisecond resolve pass — full video composite: {}", stage4_full_est))
                                    .italics()
                                    .small()
                                    .color(egui::Color32::from_rgb(160, 160, 170)),
                            );

                            ui.add_space(3.0);
                            ui.label(egui::RichText::new("👁 View Mode:").strong())
                                .on_hover_text("Select viewport display mode: final reconstructed result, split comparisons, or diagnostic heatmaps");
                            ui.horizontal_wrapped(|ui| {
                                changed |= ui
                                    .selectable_value(&mut self.view_mode, ViewMode::Result, "Filled Result")
                                    .on_hover_text(format!("Show final reconstructed image with borders filled and seamlessly blended\n[Est. Cost: < 1 ms/frame, {} for full video]", stage4_full_est))
                                    .changed();
                                changed |= ui
                                    .selectable_value(&mut self.view_mode, ViewMode::WipeSplit, "Wipe Split")
                                    .on_hover_text(format!("Interactive split screen comparing original input (left) and filled result (right). Drag the yellow divider in the viewport.\n[Est. Cost: < 1 ms/frame, {} for full video]", stage4_full_est))
                                    .changed();
                                changed |= ui
                                    .selectable_value(&mut self.view_mode, ViewMode::Original, "Original")
                                    .on_hover_text(format!("Show unmodified source input frame\n[Est. Cost: < 1 ms/frame, {} for full video]", stage4_full_est))
                                    .changed();
                                changed |= ui
                                    .selectable_value(&mut self.view_mode, ViewMode::SideBySide, "Side by Side")
                                    .on_hover_text(format!("Display original input and filled result side-by-side for direct comparison\n[Est. Cost: < 1 ms/frame, {} for full video]", stage4_full_est))
                                    .changed();
                                changed |= ui
                                    .selectable_value(&mut self.view_mode, ViewMode::DebugFillMask, "Fill Mask")
                                    .on_hover_text(format!("Diagnostic mask: Source content = natural colors, Filled border = green, Unfilled missing areas = magenta\n[Est. Cost: < 1 ms/frame, {} for full video]", stage4_full_est))
                                    .changed();
                                changed |= ui
                                    .selectable_value(&mut self.view_mode, ViewMode::DebugTemporalDepth, "Heatmap")
                                    .on_hover_text(format!("Temporal contribution heatmap: Cool colors (blue) = few frames, Warm colors (yellow/red) = many contributing frames\n[Est. Cost: < 1 ms/frame, {} for full video]", stage4_full_est))
                                    .changed();
                                changed |= ui
                                    .selectable_value(&mut self.view_mode, ViewMode::DebugBorderOrigin, "Border Origin")
                                    .on_hover_text(format!("Diagnostic visualization showing pixel origin: Blue = streaming temporal frame, Orange/Yellow = panorama consensus\n[Est. Cost: < 1 ms/frame, {} for full video]", stage4_full_est))
                                    .changed();
                            });

                            if self.view_mode == ViewMode::WipeSplit {
                                ui.horizontal(|ui| {
                                    ui.label("Wipe Split:")
                                        .on_hover_text("Position of the interactive split screen divider");
                                    ui.add(egui::Slider::new(&mut self.wipe_ratio, 0.0..=1.0).show_value(false))
                                        .on_hover_text("Adjust split wipe line position between original input (left) and filled result (right)");
                                });
                            }

                            ui.add_space(2.0);
                            ui.horizontal(|ui| {
                                ui.label("Nearest Frame Priority:").on_hover_text(
                                    "Who owns a border pixel when several frames saw it.",
                                );
                                let resp = ui
                                    .add(
                                        egui::Slider::new(
                                            &mut self.params.nearest_priority,
                                            0.0..=1.0,
                                        )
                                        .text("0=Average, 1=Nearest wins"),
                                    )
                                    .on_hover_text(
                                        "1.0 = the temporally nearest frame that actually saw the pixel owns it outright, so the border is made of real pixels from one moment.\n0.0 = the whole search window is averaged: quieter on noisy footage, but it smears anything that moved or changed exposure between frames.\n\nA frame that only grazes a pixel with the edge of its own rectangle never owns it while a frame that saw it properly is still available, whatever this is set to.",
                                    );
                                changed |= resp.changed();
                            });

                            ui.horizontal(|ui| {
                                ui.label("Border Source:")
                                    .on_hover_text(format!("Blend balance between nearest streaming temporal frames and the panorama consensus canvas\n[Est. Cost: < 1 ms/frame, {} for full video]", stage4_full_est));
                                let resp = ui
                                    .add(egui::Slider::new(&mut self.params.border_source, 0.0..=1.0).text("0=Nearest, 1=Consensus"))
                                    .on_hover_text(format!("0.0 = Nearest streaming frame (sharper, responsive, best for dynamic action)\n1.0 = Panorama consensus (voted, removes moving foreground ghosts, best for static pans)\n[Est. Cost: < 1 ms/frame, {} for full video]", stage4_full_est));
                                changed |= resp.changed();
                            });

                            ui.horizontal(|ui| {
                                ui.label("Feather Radius:")
                                    .on_hover_text(format!("Width in pixels of the soft alpha blend transition between original frame content and reconstructed borders\n[Est. Cost: < 1 ms/frame, {} for full video]", stage4_full_est));
                                let resp = ui
                                    .add(egui::Slider::new(&mut self.params.feather, 0.0..=50.0).suffix(" px"))
                                    .on_hover_text(format!("Feather blend radius in pixels (0 = sharp seam cut, higher = smoother, imperceptible transition)\n[Est. Cost: < 1 ms/frame, {} for full video]", stage4_full_est));
                                changed |= resp.changed();
                            });

                            ui.horizontal(|ui| {
                                ui.label("Fallback Infill:")
                                    .on_hover_text(format!("Fill strategy for residual border pixels that could not be reached by any temporal frame or panorama\n[Est. Cost: < 1 ms/frame, {} for full video]", stage4_full_est));
                                changed |= ui
                                    .radio_value(&mut self.params.fallback, FallbackFill::Diffuse, "Diffuse")
                                    .on_hover_text("Diffuse: interpolates the surrounding content smoothly into residual holes. Unlike Extend and Mirror it has no direction, so a deep hole goes soft instead of growing radial streaks. The default.")
                                    .changed();
                                changed |= ui
                                    .radio_value(&mut self.params.fallback, FallbackFill::Extend, "Extend")
                                    .on_hover_text(format!("Extend (Voronoi): stretches the nearest valid border pixel outward. Every hole on a ray from the boundary gets the SAME pixel, so deep holes come out as radial streaks\n[Est. Cost: < 1 ms/frame, {} for full video]", stage4_full_est))
                                    .changed();
                                changed |= ui
                                    .radio_value(&mut self.params.fallback, FallbackFill::Mirror, "Mirror")
                                    .on_hover_text(format!("Mirror: Reflects neighboring edge pixels across the seam into residual holes\n[Est. Cost: < 1 ms/frame, {} for full video]", stage4_full_est))
                                    .changed();
                                changed |= ui
                                    .radio_value(&mut self.params.fallback, FallbackFill::Transparent, "Transparent")
                                    .on_hover_text(format!("Transparent: Leaves residual unfilled pixels transparent with zero alpha (ideal for downstream compositing)\n[Est. Cost: < 1 ms/frame, {} for full video]", stage4_full_est))
                                    .changed();
                            });
                        });

                        ui.add_space(8.0);
                        if ui
                            .button("🔄 Reset Parameters to Defaults")
                            .on_hover_text(format!("Reset all transform geometry, temporal search, panorama, motion tracking, and blending parameters to engine defaults\n[Est. Cost: ~10–15 ms/frame, {} for full video]", stage3_full_est))
                            .clicked()
                        {
                            self.params = GuiParams::default();
                            changed = true;
                        }
                    }

                    if changed {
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

            if response.dragged_by(egui::PointerButton::Middle) || response.dragged_by(egui::PointerButton::Secondary) {
                self.pan += response.drag_delta();
            }

            let scroll_delta = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll_delta != 0.0 {
                let zoom_factor = if scroll_delta > 0.0 { 1.1 } else { 0.9 };
                self.zoom = (self.zoom * zoom_factor).clamp(0.1, 10.0);
            }

            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, 0.0, egui::Color32::from_rgb(20, 20, 24));

            if let Some(tex) = &self.result_texture {
                let img_w = tex.size_vec2().x;
                let img_h = tex.size_vec2().y;

                let aspect = img_w / img_h.max(1.0);
                let fit_w = (rect.width() * 0.95).min(rect.height() * 0.95 * aspect);
                let fit_h = fit_w / aspect;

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
                            let half_w = draw_w * 0.48;
                            let left_rect = egui::Rect::from_center_size(center - egui::vec2(half_w * 0.55, 0.0), egui::vec2(half_w, draw_h));
                            let right_rect = egui::Rect::from_center_size(center + egui::vec2(half_w * 0.55, 0.0), egui::vec2(half_w, draw_h));

                            if let Some(orig_tex) = &self.original_texture {
                                painter.image(orig_tex.id(), left_rect, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), egui::Color32::WHITE);
                            }
                            painter.image(tex.id(), right_rect, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), egui::Color32::WHITE);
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
                                egui::Stroke::new(2.0, egui::Color32::YELLOW),
                            );

                            if response.dragged_by(egui::PointerButton::Primary) {
                                if let Some(pointer_pos) = ui.input(|i| i.pointer.hover_pos()) {
                                    if img_rect.contains(pointer_pos) {
                                        self.wipe_ratio = ((pointer_pos.x - img_rect.left()) / img_rect.width()).clamp(0.0, 1.0);
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                painter.text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    "Loading Media / Processing Frame...",
                    egui::FontId::proportional(18.0),
                    egui::Color32::GRAY,
                );
            }

            let btn_rect = egui::Rect::from_min_size(rect.left_bottom() + egui::vec2(10.0, -40.0), egui::vec2(150.0, 30.0));
            ui.allocate_new_ui(egui::UiBuilder::new().max_rect(btn_rect), |ui| {
                ui.horizontal(|ui| {
                    if ui.button("Fit").on_hover_text("Fit and center image within the viewport (resets zoom to 100% and centers pan)").clicked() {
                        self.zoom = 1.0;
                        self.pan = egui::Vec2::ZERO;
                    }
                    if ui.button("1:1").on_hover_text("Set zoom level to 100% (1:1 pixel scale)").clicked() {
                        self.zoom = 1.0;
                    }
                    ui.label(format!("{:.0}%", self.zoom * 100.0))
                        .on_hover_text("Current viewport zoom level. Scroll mouse wheel to zoom, drag with middle or right mouse button to pan.");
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
                        let cached_n = self.rendered_cache.len();
                        let total_n = self.sequence.as_ref().map_or(1, |s| s.frame_count());
                        let active_f = self.rendering_frame.unwrap_or(self.current_frame);
                        ui.label(
                            egui::RichText::new(format!("⚡ Caching Frame #{} ({}/{})", active_f, cached_n, total_n))
                                .color(egui::Color32::from_rgb(90, 180, 255))
                                .strong()
                                .small(),
                        )
                        .on_hover_text("Background worker is pre-rendering timeline frames into RAM cache for real-time playback");
                    } else if self.is_rendering {
                        ui.spinner();
                        let active_f = self.rendering_frame.unwrap_or(self.current_frame);
                        ui.label(
                            egui::RichText::new(format!("⚡ Rendering Frame #{}...", active_f))
                                .color(egui::Color32::from_rgb(250, 190, 70))
                                .strong()
                                .small(),
                        )
                        .on_hover_text("Reconstructing current frame on worker thread");
                    } else if self.result_texture.is_some() {
                        ui.label(
                            egui::RichText::new(format!("✓ Render Complete ({:.1} ms)", self.last_render_time_ms))
                                .color(egui::Color32::from_rgb(46, 204, 113))
                                .strong()
                                .small(),
                        )
                        .on_hover_text("Frame reconstruction complete and displayed in viewport");
                    } else {
                        ui.label(
                            egui::RichText::new("⏳ Awaiting Frame")
                                .color(egui::Color32::from_rgb(180, 180, 190))
                                .small(),
                        )
                        .on_hover_text("Waiting for media sequence to load or frame to render");
                    }
                });
            });
        });

        // Batch Export Modal Dialog
        if self.show_export_modal {
            egui::Window::new("💾 Batch Export Video / Image Sequence")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
                .show(ctx, |ui| {
                    ui.add_space(4.0);
                    if let Some(seq) = &self.sequence {
                        if self.params.panogif {
                            if let Some(stats) = self.panogif_stats {
                                ui.label(egui::RichText::new(format!("🎞 Mode: Progressive Panorama Canvas (Exporting swept canvas {} × {} px)", stats.canvas_w, stats.canvas_h)).color(egui::Color32::from_rgb(250, 185, 65)))
                                    .on_hover_text("In Panogif mode, the export renders in stationary canvas space across the swept scene.");
                            } else {
                                ui.label(egui::RichText::new("🎞 Mode: Progressive Panorama Canvas").color(egui::Color32::from_rgb(250, 185, 65)))
                                    .on_hover_text("In Panogif mode, the export renders in stationary canvas space across the swept scene.");
                            }
                        } else {
                            ui.label(egui::RichText::new("🎯 Mode: Reconstructed Video (Source frame resolution)").color(egui::Color32::from_rgb(90, 180, 255)))
                                .on_hover_text("In Reconstructed Video mode, every frame is exported with borders filled at native source resolution.");
                        }
                        ui.separator();

                        ui.horizontal(|ui| {
                            ui.label("Output Folder:")
                                .on_hover_text("Destination folder where exported files will be written");
                            ui.monospace(self.export_dir.to_string_lossy().to_string())
                                .on_hover_text("Current destination directory");
                            if ui.button("Browse...").on_hover_text("Choose export destination directory via file explorer").clicked() {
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

                        ui.horizontal(|ui| {
                            ui.label("Frame Range:")
                                .on_hover_text("Specify inclusive frame range to render and export");
                            ui.add(egui::DragValue::new(&mut self.export_start).range(0..=seq.frame_count().saturating_sub(1)))
                                .on_hover_text("Starting frame index (0-indexed)");
                            ui.label("to");
                            ui.add(egui::DragValue::new(&mut self.export_end).range(0..=seq.frame_count().saturating_sub(1)))
                                .on_hover_text("Ending frame index (inclusive)");
                        });

                        ui.separator();

                        if let Some(progress) = &self.export_progress {
                            let fraction = if progress.total > 0 {
                                progress.current as f32 / progress.total as f32
                            } else {
                                0.0
                            };
                            ui.add(egui::ProgressBar::new(fraction).show_percentage())
                                .on_hover_text(format!("Export progress: {:.1}%", fraction * 100.0));
                            ui.label(format!(
                                "Progress: {} / {} frames ({:.1} fps)",
                                progress.current, progress.total, progress.fps
                            ))
                            .on_hover_text("Rendered frames / total frames and rendering speed in frames per second");

                            if let Some(err) = &progress.error {
                                ui.colored_label(egui::Color32::RED, err);
                            }
                        }

                        ui.horizontal(|ui| {
                            if self.export_handle.is_none() {
                                if ui
                                    .button("🚀 Start Export")
                                    .on_hover_text("Start background batch rendering and export of the selected frame range")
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
                            } else if ui
                                .button("⏹ Cancel Export")
                                .on_hover_text("Cancel current ongoing export rendering process")
                                .clicked()
                            {
                                if let Some(h) = &self.export_handle {
                                    h.cancel();
                                }
                            }

                            if ui.button("Close").on_hover_text("Close the export dialog").clicked() {
                                self.show_export_modal = false;
                            }
                        });
                    } else {
                        ui.label("No media loaded.");
                        if ui.button("Close").on_hover_text("Close the export dialog").clicked() {
                            self.show_export_modal = false;
                        }
                    }
                    ui.add_space(4.0);
                });
        }

        if self.is_playing || self.is_rendering || self.export_handle.is_some() {
            ctx.request_repaint();
        }
    }
}
