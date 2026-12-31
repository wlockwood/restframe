use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crossbeam_channel::{Receiver, Sender};
use eframe::egui;
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{ExtendedColorType, ImageEncoder, ImageFormat};
use rayon::prelude::*;

use teffy::engine::export::{start_export, ExportConfig, ExportFormat, ExportHandle, ExportProgress};
use teffy::engine::pipeline::{render_frame_cancellable, FrameBuffer, GuiParams, PanogifStats, PipelineScratch, SubjectCrop};
use teffy::tracking::TrackModel;
use teffy::engine::sequence::{ImageSequence, MediaSequence};
use teffy::engine::video::VideoSequence;
use teffy::panogif::LoopTrim;
use crate::batch::BatchPanel;
use teffy::params::{DebugView, FallbackFill, MotionMode, TransformMode};

/// Shortest gap between two audio restarts while scrubbing.
const AUDIO_SEEK_COALESCE: std::time::Duration = std::time::Duration::from_millis(120);

/// Maximum width or height for a preview texture.
const MAX_PREVIEW_DIM: usize = 8192;
/// Tilt that gives the demo clip a border to fill.
const DEMO_TILT: f64 = 5.0;
const PRERENDER_DIM: usize = 720;
const PRERENDER_BUDGET: usize = 384 * 1024 * 1024;

struct PreviewImage {
    width: usize,
    height: usize,
    rgba8: Vec<u8>,
}

impl PreviewImage {
    fn from_framebuffer(fb: &FrameBuffer, max_dim: usize) -> Self {
        let src_w = fb.width as usize;
        let src_h = fb.height as usize;
        if src_w == 0 || src_h == 0 {
            return Self {
                width: 0,
                height: 0,
                rgba8: Vec::new(),
            };
        }
        if src_w <= max_dim && src_h <= max_dim {
            return Self {
                width: src_w,
                height: src_h,
                rgba8: fb.to_rgba8(),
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
            rgba8: out,
        }
    }
}

impl PreviewImage {
    fn encode(&self) -> image::ImageResult<Vec<u8>> {
        let mut compressed = Vec::new();
        PngEncoder::new_with_quality(&mut compressed, CompressionType::Fast, FilterType::Adaptive)
            .write_image(&self.rgba8, self.width as u32, self.height as u32, ExtendedColorType::Rgba8)?;
        Ok(compressed)
    }

    fn decode(compressed: &[u8]) -> image::ImageResult<Self> {
        let image = image::load_from_memory_with_format(compressed, ImageFormat::Png)?.into_rgba8();
        Ok(Self {
            width: image.width() as usize,
            height: image.height() as usize,
            rgba8: image.into_raw(),
        })
    }
}

struct CompressedPreview {
    output: Box<[u8]>,
    original: Option<Box<[u8]>>,
    panogif_stats: Option<PanogifStats>,
}

impl CompressedPreview {
    fn encode(frame: RenderSuccess) -> image::ImageResult<Self> {
        Ok(Self {
            output: frame.output.encode()?.into_boxed_slice(),
            original: frame.original.map(|image| image.encode().map(Vec::into_boxed_slice)).transpose()?,
            panogif_stats: frame.panogif_stats,
        })
    }

    fn decode(&self) -> image::ImageResult<RenderSuccess> {
        let start = Instant::now();
        Ok(RenderSuccess {
            loop_search: None,
            output: PreviewImage::decode(&self.output)?,
            original: self.original.as_deref().map(PreviewImage::decode).transpose()?,
            panogif_stats: self.panogif_stats,
            render_time_ms: start.elapsed().as_secs_f32() * 1000.0,
        })
    }

    fn byte_len(&self) -> usize {
        self.output.len() + self.original.as_ref().map_or(0, |png| png.len())
    }
}

#[derive(Default)]
struct PreviewCache {
    frames: HashMap<usize, Arc<CompressedPreview>>,
    bytes: usize,
}

impl PreviewCache {
    fn insert(&mut self, index: usize, frame: CompressedPreview, budget: usize) -> bool {
        let previous = self.frames.get(&index).map_or(0, |frame| frame.byte_len());
        let bytes = self.bytes - previous + frame.byte_len();
        if bytes > budget {
            return false;
        }
        self.bytes = bytes;
        self.frames.insert(index, Arc::new(frame));
        true
    }
}

/// Frame rate as an editor writes it: `23.98`, `25`, `59.94`.
pub(crate) fn time_text(time: std::time::Duration) -> String {
    let seconds = time.as_secs();
    match seconds {
        0 if time.is_zero() => "0s".into(),
        0 => format!("{:.1}s", time.as_secs_f64()),
        1..=59 => format!("{seconds}s"),
        60..=3599 => format!("{}m {:02}s", seconds / 60, seconds % 60),
        _ => format!("{}h {:02}m", seconds / 3600, seconds / 60 % 60),
    }
}

pub(crate) fn show_phase_rows(ui: &mut egui::Ui, title: &str, run: &ProgressSnapshot) {
    egui::CollapsingHeader::new(title)
        .default_open(true)
        .show(ui, |ui| {
            for phase in &run.phases {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(phase.stage.label()).small());
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let status = if phase.skipped {
                            "Skipped".into()
                        } else if phase.complete {
                            time_text(phase.elapsed)
                        } else if run.finished {
                            format!("{} elapsed", time_text(phase.elapsed))
                        } else {
                            let eta = phase.remaining.map(time_text).unwrap_or_else(|| "estimating".into());
                            format!("{} · ETA {eta}", time_text(phase.elapsed))
                        };
                        ui.label(egui::RichText::new(status).small().color(theme::INK_MID));
                    });
                });
                if !phase.skipped && phase.total > 0 {
                    let ratio = phase.done as f32 / phase.total as f32;
                    ui.add(egui::ProgressBar::new(ratio.clamp(0.0, 1.0))
                        .desired_height(10.0)
                        .text(format!("{} / {}", phase.done, phase.total)));
                } else if phase.active {
                    ui.spinner();
                }
            }
        });
}

fn show_phase_progress(ui: &mut egui::Ui, title: &str, run: &ProgressSnapshot) {
    show_phase_rows(ui, title, run);
    ui.separator();
    let status = if run.finished {
        if run.success { "Complete".into() } else { "Stopped".into() }
    } else {
        match run.remaining {
            Some(eta) => format!("ETA {}", time_text(eta)),
            None => "ETA estimating".into(),
        }
    };
    ui.label(egui::RichText::new(format!("Total {} elapsed · {status}", time_text(run.elapsed))).strong());
    if let Some(eta) = run.remaining {
        let fraction = if run.finished {
            1.0
        } else {
            (run.elapsed.as_secs_f64() / (run.elapsed + eta).as_secs_f64().max(0.001)) as f32
        };
        ui.add(egui::ProgressBar::new(fraction).desired_height(8.0))
            .on_hover_text("Estimated fraction of total work time.");
    }
}

fn format_fps(fps: f32) -> String {
    if (fps - fps.round()).abs() < 0.001 {
        format!("{:.0}", fps)
    } else {
        format!("{:.2}", fps)
    }
}

use teffy::engine::options::*;
use teffy::panogif::{CanvasMode, Diagnostic, LiveCompositeMode};
use teffy::progress::{PhasePlan, Progress, ProgressSnapshot, Stage};
use teffy::engine::timing::{megapixel_ratio, preview_compression_plan, render_plan};
use teffy::solver::TrackSolver;

fn pano_choice<T: Copy + PartialEq>(
    ui: &mut egui::Ui,
    label: &str,
    selected: &mut T,
    choices: &[Choice<T>],
) {
    ui.horizontal(|ui| {
        ui.add_sized([82.0, 20.0], egui::Label::new(label));
        let text = choices.iter().find(|c| c.0 == *selected).map_or("", |c| c.2);
        egui::ComboBox::from_id_salt(label)
            .width(ui.available_width().min(240.0))
            .selected_text(text)
            .show_ui(ui, |ui| {
                for &(value, key, title) in choices {
                    let available = match key {
                        "ml-ba" => ml_available(false),
                        "ml" => ml_available(true),
                        _ => true,
                    };
                    ui.add_enabled_ui(available, |ui| {
                        ui.selectable_value(selected, value, title)
                            .on_disabled_hover_text(if cfg!(feature = "ml") {
                                "Needs the ONNX models in the Teffy models directory, and ONNX Runtime. See the README."
                            } else {
                                "Requires a build with ML (the default) and the ONNX models."
                            });
                    });
                }
            });
    });
}

fn starting_params() -> GuiParams {
    GuiParams { pano: PanoOptions::recommended(), ..GuiParams::default() }
}

fn panogif_controls(ui: &mut egui::Ui, params: &mut GuiParams) -> bool {
    let before = *params;
    ui.group(|ui| {
        ui.set_min_width(ui.available_width());
        ui.label(egui::RichText::new("Camera tracking").strong().color(theme::STAGE_TRACK));
        pano_choice(ui, "Solver", &mut params.pano.solver, SOLVERS);
        if params.pano.solver == TrackSolver::AffineLk {
            pano_choice(ui, "Track model", &mut params.track_model, &[
                (TrackModel::Auto, "auto", "Auto"),
                (TrackModel::Raw, "raw", "Raw luma"),
                (TrackModel::LocalContrast, "local-contrast", "Local contrast"),
                (TrackModel::GainBias, "gain-bias", "Gain + bias"),
                (TrackModel::StaticPrior, "static-prior", "Static prior"),
            ]);
            pano_choice(ui, "Motion", &mut params.motion_mode, &[
                (MotionMode::Hybrid, "hybrid", "Hybrid"),
                (MotionMode::Estimated, "estimated", "Estimated"),
                (MotionMode::Analytic, "analytic", "Analytic"),
            ]);
            ui.small("Planar projection. Choose a rotation solver for wide pans.");
        } else {
            ui.checkbox(&mut params.pano.mesh, "Correct parallax (experimental)")
                .on_hover_text("Adjust small local shifts between near and distant objects.");
            pano_choice(ui, "Projection", &mut params.pano.projection, PROJECTIONS);
            ui.small("Auto uses a cylinder for wide rotation paths.");
        }
    });
    ui.add_space(4.0);
    ui.group(|ui| {
        ui.set_min_width(ui.available_width());
        ui.label(egui::RichText::new("Panorama").strong().color(theme::STAGE_PANO));
        pano_choice(ui, "Canvas", &mut params.pano.canvas, CANVASES);
        ui.small(match params.pano.canvas {
            CanvasMode::FirstWriter => "Keep the first view of each area as it appears.",
            CanvasMode::Medoid => "Use typical colors from across the shot to remove passing objects.",
            _ => "Prefer background samples where the subject moves away.",
        });
        // A loop needs the same background at both ends, so it decides this.
        let mut shown = params.pano.full_canvas || params.pano.trim_loop;
        if ui.add_enabled(!params.pano.trim_loop, egui::Checkbox::new(&mut shown, "Show the whole panorama from the start"))
            .on_hover_text("Show the finished panorama from the first frame. When off, it fills in as the camera moves.")
            .on_disabled_hover_text("Always on with Trim for loop, because a loop needs the same background at both ends.")
            .changed()
        {
            params.pano.full_canvas = shown;
        }
        ui.checkbox(&mut params.pano.trim_loop, "Trim for loop")
            .on_hover_text("Keep only the frames that loop with the least visible jump from the end back to the start. Longer loops are preferred. Turn on Loop to watch the result.");
        ui.checkbox(&mut params.pano.crop_subject, "Crop to the subject")
            .on_hover_text("Trim the panorama to the area the moving subject passes through. The crop stays put for the whole clip.");
        if params.pano.crop_subject {
            ui.horizontal(|ui| {
                let tip = "How much space to leave around the subject, compared with its size. Lower is tighter.";
                ui.add_sized([82.0, 20.0], egui::Label::new("Breathing room")).on_hover_text(tip);
                let mut percent = params.pano.crop_room * 100.0;
                if ui.add(egui::Slider::new(&mut percent, 0.0..=300.0).step_by(5.0).suffix("%")).on_hover_text(tip).changed() {
                    params.pano.crop_room = percent / 100.0;
                }
            });
        }
        ui.checkbox(&mut params.pano.polish, "Refine alignment against the canvas")
            .on_hover_text("Correct small seams by matching each frame to the revealed background. Limits adjustments to two pixels.");
        ui.checkbox(&mut params.panogif_exposure, "Match exposure across the canvas");
        pano_choice(ui, "Background", &mut params.panogif_bg_mode, &[
            (0, "black", "Black"), (1, "charcoal", "Charcoal"), (2, "transparent", "Transparent")
        ]);
    });
    ui.add_space(4.0);
    ui.group(|ui| {
        ui.set_min_width(ui.available_width());
        ui.label(egui::RichText::new("Live frame").strong().color(theme::STAGE_GEOM));
        ui.checkbox(&mut params.panogif_show_live, "Show current frame over the panorama");
        ui.add_enabled_ui(params.panogif_show_live, |ui| {
            pano_choice(ui, "Composite", &mut params.pano.live, LIVE_MODES);
        });
        if params.panogif_show_live && params.pano.canvas == CanvasMode::FirstWriter &&
            matches!(params.pano.live, LiveCompositeMode::SubjectCutout | LiveCompositeMode::SubjectPlusViewfinder) {
            ui.small("Choose a clean plate to remove earlier copies of the subject.");
        }
        if params.pano.solver == TrackSolver::AffineLk {
            if params.pano.diagnostic == Diagnostic::Tracks {
                params.pano.diagnostic = Diagnostic::None;
            }
            pano_choice(ui, "Overlay", &mut params.pano.diagnostic, &[DIAGNOSTICS[0], DIAGNOSTICS[2], DIAGNOSTICS[3]]);
        } else {
            pano_choice(ui, "Overlay", &mut params.pano.diagnostic, DIAGNOSTICS);
        }
        if params.pano.diagnostic != Diagnostic::None {
            ui.colored_label(theme::WARN, "Diagnostic overlay will appear in exports.");
            if params.pano.diagnostic == Diagnostic::Tracks {
                ui.small("Green tracks fit the camera motion. Red tracks disagree.");
            }
        }
    });
    before != *params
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

pub(crate) fn export_format_combo(ui: &mut egui::Ui, salt: &str, format: &mut ExportFormat) {
    egui::ComboBox::from_id_salt(salt)
        .truncate()
        .selected_text(format.label())
        .show_ui(ui, |ui| {
            ui.selectable_value(format, ExportFormat::Gif, ExportFormat::Gif.label())
                .on_hover_text("High-quality animated GIF (.gif) with optimized differential palette — ideal for looping Panogif animations");
            ui.selectable_value(format, ExportFormat::Mp4H264, ExportFormat::Mp4H264.label())
                .on_hover_text("MP4 container with H.264 video encoding and AAC audio — universally compatible");
            ui.selectable_value(format, ExportFormat::Mp4H265, ExportFormat::Mp4H265.label())
                .on_hover_text("MP4 container with H.265/HEVC video encoding and AAC audio — high efficiency and smaller file size");
            ui.selectable_value(format, ExportFormat::MovProRes, ExportFormat::MovProRes.label())
                .on_hover_text("QuickTime MOV with Apple ProRes 422 HQ and uncompressed PCM audio — editing/post-production master");
            ui.selectable_value(format, ExportFormat::PngSequence, ExportFormat::PngSequence.label())
                .on_hover_text("Lossless 8-bit PNG image sequence (one image file per frame)");
            ui.selectable_value(format, ExportFormat::JpegSequence, ExportFormat::JpegSequence.label())
                .on_hover_text("High-quality JPEG image sequence (one image file per frame)");
            ui.selectable_value(format, ExportFormat::TiffSequence, ExportFormat::TiffSequence.label())
                .on_hover_text("Uncompressed 8-bit TIFF image sequence (one image file per frame)");
        });
}

/// Open a folder in the platform's file manager.
pub(crate) fn reveal_in_file_manager(dir: &std::path::Path) {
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
pub(crate) mod theme {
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

#[derive(Clone, Copy, PartialEq)]
struct RenderTarget {
    frame_idx: usize,
    params: GuiParams,
    seq_gen: u64,
}

enum RenderWork {
    Live,
    PreRender,
    ReadPreview(Arc<CompressedPreview>),
}

struct RenderRequest {
    target: RenderTarget,
    work: RenderWork,
    progress: Arc<Progress>,
    sequence: Arc<MediaSequence>,
    cancel_token: Arc<AtomicBool>,
}

struct RenderSuccess {
    output: PreviewImage,
    original: Option<PreviewImage>,
    render_time_ms: f32,
    panogif_stats: Option<PanogifStats>,
    /// Set if this render looked for a loop.
    loop_search: Option<Option<LoopTrim>>,
}

enum RenderOutput {
    Live(RenderSuccess),
    Preview(RenderSuccess),
    Compressed(CompressedPreview),
}

struct RenderResponse {
    target: RenderTarget,
    result: Option<RenderOutput>,
}

fn perform_render(req: &RenderRequest, scratch: &mut PipelineScratch) -> Option<RenderOutput> {
    let target = req.target;
    let t0 = Instant::now();
    if req.cancel_token.load(Ordering::Relaxed) {
        return None;
    }
    if let RenderWork::ReadPreview(preview) = &req.work {
        req.progress.enter(Stage::Reading);
        let result = preview.decode().ok().map(RenderOutput::Preview);
        if result.is_some() {
            req.progress.advance(Stage::Reading);
        }
        return result;
    }
    let pre_render = matches!(req.work, RenderWork::PreRender);
    let progress = &req.progress;
    progress.enter(Stage::Rendering);
    let max_dim = if pre_render { PRERENDER_DIM } else { MAX_PREVIEW_DIM };
    if !target.params.panogif && target.params.temporal_window > 0 {
        req.sequence.prefetch_around(
            target.frame_idx,
            target.params.temporal_window as usize + 2,
        );
    }
    let original = if target.params.panogif {
        None
    } else {
        Some(req.sequence.get_or_load(target.frame_idx)?)
    };
    let output = render_frame_cancellable(
        target.frame_idx,
        req.sequence.as_ref(),
        &target.params,
        scratch,
        Some(&req.cancel_token),
    )?;
    if req.cancel_token.load(Ordering::Relaxed) {
        return None;
    }
    // Pre-rendered frames are stored without it; the live render finds it.
    let loop_search = (!pre_render && target.params.panogif && target.params.pano.trim_loop).then(|| {
        scratch.find_loop(
            req.sequence.as_ref(),
            &target.params,
            0..=req.sequence.frame_count().saturating_sub(1),
            req.sequence.fps(),
            &|| req.cancel_token.load(Ordering::Relaxed),
        )
    });
    if req.cancel_token.load(Ordering::Relaxed) {
        return None;
    }
    progress.enter(Stage::Rendering);
    progress.frame_ready();
    if pre_render {
        progress.enter(Stage::Compressing);
    }
    let output = PreviewImage::from_framebuffer(&output, max_dim);
    let original = original
        .map(|frame| PreviewImage::from_framebuffer(&frame, max_dim));
    let frame = RenderSuccess {
        loop_search,
        output,
        original,
        render_time_ms: t0.elapsed().as_secs_f32() * 1000.0,
        panogif_stats: if target.params.panogif {
            scratch.panogif_stats()
        } else {
            None
        },
    };
    if pre_render {
        let compressed = CompressedPreview::encode(frame).ok()?;
        if req.cancel_token.load(Ordering::Relaxed) {
            return None;
        }
        progress.advance(Stage::Rendering);
        progress.advance(Stage::Compressing);
        Some(RenderOutput::Compressed(compressed))
    } else {
        progress.advance(Stage::Rendering);
        Some(RenderOutput::Live(frame))
    }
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

struct ExportRun {
    filename: String,
    folder: PathBuf,
    total: usize,
    timing: Arc<Progress>,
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
    playback_start_instant: Option<Instant>,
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
    displayed_target: Option<RenderTarget>,
    displayed_preview: bool,
    last_render_time_ms: f32,
    /// Recent measured render times, newest last.
    ///
    /// The panel used to advertise per-stage costs derived from four hardcoded
    /// constants that ignored resolution, temporal window and span — while the
    /// real measurement sat a few pixels away in the HUD. One honest number
    /// beats four invented ones.
    render_time_samples: std::collections::VecDeque<f32>,
    panogif_stats: Option<PanogifStats>,
    /// The frames "Trim for loop" chose for the current settings.
    loop_trim: Option<LoopTrim>,

    seq_gen: u64,

    // Worker channels & cancellation
    render_tx: Sender<RenderRequest>,
    render_rx: Receiver<RenderResponse>,
    progress: Option<Arc<Progress>>,
    pre_render_progress: Option<Arc<Progress>>,
    active_render: Option<(RenderTarget, bool)>,
    preview_cache: PreviewCache,
    preview_cache_params: GuiParams,
    pre_render_remaining: Option<std::ops::Range<usize>>,
    pre_render_full: bool,
    decode_wait: Option<(usize, Instant)>,
    current_cancel_token: Arc<AtomicBool>,

    // Export UI state
    show_export_panel: bool,
    export_dir: PathBuf,
    export_filename: String,
    export_format: ExportFormat,
    export_retain_audio: bool,
    export_start: usize,
    export_end: usize,
    export_handle: Option<ExportHandle>,
    export_run: Option<ExportRun>,
    export_progress: Option<ExportProgress>,

    show_batch_panel: bool,
    batch: BatchPanel,

    show_settings: bool,
    /// CPU cores for ML. `None` is automatic.
    ml_cores: Option<usize>,
}

impl TeffyGuiApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        Self::new_with_context(&cc.egui_ctx, cc.storage)
    }

    fn new_with_context(ctx: &egui::Context, storage: Option<&dyn eframe::Storage>) -> Self {
        Self::install_style(ctx);

        let (req_tx, req_rx) = crossbeam_channel::bounded::<RenderRequest>(1);
        let (resp_tx, resp_rx) = crossbeam_channel::bounded::<RenderResponse>(1);

        let worker_ctx = ctx.clone();
        std::thread::spawn(move || {
            teffy::priority::lower_current_thread_priority();
            let mut scratch = PipelineScratch::default();
            // Keyed on the generation rather than the file name: two files can
            // share a basename in different folders, and re-opening the same
            // file should still start from a clean camera path.
            let mut last_seq_gen = u64::MAX;
            while let Ok(req) = req_rx.recv() {
                let target = req.target;
                if target.seq_gen != last_seq_gen {
                    // The trajectory, panorama, panogif canvas and exposure links
                    // are all indexed by frame number and belong to the media
                    // that produced them.
                    scratch = PipelineScratch::default();
                    last_seq_gen = target.seq_gen;
                }

                scratch.progress = Arc::clone(&req.progress);
                let pre_render = matches!(req.work, RenderWork::PreRender);
                let result = perform_render(&req, &mut scratch);
                req.progress.pause();
                if !pre_render {
                    req.progress.finish(result.is_some());
                }
                if resp_tx.send(RenderResponse { target, result }).is_err() {
                    break;
                }
                worker_ctx.request_repaint();
            }
        });


        let ffmpeg_available = Self::probe_ffmpeg();

        let saved: Settings = storage
            .and_then(|s| eframe::get_value::<Settings>(s, "teffy_settings"))
            .unwrap_or(Settings {
                export_retain_audio: true,
                playback_fps: 24.0,
                loop_playback: true,
                volume: 1.0,
                ..Default::default()
            });

        teffy::engine::options::set_ml_cores(saved.ml_cores);

        let demo_seq = Arc::new(MediaSequence::Demo(ImageSequence::synthetic_demo(960, 540, 60)));

        let default_params = starting_params();
        let export_dir = saved.export_dir.unwrap_or_else(|| {
            std::env::current_dir().unwrap_or_default().join("output")
        });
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
            playback_start_instant: None,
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
            displayed_target: None,
            displayed_preview: false,
            last_render_time_ms: 0.0,
            render_time_samples: std::collections::VecDeque::new(),
            panogif_stats: None,
            loop_trim: None,
            seq_gen: 0,
            render_tx: req_tx,
            render_rx: resp_rx,
            progress: None,
            pre_render_progress: None,
            active_render: None,
            preview_cache: PreviewCache::default(),
            preview_cache_params: default_params,
            pre_render_remaining: None,
            pre_render_full: false,
            decode_wait: None,
            current_cancel_token: Arc::new(AtomicBool::new(false)),
            show_export_panel: false,
            batch: BatchPanel::new(export_dir.clone()),
            show_batch_panel: false,
            show_settings: false,
            ml_cores: saved.ml_cores,
            export_dir,
            export_filename: "teffy".to_string(),
            export_format: ExportFormat::Mp4H264,
            export_retain_audio: saved.export_retain_audio,
            export_start: 0,
            // The demo clip is 60 frames; opening anything resets this anyway.
            export_end: 59,
            export_handle: None,
            export_run: None,
            export_progress: None,
        };

        // Startup lands on the demo clip, which wants the same tilt the Demo
        // button gives it — otherwise the app opens showing a fill that has
        // nothing to fill.
        app.params.rotation_degrees = DEMO_TILT;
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

    fn cost_summary(&self) -> String {
        match self.mean_render_ms() {
            Some(mean) => format!(
                "Last frame {:.0} ms, average {:.0} ms",
                self.last_render_time_ms, mean,
            ),
            None => "Render a frame to see timings.".to_string(),
        }
    }

    /// Show the image at preview pixel scale.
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

    /// Scale of one preview pixel on screen, as a percentage.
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

    fn show_export_controls(
        &mut self,
        ui: &mut egui::Ui,
        pick_folder: impl FnOnce(&std::path::Path) -> Option<PathBuf>,
    ) {
        ui.horizontal(|ui| {
            ui.heading("Export");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Back to settings").clicked() {
                    self.show_export_panel = false;
                }
            });
        });
        ui.separator();
        egui::ScrollArea::vertical().id_salt("export_controls").show(ui, |ui| {
            if let Some(handle) = &self.export_handle {
                self.export_status(ui, true);
                ui.separator();
                ui.horizontal(|ui| {
                    let cancelling = handle.cancel_flag.load(Ordering::Relaxed);
                    if ui.add_enabled(!cancelling, egui::Button::new(
                        if cancelling { "Cancelling…" } else { "Cancel export" },
                    )).clicked() {
                        handle.cancel();
                    }
                });
                return;
            }
            let finished_ok = self.export_progress.as_ref()
                .is_some_and(|progress| progress.is_complete && progress.error.is_none());
            if self.export_progress.is_some() {
                self.export_status(ui, true);
                ui.separator();
            }
            if let Some(seq) = &self.sequence {
                if self.params.panogif {
                    let label = match self.panogif_stats {
                        Some(PanogifStats { crop: SubjectCrop::Cropped { w, h }, .. }) =>
                            format!("Progressive panorama, cropped to the subject — {w} × {h} px"),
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

                ui.label("Destination folder");
                ui.horizontal(|ui| {
                    if ui.button("Browse…").on_hover_text("Choose a destination folder").clicked() {
                        if let Some(path) = pick_folder(&self.export_dir) {
                            self.export_dir = path;
                        }
                    }
                    let folder = self.export_dir.to_string_lossy();
                    ui.add(egui::Label::new(egui::RichText::new(folder.as_ref()).monospace()).truncate())
                        .on_hover_text(folder.as_ref());
                });
                ui.add_space(6.0);
                ui.label("Filename");
                ui.add(egui::TextEdit::singleline(&mut self.export_filename).desired_width(f32::INFINITY))
                    .on_hover_text("Enter the base filename for the export");
                ui.horizontal(|ui| {
                    ui.label("Format");
                    export_format_combo(ui, "export_fmt_combo", &mut self.export_format);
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
                let trimming = self.params.panogif && self.params.pano.trim_loop;
                if trimming {
                    let found = self.loop_trim.map_or_else(
                        || "found during export".into(),
                        |found| found.describe(seq.fps()),
                    );
                    ui.label(format!("Loop: {found}"))
                        .on_hover_text("Trim for loop chooses the frames to export. Turn it off to choose them yourself.");
                } else {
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
                }

                ui.separator();

                ui.horizontal(|ui| {
                    let batching = self.batch.is_running();
                    let ready = !self.export_filename.trim().is_empty() && !batching;
                    if ui.add_enabled(ready, egui::Button::new("Export"))
                        .on_disabled_hover_text(if batching {
                            "Wait for the batch to finish."
                        } else {
                            "Enter an output filename."
                        })
                        .clicked()
                    {
                        let config = ExportConfig {
                            output_dir: self.export_dir.clone(),
                            filename: self.export_filename.clone(),
                            format: self.export_format,
                            retain_audio: self.export_retain_audio,
                            start_frame: if trimming { 0 } else { self.export_start },
                            end_frame: if trimming { last } else { self.export_end },
                            params: self.params,
                        };
                        let folder = config.output_dir.clone();
                        let filename = if config.format.is_video() {
                            format!("{}.{}", config.filename, config.format.extension())
                        } else {
                            config.filename.clone()
                        };
                        let total = config.end_frame - config.start_frame + 1;
                        self.export_run = None;
                        match start_export(Arc::clone(seq), config) {
                            Ok(handle) => {
                                self.export_run = Some(ExportRun {
                                    filename, folder, total, timing: Arc::clone(&handle.timing),
                                });
                                self.export_handle = Some(handle);
                                self.export_progress = None;
                            }
                            Err(error) => {
                                self.export_progress = Some(ExportProgress {
                                    current: 0, total, fps: 0.0, is_complete: true, error: Some(error),
                                });
                            }
                        }
                    }

                    if finished_ok
                        && ui
                            .button("Show in folder")
                            .on_hover_text("Open the destination folder")
                            .clicked()
                    {
                        if let Some(job) = &self.export_run {
                            reveal_in_file_manager(&job.folder);
                        }
                    }

                });
            } else {
                ui.label("Nothing is open to export.");
            }
            ui.add_space(4.0);
        });
    }

    fn export_status(&self, ui: &mut egui::Ui, show_phases: bool) {
        let status = self.export_progress.as_ref();
        if let Some(error) = status.and_then(|status| status.error.as_deref()) {
            ui.colored_label(theme::DANGER, error);
        }

        let Some(job) = &self.export_run else {
            return;
        };
        let Some(run) = job.timing.snapshot() else {
            return;
        };
        let written = status.map_or(0, |status| status.current);
        // Fewer than were asked for, once a loop has been chosen.
        let total = status.map_or(job.total, |status| status.total);
        let complete = status.is_some_and(|status| status.is_complete && status.error.is_none());
        let running = self.export_handle.is_some();
        let cancelling = self.export_handle.as_ref().is_some_and(|handle| handle.cancel_flag.load(Ordering::Relaxed));
        let active = run.phases.iter().find(|phase| phase.active);
        ui.horizontal_wrapped(|ui| {
            let title = if complete {
                format!("Exported {}", job.filename)
            } else if cancelling {
                "Cancelling export".into()
            } else if running {
                active.map_or_else(|| "Preparing export".into(), |phase| format!("Export · {}", phase.stage.label()))
            } else {
                "Export stopped".into()
            };
            ui.label(egui::RichText::new(title).strong());
            if running {
                let frames = if let Some(encoded) = self.export_handle.as_ref().and_then(ExportHandle::encoded_frames) {
                    let rendered = run.phases.iter().find(|phase| phase.stage == Stage::Rendering)
                        .map_or(written, |phase| phase.done);
                    format!("{}/{total} encoded · {}/{total} rendered", encoded.min(total), rendered.min(total))
                } else {
                    format!("{written}/{total} frames written")
                };
                ui.label(frames);
            }
            let remaining = run.remaining.map(time_text).unwrap_or_else(|| "estimating".into());
            let elapsed = time_text(run.elapsed);
            let time = if running && !cancelling {
                format!("{elapsed} elapsed · ETA {remaining}")
            } else {
                format!("{elapsed} elapsed")
            };
            ui.label(egui::RichText::new(time).monospace());
        });
        if running || complete {
            let fraction = if complete {
                1.0
            } else if let Some(eta) = run.remaining {
                (run.elapsed.as_secs_f64() / (run.elapsed + eta).as_secs_f64().max(0.001)) as f32
            } else {
                written as f32 / total.max(1) as f32
            };
            let fraction = if running { fraction.clamp(0.0, 0.99) } else { fraction };
            ui.add(egui::ProgressBar::new(fraction).show_percentage())
                .on_hover_text("Estimated overall export progress, including tracking and finalizing.");
        }
        if show_phases {
            show_phase_rows(ui, "Export phases", &run);
        }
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
        if self.is_playing && self.playback_start_instant.is_some() {
            self.playback_start_instant = Some(Instant::now());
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
        visuals.selection.stroke = egui::Stroke::new(1.0_f32, theme::INK);
        visuals.window_stroke = egui::Stroke::new(1.0_f32, theme::RULE);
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
        visuals.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0_f32, theme::RULE);
        visuals.widgets.inactive.bg_fill = theme::SURFACE;
        visuals.widgets.inactive.weak_bg_fill = theme::SURFACE;
        visuals.widgets.hovered.bg_stroke = egui::Stroke::new(1.0_f32, theme::ACCENT.gamma_multiply(0.6));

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

    fn sync_debug_view(&mut self) {
        self.params.debug = if self.params.panogif {
            DebugView::Off
        } else {
            self.view_mode.debug_view()
        };
    }

    fn load_preview_textures(
        &mut self,
        ctx: &egui::Context,
        output: &PreviewImage,
        original: Option<&PreviewImage>,
    ) {
        let out_img =
            egui::ColorImage::from_rgba_unmultiplied([output.width, output.height], &output.rgba8);
        let options = egui::TextureOptions::LINEAR;
        if let Some(texture) = &mut self.result_texture {
            texture.set(out_img, options);
        } else {
            self.result_texture = Some(ctx.load_texture("result_preview", out_img, options));
        }

        if let Some(orig) = original {
            let image =
                egui::ColorImage::from_rgba_unmultiplied([orig.width, orig.height], &orig.rgba8);
            if let Some(texture) = &mut self.original_texture {
                texture.set(image, options);
            } else {
                self.original_texture = Some(ctx.load_texture("orig_preview", image, options));
            }
        } else {
            self.original_texture = None;
        }
    }

    fn begin_new_sequence(&mut self) {
        self.seq_gen = self.seq_gen.wrapping_add(1);
        self.clear_previews();
        self.progress = None;
        self.result_texture = None;
        self.original_texture = None;
        self.displayed_target = None;
        self.displayed_preview = false;
        self.panogif_stats = None;
        self.last_render_time_ms = 0.0;
        self.render_time_samples.clear();
        self.current_cancel_token.store(true, Ordering::Relaxed);
    }

    /// A new generation makes the worker build a fresh path and panorama.
    fn refold_canvas(&mut self) {
        self.clear_previews();
        self.seq_gen = self.seq_gen.wrapping_add(1);
        self.request_render();
    }

    fn render_target(&self) -> RenderTarget {
        RenderTarget {
            frame_idx: self.current_frame,
            params: self.params,
            seq_gen: self.seq_gen,
        }
    }

    fn clear_previews(&mut self) {
        self.stop_pre_render();
        self.preview_cache = PreviewCache::default();
        self.pre_render_progress = None;
        self.pre_render_full = false;
    }

    fn stop_pre_render(&mut self) {
        self.decode_wait = None;
        if self.pre_render_remaining.take().is_some() {
            if let Some(progress) = &self.pre_render_progress {
                progress.finish(false);
            }
        }
        if self.active_render.is_some_and(|(_, pre_render)| pre_render) {
            self.current_cancel_token.store(true, Ordering::Relaxed);
        }
    }

    /// A settings change supersedes a render in flight, and so does a seek
    /// unless cancelling it would throw away setup the new frame also needs.
    fn request_render(&mut self) {
        self.sync_debug_view();
        let target = self.render_target();
        if self.preview_cache_params != target.params {
            self.clear_previews();
            self.preview_cache_params = target.params;
            self.loop_trim = None;
        }
        if let Some((active, _)) = self.active_render {
            let seek_only = active.seq_gen == target.seq_gen && active.params == target.params;
            if active != target && !(seek_only && target.params.seek_keeps_setup()) {
                self.current_cancel_token.store(true, Ordering::Relaxed);
            }
        }
        self.start_render();
    }

    fn start_render(&mut self) {
        let target = self.render_target();
        if self.active_render.is_some() || self.displayed_target == Some(target) {
            return;
        }
        let work = self.preview_cache.frames.get(&target.frame_idx)
            .map_or(RenderWork::Live, |frame| RenderWork::ReadPreview(Arc::clone(frame)));
        self.send_render(target, work);
    }

    fn start_next_pre_render(&mut self) {
        if self.active_render.is_some() {
            return;
        }
        let (Some(sequence), Some(remaining)) = (&self.sequence, &mut self.pre_render_remaining) else {
            return;
        };
        if let MediaSequence::Video(video) = sequence.as_ref() {
            if let Some((start, last_poll)) = &mut self.decode_wait {
                let done = video.is_extraction_done();
                if done || last_poll.elapsed().as_millis() >= 250 {
                    *last_poll = Instant::now();
                    if let Some(progress) = &self.pre_render_progress {
                        progress.set(Stage::Decoding, video.extracted_frame_count().saturating_sub(*start),
                            video.frame_count().saturating_sub(*start));
                    }
                }
                if !done {
                    return;
                }
                self.decode_wait = None;
            }
        }
        let total = sequence.frame_count();
        if let Some(frame_idx) = remaining
            .map(|idx| idx % total)
            .find(|idx| !self.preview_cache.frames.contains_key(idx))
        {
            // Keep this slot pending until the result lands in the cache.
            // Seeking can interrupt the worker before it finishes compressing.
            remaining.start -= 1;
            let mut target = self.render_target();
            target.frame_idx = frame_idx;
            self.send_render(target, RenderWork::PreRender);
        } else {
            self.pre_render_remaining = None;
            if let Some(progress) = &self.pre_render_progress {
                progress.finish(true);
            }
        }
    }

    fn send_render(&mut self, target: RenderTarget, work: RenderWork) {
        if let Some(sequence) = &self.sequence {
            let cancel_token = Arc::new(AtomicBool::new(false));
            let pre_render = matches!(work, RenderWork::PreRender);
            let progress = if let Some(batch) = self.pre_render_progress.as_ref().filter(|_| pre_render) {
                Arc::clone(batch)
            } else {
                let plan = if matches!(work, RenderWork::ReadPreview(_)) {
                    vec![PhasePlan::new(Stage::Reading, 1, 0.005)]
                } else {
                    render_plan(&target.params, sequence, target.frame_idx, 1)
                };
                Arc::new(Progress::new(plan))
            };
            let request = RenderRequest {
                target,
                work,
                progress: Arc::clone(&progress),
                sequence: Arc::clone(sequence),
                cancel_token: Arc::clone(&cancel_token),
            };
            if self.render_tx.send(request).is_ok() {
                self.current_cancel_token = cancel_token;
                self.active_render = Some((target, pre_render));
                self.progress = Some(progress);
            }
        }
    }

    fn update_textures(&mut self, ctx: &egui::Context) {
        let Ok(response) = self.render_rx.try_recv() else {
            return;
        };
        let pre_render = self.active_render.take().is_some_and(|(_, pre_render)| pre_render);
        let desired = self.render_target();
        let target = response.target;
        let cancelled = self.current_cancel_token.load(Ordering::Relaxed);
        if !cancelled && target.seq_gen == desired.seq_gen && target.params == desired.params {
            let live_render = matches!(&response.result, Some(RenderOutput::Live(_)));
            match response.result {
                Some(RenderOutput::Compressed(frame)) => {
                    if !self.preview_cache.insert(target.frame_idx, frame, PRERENDER_BUDGET) {
                        self.pre_render_remaining = None;
                        self.pre_render_full = true;
                        if let Some(progress) = &self.pre_render_progress {
                            progress.finish(true);
                        }
                    } else if let (Some(progress), Some(sequence)) = (&self.pre_render_progress, &self.sequence) {
                        let count = self.preview_cache.frames.len();
                        if count >= 8 {
                            let mean_bytes = self.preview_cache.bytes / count;
                            let remaining_bytes = PRERENDER_BUDGET - self.preview_cache.bytes;
                            let remaining = (remaining_bytes / mean_bytes.max(1)).max(1)
                                .min(sequence.frame_count().saturating_sub(count));
                            progress.estimate_preview_count(remaining);
                        }
                    }
                }
                Some(RenderOutput::Live(success) | RenderOutput::Preview(success)) => {
                    if live_render {
                        self.last_render_time_ms = success.render_time_ms;
                        self.record_render_time(success.render_time_ms);
                    }
                    self.panogif_stats = success.panogif_stats;
                    // Cached frames do not search, and leave the loop as it was.
                    if let Some(found) = success.loop_search {
                        self.loop_trim = found;
                    }
                    self.load_preview_textures(ctx, &success.output, success.original.as_ref());
                    self.displayed_target = Some(target);
                    self.displayed_preview = !live_render;
                }
                None if pre_render => {
                    self.stop_pre_render();
                    self.report(Notice::warning(format!("Could not pre-render frame {}.", target.frame_idx)));
                }
                None if target == desired => {
                    self.set_playing(false);
                    self.report(Notice::warning(format!("Could not render frame {}.", target.frame_idx)));
                }
                None => {}
            }
        }
        if cancelled || target != desired {
            self.start_render();
        }
    }

    fn update_playback(&mut self) {
        if !self.is_playing {
            return;
        }
        let total = self.sequence.as_ref().map_or(0, |seq| seq.frame_count());
        if total == 0 {
            self.set_playing(false);
            return;
        }

        // Let the opening decode and camera solve finish before starting audio.
        let Some(start) = self.playback_start_instant else {
            if self.displayed_target == Some(self.render_target()) {
                self.playback_start_instant = Some(Instant::now());
                self.playback_start_frame = self.current_frame;
                self.queue_audio_seek();
                self.last_audio_start = Instant::now() - AUDIO_SEEK_COALESCE;
                self.flush_audio_seek();
            }
            return;
        };

        let elapsed = start.elapsed().as_secs_f64();
        let frame = self.playback_start_frame + (elapsed * self.playback_fps as f64).floor() as usize;
        // Loop over the trimmed frames. Playback started after them runs on to
        // the end of the clip first.
        let trim = self.loop_trim.filter(|_| self.loop_playback);
        let end = trim
            .filter(|t| self.playback_start_frame <= t.last)
            .map_or(total, |t| (t.last + 1).min(total));
        if frame >= end {
            if self.loop_playback {
                let first = trim.map_or(0, |t| t.first);
                self.current_frame = first;
                self.playback_start_frame = first;
                self.playback_start_instant = Some(Instant::now());
                self.queue_audio_seek();
                self.last_audio_start = Instant::now() - AUDIO_SEEK_COALESCE;
                self.request_render();
            } else {
                self.current_frame = total - 1;
                self.set_playing(false);
                self.request_render();
            }
        } else if frame != self.current_frame {
            self.current_frame = frame;
            self.start_render();
        }
    }

    fn set_playing(&mut self, playing: bool) {
        if self.is_playing == playing {
            return;
        }
        self.is_playing = playing;
        self.playback_start_instant = None;
        if playing {
            self.stop_pre_render();
            self.start_render();
            self.update_playback();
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
        self.params.rotation_degrees = self.source_rotation();
        self.sequence = Some(Arc::new(seq));
        self.loop_trim = None;
        self.current_frame = 0;
        self.export_start = 0;
        self.export_end = count.saturating_sub(1);
        self.fit_view();
        self.fit_basis = None;
        self.set_playing(false);
        self.begin_new_sequence();
        self.notice = None;
        self.request_render();
    }

    /// The chosen rotation, without the tilt that only the demo clip should have.
    fn source_rotation(&self) -> f64 {
        let demo = matches!(self.sequence.as_deref(), Some(MediaSequence::Demo(_)));
        if demo && self.params.rotation_degrees == DEMO_TILT {
            0.0
        } else {
            self.params.rotation_degrees
        }
    }

    /// The current settings, minus views that are only meant for inspection.
    fn batch_params(&self) -> GuiParams {
        let mut params = self.params;
        params.rotation_degrees = self.source_rotation();
        params.debug = DebugView::Off;
        params.pano.diagnostic = Diagnostic::None;
        params
    }

    fn open_batch(&mut self) {
        self.show_batch_panel = true;
        self.show_export_panel = false;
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
            .add_filter("Video files", teffy::engine::batch::VIDEO_EXTENSIONS)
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
        self.params.rotation_degrees = DEMO_TILT;
        self.request_render();
    }

    /// Accept files dropped onto the window.
    ///
    /// A media tool with no drop target makes people go looking for a menu.
    fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        let paths: Vec<PathBuf> = dropped.into_iter().filter_map(|f| f.path).collect();
        let Some(path) = paths.first() else {
            return;
        };
        let video_folder = path.is_dir() && ImageSequence::from_directory(path).is_none()
            && teffy::engine::batch::videos_in_folder(path).is_ok_and(|scan| !scan.videos.is_empty());
        if self.show_batch_panel || paths.len() > 1 || video_folder {
            if self.batch.is_running() {
                self.report(Notice::warning("Videos cannot be added while a batch is running."));
                return;
            }
            if self.batch.add(&paths) > 0 || self.show_batch_panel {
                self.open_batch();
                return;
            }
        }
        if path.is_dir() {
            self.load_image_sequence(path);
        } else {
            self.load_video(path);
        }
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
            .stroke(egui::Stroke::new(1.0_f32, tint.gamma_multiply(0.5)))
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
                            .small_button("×")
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
    ml_cores: Option<usize>,
}

fn paint_drop_hint(ctx: &egui::Context) {
    if ctx.input(|input| input.raw.hovered_files.is_empty()) {
        return;
    }

    let screen = ctx.screen_rect();
    let card = egui::Rect::from_center_size(
        screen.center(),
        egui::vec2(screen.width().min(340.0), 68.0),
    );
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Foreground,
        egui::Id::new("drop_hint"),
    ));
    painter.rect_filled(card, 8.0, theme::SURFACE);
    painter.text(
        card.center() - egui::vec2(0.0, 10.0),
        egui::Align2::CENTER_CENTER,
        "Drop to open",
        egui::FontId::proportional(20.0),
        theme::INK,
    );
    painter.text(
        card.center() + egui::vec2(0.0, 14.0),
        egui::Align2::CENTER_CENTER,
        "Videos, or a folder of videos or numbered images",
        egui::FontId::proportional(13.0),
        theme::INK_DIM,
    );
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
            ml_cores: self.ml_cores,
        };
        eframe::set_value(storage, "teffy_settings", &settings);
    }

    /// Exiting while a worker still holds a video would leave its frames on disk.
    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.current_cancel_token.store(true, Ordering::Relaxed);
        if let Some(handle) = &self.export_handle {
            handle.cancel();
        }
        self.batch.shutdown();
        if let Some(handle) = self.export_handle.take() {
            handle.wait();
        }
    }

    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        self.update_editor(ctx, |directory| {
            rfd::FileDialog::new()
                .set_parent(frame)
                .set_directory(directory)
                .pick_folder()
        });
    }
}

impl TeffyGuiApp {
    fn settings_window(&mut self, ctx: &egui::Context) {
        if !self.show_settings {
            return;
        }
        let cores = teffy::engine::options::physical_cores();
        let automatic = teffy::engine::options::default_ml_cores(cores);
        let mut chosen = self.ml_cores;
        egui::Window::new("Settings")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .show(ctx, |ui| {
                let mut auto = chosen.is_none();
                if ui
                    .checkbox(&mut auto, format!("Pick AI CPU cores automatically ({automatic} of {cores})"))
                    .on_hover_text("Use about three quarters of this computer's cores, and no more than 12.")
                    .changed()
                {
                    chosen = (!auto).then_some(automatic);
                }
                // A saved choice may come from a computer with more cores.
                let mut count = chosen.unwrap_or(automatic).min(cores);
                ui.horizontal(|ui| {
                    ui.label("AI CPU cores");
                    let slider = ui
                        .add_enabled(!auto, egui::Slider::new(&mut count, 1..=cores))
                        .on_hover_text(
                            "How many cores AI tracking and masking use. More is not always faster.",
                        )
                        .on_disabled_hover_text(
                            "Turn off automatic picking to choose a number.",
                        );
                    if slider.changed() {
                        chosen = Some(count);
                    }
                });
                ui.label(
                    egui::RichText::new("Applies to work started from now on. Not used when AI runs on an NVIDIA GPU.")
                        .small()
                        .color(theme::INK_DIM),
                );
                if ui.button("Close").on_hover_text("Close this window. Your choice is kept.").clicked() {
                    self.show_settings = false;
                }
            });
        if chosen != self.ml_cores {
            self.ml_cores = chosen;
            teffy::engine::options::set_ml_cores(chosen);
        }
    }

    fn update_editor(
        &mut self,
        ctx: &egui::Context,
        pick_folder: impl FnOnce(&std::path::Path) -> Option<PathBuf>,
    ) {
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
                if self.show_settings {
                    self.show_settings = false;
                } else if self.show_export_panel {
                    self.show_export_panel = false;
                } else if self.show_batch_panel {
                    self.show_batch_panel = false;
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
            if open_export {
                self.show_export_panel = true;
            }
        }

        self.update_playback();
        self.update_textures(ctx);
        self.start_next_pre_render();
        self.batch.poll();

        if let Some(handle) = &self.export_handle {
            loop {
                match handle.progress_rx.try_recv() {
                    Ok(progress) => {
                        let finished = progress.is_complete || progress.error.is_some();
                        if finished {
                            handle.timing.finish(progress.error.is_none());
                        }
                        self.export_progress = Some(progress);
                        if finished {
                            self.export_handle = None;
                            break;
                        }
                    }
                    Err(crossbeam_channel::TryRecvError::Empty) => break,
                    Err(crossbeam_channel::TryRecvError::Disconnected) => {
                        handle.timing.finish(false);
                        let total = self.export_run.as_ref().map_or(0, |job| job.total);
                        let current = self.export_progress.as_ref().map_or(0, |progress| progress.current);
                        self.export_progress = Some(ExportProgress {
                            current, total, fps: 0.0, is_complete: true,
                            error: Some("The export worker stopped before finishing.".into()),
                        });
                        self.export_handle = None;
                        break;
                    }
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
                let previous = self.params.panogif;
                ui.selectable_value(&mut self.params.panogif, true, "Panogif")
                    .on_hover_text("Build a stationary panorama as the camera moves.");
                ui.selectable_value(&mut self.params.panogif, false, "Border Fill (experimental)")
                    .on_hover_text("Reconstruct missing edges after rotation or stabilization.");
                if previous != self.params.panogif {
                    self.request_render();
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if let Some(seq) = &self.sequence {
                        let audio_tag = if let Some(audio) = seq.audio_info() {
                            format!(" • 🔊 {} ({}Hz, {}ch)", audio.codec.to_uppercase(), audio.sample_rate, audio.channels)
                        } else {
                            "".to_string()
                        };

                        if matches!(seq.as_ref(), MediaSequence::Video(video) if !video.is_extraction_done()) {
                            ui.label(egui::RichText::new("Decoding source").small().color(theme::WARN));
                            ctx.request_repaint_after(std::time::Duration::from_millis(200));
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

                if ui
                    .add_enabled(self.ffmpeg_available, egui::Button::new("Batch videos…"))
                    .on_hover_text("Process several videos, or a whole folder of them, with the current settings")
                    .on_disabled_hover_text("Requires FFmpeg on PATH. Install it and restart Teffy.")
                    .clicked()
                {
                    self.open_batch();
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
                        "Open export settings to render the reconstructed sequence to video or image files"
                    })
                    .clicked()
                {
                    self.show_export_panel = true;
                }

                if cfg!(feature = "ml") {
                    ui.separator();
                    if ui
                        .button("Settings…")
                        .on_hover_text("Choose how much of this computer Teffy's AI features use.")
                        .clicked()
                    {
                        self.show_settings = true;
                    }
                }
            });
            ui.add_space(2.0);
        });

        self.settings_window(ctx);

        if !self.show_export_panel && (self.export_handle.is_some() || self.export_progress.is_some()) {
            egui::TopBottomPanel::top("export_status").show(ctx, |ui| {
                self.export_status(ui, false);
                ui.horizontal(|ui| {
                    if ui.button("Export details").clicked() {
                        self.show_export_panel = true;
                    }
                    if self.export_handle.is_none() && ui.button("Dismiss").clicked() {
                        self.export_progress = None;
                        self.export_run = None;
                    }
                });
            });
        }

        if (!self.show_batch_panel || self.show_export_panel) && self.batch.has_status() {
            egui::TopBottomPanel::top("batch_status").show(ctx, |ui| {
                self.batch.show_status(ui);
                ui.horizontal(|ui| {
                    if ui.button("Batch details").clicked() {
                        self.open_batch();
                    }
                    if !self.batch.is_running() && ui.button("Dismiss").clicked() {
                        self.batch.dismiss();
                    }
                });
            });
        }

        // Bottom Timeline & Playback Panel
        egui::TopBottomPanel::bottom("bottom_panel").show(ctx, |ui| {
            ui.add_space(6.0);
            let seq_info = self.sequence.as_ref().map(|s| {
                (s.frame_count(), s.audio_info().map(|a| a.codec.clone()))
            });
            if let Some((total, audio_codec)) = seq_info {
                let max_frame = total.saturating_sub(1);
                let compact = ui.available_width() < 1120.0;
                ui.horizontal_wrapped(|ui| {
                    if compact {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        ui.spacing_mut().slider_width = 65.0;
                    }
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
                        .width(if compact { 70.0 } else { 96.0 })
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
                        if !compact {
                            ui.label(format!("{} Audio", codec.to_uppercase()))
                                .on_hover_text("Detected audio stream codec in loaded video");
                        }
                    }

                    ui.separator();
                    ui.monospace(format_timecode(self.current_frame, self.playback_fps))
                        .on_hover_text("Timecode at the playhead (hours : minutes : seconds : frames)");
                    ui.monospace(format!("{} / {}", self.current_frame, max_frame))
                        .on_hover_text("Playhead frame and last frame of the sequence");

                    ui.separator();
                    let cached = self.preview_cache.frames.len();
                    let used_mib = self.preview_cache.bytes as f64 / (1024.0 * 1024.0);
                    let budget_mib = PRERENDER_BUDGET / (1024 * 1024);
                    if self.pre_render_remaining.is_some() {
                        if ui.button("Stop Pre-render")
                            .on_hover_text("Stop preparing previews and keep the frames already in RAM.")
                            .clicked()
                        {
                            self.stop_pre_render();
                        }
                    } else {
                        let enabled = !self.is_playing && cached < total && !self.pre_render_full;
                        let tip = if self.is_playing {
                            "Pause playback to pre-render previews."
                        } else if self.pre_render_full {
                            "Clear previews, then pre-render from the playhead to prepare a different range."
                        } else if cached == total {
                            "Every frame has a pre-rendered preview."
                        } else {
                            "Prepare compressed previews from the playhead at up to 720 pixels on the longest edge."
                        };
                        if ui.add_enabled(enabled, egui::Button::new("Pre-render"))
                            .on_hover_text(tip)
                            .on_disabled_hover_text(tip)
                            .clicked()
                        {
                            if let Some(sequence) = &self.sequence {
                                let frames = total - cached;
                                let mut plan = render_plan(&self.params, sequence, self.current_frame, frames);
                                if let Some((decoded, total, false)) = sequence.extraction_status() {
                                    let remaining = total.saturating_sub(decoded);
                                    let pixels = megapixel_ratio(sequence);
                                    plan.insert(0, PhasePlan::new(Stage::Decoding, remaining, 0.006 * pixels));
                                    self.decode_wait = Some((decoded, Instant::now()));
                                }
                                plan.push(preview_compression_plan(&self.params, frames));
                                let progress = Arc::new(Progress::new(plan));
                                if self.decode_wait.is_some() {
                                    progress.enter(Stage::Decoding);
                                }
                                self.pre_render_progress = Some(progress);
                                let start = self.current_frame;
                                self.pre_render_remaining = Some(start..start + total);
                                self.start_next_pre_render();
                            }
                        }
                    }
                    if cached > 0 {
                        ui.label(format!("{cached}/{total} previews, {used_mib:.0}/{budget_mib} MiB"))
                            .on_hover_text(if self.pre_render_full {
                                "Preview memory limit reached."
                            } else {
                                "RAM used by compressed previews."
                            });
                        if ui.button("Clear Previews").clicked() {
                            self.clear_previews();
                            if self.displayed_preview {
                                self.displayed_target = None;
                                self.start_render();
                            }
                        }
                    } else if self.pre_render_remaining.is_some() && self.active_render.is_none() {
                        ui.label("Waiting for source frames");
                    }
                });

                ui.add_space(3.0);

                let track_height = 26.0;
                let (track_rect, track_response) = ui.allocate_exact_size(
                    egui::vec2(ui.available_width(), track_height),
                    egui::Sense::click_and_drag(),
                );
                let track_response = track_response
                    .on_hover_cursor(egui::CursorIcon::ResizeHorizontal)
                    .on_hover_text("Click or drag to scrub. Green marks indicate pre-rendered frames.");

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
                    let step_width = bar.width() / total as f32;
                    for &index in self.preview_cache.frames.keys() {
                        let mark = egui::Rect::from_min_size(
                            bar.left_top() + egui::vec2(index as f32 * step_width, 0.0),
                            egui::vec2(step_width.max(1.0), bar.height()),
                        );
                        painter.rect_filled(mark.intersect(bar), 0.0, theme::OK);
                    }

                    // Shade what "Trim for loop" leaves out.
                    if let Some(found) = self.loop_trim {
                        let edge = |frame: usize| bar.left() + frame as f32 * step_width;
                        for (from, to) in [(bar.left(), edge(found.first)), (edge(found.last + 1), bar.right())] {
                            let cut = egui::Rect::from_x_y_ranges(from..=to, track_rect.y_range());
                            painter.rect_filled(cut, 0.0, egui::Color32::from_black_alpha(150));
                        }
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
                                egui::Stroke::new(1.0_f32, theme::RULE),
                            );
                            t += tick_step;
                        }
                    }

                    // Playhead: a real handle, not a hairline.
                    let cur_x = track_rect.left()
                        + (self.current_frame as f32 / max_frame.max(1) as f32) * track_rect.width();
                    painter.line_segment(
                        [egui::pos2(cur_x, track_rect.top()), egui::pos2(cur_x, track_rect.bottom())],
                        egui::Stroke::new(1.5_f32, theme::PLAYHEAD),
                    );
                    let handle = egui::Rect::from_center_size(
                        egui::pos2(cur_x, track_rect.top() + 7.0),
                        egui::vec2(11.0, 14.0),
                    );
                    painter.rect(
                        handle,
                        2.0,
                        theme::PLAYHEAD,
                        egui::Stroke::new(1.0_f32, theme::GROUND),
                    );
                }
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
                if self.show_export_panel {
                    self.show_export_controls(ui, pick_folder);
                    return;
                }
                if self.show_batch_panel {
                    let blocked = self.export_handle.is_some().then_some("Wait for the current export to finish.");
                    let params = self.batch_params();
                    if self.batch.show(ui, params, &mut self.export_format, &mut self.export_retain_audio, blocked) {
                        self.show_batch_panel = false;
                    }
                    return;
                }
                let timing = self.pre_render_progress.as_ref().or(self.progress.as_ref())
                    .and_then(|progress| progress.snapshot());
                if let Some(run) = timing.filter(|run| self.pre_render_progress.is_some()
                    || (run.phases.len() > 1 && run.elapsed.as_millis() >= 250))
                {
                    let title = if self.pre_render_full {
                        "Pre-render · memory limit reached"
                    } else if self.pre_render_progress.is_some() {
                        "Pre-render progress"
                    } else {
                        "Preview progress"
                    };
                    show_phase_progress(ui, title, &run);
                    ui.add_space(8.0);
                }
                let cost_line = self.cost_summary();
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

                    let show_advanced = self.show_advanced;
                    if self.params.panogif {
                        changed |= panogif_controls(ui, &mut self.params);
                        ui.add_space(6.0);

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

                                match stats.crop {
                                    SubjectCrop::Off => {}
                                    SubjectCrop::Cropped { w, h } => {
                                        ui.label(format!("Cropped to {w} × {h} px")).on_hover_text("The size of the part that is shown and exported.");
                                    }
                                    SubjectCrop::NotFound => {
                                        ui.colored_label(theme::WARN, "No subject stood out from the scene. Showing the whole panorama.");
                                    }
                                }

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

                                ui.label(format!("Frames {}–{} · Anchor {}", stats.run_lo, stats.run_hi, stats.anchor))
                                    .on_hover_text("Range used to build the panorama. Unsupported frames may be skipped.");

                                ui.label(format!("{:?} projection", stats.projection));
                                if stats.missing_pose {
                                    ui.colored_label(theme::WARN, "Tracking lost here. Showing the accumulated background.");
                                } else if stats.unsupported > 0 {
                                    ui.colored_label(theme::WARN, format!("{} frames lack a reliable camera pose.", stats.unsupported));
                                }
                                if let Some((error, fraction, sweep)) = stats.tracking {
                                    ui.label(format!("Residual {error:.2} px  ·  {:.0}% inliers  ·  {sweep:.1}° sweep", fraction * 100.0));
                                }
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
                                .on_hover_text("Open export settings, preset to animated GIF")
                                .clicked()
                            {
                                // The tooltip used to promise canvas presets and
                                // set none.
                                self.export_format = ExportFormat::Gif;
                                self.show_export_panel = true;
                            }
                        });
                    } else {
                        ui.checkbox(&mut self.show_advanced, "Advanced controls")
                            .on_hover_text("Show ghost rejection, first-writer weight, temporal decay, nearest-frame priority and the tracking model.");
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
                            self.params = starting_params();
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
                                egui::Stroke::new(2.0_f32, theme::PLAYHEAD),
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
                                egui::Stroke::new(1.0_f32, theme::GROUND),
                            );
                            for dy in [-5.0, 0.0, 5.0] {
                                painter.line_segment(
                                    [
                                        egui::pos2(grip.left() + 3.0, grip.center().y + dy),
                                        egui::pos2(grip.right() - 3.0, grip.center().y + dy),
                                    ],
                                    egui::Stroke::new(1.0_f32, theme::GROUND),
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
                    Some(seq) => (
                        if self.active_render.is_some() {
                            format!("Rendering {}", seq.name())
                        } else {
                            format!("No preview for {}", seq.name())
                        },
                        format!("Frame {}", self.current_frame),
                    ),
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
                        .on_hover_text("Show the image at preview pixel scale  (Ctrl+1)")
                        .clicked()
                    {
                        self.zoom_one_to_one();
                    }
                    ui.label(
                        egui::RichText::new(format!("{:.0}%", self.pixel_scale_pct()))
                            .monospace()
                            .color(theme::INK_MID),
                    )
                    .on_hover_text("Scale of one preview pixel on screen. Scroll to zoom toward the cursor; drag to pan.");
                });
            });

        });

        paint_drop_hint(ctx);
        self.flush_audio_seek();

        if self.is_playing || self.active_render.is_some() {
            ctx.request_repaint();
        } else if self.export_handle.is_some() || self.batch.is_running() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        } else if self.pre_render_remaining.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(200));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opening_export_and_drag_hover_keep_the_editor_visible() {
        let ctx = egui::Context::default();
        let mut app = TeffyGuiApp::new_with_context(&ctx, None);
        let size = egui::vec2(1150.0, 740.0);
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, size);
        let preview = ctx.load_texture(
            "test_preview",
            egui::ColorImage::new([16, 16], egui::Color32::WHITE),
            egui::TextureOptions::LINEAR,
        );
        let preview_id = preview.id();
        app.result_texture = Some(preview);
        app.render_rx = crossbeam_channel::never();

        for (export_open, drag_hover) in [(true, false), (true, true), (false, true)] {
            app.show_export_panel = export_open;
            let hovered_files = if drag_hover { vec![egui::HoveredFile::default()] } else { Vec::new() };
            let output = ctx.run(
                egui::RawInput { screen_rect: Some(screen), hovered_files, ..Default::default() },
                |ctx| app.update_editor(ctx, |_| None),
            );
            let mut export_heading = false;
            let mut drop_hint = false;
            for clipped in &output.shapes {
                match &clipped.shape {
                    egui::Shape::Rect(rect) if rect.fill.a() > 0 && rect.fill.a() < 255 => {
                        let painted = rect.rect.intersect(clipped.clip_rect);
                        assert!(!painted.contains_rect(screen.shrink(1.0)), "full-window translucent fill");
                    }
                    egui::Shape::Text(text) => {
                        export_heading |= text.galley.job.text == "Back to settings";
                        drop_hint |= text.galley.job.text == "Drop to open";
                    }
                    _ => {}
                }
            }
            let preview_drawn = ctx.tessellate(output.shapes, output.pixels_per_point).iter()
                .any(|shape| matches!(&shape.primitive, egui::epaint::Primitive::Mesh(mesh) if mesh.texture_id == preview_id));
            assert!(preview_drawn, "opening export or hovering a file must preserve the preview");
            assert_eq!(export_heading, export_open);
            assert_eq!(drop_hint, drag_hover);
        }
    }

    #[test]
    fn dropping_several_videos_opens_a_batch_without_the_demo_tilt() {
        let folder = std::env::temp_dir().join(format!("teffy-drop-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let files = ["one.mp4", "two.mov"].map(|name| folder.join(name));
        for file in &files {
            std::fs::write(file, "").unwrap();
        }
        let ctx = egui::Context::default();
        let mut app = TeffyGuiApp::new_with_context(&ctx, None);
        app.params.pano.diagnostic = Diagnostic::Tracks;
        let dropped_files = files.iter()
            .map(|path| egui::DroppedFile { path: Some(path.clone()), ..Default::default() })
            .collect();
        let screen_rect = Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1150.0, 740.0)));
        let output = ctx.run(
            egui::RawInput { screen_rect, dropped_files, ..Default::default() },
            |ctx| app.update_editor(ctx, |_| None),
        );
        std::fs::remove_dir_all(&folder).unwrap();
        let text: Vec<_> = output.shapes.iter().filter_map(|clipped| match &clipped.shape {
            egui::Shape::Text(text) => Some(text.galley.job.text.as_str()),
            _ => None,
        }).collect();
        for expected in ["Batch videos", "one.mp4", "two.mov", "Process 2 videos"] {
            assert!(text.contains(&expected), "{expected} is missing from {text:?}");
        }
        assert_eq!(app.params.rotation_degrees, DEMO_TILT);
        assert_eq!(app.batch_params().rotation_degrees, 0.0);
        assert_eq!(app.batch_params().pano.diagnostic, Diagnostic::None);
    }

    #[test]
    #[ignore = "manual release-mode timing benchmark"]
    fn benchmark_progress_phases() {
        use teffy::engine::timing::render_plan;
        teffy::priority::init_low_priority_rayon_pool();
        let open_source = |path: Option<&std::ffi::OsStr>| {
            let Some(path) = path else {
                return Arc::new(MediaSequence::Demo(ImageSequence::synthetic_demo(960, 540, 36)));
            };
            let started = Instant::now();
            let video = VideoSequence::open(std::path::Path::new(path)).unwrap();
            while !video.is_extraction_done() {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            println!("source decode {} frames {:.3}s", video.frame_count(), started.elapsed().as_secs_f64());
            Arc::new(MediaSequence::Video(video))
        };
        let video_path = std::env::var_os("TEFFY_BENCH_VIDEO");
        for path in std::iter::once(None).chain(video_path.as_deref().map(Some)) {
            for solver in [TrackSolver::AffineLk, TrackSolver::KltRotationBa, TrackSolver::DisKeyframeBa, TrackSolver::SiftRotationBa] {
                let source = open_source(path);
                let mut params = GuiParams::default();
                params.panogif = true;
                params.pano.solver = solver;
                let count = source.frame_count().min(24);
                let mut plan = render_plan(&params, &source, 0, count);
                plan.push(preview_compression_plan(&params, count));
                let progress = Arc::new(Progress::new(plan));
                let mut scratch = PipelineScratch::default();
                scratch.progress = Arc::clone(&progress);
                let mut req = RenderRequest {
                    target: RenderTarget { frame_idx: 0, params, seq_gen: 0 },
                    work: RenderWork::PreRender,
                    progress: Arc::clone(&progress),
                    sequence: Arc::clone(&source),
                    cancel_token: Arc::new(AtomicBool::new(false)),
                };
                let seed = progress.snapshot().unwrap().remaining;
                let mut predicted = None;
                for index in 0..count {
                    req.target.frame_idx = index;
                    assert!(perform_render(&req, &mut scratch).is_some(), "{solver:?}, frame {index}");
                    progress.pause();
                    if index + 1 == count / 2 {
                        let snapshot = progress.snapshot().unwrap();
                        predicted = snapshot.remaining.map(|remaining| remaining + snapshot.elapsed);
                    }
                }
                progress.finish(true);
                let run = progress.snapshot().unwrap();
                println!("{} {solver:?}: seed {seed:?}, halfway total {predicted:?}, actual {:?}", source.name(), run.elapsed);
                for phase in run.phases.iter().filter(|phase| !phase.skipped) {
                    println!("  {:?}: {} units {:.4}s", phase.stage, phase.done, phase.elapsed.as_secs_f64());
                }
            }
            if path.is_some() {
                let source = open_source(path);
                let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
                let output = std::env::temp_dir().join(format!("teffy-eta-bench-{}-{stamp}", std::process::id()));
                std::fs::create_dir(&output).unwrap();
                for format in [ExportFormat::PngSequence, ExportFormat::Mp4H264] {
                    let name = format!("timing-{}", format.extension());
                    let handle = start_export(Arc::clone(&source), ExportConfig {
                        output_dir: output.clone(), filename: name, format, retain_audio: false,
                        start_frame: 0, end_frame: 23, params: GuiParams::default(),
                    }).unwrap();
                    while let Ok(event) = handle.progress_rx.recv() {
                        if event.is_complete {
                            assert!(event.error.is_none(), "{:?}", event.error);
                            break;
                        }
                    }
                    let run = handle.timing.snapshot().unwrap();
                    println!("Export {format:?} total {:?}", run.elapsed);
                    for phase in run.phases.iter().filter(|phase| !phase.skipped) {
                        println!("  {:?}: {} units {:.4}s", phase.stage, phase.done, phase.elapsed.as_secs_f64());
                    }
                }
                std::fs::remove_dir_all(output).unwrap();
            }
        }
    }

    #[test]
    fn compressed_previews_round_trip_and_obey_the_byte_limit() {
        let mut frame = FrameBuffer::new(1080, 1920);
        for px in frame.data.chunks_exact_mut(4) {
            px.copy_from_slice(&[25, 70, 145, 100]);
        }
        let preview = PreviewImage::from_framebuffer(&frame, PRERENDER_DIM);
        assert_eq!((preview.width, preview.height), (405, 720));
        let expected = preview.rgba8.clone();
        let original = PreviewImage::from_framebuffer(&frame, PRERENDER_DIM);
        let entry = CompressedPreview::encode(RenderSuccess {
            loop_search: None,
            output: preview,
            original: Some(original),
            panogif_stats: None,
            render_time_ms: 0.0,
        })
        .unwrap();

        let bytes = entry.byte_len();
        assert!(bytes < expected.len());
        let decoded = entry.decode().unwrap();
        assert_eq!((decoded.output.width, decoded.output.height), (405, 720));
        assert_eq!(decoded.output.rgba8, expected);
        assert_eq!(decoded.original.unwrap().rgba8, expected);

        let mut cache = PreviewCache::default();
        let second = CompressedPreview {
            output: entry.output.clone(),
            original: entry.original.clone(),
            panogif_stats: None,
        };
        assert!(cache.insert(0, entry, bytes));
        assert!(!cache.insert(1, second, bytes));
        assert_eq!(cache.frames.len(), 1);
        assert_eq!(cache.bytes, bytes);
    }

    #[test]
    fn preview_image_preserves_small_and_downscales_oversized() {
        let small_fb = FrameBuffer::new(32, 24);
        let small = PreviewImage::from_framebuffer(&small_fb, MAX_PREVIEW_DIM);
        assert_eq!((small.width, small.height), (32, 24));
        assert_eq!(small.rgba8.len(), 32 * 24 * 4);

        let big_fb = FrameBuffer::new(1000, 500);
        let down = PreviewImage::from_framebuffer(&big_fb, 200);
        assert_eq!((down.width, down.height), (200, 100));
        assert_eq!(down.rgba8.len(), 200 * 100 * 4);
    }
}
