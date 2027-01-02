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

use restframe::engine::estimate::{self, EstimateInput};
use restframe::engine::export::{
    start_export_shared, ExportConfig, ExportFormat, ExportHandle, ExportOptions, ExportProgress,
};
use restframe::engine::pipeline::{
    render_frame_cancellable, FrameBuffer, FrameSource, GuiParams, PanogifStats, PipelineScratch, SubjectCrop,
};
use restframe::tracking::TrackModel;
use restframe::engine::sequence::{ImageSequence, MediaSequence};
use restframe::engine::shared::SharedSetup;
use restframe::engine::video::VideoSequence;
use restframe::panogif::LoopTrim;
use crate::ai_setup::{AiSetup, Asked, News, Row};
use crate::batch::BatchPanel;
use crate::crop_tool::{self, CropTool, Ending, PanelAction};
use crate::job_view::{JobView, LiveView};
use crate::tip_pictures::Picture;
use crate::tips::{self, Tip, WithTip, NEEDS_FFMPEG};
use restframe::params::{DebugView, FallbackFill, MotionMode, TransformMode};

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

/// A length of time in as few words as it needs: `0.4s`, `12s`, `3m 05s`.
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

// The worker alternates between these two stages for every frame.
fn export_stage_label(active: Option<Stage>) -> &'static str {
    match active {
        Some(Stage::Rendering | Stage::Writing) => "Render and write frames",
        Some(stage) => stage.label(),
        None => "Preparing",
    }
}

fn export_metrics(
    ui: &mut egui::Ui,
    total: usize,
    written: usize,
    encoded_and_rendered: Option<(usize, usize)>,
    elapsed: std::time::Duration,
    estimate: Option<(f64, std::time::Duration)>,
) {
    ui.horizontal_wrapped(|ui| {
        // Wrap whole metrics and reserve the digits they'll need at the end.
        let mut metric = |text: String| {
            ui.add(egui::Label::new(egui::RichText::new(text).monospace()).extend());
        };
        let width = total.to_string().len();
        if let Some((encoded, rendered)) = encoded_and_rendered {
            metric(format!("{:width$}/{total} encoded", encoded.min(total)));
            metric(format!("{:width$}/{total} rendered", rendered.min(total)));
        } else {
            metric(format!("{written:width$}/{total} frames written"));
        }
        let elapsed = time_text(elapsed);
        if let Some((position, remaining)) = estimate {
            metric(format!("{:3.0}%", (position * 100.0).floor()));
            metric(format!("{elapsed:>7} elapsed"));
            metric(format!("ETA {:<7}", time_text(remaining)));
        } else {
            metric(format!("{elapsed} elapsed"));
        }
    });
}

pub(crate) fn show_phase_rows(ui: &mut egui::Ui, title: &str, run: &ProgressSnapshot) {
    phase_rows(ui, title, run, None);
}

fn phase_rows(ui: &mut egui::Ui, title: &str, run: &ProgressSnapshot, reuse_tip: Option<&str>) {
    egui::CollapsingHeader::new(title)
        .default_open(true)
        .show(ui, |ui| {
            for phase in &run.phases {
                let row = ui.scope(|ui| {
                    // Selectable text would keep the tooltip from showing.
                    ui.style_mut().interaction.selectable_labels = false;
                    show_phase_row(ui, phase, run.finished);
                }).response;
                let description = crate::tips::stage_text(phase.stage);
                if let Some(reason) = reuse_tip.filter(|_| phase.reused) {
                    row.tip(format!("{reason}\n\n{description}"));
                } else {
                    row.tip(description);
                }
            }
        })
        .header_response
        .tip("The steps of the current job and how long each takes. Click to show or hide them.");
}

fn show_phase_row(ui: &mut egui::Ui, phase: &PhaseProgress, finished: bool) {
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(phase.stage.label()).small());
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let status = if phase.skipped {
                "Skipped".into()
            } else if phase.complete {
                time_text(phase.elapsed)
            } else if finished {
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

fn show_phase_progress(ui: &mut egui::Ui, title: &str, run: &ProgressSnapshot, job: &TrackedJob) {
    show_phase_rows(ui, title, run);
    ui.separator();
    let view = job.timeline.view();
    let status = if run.finished {
        if run.success { "Complete".into() } else { "Stopped".into() }
    } else {
        view.as_ref().map_or_else(|| "ETA estimating".into(), |view| format!("ETA {}", time_text(view.remaining)))
    };
    ui.label(egui::RichText::new(format!("Total {} elapsed · {status}", time_text(run.elapsed))).strong());
    if let Some(view) = &view {
        job.show_bar(ui, view);
    }
}

/// A run and the bar that follows it.
struct TrackedJob {
    timing: Arc<Progress>,
    timeline: Timeline,
    bar: egui::Id,
}

impl TrackedJob {
    fn new(timing: &Arc<Progress>) -> Self {
        Self { timing: Arc::clone(timing), timeline: Timeline::follow(timing), bar: new_bar_id() }
    }

    fn show_bar(&self, ui: &mut egui::Ui, view: &TimelineView) {
        show_timeline(ui, self.bar, view, |_| None);
    }
}

fn format_fps(fps: f32) -> String {
    if (fps - fps.round()).abs() < 0.001 {
        format!("{:.0}", fps)
    } else {
        format!("{:.2}", fps)
    }
}

use restframe::engine::options::*;
use restframe::panogif::{CanvasMode, Diagnostic, LiveCompositeMode, Projection};
use restframe::progress::{PhasePlan, PhaseProgress, Progress, ProgressSnapshot, Stage};
use restframe::engine::timeline::{Timeline, TimelineView};
use restframe::engine::timing::{megapixel_ratio, preview_compression_plan, render_plan, unpack_seconds};
use crate::timeline_bar::{new_bar_id, show_timeline};
use restframe::solver::TrackSolver;

/// A labeled menu. `explain` gives the tooltip of each option.
fn pano_choice<T: Copy + PartialEq>(
    ui: &mut egui::Ui,
    label: &str,
    tip: impl Into<Tip>,
    selected: &mut T,
    choices: &[Choice<T>],
    explain: impl Fn(T) -> Tip,
) {
    let tip = tip.into();
    ui.horizontal(|ui| {
        ui.add_sized([82.0, 20.0], egui::Label::new(label)).tip(tip.clone());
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
                    let mut tip = explain(value);
                    if !available {
                        tip = tip.needs(if cfg!(feature = "ml") {
                            "Needs the AI models. Choose Settings to download them."
                        } else {
                            "This copy of Restframe was built without AI support."
                        });
                    }
                    ui.add_enabled_ui(available, |ui| {
                        ui.selectable_value(selected, value, title).tip_beside(tip);
                    });
                }
            })
            .response
            .tip(tip);
    });
}

const TRACK_MODEL_TIP: &str = "How tracking copes when the picture gets brighter or darker between frames.";
const MOTION_TIP: &str = "Whether to follow the camera through the clip or assume it stood still.";
const OVERLAY_TIP: &str = "Draws a check over the picture to help you find problems. It also appears in exports, so set it to Off before exporting.";

fn starting_params() -> GuiParams {
    GuiParams { pano: PanoOptions::recommended(), ..GuiParams::default() }
}

/// What was asked for in [`panogif_controls`].
struct PanogifControls {
    changed: bool,
    crop: bool,
}

/// `can_crop` tells whether a finished panorama is on show.
fn panogif_controls(
    ui: &mut egui::Ui,
    params: &mut GuiParams,
    can_crop: bool,
    stats: Option<PanogifStats>,
) -> PanogifControls {
    let before = *params;
    let mut crop = false;
    ui.group(|ui| {
        ui.set_min_width(ui.available_width());
        ui.label(egui::RichText::new("Camera tracking").strong().color(theme::STAGE_TRACK));
        pano_choice(ui, "Solver",
            "How Restframe works out where the camera was pointing in each frame. If the background wobbles or doubles up, try another one. Those ending in BA also fine-tune the whole path at once, so small errors do not add up.",
            &mut params.pano.solver, SOLVERS, tips::solver);
        if params.pano.solver == TrackSolver::AffineLk {
            pano_choice(ui, "Track model", TRACK_MODEL_TIP, &mut params.track_model, &[
                (TrackModel::Auto, "auto", "Auto"),
                (TrackModel::Raw, "raw", "Raw luma"),
                (TrackModel::LocalContrast, "local-contrast", "Local contrast"),
                (TrackModel::GainBias, "gain-bias", "Gain + bias"),
                (TrackModel::StaticPrior, "static-prior", "Static prior"),
            ], tips::track_model);
            pano_choice(ui, "Motion", MOTION_TIP, &mut params.motion_mode, &[
                (MotionMode::Hybrid, "hybrid", "Hybrid"),
                (MotionMode::Estimated, "estimated", "Estimated"),
                (MotionMode::Analytic, "analytic", "Analytic"),
            ], tips::motion_mode);
            ui.small("Planar projection. Choose a rotation solver for wide pans.");
        } else {
            ui.checkbox(&mut params.pano.lens, "Correct lens distortion")
                .tip("Straighten the bulge or pinch that a lens adds toward the edges of the picture. Restframe measures it from the camera movement, and only corrects it when the shot shows it clearly. Turn this off if the edges look stretched.");
            ui.checkbox(&mut params.pano.mesh, "Correct parallax (experimental)")
                .tip("When the camera moves sideways, near things shift more than far ones. This bends the picture slightly to line up both. It only helps with small shifts.");
            pano_choice(ui, "Projection", "How a wide scene is laid out on one flat picture.",
                &mut params.pano.projection, PROJECTIONS, tips::projection);
            ui.small("Auto uses a cylinder for wide rotation paths.");
            let is_360 = stats.is_some_and(|s| s.is_360);
            let show_360 = is_360
                || matches!(
                    params.pano.projection,
                    Projection::Stacked360 | Projection::LittlePlanet
                );
            if show_360 {
                ui.add_space(4.0);
                ui.separator();
                ui.label(egui::RichText::new("360° layout").strong().color(theme::STAGE_TRACK));
                if let Some(s) = stats.filter(|s| s.is_360) {
                    ui.small(format!("360° pan detected ({:.1} turns)", s.turns));
                    ui.small(s.closure.summary()).on_hover_text("Median background alignment error across matching views, as a percentage of the longer frame dimension.");
                    if !s.closure.verified() && s.projection != Projection::LittlePlanet {
                        ui.small(if s.wrapped_360 {
                            "Laps may overlap poorly. Use Auto to keep them separate."
                        } else {
                            "Auto keeps laps separate. Choose Cylindrical to force wrapping."
                        });
                    }
                }
                if matches!(params.pano.projection, Projection::Auto | Projection::Cylindrical) {
                    ui.checkbox(&mut params.pano.layout_360.wrap_360, "Wrap 360° loop")
                        .tip("Overlap multiple laps on a single 360° cylinder instead of unrolling a very wide strip.");
                }
                let auto_label = if params.pano.projection == Projection::LittlePlanet {
                    "Auto rotation"
                } else {
                    "Auto break point"
                };
                let mut auto_seam = params.pano.layout_360.seam_degrees.is_none();
                if ui
                    .checkbox(&mut auto_seam, auto_label)
                    .tip("Automatically pick a quiet place in the scene (crossed quickly with little subject clutter) to split or orient the 360° layout.")
                    .changed()
                {
                    params.pano.layout_360.seam_degrees = if auto_seam {
                        None
                    } else {
                        Some(stats.map_or(0, |s| s.seam_degrees.round() as i16).rem_euclid(360))
                    };
                }
                let angle_label = if params.pano.projection == Projection::LittlePlanet {
                    "Rotation"
                } else {
                    "Break angle"
                };
                let mut deg = params
                    .pano
                    .layout_360
                    .seam_degrees
                    .unwrap_or_else(|| stats.map_or(0, |s| s.seam_degrees.round() as i16))
                    .rem_euclid(360);
                ui.horizontal(|ui| {
                    ui.add_sized([82.0, 20.0], egui::Label::new(angle_label));
                    if ui
                        .add(egui::Slider::new(&mut deg, 0..=359).suffix("°"))
                        .tip("Turn or move where the 360° circle is broken.")
                        .changed()
                    {
                        params.pano.layout_360.seam_degrees = Some(deg);
                    }
                });
                if matches!(params.pano.projection, Projection::Auto | Projection::Cylindrical | Projection::Stacked360) {
                    let layout = &mut params.pano.layout_360;
                    ui.horizontal_wrapped(|ui| {
                        ui.label("Flatten rows");
                        if ui.small_button("Natural")
                            .tip("Set straightening to 80% and trim up to 18% of each row's height.")
                            .clicked()
                        {
                            layout.straighten_pct = 80;
                            layout.trim_edges_pct = 18;
                            layout.structure_aware = false;
                        }
                        if ui.small_button("Buildings")
                            .tip("Use repeated lines such as roofs and railings to reduce bowing. Start at 80% straightening and 18% edge trim.")
                            .clicked()
                        {
                            layout.straighten_pct = 80;
                            layout.trim_edges_pct = 18;
                            layout.structure_aware = true;
                        }
                        if ui.small_button("Original")
                            .tip("Turn off straightening and edge trimming without changing the layout.")
                            .clicked()
                        {
                            layout.straighten_pct = 0;
                            layout.trim_edges_pct = 0;
                            layout.structure_aware = false;
                        }
                    });
                    if ui.checkbox(&mut layout.structure_aware, "Follow straight edges")
                        .tip("Look for long edges in overlapping 45° views. Where no stable lines are found, use the outline of the strip.")
                        .changed() && layout.structure_aware && layout.straighten_pct == 0
                    {
                        layout.straighten_pct = 80;
                    }
                    ui.horizontal(|ui| {
                        ui.add_sized([82.0, 20.0], egui::Label::new("Straighten"));
                        ui.add(egui::Slider::new(&mut layout.straighten_pct, 0..=100).suffix("%"))
                            .tip("Reduce broad rises and dips in the strip. Every pass uses the same gentle curve. Reduce this if rooflines start to bend.");
                    });
                    ui.horizontal(|ui| {
                        ui.add_sized([82.0, 20.0], egui::Label::new("Edge trim"));
                        ui.add(egui::Slider::new(&mut layout.trim_edges_pct, 0..=50).suffix("%"))
                            .tip("Limit how much height each row can lose to remove uneven edges. Check the subject at the top and bottom before exporting.");
                    });
                }
                if params.pano.projection == Projection::Stacked360 {
                    ui.horizontal(|ui| {
                        ui.add_sized([82.0, 20.0], egui::Label::new("Rows"));
                        for (val, label) in [(0u8, "Auto"), (2, "2"), (3, "3"), (4, "4")] {
                            ui.selectable_value(&mut params.pano.layout_360.stack_rows, val, label);
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.add_sized([82.0, 20.0], egui::Label::new("Row overlap"));
                        ui.add(egui::Slider::new(&mut params.pano.layout_360.stack_overlap_pct, 0..=25).suffix("%"))
                            .tip("Repeat this fraction of each row span at both ends so moving subjects are not cut in half at the edges.");
                    });
                    ui.checkbox(&mut params.pano.layout_360.stack_mirror, "Mirror alternate rows for flow")
                        .tip("Flip every other row horizontally so the subject leaves and re-enters on the same side. This also mirrors landmarks and any text on those rows.");
                    ui.horizontal(|ui| {
                        ui.add_sized([82.0, 20.0], egui::Label::new("Separator bar"));
                        ui.add(egui::Slider::new(&mut params.pano.layout_360.stack_separator_px, 0..=32).suffix(" px"))
                            .tip("Gap between stacked rows. Set to 0 for no separator.");
                    });
                }
            }
        }
    });
    ui.add_space(4.0);
    ui.group(|ui| {
        ui.set_min_width(ui.available_width());
        ui.label(egui::RichText::new("Panorama").strong().color(theme::STAGE_PANO));
        pano_choice(ui, "Canvas",
            "What the background shows where something moved through the shot. A clean plate is the scene without the things that moved.",
            &mut params.pano.canvas, CANVASES, tips::canvas);
        ui.small(match params.pano.canvas {
            CanvasMode::FirstWriter => "Keep the first view of each area as it appears.",
            CanvasMode::Medoid => "Use typical colors from across the shot to remove passing objects.",
            _ => "Prefer background samples where the subject moves away.",
        });
        // A loop needs the same background at both ends, so it decides this.
        let mut shown = params.pano.full_canvas || params.pano.trim_loop;
        if ui.add_enabled(!params.pano.trim_loop, egui::Checkbox::new(&mut shown, "Show the whole panorama from the start"))
            .tip_or(
                Tip::new("Show the finished panorama from the first frame. When off, it fills in as the camera moves.").picture(Picture::FullCanvas),
                "Always on with Trim for loop, because a loop needs the same background at both ends.",
            )
            .changed()
        {
            params.pano.full_canvas = shown;
        }
        ui.checkbox(&mut params.pano.trim_loop, "Trim for loop")
            .tip("Keep only the frames that loop with the least visible jump from the end back to the start. Longer loops are preferred. Turn on Loop to watch the result.");
        if ui.checkbox(&mut params.pano.crop_subject, "Crop to the subject")
            .tip(Tip::new("Trim the panorama to the area the moving subject passes through. The crop stays put for the whole clip.").picture(Picture::Crop))
            .changed()
        {
            // There is only one crop, and the last choice decides it.
            params.pano.crop = None;
        }
        if params.pano.crop_subject {
            ui.horizontal(|ui| {
                let tip = Tip::new("How much space to leave around the subject, compared with its size. Lower is tighter.")
                    .picture(Picture::CropRoom);
                ui.add_sized([82.0, 20.0], egui::Label::new("Breathing room")).tip(tip.clone());
                let mut percent = params.pano.crop_room * 100.0;
                if ui.add(egui::Slider::new(&mut percent, 0.0..=300.0).step_by(5.0).suffix("%")).tip(tip).changed() {
                    params.pano.crop_room = percent / 100.0;
                }
            });
        }
        ui.horizontal(|ui| {
            let cropped = params.pano.crop.is_some();
            let name = if cropped { "Adjust crop…" } else { "Crop by hand…" };
            crop = ui.add_enabled(can_crop, egui::Button::new(name))
                .tip_or(
                    Tip::new("Drag a frame over the finished panorama, with a live subject path guide, snapping, and aspect ratio presets. Exports save only that part.").keys("C"),
                    "Wait for the preview of the panorama first.",
                )
                .clicked();
            if cropped && ui.button("Remove crop").tip("Show and export the whole panorama again.").clicked() {
                params.pano.crop = None;
            }
        });
        ui.checkbox(&mut params.pano.polish, "Refine alignment against the canvas")
            .tip(Tip::new("Nudge each frame by up to two pixels so it lines up with the background. Try it if you see small breaks or doubled edges.").picture(Picture::Polish));
        ui.checkbox(&mut params.panogif_exposure, "Match exposure across the canvas")
            .tip(Tip::new("Even out brightness and color as the camera adjusts itself, so the panorama has no light and dark patches.").picture(Picture::PanoramaExposure));
        pano_choice(ui, "Background", "What to show where the camera has not looked.", &mut params.panogif_bg_mode, &[
            (0, "black", "Black"), (1, "charcoal", "Charcoal"), (2, "transparent", "Transparent")
        ], tips::background);
    });
    ui.add_space(4.0);
    ui.group(|ui| {
        ui.set_min_width(ui.available_width());
        ui.label(egui::RichText::new("Live frame").strong().color(theme::STAGE_GEOM));
        ui.checkbox(&mut params.panogif_show_live, "Show current frame over the panorama")
            .tip(Tip::new("Play the video on top of the panorama. When off, you see only the background. The video is tinted here so you can see where it is.").picture(Picture::ShowLive));
        ui.add_enabled_ui(params.panogif_show_live, |ui| {
            let tip = Tip::new("How much of the current frame to show, and how it blends into the panorama.");
            let tip = if params.panogif_show_live { tip } else { tip.needs("Turn on \"Show current frame over the panorama\" first.") };
            pano_choice(ui, "Composite", tip, &mut params.pano.live, LIVE_MODES, tips::live);
        });
        if params.panogif_show_live && params.pano.canvas == CanvasMode::FirstWriter &&
            matches!(params.pano.live, LiveCompositeMode::SubjectCutout | LiveCompositeMode::SubjectPlusViewfinder) {
            ui.small("Choose a clean plate to remove earlier copies of the subject.");
        }
        if params.pano.solver == TrackSolver::AffineLk {
            if params.pano.diagnostic == Diagnostic::Tracks {
                params.pano.diagnostic = Diagnostic::None;
            }
            pano_choice(ui, "Overlay", OVERLAY_TIP, &mut params.pano.diagnostic, &[DIAGNOSTICS[0], DIAGNOSTICS[2], DIAGNOSTICS[3]], tips::overlay);
        } else {
            pano_choice(ui, "Overlay", OVERLAY_TIP, &mut params.pano.diagnostic, DIAGNOSTICS, tips::overlay);
        }
        if params.pano.diagnostic != Diagnostic::None {
            ui.colored_label(theme::WARN, "Diagnostic overlay will appear in exports.");
            if params.pano.diagnostic == Diagnostic::Tracks {
                ui.small("Green tracks fit the camera motion. Red tracks disagree.");
            }
        }
    });
    PanogifControls { changed: before != *params, crop }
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
    tip: &'static str,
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
        })
        .header_response
        .tip(tip);
}

/// A label/control row on a shared grid.
///
/// Every parameter row used to be its own `horizontal`, so no two controls
/// lined up vertically and the widest rows overflowed the panel.
fn param_row<R>(
    ui: &mut egui::Ui,
    label: &str,
    tip: impl Into<Tip>,
    control: impl FnOnce(&mut egui::Ui) -> R,
) -> R {
    ui.label(label).tip(tip);
    let r = control(ui);
    ui.end_row();
    r
}

/// A [`param_row`] with one slider. Returns whether it changed.
fn slider_row(ui: &mut egui::Ui, label: &str, tip: impl Into<Tip>, slider: egui::Slider) -> bool {
    let tip = tip.into();
    param_row(ui, label, tip.clone(), |ui| ui.add(slider).tip(tip).changed())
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
    pub(crate) fn debug_view(self) -> DebugView {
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
    FindSubject,
}

struct RenderRequest {
    target: RenderTarget,
    work: RenderWork,
    progress: Arc<Progress>,
    sequence: Arc<MediaSequence>,
    setup: Arc<SharedSetup>,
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
    Subject(Option<restframe::panogif::SubjectExtent>),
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
    let cancelled = || req.cancel_token.load(Ordering::Relaxed);
    if matches!(req.work, RenderWork::FindSubject) {
        if scratch.panogif_stats().is_none() {
            render_frame_cancellable(
                target.frame_idx,
                req.sequence.as_ref(),
                &target.params,
                scratch,
                Some(&req.cancel_token),
            )?;
        }
        let found = scratch.find_subject(req.sequence.as_ref(), &target.params, &cancelled)?;
        return Some(RenderOutput::Subject(found));
    }
    let pre_render = matches!(req.work, RenderWork::PreRender);
    let progress = &req.progress;
    // A panorama waits for the whole clip once it starts.
    if !target.params.panogif && !req.sequence.wait_for(Some(target.frame_idx), progress, &cancelled) {
        return None;
    }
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

/// Lets every playback read the same sound without a copy of its own.
struct SharedBytes(Arc<Vec<u8>>);

impl AsRef<[u8]> for SharedBytes {
    fn as_ref(&self) -> &[u8] {
        &self.0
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
        // On Windows, cpal shares one COM object that stops being valid when the
        // thread that made it ends. That is the main thread in the app, but each
        // test has its own, and none of them play sound.
        let opened = if cfg!(test) { Err(rodio::StreamError::NoDevice) } else { rodio::OutputStream::try_default() };
        let (stream, handle) = match opened {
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
        audio_info: &restframe::engine::video::AudioInfo,
        start_secs: f32,
    ) -> Result<(), String> {
        self.stop();
        // Muting used to return early here, which meant unmuting later had no
        // sink to raise: mute, press play, unmute, and the take was silent from
        // then on. Start the sink at zero instead and let `set_muted` lift it.
        let Some(handle) = self.ensure_stream() else {
            return Err("No audio output device available.".to_string());
        };

        let start = std::time::Duration::from_secs_f32(start_secs.max(0.0));
        let vol = self.effective_volume();

        // In-memory WAV wins when both are present. Building a sink from each
        // used to leave two playing at once, with only the second tracked.
        if let Some(bytes) = &audio_info.wav_bytes {
            let cursor = std::io::Cursor::new(SharedBytes(Arc::clone(bytes)));
            let source = rodio::Decoder::new(cursor)
                .map_err(|e| format!("Could not decode the extracted audio: {}", e))?;
            let sink = rodio::Sink::try_new(&handle)
                .map_err(|e| format!("Could not open an audio sink: {}", e))?;
            append_from(&sink, source, start);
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
            append_from(&sink, source, start);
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

/// Queue a sound from `start` on. Jumping there takes no time, while skipping
/// decodes everything before it.
fn append_from<R>(sink: &rodio::Sink, mut source: rodio::Decoder<R>, start: std::time::Duration)
where
    R: std::io::Read + std::io::Seek + Send + Sync + 'static,
{
    use rodio::Source;
    if start.is_zero() || source.try_seek(start).is_ok() {
        sink.append(source);
    } else {
        sink.append(source.skip_duration(start));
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
    progress: TrackedJob,
}

pub struct RestframeGuiApp {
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
    /// The open video is still being unpacked, as far as this window knows.
    unpacking: bool,
    /// The length that the timeline and the export range were set up for.
    known_frames: usize,
    /// Threads that delete the frames of videos that were replaced.
    cleaners: Vec<std::thread::JoinHandle<()>>,
    /// Videos that were replaced, which an export or the preview may still hold.
    replaced: Vec<std::sync::Weak<MediaSequence>>,

    seq_gen: u64,
    /// The camera path and panorama of this generation, for the preview and exports.
    setup: Arc<SharedSetup>,

    // Worker channels & cancellation
    render_tx: Sender<RenderRequest>,
    render_rx: Receiver<RenderResponse>,
    progress: Option<Arc<Progress>>,
    pre_render_progress: Option<Arc<Progress>>,
    /// The bar for whichever of those two is on show.
    shown_job: Option<TrackedJob>,
    active_render: Option<(RenderTarget, bool)>,
    preview_cache: PreviewCache,
    preview_cache_params: GuiParams,
    pre_render_remaining: Option<std::ops::Range<usize>>,
    pre_render_full: bool,
    decode_wait: Option<(usize, Instant)>,
    current_cancel_token: Arc<AtomicBool>,

    // Export UI state
    show_export_panel: bool,
    sample: crate::export_preview::Preview,
    /// When the export panel was last asked for, on egui's clock.
    export_called_at: Option<f64>,
    export_dir: PathBuf,
    export_filename: String,
    export_format: ExportFormat,
    export_options: ExportOptions,
    export_retain_audio: bool,
    export_start: usize,
    export_end: usize,
    export_handle: Option<ExportHandle>,
    export_run: Option<ExportRun>,
    export_progress: Option<ExportProgress>,

    show_batch_panel: bool,
    batch: BatchPanel,

    /// The crop being made by hand.
    cropping: Option<CropTool>,

    /// Pictures of the work in progress.
    live: LiveView,
    preview_view: JobView,
    export_view: JobView,

    show_settings: bool,
    /// CPU cores for ML. `None` is automatic.
    ml_cores: Option<usize>,
    ai: AiSetup,
    /// The solver and canvas that were chosen because the AI models were missing.
    stand_in: Option<(TrackSolver, CanvasMode)>,
}

impl RestframeGuiApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let mut app = Self::new_with_context(&cc.egui_ctx, cc.storage);
        app.ai.start_automatically();
        app
    }

    fn new_with_context(ctx: &egui::Context, storage: Option<&dyn eframe::Storage>) -> Self {
        Self::install_style(ctx);

        let (req_tx, req_rx) = crossbeam_channel::bounded::<RenderRequest>(1);
        let (resp_tx, resp_rx) = crossbeam_channel::bounded::<RenderResponse>(1);

        let worker_ctx = ctx.clone();
        std::thread::spawn(move || {
            restframe::priority::lower_current_thread_priority();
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
                scratch.shared = Some(Arc::clone(&req.setup));
                let pre_render = matches!(req.work, RenderWork::PreRender);
                // A panic would end this thread, and the window would wait for it
                // for good. What it was working on may be half changed.
                let work = std::panic::AssertUnwindSafe(|| perform_render(&req, &mut scratch));
                let result = std::panic::catch_unwind(work).unwrap_or_else(|_| {
                    scratch = PipelineScratch::default();
                    None
                });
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
            .and_then(|s| eframe::get_value::<Settings>(s, "restframe_settings"))
            .unwrap_or(Settings {
                export_retain_audio: true,
                playback_fps: 24.0,
                loop_playback: true,
                volume: 1.0,
                ..Default::default()
            });

        restframe::engine::options::set_ml_cores(saved.ml_cores);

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
                     Image sequences still work. Install FFmpeg and restart Restframe.",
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
            unpacking: false,
            known_frames: 0,
            cleaners: Vec::new(),
            replaced: Vec::new(),
            seq_gen: 0,
            setup: Arc::default(),
            render_tx: req_tx,
            render_rx: resp_rx,
            progress: None,
            pre_render_progress: None,
            shown_job: None,
            active_render: None,
            preview_cache: PreviewCache::default(),
            preview_cache_params: default_params,
            pre_render_remaining: None,
            pre_render_full: false,
            decode_wait: None,
            current_cancel_token: Arc::new(AtomicBool::new(false)),
            show_export_panel: false,
            sample: crate::export_preview::Preview::new(),
            export_called_at: None,
            batch: BatchPanel::new(export_dir.clone()),
            show_batch_panel: false,
            cropping: None,
            live: LiveView { on: !saved.hide_work, large: saved.enlarge_work },
            preview_view: JobView::default(),
            export_view: JobView::default(),
            show_settings: false,
            ml_cores: saved.ml_cores,
            ai: AiSetup::new(saved.ai_only_on_request),
            stand_in: Some((default_params.pano.solver, default_params.pano.canvas))
                .filter(|&(_, canvas)| !ml_available(false) || canvas != CanvasMode::Ml),
            export_dir,
            export_filename: "restframe".to_string(),
            export_format: saved
                .export_format
                .filter(ExportFormat::is_available)
                .unwrap_or(ExportFormat::Mp4H264),
            export_options: saved.export_options,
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
                if ui.button("Back to settings")
                    .tip(Tip::new("Close this and go back to the picture settings. A running export carries on.").keys("Esc"))
                    .clicked()
                {
                    self.show_export_panel = false;
                }
            });
        });
        ui.separator();
        egui::ScrollArea::vertical().id_salt("export_controls").show(ui, |ui| {
            if let Some(handle) = &self.export_handle {
                ui.horizontal(|ui| {
                    let cancelling = handle.cancel_flag.load(Ordering::Relaxed);
                    if ui.add_enabled(!cancelling, egui::Button::new(
                        if cancelling { "Cancelling…" } else { "Cancel export" },
                    )).tip_or("Stop the export. An unfinished video is deleted.", "Stopping. This can take a moment.").clicked() {
                        handle.cancel();
                    }
                });
                // These go above the phases, which would push them out of sight.
                if self.live.controls(ui) {
                    self.export_view.card(ui, &handle.timing);
                }
                self.export_status(ui, true);
                return;
            }
            let finished_ok = self.export_progress.as_ref()
                .is_some_and(|progress| progress.is_complete && progress.error.is_none());
            if self.export_progress.is_some() {
                self.export_status(ui, true);
                ui.separator();
            }
            let mut open_crop = false;
            if let Some(seq) = &self.sequence {
                let is_video = self.export_format.is_video();
                let (base_w, base_h, canvas_estimated) = if self.params.panogif {
                    match self.panogif_stats {
                        Some(stats) if self.params.pano.crop.is_some() => {
                            let area = crop_tool::chosen(&self.params, (stats.canvas_w, stats.canvas_h));
                            (area.width() as u32, area.height() as u32, false)
                        }
                        Some(PanogifStats { crop: SubjectCrop::Cropped { w, h }, .. }) => {
                            (w as u32, h as u32, false)
                        }
                        Some(stats) => (stats.canvas_w as u32, stats.canvas_h as u32, false),
                        None => {
                            let (w, h) = estimate::panogif_canvas_guess(seq.width(), seq.height(), &self.params);
                            (w, h, true)
                        }
                    }
                } else {
                    (seq.width(), seq.height(), false)
                };
                let (out_w, out_h) = self.export_options.scaled_dimensions(base_w, base_h, is_video);
                let size_suffix = if (out_w, out_h) != (base_w, base_h) {
                    format!("{base_w} × {base_h} px → {out_w} × {out_h} px")
                } else {
                    format!("{base_w} × {base_h} px")
                };

                if self.params.panogif {
                    let label = match self.panogif_stats {
                        Some(_) if self.params.pano.crop.is_some() => {
                            format!("Progressive panorama, cropped by hand — {size_suffix}")
                        }
                        Some(PanogifStats { crop: SubjectCrop::Cropped { .. }, .. }) => {
                            format!("Progressive panorama, cropped to the subject — {size_suffix}")
                        }
                        Some(_) => format!("Progressive panorama canvas — {size_suffix}"),
                        None => "Progressive panorama canvas".to_string(),
                    };
                    let can_crop = self.shown_canvas().is_some();
                    ui.horizontal_wrapped(|ui| {
                        ui.label(egui::RichText::new(label).color(theme::WARN))
                            .tip("What will be exported: the panorama, at this size.");
                        let btn_label = if self.params.pano.crop.is_some() { "Adjust crop…" } else { "Crop…" };
                        if ui
                            .add_enabled(can_crop, egui::Button::new(btn_label).small())
                            .tip_or(
                                Tip::new("Open the visual crop tool to shrink the exported panorama or fit it to the subject.").keys("C"),
                                "Wait for the panorama preview to finish first.",
                            )
                            .clicked()
                        {
                            open_crop = true;
                        }
                    });
                } else {
                    ui.label(
                        egui::RichText::new(format!("Reconstructed video — {size_suffix}"))
                            .color(theme::ACCENT),
                    )
                    .tip("What will be exported: every frame with its gaps filled, at the size of the original (or capped by Max size).");
                }
                ui.separator();

                ui.label("Destination folder");
                ui.horizontal(|ui| {
                    if ui.button("Browse…").tip("Choose the folder to save in.").clicked() {
                        if let Some(path) = pick_folder(&self.export_dir) {
                            self.export_dir = path;
                        }
                    }
                    let folder = self.export_dir.to_string_lossy();
                    ui.add(egui::Label::new(egui::RichText::new(folder.as_ref()).monospace()).truncate())
                        .tip(folder.to_string());
                });
                ui.add_space(6.0);
                ui.label("Filename");
                ui.add(egui::TextEdit::singleline(&mut self.export_filename).desired_width(f32::INFINITY))
                    .tip("The name to save under. The file ending, such as .mp4, is added for you.");
                ui.horizontal(|ui| {
                    ui.label("Format");
                    crate::output_ui::export_format_combo(ui, "export_fmt_combo", &mut self.export_format);
                });

                crate::output_ui::show_audio(
                    ui, self.export_format, Some(seq.audio_info().is_some()), &mut self.export_retain_audio,
                );

                let last = seq.frame_count().saturating_sub(1);
                let trimming = self.params.panogif && self.params.pano.trim_loop;
                if trimming {
                    let found = self.loop_trim.map_or_else(
                        || "found during export".into(),
                        |found| found.describe(seq.fps()),
                    );
                    ui.label(format!("Loop: {found}"))
                        .tip("Trim for loop chooses the frames to export. Turn it off to choose them yourself.");
                } else {
                    ui.horizontal(|ui| {
                    ui.label("Frames")
                        .tip("Which part of the clip to export, counted in frames from 0.");
                    // Clamped against each other. They used to be two
                    // independent ranges, so start could exceed end.
                    ui.add(
                        egui::DragValue::new(&mut self.export_start)
                            .range(0..=self.export_end.min(last)),
                    )
                    .tip("The first frame to export. Drag sideways, or click to type a number.");
                    ui.label("to");
                    ui.add(
                        egui::DragValue::new(&mut self.export_end)
                            .range(self.export_start..=last),
                    )
                    .tip("The last frame to export. Drag sideways, or click to type a number.");

                    let count = self.export_end.saturating_sub(self.export_start) + 1;
                    let secs = count as f32 / self.playback_fps.max(1.0);
                    ui.label(
                        egui::RichText::new(format!("{} frames · {:.1}s", count, secs))
                            .small()
                            .color(theme::INK_DIM),
                    );
                });
                }

                ui.add_space(4.0);
                crate::output_ui::show_output_options(
                    ui,
                    "export",
                    self.export_format,
                    &mut self.export_options,
                );

                let config = ExportConfig {
                    output_dir: Default::default(),
                    filename: String::new(),
                    format: self.export_format,
                    retain_audio: false,
                    start_frame: if trimming { 0 } else { self.export_start },
                    end_frame: if trimming { last } else { self.export_end },
                    params: self.params,
                    options: self.export_options,
                };
                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(&mut self.sample.enabled, "Preview export (silent)")
                        .tip("Loop the first 30 encoded frames without sound. The preview scales to 1024 px after encoding. Turn off to see the editor again.");
                    if self.sample.enabled && !self.batch.is_running() {
                        self.sample.update(ui.ctx(), seq, &self.setup, config.clone());
                        ui.small(self.sample.status());
                    }
                });

                let (est_frames, frames_estimated) = if trimming {
                    match self.loop_trim {
                        Some(found) => (found.frames(), false),
                        None => (((seq.frame_count() as f64) * 0.65).round().max(1.0) as usize, true),
                    }
                } else {
                    (self.export_end.saturating_sub(self.export_start) + 1, false)
                };
                let est = estimate::estimate_size(&EstimateInput {
                    width: base_w,
                    height: base_h,
                    frames: est_frames,
                    fps: seq.fps(),
                    format: self.export_format,
                    options: self.export_options,
                    has_audio: self.export_retain_audio && seq.audio_info().is_some(),
                    is_panogif: self.params.panogif,
                    subject_only_live: EstimateInput::subject_only(&self.params),
                    canvas_estimated,
                    frames_estimated,
                });
                let detail_tip = format!(
                    "Estimated for {} × {} px, {} frames at {:.1} fps{}. Actual size varies with motion and fine detail.",
                    est.out_width,
                    est.out_height,
                    est.out_frames,
                    est.out_fps,
                    if est.approximate { " (canvas or loop length not finalized yet)" } else { "" },
                );
                let advice = estimate::advice(
                    self.export_format,
                    self.export_options,
                    &est,
                    self.params.panogif,
                    1,
                );
                let disk_free = restframe::engine::batch::free_space(&self.export_dir);
                ui.add_space(4.0);
                crate::output_ui::show_size_estimate(
                    ui,
                    "Estimated size",
                    &est,
                    detail_tip,
                    advice,
                    disk_free,
                );

                ui.separator();

                ui.horizontal(|ui| {
                    let batching = self.batch.is_running();
                    let ready = !self.export_filename.trim().is_empty() && !batching;
                    if ui.add_enabled(ready, egui::Button::new("Export"))
                        .tip_or("Start saving. You can keep working while it runs.", if batching {
                            "Wait for the batch to finish."
                        } else {
                            "Enter a filename first."
                        })
                        .clicked()
                    {
                        let config = ExportConfig {
                            output_dir: self.export_dir.clone(),
                            filename: self.export_filename.clone(),
                            retain_audio: self.export_retain_audio,
                            ..config
                        };
                        let folder = config.output_dir.clone();
                        let filename = if config.format.is_video() {
                            format!("{}.{}", config.filename, config.format.extension())
                        } else {
                            config.filename.clone()
                        };
                        let total = config.end_frame - config.start_frame + 1;
                        self.export_run = None;
                        match start_export_shared(Arc::clone(seq), config, Arc::clone(&self.setup)) {
                            Ok(handle) => {
                                self.export_run = Some(ExportRun {
                                    filename, folder, total, progress: TrackedJob::new(&handle.timing),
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
                            .tip("Open the folder with the finished export.")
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
            if open_crop {
                self.start_cropping();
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
        let Some((run, view)) = job.progress.timing.snapshot().zip(job.progress.timeline.view()) else {
            return;
        };
        let written = status.map_or(0, |status| status.current);
        // Fewer than were asked for, once a loop has been chosen.
        let total = status.map_or(job.total, |status| status.total);
        let complete = status.is_some_and(|status| status.is_complete && status.error.is_none());
        let running = self.export_handle.is_some();
        let cancelling = self.export_handle.as_ref().is_some_and(|handle| handle.cancel_flag.load(Ordering::Relaxed));
        let title = if complete {
            format!("Exported {}", job.filename)
        } else if cancelling {
            format!("Cancelling {}", job.filename)
        } else if running {
            let active = run.phases.iter().find(|phase| phase.active).map(|phase| phase.stage);
            format!("Exporting {} · {}", job.filename, export_stage_label(active))
        } else {
            format!("Stopped exporting {}", job.filename)
        };
        ui.label(egui::RichText::new(title).strong());
        if let Some(handle) = &self.export_handle {
            let encoded = handle.encoded_frames().map(|count| {
                let rendered = run.phases.iter().find(|phase| phase.stage == Stage::Rendering)
                    .map_or(written, |phase| phase.done);
                (count, rendered)
            });
            let estimate = (!cancelling).then_some((view.position, view.remaining));
            export_metrics(ui, total, written, encoded, run.elapsed, estimate);
        } else {
            ui.monospace(format!("{} elapsed", time_text(run.elapsed)));
        }
        if running || complete {
            job.progress.show_bar(ui, &view);
        }
        if show_phases {
            phase_rows(ui, "Export phases", &run, Some(
                "This step was already calculated for the preview. The export will reuse the result.",
            ));
        }
    }

    fn report(&mut self, notice: Notice) {
        eprintln!("[Restframe] {}", notice.message);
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
        style.spacing.tooltip_width = tips::WIDTH;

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
        self.setup = Arc::default();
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
        self.setup = Arc::default();
        self.request_render();
    }

    /// The settings the preview is drawn with.
    fn preview_params(&self) -> GuiParams {
        if self.cropping.is_some() { CropTool::preview(self.params) } else { self.params }
    }

    /// The whole canvas, if the preview shows what the settings ask for.
    fn shown_canvas(&self) -> Option<crop_tool::Size> {
        let wanted = self.render_target();
        self.displayed_target.filter(|shown| shown.seq_gen == wanted.seq_gen && shown.params == wanted.params)?;
        self.panogif_stats.map(|stats| (stats.canvas_w, stats.canvas_h)).filter(|_| self.params.panogif)
    }

    fn start_cropping(&mut self) {
        let (Some(canvas), Some(stats)) = (self.shown_canvas(), self.panogif_stats) else { return };
        self.show_export_panel = false;
        self.show_batch_panel = false;
        self.cropping = Some(CropTool::start(
            &mut self.params,
            stats.area,
            stats.subject,
            stats.subject_searched,
            canvas,
        ));
        self.fit_view();
        self.request_render();
    }

    fn request_subject_search(&mut self) {
        if self.cropping.is_none() {
            return;
        }
        self.stop_pre_render();
        if let Some(tool) = &mut self.cropping {
            tool.begin_subject_search();
        }
        let target = self.render_target();
        if self.active_render.is_some() {
            self.current_cancel_token.store(true, Ordering::Relaxed);
        }
        self.send_render(target, RenderWork::FindSubject);
    }

    fn end_cropping(&mut self, ending: Ending) {
        let Some(tool) = self.cropping.take() else { return };
        if ending == Ending::Cancelled {
            tool.cancel(&mut self.params);
        }
        self.fit_view();
        self.request_render();
    }

    fn render_target(&self) -> RenderTarget {
        RenderTarget {
            frame_idx: self.current_frame,
            params: self.preview_params(),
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
                        let (unpacked, expected) = (video.extracted_frame_count(), video.frame_count());
                        progress.set(Stage::Decoding, unpacked.saturating_sub(*start), expected.saturating_sub(*start));
                        VideoSequence::show_unpacking(progress, &video.temp_dir, unpacked, expected);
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
                } else if matches!(work, RenderWork::FindSubject) {
                    let samples = sequence.frame_count().clamp(1, restframe::panogif::SUBJECT_SAMPLES);
                    vec![PhasePlan::new(Stage::Subject, samples, 0.010 * megapixel_ratio(sequence))]
                } else {
                    let mut plan = render_plan(&target.params, sequence, target.frame_idx, 1);
                    if let Some((unpacked, total, false)) = sequence.extraction_status().filter(|_| target.params.panogif) {
                        let each = unpack_seconds(megapixel_ratio(sequence));
                        plan.insert(0, PhasePlan::new(Stage::Decoding, total.saturating_sub(unpacked), each));
                    }
                    plan
                };
                Arc::new(Progress::new(plan))
            };
            let request = RenderRequest {
                target,
                work,
                progress: Arc::clone(&progress),
                sequence: Arc::clone(sequence),
                setup: Arc::clone(&self.setup),
                cancel_token: Arc::clone(&cancel_token),
            };
            if self.render_tx.send(request).is_ok() {
                self.current_cancel_token = cancel_token;
                self.active_render = Some((target, pre_render));
                self.progress = Some(progress);
            }
        }
    }

    /// Fill the preview area with the work in progress, if it should have it:
    /// a running batch while its panel is open, an enlarged export, or a
    /// preview that takes a while to prepare. Returns false to leave the
    /// preview as it is.
    fn show_work(&mut self, ui: &mut egui::Ui, rect: egui::Rect) -> bool {
        if !self.live.on {
            return false;
        }
        if self.show_export_panel {
            if let Some(job) = self.live.large
                .then(|| self.export_handle.as_ref().map(|handle| &handle.timing))
                .flatten()
            {
                let ready = self.export_view.follow(ui.ctx(), job);
                if ready {
                    self.export_view.paint(ui, rect);
                }
                return ready;
            }
        } else if self.show_batch_panel && self.batch.is_running() {
            if let Some(job) = self.batch.job() {
                if self.export_view.follow(ui.ctx(), job) {
                    self.export_view.paint(ui, rect);
                    return true;
                }
            }
            if let Some((headline, detail)) = self.batch.waiting_status() {
                let painter = ui.painter_at(rect);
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
                return true;
            }
        }
        if self.is_playing {
            return false;
        }
        let pre_render = self.pre_render_remaining.is_some();
        let job = if pre_render {
            self.pre_render_progress.as_ref()
        } else {
            self.progress.as_ref().filter(|_| self.active_render.is_some() || self.preview_view.is_showing_loop())
        };
        let Some(job) = job else { return false };
        // Followed from the start, so that there is a picture once it is due.
        let ready = self.preview_view.follow(ui.ctx(), job);
        let Some(run) = job.snapshot().filter(|_| ready) else { return false };
        // After its preparations, a pre-render is no reason to hide the preview.
        let preparing = run.phases.iter().any(|phase| phase.active && phase.stage.setup());
        let busy = !run.finished && run.elapsed.as_millis() >= 250 && (preparing || !pre_render);
        if !busy && !self.preview_view.is_showing_loop() {
            return false;
        }
        self.preview_view.paint(ui, rect);
        true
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
                    if let (Some(tool), Some(stats)) = (&mut self.cropping, success.panogif_stats) {
                        tool.sync_subject(stats.subject, stats.subject_searched);
                    }
                    // Cached frames do not search, and leave the loop as it was.
                    if let Some(found) = success.loop_search {
                        self.loop_trim = found;
                    }
                    self.load_preview_textures(ctx, &success.output, success.original.as_ref());
                    self.displayed_target = Some(target);
                    self.displayed_preview = !live_render;
                }
                Some(RenderOutput::Subject(found)) => {
                    if let Some(stats) = &mut self.panogif_stats {
                        stats.subject = found;
                        stats.subject_searched = true;
                    }
                    let canvas = self.shown_canvas();
                    let source = self.sequence.as_ref().map_or((1, 1), |s| (s.width(), s.height()));
                    if let Some(tool) = &mut self.cropping {
                        tool.on_subject_found(found, &mut self.params, canvas, source);
                    }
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
        self.sample.clear();
        let count = seq.frame_count();
        self.playback_fps = fps;
        self.params.rotation_degrees = self.source_rotation();
        self.unpacking = matches!(seq, MediaSequence::Video(_));
        self.known_frames = count;
        // Deletes gigabytes of frames if nothing else holds the old video.
        if let Some(old) = self.sequence.replace(Arc::new(seq)) {
            self.replaced.retain(|old| old.strong_count() > 0);
            self.replaced.push(Arc::downgrade(&old));
            self.cleaners.retain(|cleaner| !cleaner.is_finished());
            self.cleaners.push(std::thread::spawn(move || drop(old)));
        }
        self.loop_trim = None;
        if self.stand_in.is_some() && (ml_available(false) || ml_available(true)) {
            self.use_ai();
        }
        // Make way for the progress of the new clip. An export that still runs
        // carries on, and the strip at the top has its name and progress.
        self.show_export_panel = false;
        if self.export_handle.is_none() {
            self.export_progress = None;
            self.export_run = None;
        }
        // A crop belongs to the panorama it was made on.
        self.cropping = None;
        self.params.pano.crop = None;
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

    fn follow_ai_setup(&mut self, ctx: &egui::Context) {
        match self.ai.poll(ctx) {
            Some(News::Ready) if self.stand_in_is_used() => {
                // Nobody waits for the demo, but a clip may have taken minutes.
                if matches!(self.sequence.as_deref(), Some(MediaSequence::Demo(_))) {
                    self.use_ai();
                } else {
                    self.ai.row = Row::Ready;
                }
            }
            Some(News::Failed(reason)) => self.report(
                Notice::warning(format!("The AI models are not available. {reason}."))
                    .with_remedy("Restframe uses its built-in tracking until then. To try again, choose Settings, or restart Restframe."),
            ),
            _ => {}
        }
    }

    fn stand_in_is_used(&self) -> bool {
        self.stand_in.is_some_and(|(solver, canvas)| self.params.pano.solver == solver || self.params.pano.canvas == canvas)
    }

    /// Switch to the AI versions, except where another one was chosen.
    fn use_ai(&mut self) {
        self.ai.row = Row::Hidden;
        let Some((solver, canvas)) = self.stand_in.take() else { return };
        let best = PanoOptions::recommended();
        let before = self.params;
        let refresh_adaptive = self.params.pano.solver == TrackSolver::AdaptiveBa;
        if self.params.pano.solver == solver {
            self.params.pano.solver = best.solver;
        }
        if self.params.pano.canvas == canvas {
            self.params.pano.canvas = best.canvas;
        }
        if self.params != before || refresh_adaptive {
            self.request_render();
        }
    }

    /// The length of a video is only known for sure once it has been unpacked.
    fn follow_unpacking(&mut self) {
        let Some(sequence) = self.sequence.clone().filter(|_| self.unpacking) else { return };
        let MediaSequence::Video(video) = sequence.as_ref() else { return };
        if !video.is_extraction_done() {
            return;
        }
        self.unpacking = false;
        let (claimed, count) = (self.known_frames, video.frame_count());
        self.known_frames = count;
        let last = count.saturating_sub(1);
        if self.export_end + 1 >= claimed {
            self.export_end = last;
        }
        self.export_end = self.export_end.min(last);
        self.export_start = self.export_start.min(self.export_end);
        if self.current_frame > last {
            self.seek_to(last);
        }
        if let Err(reason) = video.check_extraction() {
            self.report(Notice::warning(format!("{reason}. The first {count} frames can be shown, but not exported.")));
        }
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

    /// The current settings, minus views that are only meant for inspection and
    /// the crop, which was made for one panorama.
    fn batch_params(&self) -> GuiParams {
        let mut params = self.params;
        params.rotation_degrees = self.source_rotation();
        params.debug = DebugView::Off;
        params.pano.diagnostic = Diagnostic::None;
        params.pano.crop = None;
        params
    }

    /// Show the export panel, and point it out: it is on the far side of the
    /// window from the toolbar. Asking again points it out again.
    fn open_export(&mut self, ctx: &egui::Context) {
        self.set_playing(false);
        self.show_export_panel = true;
        self.export_called_at = Some(ctx.input(|i| i.time));
    }

    /// Light up the export panel for a moment after it was asked for.
    fn point_out_export(&mut self, ctx: &egui::Context, panel: egui::Rect) {
        const SECONDS: f64 = 1.2;
        let Some(called_at) = self.export_called_at else { return };
        let age = (ctx.input(|i| i.time) - called_at) / SECONDS;
        if !self.show_export_panel || age >= 1.0 {
            self.export_called_at = None;
            return;
        }
        let strength = (1.0 - age as f32).powi(2);
        ctx.layer_painter(egui::LayerId::background()).rect(
            panel.shrink(1.0),
            0.0,
            theme::ACCENT.gamma_multiply(0.14 * strength),
            egui::Stroke::new(2.0_f32, theme::ACCENT.gamma_multiply(strength)),
        );
        ctx.request_repaint();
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
                    self.export_filename = format!("{}_restframe", stem);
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
                self.export_filename = format!("{}_restframe", seq.folder_name);
                self.adopt_sequence(MediaSequence::ImageSeq(seq), fps);
            }
            None => {
                // This branch previously did not exist at all: the `if let`
                // simply fell through and the previous clip stayed on screen.
                self.report(
                    Notice::error(format!("No image sequence found in {}.", path.display()))
                        .with_remedy(
                            "Restframe looks for numbered PNG, JPEG, TIFF or EXR files, \
                             such as shot_0001.png through shot_0240.png.",
                        ),
                );
            }
        }
    }

    fn open_video_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("Video files", restframe::engine::batch::VIDEO_EXTENSIONS)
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
            && restframe::engine::batch::videos_in_folder(path).is_ok_and(|scan| !scan.videos.is_empty());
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

        const COMPARE: [(ViewMode, &str, &str, &str); 4] = [
            (ViewMode::Result, "Result", "1", "The finished frame, with its gaps filled."),
            (ViewMode::Original, "Original", "2", "The frame as it is in your clip, before any changes."),
            (ViewMode::WipeSplit, "Wipe", "3", "Original on the left, result on the right. Drag the divider across the picture to compare."),
            (ViewMode::SideBySide, "Side by side", "4", "Original and result next to each other."),
        ];
        const DIAGNOSE: [(ViewMode, &str, &str, &str); 3] = [
            (ViewMode::DebugFillMask, "Fill mask", "5", "Shows which gaps were filled. Green came from other frames. Pink had nothing to use, so the fallback fills it."),
            (ViewMode::DebugTemporalDepth, "Depth", "6", "Shows how many frames saw each filled spot, from blue for few to red for many. More frames usually means a steadier fill."),
            (ViewMode::DebugBorderOrigin, "Origin", "7", "Shows where each filled spot came from. Blue is a nearby frame, orange is the combined background, green is both and pink is neither."),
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
                    let mut cluster = |ui: &mut egui::Ui, label: &str, items: &[(ViewMode, &str, &'static str, &'static str)]| {
                        ui.label(
                            egui::RichText::new(label)
                                .small()
                                .color(theme::INK_DIM),
                        );
                        for (mode, text, key, about) in items {
                            if ui
                                .selectable_label(self.view_mode == *mode, *text)
                                .tip(Tip::new(*about).keys(key).picture(Picture::View(*mode)))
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
                            .tip(Tip::new("Hide this message.").keys("Esc"))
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
    // Settings saved by earlier versions do not have these.
    #[serde(default)]
    export_format: Option<ExportFormat>,
    #[serde(default)]
    export_options: ExportOptions,
    #[serde(default)]
    hide_work: bool,
    #[serde(default)]
    enlarge_work: bool,
    #[serde(default)]
    ai_only_on_request: bool,
}

/// Where a picture of this size goes in the preview area. At a zoom of 1 it
/// fills most of it.
fn image_rect(rect: egui::Rect, size: egui::Vec2, zoom: f32, pan: egui::Vec2) -> egui::Rect {
    let aspect = size.x / size.y.max(1.0);
    let width = (rect.width() * 0.95).min(rect.height() * 0.95 * aspect);
    egui::Rect::from_center_size(rect.center() + pan, egui::vec2(width, width / aspect) * zoom)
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

impl eframe::App for RestframeGuiApp {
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
            export_format: Some(self.export_format),
            export_options: self.export_options,
            hide_work: !self.live.on,
            enlarge_work: self.live.large,
            ai_only_on_request: self.ai.only_on_request,
        };
        eframe::set_value(storage, "restframe_settings", &settings);
    }

    /// Exiting while a worker still holds a video would leave its frames on disk.
    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.ai.stop();
        self.current_cancel_token.store(true, Ordering::Relaxed);
        if let Some(handle) = &self.export_handle {
            handle.cancel();
        }
        self.batch.shutdown();
        if let Some(handle) = self.export_handle.take() {
            handle.wait();
        }
        for cleaner in self.cleaners.drain(..) {
            let _ = cleaner.join();
        }
        // The preview thread may be in the middle of a frame, and would only let
        // go of its video after the process has ended.
        let replaced = self.replaced.drain(..).filter_map(|old| old.upgrade());
        for sequence in self.sequence.take().into_iter().chain(replaced) {
            if let MediaSequence::Video(video) = sequence.as_ref() {
                video.discard();
            }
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

impl RestframeGuiApp {
    fn settings_window(&mut self, ctx: &egui::Context) {
        if !self.show_settings {
            return;
        }
        let cores = restframe::engine::options::physical_cores();
        let automatic = restframe::engine::options::default_ml_cores(cores);
        let mut chosen = self.ml_cores;
        egui::Window::new("Settings")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .show(ctx, |ui| {
                self.ai.show_settings(ui);
                ui.separator();
                let mut auto = chosen.is_none();
                if ui
                    .checkbox(&mut auto, format!("Pick AI CPU cores automatically ({automatic} of {cores})"))
                    .tip("Use about three quarters of this computer's cores, and no more than 12.")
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
                        .tip_or(
                            "How many cores AI tracking and masking use. More is not always faster.",
                            "Turn off automatic picking to choose a number.",
                        );
                    if slider.changed() {
                        chosen = Some(count);
                    }
                });
                ui.label(
                    egui::RichText::new("Applies to work started from now on. Not used when AI runs on a GPU or NPU.")
                        .small()
                        .color(theme::INK_DIM),
                );
                if ui.button("Close").tip("Close this window. Your choice is kept.").clicked() {
                    self.show_settings = false;
                }
            });
        if chosen != self.ml_cores {
            self.ml_cores = chosen;
            restframe::engine::options::set_ml_cores(chosen);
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
            Some(seq) => format!("{} — Restframe", seq.name()),
            None => "Restframe".to_string(),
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
            let sample = self.sample.position();
            let (current, total) = sample.unwrap_or_else(|| (self.current_frame, self.sequence.as_ref().map_or(0, |s| s.frame_count())));
            let last = total.saturating_sub(1);
            let mut seek: Option<usize> = None;
            let mut toggle_play = false;
            let mut toggle_mute = false;
            let mut fit_view = false;
            let mut one_to_one = false;
            let mut open_export = false;
            let mut toggle_crop = false;
            let mut pick_view: Option<ViewMode> = None;
            let mut dismiss = false;
            let mut accept = false;

            ctx.input(|i| {
                use egui::Key;
                let step = if i.modifiers.shift { 10 } else { 1 };

                toggle_play = i.key_pressed(Key::Space);
                toggle_mute = i.key_pressed(Key::M);
                fit_view = i.key_pressed(Key::F);
                dismiss = i.key_pressed(Key::Escape);
                accept = i.key_pressed(Key::Enter);
                one_to_one = i.modifiers.command && i.key_pressed(Key::Num1);
                open_export = i.modifiers.command && i.key_pressed(Key::E);
                toggle_crop = !i.modifiers.command && !i.modifiers.alt && i.key_pressed(Key::C);

                if i.key_pressed(Key::ArrowLeft) || i.key_pressed(Key::Comma) {
                    seek = Some(current.saturating_sub(step));
                }
                if i.key_pressed(Key::ArrowRight) || i.key_pressed(Key::Period) {
                    seek = Some((current + step).min(last));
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
                } else if self.cropping.is_some() {
                    self.end_cropping(Ending::Cancelled);
                } else {
                    self.notice = None;
                }
            }
            if accept && !self.show_settings {
                self.end_cropping(Ending::Done);
            }
            if toggle_play && sample.is_some() {
                self.sample.toggle();
            } else if toggle_play {
                let now_playing = !self.is_playing;
                self.set_playing(now_playing);
            }
            if toggle_mute {
                let muted = !self.audio_player.muted;
                self.audio_player.set_muted(muted);
            }
            if let Some(frame) = seek {
                if sample.is_some() {
                    self.sample.seek(frame);
                } else {
                    self.seek_to(frame);
                }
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
                self.open_export(ctx);
            }
            if toggle_crop && self.params.panogif && !self.show_settings && !self.show_batch_panel {
                if self.cropping.is_some() {
                    self.end_cropping(Ending::Done);
                } else {
                    self.start_cropping();
                }
            }
        }

        self.follow_ai_setup(ctx);
        self.follow_unpacking();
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
            match self.ai.show_row(ui) {
                Some(Asked::UseNow) => self.use_ai(),
                Some(Asked::Hide) => self.ai.row = Row::Hidden,
                None => {}
            }
            // Row 1: Mode Switcher & Media Info
            ui.horizontal(|ui| {
                ui.heading("Restframe");
                ui.separator();

                // Mode Tabs
                let previous = self.params.panogif;
                ui.selectable_value(&mut self.params.panogif, true, "Panogif")
                    .tip(Tip::new("Turn a moving camera shot into one wide, still scene with the action playing on top.").picture(Picture::Panogif));
                ui.selectable_value(&mut self.params.panogif, false, "Border Fill (experimental)")
                    .tip(Tip::new("Fill the empty corners left by rotating or stabilizing a clip, using what nearby frames saw there.").picture(Picture::BorderFill));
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
                            ui.label(egui::RichText::new("Decoding source").small().color(theme::WARN))
                                .tip("Restframe is still unpacking the video. You can start working, but later frames may take a moment to appear.");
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
                        .tip("The open clip: its name, picture size, frames per second and sound.");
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
                    .tip_or("Open a video file, such as MP4 or MOV. You can also drop one on the window.", NEEDS_FFMPEG);
                if video_btn.clicked() {
                    self.open_video_dialog();
                }

                if ui
                    .button("Open image sequence…")
                    .tip("Open a folder of numbered pictures, such as shot_001.png and shot_002.png, and treat them as a video.")
                    .clicked()
                {
                    self.open_folder_dialog();
                }

                if ui
                    .button("Demo footage")
                    .tip("Open a short made-up clip to try things out. It replaces the clip you have open.")
                    .clicked()
                {
                    self.load_demo();
                }

                if ui
                    .add_enabled(self.ffmpeg_available, egui::Button::new("Batch videos…"))
                    .tip_or("Run your current settings on several videos, or a whole folder, one after another.", NEEDS_FFMPEG)
                    .clicked()
                {
                    self.open_batch();
                }

                ui.separator();

                if self.params.panogif {
                    let can_crop = self.cropping.is_some() || self.shown_canvas().is_some();
                    if ui
                        .add_enabled(can_crop, egui::Button::new("Crop…").selected(self.cropping.is_some()))
                        .tip_or(
                            Tip::new("Open the visual crop tool to drag a frame, lock aspect ratio, or fit to the moving subject.").keys("C"),
                            "Wait for the panorama preview to finish first.",
                        )
                        .clicked()
                    {
                        if self.cropping.is_some() {
                            self.end_cropping(Ending::Done);
                        } else {
                            self.start_cropping();
                        }
                    }
                }

                let export_btn_label = if self.params.panogif {
                    "Export Panogif Animation / Video..."
                } else {
                    "Export Reconstructed Video / Sequence..."
                };
                // Lit for as long as the panel that it opens is there.
                if ui
                    .add(egui::Button::new(export_btn_label).selected(self.show_export_panel))
                    .tip(Tip::new("Choose a file type and folder, then save the result as a GIF, video or pictures.").keys("Ctrl+E"))
                    .clicked()
                {
                    self.open_export(ctx);
                }

                if cfg!(feature = "ml") {
                    ui.separator();
                    if ui
                        .button("Settings…")
                        .tip("Get the AI models, and choose how much of this computer they use.")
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
                    if ui.button("Export details").tip("Show the export panel, with every step and its progress.").clicked() {
                        self.open_export(ctx);
                    }
                    if self.export_handle.is_none() && ui.button("Dismiss").tip("Hide this message. Your files stay where they are.").clicked() {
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
                    if ui.button("Batch details").tip("Show the list of videos and their progress.").clicked() {
                        self.open_batch();
                    }
                    if !self.batch.is_running() && ui.button("Dismiss").tip("Hide this message. Your files stay where they are.").clicked() {
                        self.batch.dismiss();
                    }
                });
            });
        }

        // Bottom Timeline & Playback Panel
        egui::TopBottomPanel::bottom("bottom_panel").show(ctx, |ui| {
            ui.add_space(6.0);
            if self.sample.position().is_some() {
                self.sample.timeline(ui);
                return;
            }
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
                        .tip(Tip::new("Go to the first frame.").keys("Home"))
                        .clicked()
                    {
                        self.seek_to(0);
                    }

                    if ui
                        .add_enabled(!at_start, egui::Button::new("◀"))
                        .tip(Tip::new("Go back one frame.").keys("Left arrow. Add Shift for ten frames"))
                        .clicked()
                    {
                        self.seek_to(self.current_frame.saturating_sub(1));
                    }

                    // Fixed width: the label alternates between two lengths, and
                    // letting it resize shunted every widget to its right.
                    let play_label = if self.is_playing { "⏸ Pause" } else { "▶ Play" };
                    if ui
                        .add_sized([80.0, 24.0], egui::Button::new(play_label))
                        .tip(Tip::new("Play or pause the preview.").keys("Space"))
                        .clicked()
                    {
                        let now_playing = !self.is_playing;
                        self.set_playing(now_playing);
                    }

                    if ui
                        .add_enabled(!at_end, egui::Button::new("▶"))
                        .tip(Tip::new("Go forward one frame.").keys("Right arrow. Add Shift for ten frames"))
                        .clicked()
                    {
                        self.seek_to(self.current_frame + 1);
                    }

                    if ui
                        .add_enabled(!at_end, egui::Button::new("⏭"))
                        .tip(Tip::new("Go to the last frame.").keys("End"))
                        .clicked()
                    {
                        self.seek_to(max_frame);
                    }

                    ui.separator();
                    ui.checkbox(&mut self.loop_playback, "Loop")
                        .tip("Start again from the beginning when the preview reaches the end.");

                    const RATE_TIP: &str = "How many frames per second the preview plays. Exports always use the speed of the original clip.";
                    ui.label("Rate:").tip(RATE_TIP);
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
                                .tip_beside("The speed your clip was recorded at.");
                                ui.separator();
                            }
                            for (rate, note) in [
                                (23.976_f32, "Movies made for TV and streaming."),
                                (24.0, "Movies in the cinema."),
                                (25.0, "TV in Europe and much of Asia, Africa and Australia (PAL)."),
                                (29.97, "TV in North America and Japan (NTSC)."),
                                (30.0, "Most phones and web video."),
                                (50.0, "Smooth motion, for 25 fps regions."),
                                (59.94, "Smooth motion, for 29.97 fps regions."),
                                (60.0, "Smooth motion, such as games and sports."),
                            ] {
                                ui.selectable_value(&mut self.playback_fps, rate, format_fps(rate))
                                    .tip_beside(note);
                            }
                        })
                        .response
                        .tip(RATE_TIP);

                    // Audio controls if audio is present
                    if let Some(codec) = &audio_codec {
                        ui.separator();
                        let mute_label = if self.audio_player.muted { "🔇" } else { "🔊" };
                        if ui.button(mute_label).tip(Tip::new("Turn the preview sound off or on. Exports are not affected.").keys("M")).clicked() {
                            let new_m = !self.audio_player.muted;
                            self.audio_player.set_muted(new_m);
                        }
                        let mut vol = self.audio_player.volume;
                        let vol_pct = (vol * 100.0).round();
                        if ui
                            .add_sized([60.0, 18.0], egui::Slider::new(&mut vol, 0.0..=1.0).show_value(false))
                            .tip(format!("Preview volume: {vol_pct:.0}%. Exports are not affected."))
                            .changed()
                        {
                            self.audio_player.set_volume(vol);
                        }
                        if !compact {
                            ui.label(format!("{} Audio", codec.to_uppercase()))
                                .tip("Your clip has sound, stored in this format.");
                        }
                    }

                    ui.separator();
                    ui.monospace(format_timecode(self.current_frame, self.playback_fps))
                        .tip("Where you are in the clip: hours, minutes, seconds and frames.");
                    ui.monospace(format!("{} / {}", self.current_frame, max_frame))
                        .tip("The current frame and the last one, counted from 0.");

                    ui.separator();
                    let cached = self.preview_cache.frames.len();
                    let used_mib = self.preview_cache.bytes as f64 / (1024.0 * 1024.0);
                    let budget_mib = PRERENDER_BUDGET / (1024 * 1024);
                    if self.pre_render_remaining.is_some() {
                        if ui.button("Stop Pre-render")
                            .tip("Stop preparing frames. Those already done stay ready to play.")
                            .clicked()
                        {
                            self.stop_pre_render();
                        }
                    } else {
                        let enabled = !self.is_playing && cached < total && !self.pre_render_full;
                        let tip = if self.is_playing {
                            "Pause the preview first."
                        } else if self.pre_render_full {
                            "The memory for previews is full. To prepare another part of the clip, clear them, move there and start again."
                        } else if cached == total {
                            "Every frame is ready to play."
                        } else {
                            "Prepare frames ahead of time so the preview plays smoothly. They are shown at a lower resolution, but exports stay full size."
                        };
                        if ui.add_enabled(enabled, egui::Button::new("Pre-render"))
                            .tip(tip)
                            .clicked()
                        {
                            if let Some(sequence) = &self.sequence {
                                let frames = total - cached;
                                let params = self.preview_params();
                                let mut plan = render_plan(&params, sequence, self.current_frame, frames);
                                if let Some((decoded, total, false)) = sequence.extraction_status() {
                                    let remaining = total.saturating_sub(decoded);
                                    let pixels = megapixel_ratio(sequence);
                                    plan.insert(0, PhasePlan::new(Stage::Decoding, remaining, unpack_seconds(pixels)));
                                    self.decode_wait = Some((decoded, Instant::now()));
                                }
                                plan.push(preview_compression_plan(&params, frames));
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
                            .tip(if self.pre_render_full {
                                "Frames ready to play, and the memory they use. The limit has been reached."
                            } else {
                                "Frames ready to play, and the memory they use."
                            });
                        if ui.button("Clear Previews").tip("Free the memory used by prepared frames. You can prepare them again at any time.").clicked() {
                            self.clear_previews();
                            if self.displayed_preview {
                                self.displayed_target = None;
                                self.start_render();
                            }
                        }
                    } else if self.pre_render_remaining.is_some() && self.active_render.is_none() {
                        ui.label("Waiting for source frames").tip("The video is still being unpacked. This starts by itself when it is done.");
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
                    .tip("Click or drag to move through the clip. Green marks the frames that are ready to play smoothly. A blue bracket marks the frames chosen by Trim for loop.");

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

                    // A bracket over the frames "Trim for loop" chose, clear of
                    // the bar so that it stays readable.
                    if let Some(found) = self.loop_trim {
                        let stroke = egui::Stroke::new(2.0_f32, theme::ACCENT);
                        let [from, to] = [found.first, found.last + 1]
                            .map(|frame| bar.left() + frame as f32 * step_width);
                        let y = bar.top() - 3.0;
                        painter.line_segment([egui::pos2(from, y), egui::pos2(to, y)], stroke);
                        for x in [from, to] {
                            painter.line_segment([egui::pos2(x, y - 4.0), egui::pos2(x, bar.top())], stroke);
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

        // The crop is kept: an export has to match what the frame showed.
        if self.show_export_panel || self.show_batch_panel || !self.params.panogif {
            self.end_cropping(Ending::Done);
        }

        // Right Parameter Controls Panel
        let side_panel = egui::SidePanel::right("params_panel")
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
                    if self.batch.show(
                        ui,
                        params,
                        &mut self.export_format,
                        &mut self.export_options,
                        &mut self.export_retain_audio,
                        &mut self.live,
                        blocked,
                    ) {
                        self.show_batch_panel = false;
                    }
                    return;
                }
                if self.cropping.is_some() {
                    let canvas = self.shown_canvas();
                    let source = self.sequence.as_ref().map_or((1, 1), |s| (s.width(), s.height()));
                    let action = self.cropping.as_mut().and_then(|tool| tool.panel(ui, &mut self.params, canvas, source));
                    match action {
                        Some(PanelAction::End(ending)) => self.end_cropping(ending),
                        Some(PanelAction::FindSubject) => self.request_subject_search(),
                        None => {}
                    }
                    return;
                }
                let current = self.pre_render_progress.as_ref().or(self.progress.as_ref());
                if !matches!((&self.shown_job, current), (Some(job), Some(progress)) if Arc::ptr_eq(&job.timing, progress)) {
                    self.shown_job = current.map(TrackedJob::new);
                }
                let timing = current.and_then(|progress| progress.snapshot());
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
                    if let Some(job) = &self.shown_job {
                        show_phase_progress(ui, title, &run, job);
                    }
                    self.live.checkbox(ui);
                    ui.add_space(8.0);
                }
                let cost_line = self.cost_summary();
                egui::ScrollArea::vertical().show(ui, |ui| {
                    let mut changed = false;
                    let mut refold_requested = false;
                    let mut crop_requested = false;

                    // One measured line, at the top, replacing four fabricated
                    // per-stage estimates that were repeated into 41 tooltips.
                    ui.label(
                        egui::RichText::new(&cost_line)
                            .small()
                            .color(theme::INK_MID),
                    )
                    .tip("How long the last few preview frames took to draw. 1000 ms is one second.");
                    ui.add_space(6.0);

                    let purple = theme::STAGE_TRACK;
                    let amber = theme::STAGE_PANO;
                    let blue = theme::STAGE_GEOM;
                    let green = theme::STAGE_RESOLVE;

                    let show_advanced = self.show_advanced;
                    if self.params.panogif {
                        let can_crop = self.shown_canvas().is_some();
                        let asked = panogif_controls(ui, &mut self.params, can_crop, self.panogif_stats);
                        changed |= asked.changed;
                        crop_requested = asked.crop;
                        ui.add_space(6.0);

                        // Real-time Canvas Status & Metrics HUD
                        if let Some(stats) = self.panogif_stats {
                            ui.group(|ui| {
                                ui.label(egui::RichText::new("Live Canvas Diagnostics").strong().color(green))
                                    .tip("Facts about the panorama as it is right now.");
                                ui.label(
                                    egui::RichText::new(format!("Dimensions: {} × {} px", stats.canvas_w, stats.canvas_h))
                                        .strong()
                                )
                                .tip("The size of the whole panorama.");

                                let (w, h) = (stats.area.width(), stats.area.height());
                                if stats.crop == SubjectCrop::NotFound {
                                    ui.colored_label(theme::WARN, "No subject stood out from the scene. Showing the whole panorama.");
                                } else if (w as usize, h as usize) != (stats.canvas_w, stats.canvas_h) {
                                    ui.label(format!("Cropped to {w} × {h} px")).tip("The size of the part that is shown and exported.");
                                }

                                let mb = stats.memory_bytes as f64 / (1024.0 * 1024.0);
                                ui.label(format!("Memory Usage: {:.1} MB / 2,048 MB (2 GB ceiling)", mb))
                                    .tip("Memory used by the panorama. Very large ones are shrunk to stay under the limit.");

                                if (stats.scale - 1.0).abs() > 1e-4 {
                                    ui.label(egui::RichText::new(format!("Scale: {:.1}% (fitted to 2GB budget)", stats.scale * 100.0)).color(amber))
                                        .tip("The panorama was shrunk to fit in memory. 100% would match your clip.");
                                } else {
                                    ui.label("Scale: 100% (1:1 native source pixel scale)")
                                        .tip("The panorama has the same detail as your clip.");
                                }

                                ui.label(format!("Frames {}–{} · Anchor {}", stats.run_lo, stats.run_hi, stats.anchor))
                                    .tip("The frames the panorama is built from. The anchor is the one the others are lined up with.");

                                let proj_label = match stats.projection {
                                    Projection::Cylindrical if stats.wrapped_360 => {
                                        "Cylindrical (360° wrap)"
                                    }
                                    Projection::Cylindrical => "Cylindrical",
                                    Projection::Stacked360 => "Stacked 360°",
                                    Projection::LittlePlanet => "Little Planet",
                                    _ => "Planar",
                                };
                                ui.label(format!("{proj_label} projection"))
                                    .tip("How the scene is laid out.");
                                if let Some(shift) = stats.lens {
                                    ui.label(format!("Lens distortion corrected, corners moved {:+.1}%", shift * 100.0))
                                        .tip("How far the corners of each frame moved from the center. Plus is outward, which undoes a bulge. Minus is inward, which undoes a pinch.");
                                }
                                if stats.missing_pose {
                                    ui.colored_label(theme::WARN, "Tracking lost here. Showing the accumulated background.")
                                        .tip("Restframe could not tell where the camera was pointing in this frame. Another solver may help.");
                                } else if stats.unsupported > 0 {
                                    ui.colored_label(theme::WARN, format!("{} frames lack a reliable camera pose.", stats.unsupported))
                                        .tip("Restframe could not tell where the camera was pointing in these frames, so they are left out. Another solver may help.");
                                }
                                if let Some((error, fraction, sweep)) = stats.tracking {
                                    ui.label(format!("Residual {error:.2} px  ·  {:.0}% inliers  ·  {sweep:.1}° sweep", fraction * 100.0))
                                        .tip("How well the camera was followed. Residual is the typical error, where lower is better. Inliers are the details that agree, where higher is better. Sweep is how far the camera turned.");
                                }
                                let through_str = stats.through.map_or("None".to_string(), |t| format!("Frame {}", t));
                                ui.label(format!("Accumulated Through: {}", through_str))
                                    .tip("The panorama shows everything the camera saw up to this frame.");

                                ui.add_space(2.0);
                                let cov_pct = (stats.coverage * 100.0).clamp(0.0, 100.0);
                                ui.add(egui::ProgressBar::new(stats.coverage as f32).text(format!("Scene Coverage: {:.1}%", cov_pct)))
                                    .tip("How much of the panorama has been filled in so far. The corners often stay empty, so it may never reach 100%.");
                            });
                        }

                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            if ui.button("Re-fold canvas").tip("Build the panorama again from scratch, including following the camera. Try it if the picture looks wrong.").clicked() {
                                refold_requested = true;
                            }
                            if ui
                                .button("Export…")
                                .tip(Tip::new("Save the result. Opens the export settings with animated GIF selected."))
                                .clicked()
                            {
                                // The tooltip used to promise canvas presets and
                                // set none.
                                self.export_format = ExportFormat::Gif;
                                self.open_export(ctx);
                            }
                        });
                    } else {
                        ui.checkbox(&mut self.show_advanced, "Advanced controls")
                            .tip("Show extra settings for fine-tuning. The defaults suit most clips.");
                        // Stages 1 and 2 are set-once-and-forget; 3 and 4 are
                        // the ones you iterate on, so only those start open.
                        // Everything used to render expanded at all times —
                        // about 1,400px of controls in a panel a third that
                        // tall at the minimum window size.
                        stage_section(ui, 1, "Motion tracking", "How Restframe follows the camera, so it knows which part of another frame belongs in each gap.", purple, false, |ui| {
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
                                for (mode, label) in [
                                    (MotionMode::Hybrid, "Hybrid"),
                                    (MotionMode::Estimated, "Estimated"),
                                    (MotionMode::Analytic, "Analytic"),
                                ] {
                                    changed |= ui.radio_value(&mut self.params.motion_mode, mode, label)
                                        .tip(tips::motion_mode(mode)).changed();
                                }
                            });
                        });

                        ui.add_space(4.0);

                        stage_section(ui, 2, "Panorama background", "Many frames combined into one background, which can fill gaps that nearby frames miss.", amber, false, |ui| {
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
                                changed |= slider_row(
                                    ui,
                                    "Span",
                                    "How many frames before and after this one go into the combined background. 0 turns it off.",
                                    egui::Slider::new(&mut self.params.pano_span, 0..=120).suffix(" frames"),
                                );
                                if show_advanced {
                                    changed |= slider_row(
                                        ui,
                                        "Ghost rejection",
                                        "How different a spot may look before it counts as something passing by and is left out. Lower is stricter.",
                                        egui::Slider::new(&mut self.params.ghost_threshold, 0.01..=1.00),
                                    );
                                    changed |= slider_row(
                                        ui,
                                        "First writer",
                                        "What to do when several frames saw the same spot. 0 averages them, which hides noise. 1 keeps a single one, which is sharper but can keep a passing object.",
                                        egui::Slider::new(&mut self.params.pano_first_writer, 0.0..=1.0),
                                    );
                                }
                            });
                        });

                        stage_section(ui, 3, "Geometry and search", "Rotate, resize or move the picture, and choose how far to look for what is missing.", blue, true, |ui| {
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
                                .tip("Whether Restframe moves the picture, or another program already did.");
                            ui.horizontal(|ui| {
                                changed |= ui
                                    .radio_value(&mut self.params.transform_mode, TransformMode::ApplyHere, "Apply Rotation Here")
                                    .tip("Rotate, resize and move the picture with the controls below. Restframe fills the gaps this leaves.")
                                    .changed();
                                changed |= ui
                                    .radio_value(&mut self.params.transform_mode, TransformMode::PreTransformed, "Pre-Transformed")
                                    .tip("Choose this if another program already rotated or stabilized your clip. Restframe finds the black or see-through edges and fills them.")
                                    .changed();
                            });

                            if self.params.transform_mode == TransformMode::ApplyHere {
                                param_grid(ui, "stage3_geom", |ui| {
                                    let tip = Tip::new("Turn the picture. Above 0 turns it clockwise. This leaves empty corners, which Restframe fills.")
                                        .picture(Picture::Rotation);
                                    param_row(ui, "Rotation", tip.clone(), |ui| {
                                        ui.horizontal(|ui| {
                                            changed |= ui
                                                .add(
                                                    egui::Slider::new(&mut self.params.rotation_degrees, -180.0..=180.0)
                                                        .suffix("°")
                                                        .step_by(0.1),
                                                )
                                                .tip(tip)
                                                .changed();
                                            for (angle, label, tip) in [
                                                (-90.0, "-90", "A quarter turn counter-clockwise."),
                                                (0.0, "0", "Back to level."),
                                                (90.0, "+90", "A quarter turn clockwise."),
                                                (180.0, "180", "Upside down."),
                                            ] {
                                                if ui.small_button(label).tip(tip).clicked() {
                                                    self.params.rotation_degrees = angle;
                                                    changed = true;
                                                }
                                            }
                                        });
                                    });

                                    let tip = Tip::new("Resize the picture. Below 1 shrinks it, which leaves a gap all around for Restframe to fill. Above 1 zooms in.")
                                        .picture(Picture::Scale);
                                    param_row(ui, "Scale", tip.clone(), |ui| {
                                        ui.horizontal(|ui| {
                                            changed |= ui
                                                .add(egui::Slider::new(&mut self.params.scale, 0.5..=2.0))
                                                .tip(tip)
                                                .changed();
                                            if ui.small_button("1.0").tip("Back to the original size.").clicked() {
                                                self.params.scale = 1.0;
                                                changed = true;
                                            }
                                        });
                                    });

                                    changed |= slider_row(
                                        ui,
                                        "Pan X",
                                        Tip::new("Move the picture sideways. Above 0 moves it right.").picture(Picture::PanX),
                                        egui::Slider::new(&mut self.params.pan_x, -200.0..=200.0).suffix(" px"),
                                    );
                                    changed |= slider_row(
                                        ui,
                                        "Pan Y",
                                        Tip::new("Move the picture up or down. Above 0 moves it down.").picture(Picture::PanY),
                                        egui::Slider::new(&mut self.params.pan_y, -200.0..=200.0).suffix(" px"),
                                    );
                                });
                            }

                            ui.add_space(6.0);
                            ui.label(egui::RichText::new("Temporal search").strong());
                            param_grid(ui, "stage3_search", |ui| {
                                changed |= slider_row(
                                    ui,
                                    "Window",
                                    Tip::new("How many frames away to look for the missing parts. More can fill bigger gaps, but takes longer.")
                                        .picture(Picture::Reach),
                                    egui::Slider::new(&mut self.params.temporal_window, 0..=32).suffix(" frames"),
                                );
                            });

                            changed |= ui
                                .checkbox(&mut self.params.use_future, "Search forward in time too")
                                .tip(Tip::new("Look at later frames as well as earlier ones. This fills gaps the camera only shows later in the clip.").picture(Picture::SearchAhead))
                                .changed();

                            changed |= ui
                                .checkbox(&mut self.params.match_exposure, "Match exposure")
                                .tip(Tip::new("Match the brightness and color of the filled parts to the current frame. Without it, they can look like darker or lighter strips.").picture(Picture::BorderExposure))
                                .changed();

                            if show_advanced {
                                param_grid(ui, "stage3_adv", |ui| {
                                    param_row(ui, "Tracking model", TRACK_MODEL_TIP, |ui| {
                                        let before = self.params.track_model;
                                        egui::ComboBox::from_id_salt("track_model")
                                            .selected_text(track_model_label(before))
                                            .show_ui(ui, |ui| {
                                                for model in [
                                                    TrackModel::Auto,
                                                    TrackModel::Raw,
                                                    TrackModel::LocalContrast,
                                                    TrackModel::GainBias,
                                                    TrackModel::StaticPrior,
                                                ] {
                                                    ui.selectable_value(&mut self.params.track_model, model, track_model_label(model))
                                                        .tip_beside(tips::track_model(model));
                                                }
                                            })
                                            .response
                                            .tip(TRACK_MODEL_TIP);
                                        changed |= before != self.params.track_model;
                                    });
                                    changed |= slider_row(
                                        ui,
                                        "Decay",
                                        "How quickly frames count for less the further away they are. Lower favors the closest frames and stays sharp. Higher mixes more frames and hides noise.",
                                        egui::Slider::new(&mut self.params.temporal_decay, 0.50..=1.00),
                                    );
                                });
                            }
                        });

                        ui.add_space(4.0);

                        stage_section(ui, 4, "Composite and blend", "How the pieces are put together, and what to do with gaps that nothing can fill.", green, true, |ui| {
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
                                    changed |= slider_row(
                                        ui,
                                        "Nearest wins",
                                        "What to do when several frames saw the same gap. 1 uses the closest one in time, which stays crisp. 0 averages them, which hides noise but smears anything that moved.",
                                        egui::Slider::new(&mut self.params.nearest_priority, 0.0..=1.0),
                                    );
                                }
                                changed |= slider_row(
                                    ui,
                                    "Border source",
                                    "What fills the gaps. 0 uses nearby frames, which is sharper and better when things move. 1 uses the combined background, which is steadier and suits slow shots of still scenes.",
                                    egui::Slider::new(&mut self.params.border_source, 0.0..=1.0),
                                );
                                changed |= slider_row(
                                    ui,
                                    "Feather",
                                    "Softens the joins between pieces taken from different frames, inside the filled area. 0 leaves hard joins. The original picture is not blurred.",
                                    egui::Slider::new(&mut self.params.feather, 0.0..=50.0).suffix(" px"),
                                );
                                param_row(ui, "Fallback", "What to do with gaps that no other frame can fill.", |ui| {
                                    ui.vertical(|ui| {
                                        for (fallback, label, tip) in [
                                            (FallbackFill::Diffuse, "Diffuse", "Spread the surrounding colors into the gap as a soft blur. The least distracting choice for most clips."),
                                            (FallbackFill::Extend, "Extend", "Stretch the edge of the picture outward. Big gaps show streaks."),
                                            (FallbackFill::Mirror, "Mirror", "Reflect the picture at its edge."),
                                            (FallbackFill::Transparent, "Transparent", "Leave the gap empty, so you can fill it in another program. Stays see-through in GIF, WebP, PNG and TIFF exports. Other formats show black."),
                                        ] {
                                            changed |= ui.radio_value(&mut self.params.fallback, fallback, label)
                                                .tip(Tip::new(tip).picture(Picture::Fallback(fallback)))
                                                .changed();
                                        }
                                    });
                                });
                            });
                        });

                        ui.add_space(8.0);
                        if ui
                            .button("Reset parameters")
                            .tip("Set everything in this panel back to its default. Your clip stays open.")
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
                    } else if crop_requested {
                        self.start_cropping();
                    } else if changed {
                        self.request_render();
                    }
                });
            });
        self.point_out_export(ctx, side_panel.response.rect);
        if self.sample.position().is_some() && self.is_playing {
            self.set_playing(false);
        }
        if !self.show_export_panel || !self.sample.enabled || self.export_handle.is_some()
            || self.batch.is_running() || self.sequence.is_none()
        {
            self.sample.clear();
        }

        // Center Viewport Panel
        egui::CentralPanel::default().show(ctx, |ui| {
            let available_size = ui.available_size();
            if available_size.x <= 1.0 || available_size.y <= 1.0 {
                return;
            }

            let (rect, response) = ui.allocate_exact_size(available_size, egui::Sense::click_and_drag());
            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, 0.0, theme::GROUND);

            // Before anything that the mouse could change without being seen.
            if self.show_work(ui, rect.shrink(12.0)) {
                return;
            }

            let crop_canvas = self.shown_canvas().filter(|_| self.cropping.is_some());
            let source_dims = self.sequence.as_ref().map_or((1, 1), |s| (s.width(), s.height()));
            let on_crop = match (&mut self.cropping, crop_canvas, &self.result_texture) {
                (Some(tool), Some(canvas), Some(texture)) => {
                    let image = image_rect(rect, texture.size_vec2(), self.zoom, self.pan);
                    tool.drag(&response, image, &mut self.params, canvas, source_dims)
                }
                _ => false,
            };

            // Primary-drag pans in every mode except the wipe, where it drives
            // the divider instead. Previously only middle and right dragged,
            // so the obvious gesture did nothing.
            let wipe_active = !self.params.panogif && self.view_mode == ViewMode::WipeSplit;
            let pan_with_primary = !wipe_active && !on_crop && response.dragged_by(egui::PointerButton::Primary);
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
                    // By the distance scrolled. A fixed step for every frame made
                    // the speed depend on the refresh rate of the screen.
                    let factor = (scroll_delta / 100.0).exp();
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

            if let Some(tex) = self.sample.frame(ctx) {
                let bounds = image_rect(rect, tex.size_vec2(), self.zoom, self.pan);
                self.fit_basis = Some((bounds.width() / self.zoom, tex.size_vec2().x));
                painter.image(tex.id(), bounds, egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1.0, 1.0)), egui::Color32::WHITE);
                return;
            }
            if let Some(tex) = &self.result_texture {
                let img_w = tex.size_vec2().x;
                let img_h = tex.size_vec2().y;

                let aspect = img_w / img_h.max(1.0);
                let img_rect = image_rect(rect, tex.size_vec2(), self.zoom, self.pan);
                let (draw_w, center) = (img_rect.width(), img_rect.center());
                self.fit_basis = Some((draw_w / self.zoom, img_w));

                if self.params.panogif {
                    // Panogif mode: always render the pure un-panned canvas image
                    painter.image(
                        tex.id(),
                        img_rect,
                        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                        egui::Color32::WHITE,
                    );
                    if let Some((tool, canvas)) = self.cropping.as_ref().zip(crop_canvas) {
                        tool.paint(&painter, img_rect, &self.params, canvas);
                    }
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
                    if ui.button("Fit").tip(Tip::new("Show the whole picture, centered.").keys("F")).clicked() {
                        self.fit_view();
                    }
                    if ui
                        .add_enabled(self.fit_basis.is_some(), egui::Button::new("1:1"))
                        .tip(Tip::new("Show the picture at its actual size, for judging fine detail.").keys("Ctrl+1"))
                        .clicked()
                    {
                        self.zoom_one_to_one();
                    }
                    ui.label(
                        egui::RichText::new(format!("{:.0}%", self.pixel_scale_pct()))
                            .monospace()
                            .color(theme::INK_MID),
                    )
                    .tip("The current zoom. Scroll over the picture to zoom, and drag it to move around.");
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
    fn export_metrics_stay_put_between_frames() {
        use std::time::Duration;
        assert_eq!(export_stage_label(Some(Stage::Rendering)), export_stage_label(Some(Stage::Writing)));
        for width in [556.0, 340.0] {
            let positions = |frame: usize, seconds: u64| {
                let ctx = egui::Context::default();
                let screen_rect = Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(width, 100.0)));
                let output = ctx.run(egui::RawInput { screen_rect, ..Default::default() }, |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| {
                        let estimate = (frame as f64 / 681.0, Duration::from_secs(100 - seconds));
                        export_metrics(ui, 681, frame, Some((frame, frame + 3)), Duration::from_secs(seconds), Some(estimate));
                    });
                });
                output.shapes.iter().filter_map(|clipped| match &clipped.shape {
                    egui::Shape::Text(text) => Some(text.pos),
                    _ => None,
                }).collect::<Vec<_>>()
            };
            let early = positions(9, 5);
            assert_eq!(early.len(), 5);
            assert_eq!(early, positions(124, 61));
        }
    }

    #[test]
    #[cfg(debug_assertions)]
    fn export_preview_updates_with_the_controls() {
        use restframe::engine::export::ExportQuality;
        let ctx = egui::Context::default();
        let mut hover = Hover { app: RestframeGuiApp::new_with_context(&ctx, None), ctx, time: 0.0 };
        hover.app.params.panogif = false;
        hover.app.adopt_sequence(MediaSequence::Demo(ImageSequence::synthetic_demo(192, 108, 10)), 24.0);
        hover.app.open_export(&hover.ctx);
        hover.app.export_format = ExportFormat::JpegSequence;
        let mut raster = crate::raster::Raster::default();
        for (quality, end) in [(ExportQuality::Compact, 9), (ExportQuality::High, 3)] {
            hover.app.export_options.quality = quality;
            hover.app.export_end = end;
            let started = Instant::now();
            let first = hover.frame_of(vec![]);
            raster.update(&first.textures_delta);
            assert!(hover.app.sample.frame(&hover.ctx).is_none());
            loop {
                std::thread::sleep(std::time::Duration::from_millis(20));
                let output = hover.frame_of(vec![]);
                raster.update(&output.textures_delta);
                let status = hover.app.sample.status();
                assert!(started.elapsed().as_secs() < 60 && !status.contains("unavailable"), "{status}");
                if hover.app.sample.frame(&hover.ctx).is_none() { continue; }
                assert!(status.starts_with(&format!("{} frames", end + 1)), "{status}");
                let output = hover.frame_of(vec![]);
                raster.update(&output.textures_delta);
                for field in ["Quality", "Speed", "Max size", "Frame rate", "Silent preview", "Audio saved as a separate WAV"] {
                    assert!(output.shapes.iter().any(|s| matches!(&s.shape, egui::Shape::Text(t) if t.galley.job.text == field)), "{field}");
                }
                if let Some(folder) = std::env::var_os("RESTFRAME_VIEW_DIR") {
                    let shapes = hover.ctx.tessellate(output.shapes, output.pixels_per_point);
                    raster.draw(&shapes, (1360, 1100)).save(PathBuf::from(folder).join(format!("preview-{end}.png"))).unwrap();
                }
                hover.press(egui::Key::End);
                assert_eq!(hover.app.sample.position(), Some((end, end + 1)));
                hover.press(egui::Key::ArrowLeft);
                assert_eq!(hover.app.sample.position(), Some((end - 1, end + 1)));
                break;
            }
        }
        hover.app.show_export_panel = false;
        hover.frame_of(vec![]);
        assert!(hover.app.sample.frame(&hover.ctx).is_none());
    }

    #[test]
    fn opening_export_and_drag_hover_keep_the_editor_visible() {
        let ctx = egui::Context::default();
        let mut app = RestframeGuiApp::new_with_context(&ctx, None);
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

    /// The window with a mouse, for finding out what has a tooltip. egui only
    /// names its widgets in debug builds.
    #[cfg(debug_assertions)]
    struct Hover {
        ctx: egui::Context,
        app: RestframeGuiApp,
        time: f64,
    }

    #[cfg(debug_assertions)]
    impl Hover {
        fn new() -> Self {
            let ctx = egui::Context::default();
            let mut app = RestframeGuiApp::new_with_context(&ctx, None);
            // Without results or progress, nothing moves while it is being hovered.
            app.render_rx = crossbeam_channel::never();
            app.progress = None;
            app.show_advanced = true;
            app.ffmpeg_available = true;
            // Makes egui keep the name of each widget.
            ctx.style_mut(|style| style.debug.show_interactive_widgets = true);
            Self { ctx, app, time: 0.0 }
        }

        fn frame(&mut self, events: Vec<egui::Event>) -> egui::FullOutput {
            // Longer than the delay before a tooltip.
            self.time += 1.0;
            // Tall, so that nothing has to be scrolled to.
            let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1400.0, 2400.0));
            let input = egui::RawInput { screen_rect: Some(screen), time: Some(self.time), events, ..Default::default() };
            self.ctx.clone().run(input, |ctx| self.app.update_editor(ctx, |_| None))
        }

        /// Every control in the window, or in the open menu, with its name.
        fn controls(&self, menu: bool) -> Vec<(egui::WidgetRect, String)> {
            use egui::WidgetType;
            self.ctx.viewport(|viewport| {
                let widgets = &viewport.prev_pass.widgets;
                let mut found = Vec::new();
                for (layer, rects) in widgets.layers() {
                    if (layer.order == egui::Order::Foreground) != menu || layer.order == egui::Order::Tooltip {
                        continue;
                    }
                    for widget in rects.iter().filter(|w| w.sense.interactive() && w.interact_rect.is_positive()) {
                        let Some(info) = widgets.info(widget.id) else { continue };
                        if !matches!(info.typ, WidgetType::Label | WidgetType::Other) {
                            let name = info.label.clone().or(info.current_text_value.clone()).unwrap_or_default();
                            found.push((*widget, format!("{:?} {name:?} {:?}", info.typ, widget.rect)));
                        }
                    }
                }
                found
            })
        }

        /// Whether resting the mouse on a widget brings up a tooltip.
        fn explains(&mut self, widget: &egui::WidgetRect) -> bool {
            self.frame(vec![egui::Event::PointerMoved(egui::pos2(-50.0, -50.0))]);
            let at = widget.interact_rect.center();
            for events in [vec![egui::Event::PointerMoved(at)], vec![], vec![]] {
                self.frame(events);
            }
            self.ctx.memory(|memory| memory.areas().visible_layer_ids().iter()
                .any(|layer| layer.order == egui::Order::Tooltip))
        }

        /// Hover everything, including the options of every menu.
        fn check(&mut self, place: &str) -> usize {
            self.frame(vec![]);
            self.frame(vec![]);
            let controls = self.controls(false);
            for (widget, name) in &controls {
                assert!(self.explains(widget), "{place}: {name} has no tooltip");
            }
            let mut count = controls.len();
            let menus = controls.iter().filter(|(_, name)| name.starts_with("ComboBox"));
            for (menu, name) in menus {
                let popup = menu.id.with("popup");
                self.ctx.memory_mut(|memory| memory.open_popup(popup));
                self.frame(vec![]);
                self.frame(vec![]);
                let options = self.controls(true);
                if menu.enabled {
                    assert!(options.len() > 1, "{place}: {name} did not open");
                }
                for (option, option_name) in &options {
                    assert!(self.explains(option), "{place}: {option_name} in {name} has no tooltip");
                }
                count += options.len();
                self.ctx.memory_mut(|memory| memory.close_popup());
                self.frame(vec![]);
            }
            count
        }
    }

    #[cfg(debug_assertions)]
    impl Hover {
        /// A window that renders, with a short clip open.
        fn working() -> Self {
            let mut hover = Self::new();
            hover.app = RestframeGuiApp::new_with_context(&hover.ctx, None);
            hover.app.params.pano = PanoOptions { solver: TrackSolver::KltRotationBa, canvas: CanvasMode::Medoid, ..PanoOptions::default() };
            hover.app.live.on = false;
            let clip = MediaSequence::Demo(ImageSequence::synthetic_demo(192, 108, 10));
            hover.app.adopt_sequence(clip, 24.0);
            hover.app.seek_to(4);
            hover.settle();
            hover
        }

        fn frame_of(&mut self, events: Vec<egui::Event>) -> egui::FullOutput {
            // Quick enough for a press and a release to be a click.
            self.time += 0.05;
            let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1360.0, 1100.0));
            let input = egui::RawInput { screen_rect: Some(screen), time: Some(self.time), events, ..Default::default() };
            self.ctx.clone().run(input, |ctx| self.app.update_editor(ctx, |_| None))
        }

        /// Until the preview shows what the settings ask for.
        fn settle(&mut self) {
            let started = Instant::now();
            self.frame_of(vec![]);
            while self.app.active_render.is_some() || self.app.displayed_target != Some(self.app.render_target()) {
                // Only for a hang: a small, busy machine needs minutes.
                assert!(started.elapsed().as_secs() < 600, "the preview never arrived");
                std::thread::sleep(std::time::Duration::from_millis(5));
                self.frame_of(vec![]);
            }
            self.frame_of(vec![]);
        }

        fn button(at: egui::Pos2, pressed: bool) -> egui::Event {
            egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() }
        }

        fn click(&mut self, name: &str) {
            self.frame_of(vec![]);
            let found = self.controls(false).into_iter().find(|(_, text)| text.contains(&format!("{name:?}")));
            let at = found.unwrap_or_else(|| panic!("no {name}")).0.interact_rect.center();
            self.frame_of(vec![egui::Event::PointerMoved(at)]);
            self.frame_of(vec![Self::button(at, true)]);
            self.frame_of(vec![Self::button(at, false)]);
        }

        fn drag(&mut self, from: egui::Pos2, to: egui::Pos2) {
            self.frame_of(vec![egui::Event::PointerMoved(from)]);
            self.frame_of(vec![Self::button(from, true)]);
            for part in [0.3, 0.7, 1.0] {
                self.frame_of(vec![egui::Event::PointerMoved(from.lerp(to, part))]);
            }
            self.frame_of(vec![Self::button(to, false)]);
        }

        fn press(&mut self, key: egui::Key) {
            self.frame_of(vec![egui::Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers: Default::default() }]);
        }

        /// The preview picture on the screen.
        fn picture(&mut self) -> egui::Rect {
            let output = self.frame_of(vec![]);
            let id = self.app.result_texture.as_ref().unwrap().id();
            output.shapes.iter().find_map(|clipped| match &clipped.shape {
                egui::Shape::Rect(rect) if rect.fill_texture_id == id => Some(rect.rect),
                egui::Shape::Mesh(mesh) if mesh.texture_id == id => Some(mesh.calc_bounds()),
                _ => None,
            }).expect("a picture")
        }
    }

    #[test]
    #[cfg(debug_assertions)]
    fn a_crop_dragged_on_the_preview_is_what_gets_exported() {
        let mut hover = Hover::working();
        // The whole panorama as it is exported, which fills in over time.
        let plain = hover.app.params;
        let sequence = hover.app.sequence.clone().unwrap();
        let whole = restframe::engine::pipeline::render_frame(4, sequence.as_ref(), &plain, &mut PipelineScratch::default()).unwrap();
        let canvas = (whole.width as usize, whole.height as usize);
        assert_eq!(hover.app.shown_canvas(), Some(canvas));

        hover.click("Crop by hand…");
        hover.settle();
        assert!(hover.app.cropping.is_some());
        // The preview now shows the finished panorama, and the rest is as it was.
        assert_eq!(hover.app.panogif_stats.unwrap().through, Some(9));
        assert_eq!(hover.app.params, plain);
        let picture = hover.picture();
        let at = |x: f32, y: f32| picture.min + picture.size() * egui::vec2(x / canvas.0 as f32, y / canvas.1 as f32);
        let full = |v: usize| v as f32;
        let (w, h) = (full(canvas.0), full(canvas.1));
        hover.drag(at(0.0, 0.0), at(40.0, 20.0));
        hover.drag(at(w, h), at(140.0, 80.0));
        // Inside moves the frame, and outside moves the picture.
        hover.drag(at(90.0, 50.0), at(80.0, 56.0));
        let area = crop_tool::chosen(&hover.app.params, canvas);
        assert_eq!([area.x1, area.y1, area.x2, area.y2], [30, 26, 130, 86]);
        assert_eq!(hover.app.pan, egui::Vec2::ZERO);
        hover.drag(at(10.0, 10.0), at(20.0, 10.0));
        assert!(hover.app.pan.x > 0.0);
        assert_eq!(crop_tool::chosen(&hover.app.params, canvas), area);
        // No frame had to be drawn again for that.
        assert!(hover.app.active_render.is_none());

        // Going straight to the export keeps what the frame shows.
        let folder = std::env::temp_dir().join(format!("restframe-crop-{}", std::process::id()));
        hover.app.show_export_panel = true;
        hover.settle();
        assert!(hover.app.cropping.is_none());
        assert_eq!(hover.app.result_texture.as_ref().unwrap().size(), [100, 60]);
        hover.app.export_dir = folder.clone();
        hover.app.export_filename = "crop".into();
        hover.app.export_format = ExportFormat::PngSequence;
        hover.app.export_retain_audio = false;
        let said = hover.frame_of(vec![]).shapes.iter().any(|clipped| matches!(&clipped.shape,
            egui::Shape::Text(text) if text.galley.job.text.contains("cropped by hand — 100 × 60 px")));
        assert!(said, "the export does not name its size");
        hover.click("Export");
        let timing = Arc::clone(&hover.app.export_handle.as_ref().unwrap().timing);
        let started = Instant::now();
        while hover.app.export_handle.is_some() {
            assert!(started.elapsed().as_secs() < 600, "the export never finished");
            std::thread::sleep(std::time::Duration::from_millis(5));
            hover.frame_of(vec![]);
        }
        assert_eq!(hover.app.export_progress.as_ref().unwrap().error, None);
        assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 10);
        // The preview had already done everything that comes before drawing.
        assert!(timing.snapshot().unwrap().phases.iter().all(|phase| phase.skipped == phase.stage.setup()));
        let written = image::open(folder.join("crop_00004.png")).unwrap().to_rgba8();
        assert_eq!(written.dimensions(), (100, 60));
        for (x, y, pixel) in written.enumerate_pixels() {
            let from = ((y as usize + 26) * canvas.0 + x as usize + 30) * 4;
            assert_eq!(pixel.0, whole.data[from..from + 4], "{x}, {y}");
        }
        std::fs::remove_dir_all(&folder).unwrap();

        // The crop was made for this clip only.
        assert_eq!(hover.app.batch_params().pano.crop, None);
        hover.app.show_export_panel = false;
        let clip = MediaSequence::Demo(ImageSequence::synthetic_demo(192, 108, 6));
        hover.app.adopt_sequence(clip, 24.0);
        assert_eq!(hover.app.params.pano.crop, None);
    }

    #[test]
    #[cfg(debug_assertions)]
    fn asking_for_the_export_panel_points_it_out() {
        let mut hover = Hover::working();
        // How strongly the outline of the panel is lit.
        let lit = |hover: &mut Hover| hover.frame_of(vec![]).shapes.iter().filter_map(|clipped| match &clipped.shape {
            egui::Shape::Rect(rect) if rect.stroke.width == 2.0 && rect.rect.right() > 1350.0 && rect.rect.height() > 500.0 => {
                assert!(rect.rect.left() > 700.0, "more than the panel is lit");
                Some(rect.stroke.color.a())
            }
            _ => None,
        }).max().unwrap_or(0);
        assert_eq!(lit(&mut hover), 0);
        // Asking again, while the panel is there, has to do something too.
        for _ in 0..2 {
            hover.click("Export Panogif Animation / Video...");
            assert!(hover.app.show_export_panel);
            let (first, second) = (lit(&mut hover), lit(&mut hover));
            assert!(first > 150 && second < first && second > 0, "{first}, {second}");
            hover.time += 2.0;
            assert_eq!(lit(&mut hover), 0);
        }
        hover.click("Export Panogif Animation / Video...");
        hover.click("Back to settings");
        assert_eq!(lit(&mut hover), 0);
    }

    #[test]
    #[cfg(debug_assertions)]
    fn a_new_clip_clears_the_export_of_the_last_one() {
        let mut hover = Hover::working();
        let folder = std::env::temp_dir().join(format!("restframe-clear-{}", std::process::id()));
        let clip = || MediaSequence::Demo(ImageSequence::synthetic_demo(192, 108, 6));
        let export = |hover: &mut Hover| {
            hover.app.open_export(&hover.ctx.clone());
            hover.app.export_dir = folder.clone();
            hover.app.export_filename = "first".into();
            hover.app.export_format = ExportFormat::PngSequence;
            hover.app.export_retain_audio = false;
            hover.click("Export");
            assert!(hover.app.export_handle.is_some());
        };
        let finish = |hover: &mut Hover| {
            let started = Instant::now();
            while hover.app.export_handle.is_some() {
                assert!(started.elapsed().as_secs() < 600, "the export never finished");
                std::thread::sleep(std::time::Duration::from_millis(5));
                hover.frame_of(vec![]);
            }
            assert_eq!(hover.app.export_progress.as_ref().unwrap().error, None);
        };
        let says = |hover: &mut Hover, what: &str| hover.frame_of(vec![]).shapes.iter().any(|clipped| matches!(&clipped.shape,
            egui::Shape::Text(text) if text.galley.job.text.starts_with(what)));

        export(&mut hover);
        finish(&mut hover);
        assert!(says(&mut hover, "Exported first"));
        hover.app.adopt_sequence(clip(), 24.0);
        assert!(!hover.app.show_export_panel);
        assert!(!says(&mut hover, "Exported first"));

        // One that still runs is not lost, but makes way for the new clip.
        export(&mut hover);
        hover.app.adopt_sequence(clip(), 24.0);
        assert!(!hover.app.show_export_panel);
        assert!(hover.app.export_handle.as_ref().is_some_and(|handle| !handle.cancel_flag.load(Ordering::Relaxed)));
        assert!(hover.app.export_run.is_some());
        finish(&mut hover);
        assert!(says(&mut hover, "Exported first"));
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    #[cfg(debug_assertions)]
    fn cropping_can_be_cancelled_finished_and_removed() {
        let mut hover = Hover::working();
        hover.app.params.pano.crop_subject = true;
        hover.app.request_render();
        hover.settle();
        let before = hover.app.params;
        let shown = hover.app.panogif_stats.unwrap();
        let canvas = (shown.canvas_w, shown.canvas_h);

        // It starts from the crop to the subject, and goes back to it.
        for key in [egui::Key::Enter, egui::Key::Escape] {
            hover.click("Crop by hand…");
            hover.settle();
            assert!(!hover.app.params.pano.crop_subject);
            assert_eq!(crop_tool::chosen(&hover.app.params, canvas), shown.area);
            hover.press(key);
            hover.settle();
            assert!(hover.app.cropping.is_none());
            assert_eq!(hover.app.panogif_stats.unwrap().area, shown.area);
            if key == egui::Key::Enter {
                assert!(hover.app.params.pano.crop.is_some() || shown.area.width() as usize == canvas.0);
                hover.app.params = before;
                hover.app.request_render();
                hover.settle();
            }
        }
        assert_eq!(hover.app.params, before);

        hover.app.params.pano.crop_subject = false;
        hover.app.params.pano.crop = CropArea::new(restframe::ofx::OfxRectI { x1: 10, y1: 10, x2: 90, y2: 60 }, canvas);
        hover.app.request_render();
        hover.settle();
        assert_eq!(hover.app.result_texture.as_ref().unwrap().size(), [80, 50]);
        // The last choice decides the crop.
        hover.click("Crop to the subject");
        assert_eq!(hover.app.params.pano.crop, None);
        hover.app.params.pano.crop = CropArea::new(restframe::ofx::OfxRectI { x1: 10, y1: 10, x2: 90, y2: 60 }, canvas);
        hover.click("Remove crop");
        assert_eq!(hover.app.params.pano.crop, None);
    }

    #[test]
    #[cfg(debug_assertions)]
    fn every_crop_control_has_a_tooltip() {
        let mut hover = Hover::working();
        // Without a click, after which egui waits with tooltips.
        hover.app.start_cropping();
        hover.settle();
        hover.check("Crop unknown subject");

        // The demo has no subject that stands out.
        let search = |hover: &mut Hover| {
            hover.app.request_subject_search();
            let started = Instant::now();
            while hover.app.cropping.as_ref().is_some_and(|t| matches!(t.subject_state(), crop_tool::SubjectState::Searching)) {
                assert!(started.elapsed().as_secs() < 60, "subject search timed out");
                hover.frame_of(vec![]);
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            hover.app.cropping.as_ref().unwrap().subject_state()
        };
        assert_eq!(search(&mut hover), crop_tool::SubjectState::NotFound);
        hover.check("Crop without a subject");

        let folder = std::env::temp_dir().join(format!("restframe-crop-tips-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        for n in 0..8 {
            image::RgbaImage::from_fn(160, 96, |x, y| {
                let left = 30 + 8 * n;
                if (left..left + 12).contains(&x) && (40..60).contains(&y) {
                    return image::Rgba([230, 20, 20, 255]);
                }
                let l = (50 + (x / 8 * 37 + y / 8 * 53) % 90) as u8;
                image::Rgba([l, l, l, 255])
            }).save(folder.join(format!("{n}.png"))).unwrap();
        }
        let clip = ImageSequence::from_directory(&folder).unwrap();
        hover.app.adopt_sequence(MediaSequence::ImageSeq(clip), 24.0);
        hover.settle();
        hover.app.start_cropping();
        hover.settle();
        let found = search(&mut hover);
        assert!(matches!(found, crop_tool::SubjectState::Found(_)), "{found:?}");
        std::fs::remove_dir_all(&folder).unwrap();
        hover.settle();
        hover.check("Crop with the subject inside");

        let canvas = hover.app.shown_canvas().unwrap();
        hover.app.params.pano.crop = CropArea::new(restframe::ofx::OfxRectI { x1: 10, y1: 10, x2: 50, y2: 50 }, canvas);
        hover.check("Crop that cuts into the subject");
    }

    #[test]
    #[cfg(debug_assertions)]
    fn crop_tool_finds_subject_and_cancels_cleanly() {
        let mut hover = Hover::working();
        let before = hover.app.params;
        // Open via keyboard shortcut `C`
        hover.press(egui::Key::C);
        hover.settle();
        assert!(hover.app.cropping.is_some());
        assert_eq!(hover.app.cropping.as_ref().unwrap().subject_state(), crop_tool::SubjectState::Unknown);

        // Request subject search from crop tool
        hover.click("Find & fit subject");
        let started = Instant::now();
        while hover.app.cropping.as_ref().is_some_and(|t| matches!(t.subject_state(), crop_tool::SubjectState::Searching)) {
            assert!(started.elapsed().as_secs() < 60, "subject search timed out");
            hover.frame_of(vec![]);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(hover.app.panogif_stats.unwrap().subject_searched);
        assert!(!matches!(hover.app.cropping.as_ref().unwrap().subject_state(), crop_tool::SubjectState::Unknown | crop_tool::SubjectState::Searching));

        // Cancelling restores prior crop & room settings
        hover.press(egui::Key::Escape);
        hover.settle();
        assert!(hover.app.cropping.is_none());
        assert_eq!(hover.app.params, before);
    }

    /// Set RESTFRAME_VIEW_DIR to save pictures of the crop tool.
    #[test]
    #[ignore = "saves pictures to look at"]
    #[cfg(debug_assertions)]
    fn shows_the_crop_tool() {
        let folder = PathBuf::from(std::env::var_os("RESTFRAME_VIEW_DIR").expect("RESTFRAME_VIEW_DIR"));
        let ctx = egui::Context::default();
        let mut hover = Hover { app: RestframeGuiApp::new_with_context(&ctx, None), ctx, time: 0.0 };
        let mut raster = crate::raster::Raster::default();
        hover.app.params.pano.solver = TrackSolver::KltRotationBa;
        hover.app.params.pano.canvas = CanvasMode::Medoid;
        hover.app.request_render();
        let mut shoot = |hover: &mut Hover, name: &str, events: Vec<egui::Event>| {
            let started = Instant::now();
            let mut events = Some(events);
            loop {
                let output = hover.frame_of(events.take().unwrap_or_default());
                raster.update(&output.textures_delta);
                let ready = hover.app.active_render.is_none() && hover.app.displayed_target == Some(hover.app.render_target());
                if ready && started.elapsed().as_millis() > 300 {
                    let shapes = hover.ctx.tessellate(output.shapes, output.pixels_per_point);
                    raster.draw(&shapes, (1360, 1100)).save(folder.join(format!("{name}.png"))).unwrap();
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        };
        shoot(&mut hover, "1_before", vec![]);
        hover.app.start_cropping();
        shoot(&mut hover, "2_start", vec![]);
        let canvas = hover.app.shown_canvas().unwrap();
        let (w, h) = (canvas.0 as i32, canvas.1 as i32);
        hover.app.params.pano.crop = CropArea::new(restframe::ofx::OfxRectI { x1: w / 5, y1: h / 6, x2: w * 3 / 4, y2: h * 4 / 5 }, canvas);
        shoot(&mut hover, "3_cropped", vec![]);
        hover.app.end_cropping(Ending::Done);
        shoot(&mut hover, "4_done", vec![]);
    }

    /// Start this with `LOCALAPPDATA` set to an empty folder, and without `ORT_DYLIB_PATH`.
    #[test]
    #[ignore = "downloads the AI models and saves pictures to look at"]
    #[cfg(debug_assertions)]
    fn shows_the_ai_setup() {
        let folder = PathBuf::from(std::env::var_os("RESTFRAME_VIEW_DIR").expect("RESTFRAME_VIEW_DIR"));
        let ctx = egui::Context::default();
        let mut hover = Hover { app: RestframeGuiApp::new_with_context(&ctx, None), ctx, time: 0.0 };
        let mut raster = crate::raster::Raster::default();
        let mut shoot = |hover: &mut Hover, name: &str, ready: &dyn Fn(&RestframeGuiApp) -> bool| {
            let started = Instant::now();
            loop {
                let output = hover.frame_of(vec![]);
                raster.update(&output.textures_delta);
                // A new window needs a few frames to settle.
                if ready(&hover.app) && started.elapsed().as_millis() > 300 {
                    let shapes = hover.ctx.tessellate(output.shapes, output.pixels_per_point);
                    raster.draw(&shapes, (1360, 1100)).save(folder.join(format!("{name}.png"))).unwrap();
                    return;
                }
                assert!(started.elapsed().as_secs() < 300, "{name} never came");
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        };
        assert_eq!(hover.app.params.pano.solver, TrackSolver::AdaptiveBa, "the AI models are already here");
        hover.app.show_settings = true;
        shoot(&mut hover, "1_missing", &|_| true);
        hover.app.show_settings = false;
        hover.app.ai.start_automatically();
        shoot(&mut hover, "2_getting", &|app| matches!(app.ai.row, Row::Getting(done, total) if done > total / 4));
        shoot(&mut hover, "3_used", &|app| {
            app.ai.row == Row::Hidden && app.active_render.is_none() && app.displayed_target == Some(app.render_target())
        });
        assert_eq!(hover.app.params.pano.solver, TrackSolver::AdaptiveBa);
        assert_eq!(hover.app.params.pano.canvas, CanvasMode::Ml);
        hover.app.show_settings = true;
        shoot(&mut hover, "4_installed", &|_| true);
        hover.app.show_settings = false;
        hover.app.ai.row = Row::Ready;
        shoot(&mut hover, "5_offered", &|_| true);
    }

    #[cfg(debug_assertions)]
    fn hover_panogif(solver: TrackSolver) -> usize {
        let mut hover = Hover::new();
        hover.app.params.pano.solver = solver;
        hover.app.params.pano.crop_subject = true;
        hover.app.notice = Some(Notice::warning("Something happened."));
        hover.check("Panogif")
    }

    #[test]
    #[cfg(debug_assertions)]
    fn every_panogif_control_has_a_tooltip() {
        assert!(hover_panogif(TrackSolver::KltRotationBa) > 40);
    }

    #[test]
    #[cfg(debug_assertions)]
    fn every_affine_panogif_control_has_a_tooltip() {
        assert!(hover_panogif(TrackSolver::AffineLk) > 40);
    }

    #[test]
    #[cfg(debug_assertions)]
    fn every_border_fill_control_has_a_tooltip() {
        let mut hover = Hover::new();
        hover.app.params.panogif = false;
        hover.frame(vec![]);
        // Two of the sections start closed.
        for title in ["1  Motion tracking", "2  Panorama background"] {
            let header = hover.controls(false).into_iter().find(|(_, name)| name.contains(title)).expect(title).0;
            let pos = header.interact_rect.center();
            for pressed in [true, false] {
                hover.frame(vec![egui::Event::PointerMoved(pos), egui::Event::PointerButton {
                    pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default(),
                }]);
            }
        }
        assert!(hover.check("Border Fill") > 60);
    }

    #[test]
    #[cfg(debug_assertions)]
    fn every_settings_control_has_a_tooltip() {
        let mut hover = Hover::new();
        hover.app.show_settings = true;
        hover.check("Settings, automatic");
        hover.app.ml_cores = Some(1);
        hover.check("Settings, chosen");
    }

    #[test]
    #[cfg(debug_assertions)]
    fn every_ai_setup_control_has_a_tooltip() {
        let mut hover = Hover::new();
        let plain = hover.check("No AI setup");
        hover.app.ai.row = Row::Getting(34_000_000, 91_000_000);
        assert_eq!(hover.check("Getting AI models"), plain + 1);
        hover.app.ai.row = Row::Ready;
        assert_eq!(hover.check("AI models ready"), plain + 2);
    }

    #[test]
    fn the_ai_replaces_only_what_stood_in_for_it() {
        let mut app = RestframeGuiApp::new_with_context(&egui::Context::default(), None);
        app.stand_in = Some((TrackSolver::KltRotationBa, CanvasMode::Medoid));
        app.params.pano.solver = TrackSolver::DisKeyframeBa;
        app.params.pano.canvas = CanvasMode::Medoid;
        app.ai.row = Row::Ready;
        app.use_ai();
        assert_eq!(app.params.pano.solver, TrackSolver::DisKeyframeBa);
        assert_eq!(app.params.pano.canvas, PanoOptions::recommended().canvas);
        assert!(app.ai.row == Row::Hidden && app.stand_in.is_none());
    }

    #[test]
    #[cfg(debug_assertions)]
    fn every_export_and_batch_control_has_a_tooltip() {
        let folder = std::env::temp_dir().join(format!("restframe-tips-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join("one.mp4"), "").unwrap();

        let mut hover = Hover::new();
        let expand = |hover: &mut Hover, title: &str| {
            hover.frame(vec![]);
            let header = hover.controls(false).into_iter().find(|(_, name)| name.contains(title)).expect(title).0;
            let pos = header.interact_rect.center();
            for pressed in [true, false] {
                hover.frame(vec![egui::Event::PointerMoved(pos), egui::Event::PointerButton {
                    pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default(),
                }]);
            }
            hover.frame(vec![]);
        };
        hover.app.show_export_panel = true;
        hover.check("Export");
        expand(&mut hover, "Output options");
        hover.check("Export options");
        hover.app.show_export_panel = false;
        hover.app.export_progress = Some(ExportProgress {
            current: 1, total: 1, fps: 0.0, is_complete: true, error: None,
        });
        hover.app.open_batch();
        // Empty, then with a video in it.
        hover.check("Batch");
        expand(&mut hover, "Output options");
        hover.check("Batch options");
        hover.app.batch.add(std::slice::from_ref(&folder));
        hover.check("Batch with video");
        let timing = Arc::new(Progress::new(vec![PhasePlan::new(Stage::Decoding, 10, 0.1)]));
        hover.app.batch.set_running_for_test(folder.join("one.mp4"), Some(timing));
        hover.check("Batch running");
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn batch_work_is_shown_in_the_main_pane() {
        use restframe::viewer::{Grey, Scene, FOOTAGE};

        let ctx = egui::Context::default();
        let mut app = RestframeGuiApp::new_with_context(&ctx, None);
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
        app.live = LiveView { on: true, large: false };
        app.open_batch();

        let run_frame = |app: &mut RestframeGuiApp| {
            let output = ctx.run(
                egui::RawInput { screen_rect: Some(screen), ..Default::default() },
                |ctx| app.update_editor(ctx, |_| None),
            );
            let preview_drawn = ctx.tessellate(output.shapes.clone(), output.pixels_per_point).iter()
                .any(|shape| matches!(&shape.primitive, egui::epaint::Primitive::Mesh(mesh) if mesh.texture_id == preview_id));
            let texts: Vec<(String, egui::Rect)> = output.shapes.iter().filter_map(|clipped| match &clipped.shape {
                egui::Shape::Text(text) => Some((text.galley.job.text.clone(), text.visual_bounding_rect())),
                _ => None,
            }).collect();
            (preview_drawn, texts)
        };
        let main_pane_right = size.x - 320.0;

        // While measuring videos (no job timing yet).
        app.batch.set_running_for_test(PathBuf::from("clip.mp4"), None);
        let (preview_drawn, texts) = run_frame(&mut app);
        assert!(!preview_drawn, "preview should be replaced by batch status in main pane");
        assert!(texts.iter().any(|(t, r)| t == "Measuring the videos" && r.center().x < main_pane_right),
            "expected 'Measuring the videos' in main pane, got {texts:?}");
        assert!(!texts.iter().any(|(t, _)| t == "Enlarge"),
            "batch panel should not show Enlarge toggle");

        // Job started, before the first picture is offered.
        let timing = Arc::new(Progress::new(vec![PhasePlan::new(Stage::Decoding, 10, 0.1)]));
        timing.enter(Stage::Decoding);
        app.batch.set_running_for_test(PathBuf::from("clip.mp4"), Some(Arc::clone(&timing)));
        let (preview_drawn, texts) = run_frame(&mut app);
        assert!(!preview_drawn, "preview should be replaced while waiting for first batch picture");
        assert!(timing.viewer().watched(), "batch viewer should be marked watched");
        assert!(texts.iter().any(|(t, r)| t == "clip.mp4" && r.center().x < main_pane_right),
            "expected current filename in main pane, got {texts:?}");
        assert!(texts.iter().any(|(t, r)| t == "Unpacking the video" && r.center().x < main_pane_right),
            "expected 'Unpacking the video' in main pane, got {texts:?}");

        // First picture arrives.
        timing.viewer().set_clip(10);
        timing.viewer().insist(Stage::Decoding, FOOTAGE, || {
            Some(Scene::Frame { image: Grey { width: 32, height: 18, luma: vec![128; 32 * 18] }, frame: 0 })
        });
        let (preview_drawn, texts) = run_frame(&mut app);
        assert!(!preview_drawn, "preview should be replaced by batch picture");
        assert!(texts.iter().any(|(t, r)| t.starts_with("Unpacking frame") && r.center().x < main_pane_right),
            "expected 'Unpacking frame...' caption in main pane, got {texts:?}");

        // Turning off "Show the work" restores the open clip preview.
        app.live.on = false;
        let (preview_drawn, _) = run_frame(&mut app);
        assert!(preview_drawn, "preview should show when 'Show the work' is off");

        // Closing the Batch panel restores the open clip preview.
        app.live.on = true;
        app.show_batch_panel = false;
        let (preview_drawn, _) = run_frame(&mut app);
        assert!(preview_drawn, "preview should show when the batch panel is closed");
    }

    /// Rest the mouse on each phase of a job and read what comes up.
    #[cfg(debug_assertions)]
    fn check_phase_tooltips(place: &str, stages: &[Stage], start: impl Fn(&mut RestframeGuiApp, Arc<Progress>)) {
        let mut hover = Hover::new();
        let progress = Arc::new(Progress::new(stages.iter().map(|&stage| PhasePlan::new(stage, 100, 0.01)).collect()));
        progress.set(stages[0], 40, 100);
        start(&mut hover.app, progress);
        // Selectable text is a widget of its own, and must not hide the tooltip.
        let text_in = |output: &egui::FullOutput| -> Vec<(String, egui::Rect)> {
            output.shapes.iter().filter_map(|clipped| match &clipped.shape {
                egui::Shape::Text(text) => Some((text.galley.job.text.clone(), text.visual_bounding_rect())),
                _ => None,
            }).collect()
        };
        std::thread::sleep(std::time::Duration::from_millis(300));
        hover.frame(vec![]);
        let shown = text_in(&hover.frame(vec![]));
        let mut read = |at: egui::Pos2| {
            hover.frame(vec![egui::Event::PointerMoved(egui::pos2(-50.0, -50.0))]);
            hover.frame(vec![egui::Event::PointerMoved(at)]);
            hover.frame(vec![]);
            text_in(&hover.frame(vec![])).into_iter().map(|(text, _)| text).collect::<Vec<_>>()
        };
        for &stage in stages {
            let expected = crate::tips::stage_text(stage);
            let name = shown.iter().find(|(text, _)| text == stage.label())
                .unwrap_or_else(|| panic!("{place}: no row for {stage:?} in {shown:?}")).1;
            let line = shown.iter().filter(|(text, rect)| text.contains("ETA") && (rect.center().y - name.center().y).abs() < 6.0)
                .map(|(_, rect)| *rect).next().unwrap_or_else(|| panic!("{place}: no time for {stage:?}"));
            let spots = [
                ("name", name.center()),
                ("time", line.center()),
                ("gap", egui::pos2((name.right() + line.left()) / 2.0, name.center().y)),
                ("bar", egui::pos2(name.center().x, name.bottom() + 9.0)),
            ];
            for (spot, at) in spots {
                let found = read(at);
                assert!(found.iter().any(|text| text == expected), "{place}: the {spot} of {stage:?} shows {found:?}");
            }
        }
    }

    #[test]
    #[cfg(debug_assertions)]
    fn skipped_export_tooltip_explains_preview_reuse() {
        let mut hover = Hover::new();
        let progress = Arc::new(Progress::new(vec![
            PhasePlan::new(Stage::Tracking, 100, 0.01),
            PhasePlan::new(Stage::Rendering, 100, 0.01),
        ]));
        progress.reuse(&[Stage::Tracking]);
        progress.set(Stage::Rendering, 5, 100);
        hover.app.show_export_panel = true;
        hover.app.export_progress = Some(ExportProgress {
            current: 5, total: 100, fps: 0.0, is_complete: false, error: None,
        });
        hover.app.export_run = Some(ExportRun {
            filename: "clip.mp4".into(), folder: PathBuf::new(), total: 100, progress: TrackedJob::new(&progress),
        });
        hover.frame(vec![]);
        let skipped = hover.frame(vec![]).shapes.iter().find_map(|shape| match &shape.shape {
            egui::Shape::Text(text) if text.galley.job.text == "Skipped" => Some(text.visual_bounding_rect().center()),
            _ => None,
        }).expect("skipped tracking step");
        hover.frame(vec![egui::Event::PointerMoved(skipped)]);
        hover.frame(vec![]);
        assert!(hover.frame(vec![]).shapes.iter().any(|shape| matches!(&shape.shape,
            egui::Shape::Text(text) if text.galley.job.text.contains("preview. The export will reuse")
                && text.galley.job.text.contains(crate::tips::stage_text(Stage::Tracking))
        )));
    }

    #[test]
    #[cfg(debug_assertions)]
    fn every_phase_of_a_single_video_is_explained() {
        let setup = [
            Stage::Decoding, Stage::Reading, Stage::Tracking, Stage::Revisits, Stage::Optimizing,
            Stage::Exposure, Stage::Panorama, Stage::Subject,
        ];
        let preview = [&setup[..], &[Stage::Rendering, Stage::Compressing]].concat();
        check_phase_tooltips("Preview", &preview, |app, progress| app.progress = Some(progress));
        check_phase_tooltips("Pre-render", &preview, |app, progress| app.pre_render_progress = Some(progress));
        let export = [&setup[..], &[Stage::Looping, Stage::Rendering, Stage::Writing, Stage::Finalizing]].concat();
        check_phase_tooltips("Export", &export, |app, progress| {
            app.show_export_panel = true;
            app.export_progress = Some(ExportProgress { current: 0, total: 100, fps: 0.0, is_complete: false, error: None });
            app.export_run = Some(ExportRun {
                filename: "clip.mp4".into(), folder: PathBuf::new(), total: 100, progress: TrackedJob::new(&progress),
            });
        });
    }

    #[test]
    fn dropping_several_videos_opens_a_batch_without_the_demo_tilt() {
        let folder = std::env::temp_dir().join(format!("restframe-drop-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let files = ["one.mp4", "two.mov"].map(|name| folder.join(name));
        for file in &files {
            std::fs::write(file, "").unwrap();
        }
        let ctx = egui::Context::default();
        let mut app = RestframeGuiApp::new_with_context(&ctx, None);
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

    /// Draw the window over and over while it works, and return what was said
    /// about the work. Set RESTFRAME_VIEW_DIR to save each new picture, and
    /// RESTFRAME_VIEW_ALL to save all that is drawn.
    fn watch_work(app: &mut RestframeGuiApp, ctx: &egui::Context, raster: &mut crate::raster::Raster, name: &str, busy: impl Fn(&RestframeGuiApp) -> bool) -> Vec<String> {
        let folder = std::env::var_os("RESTFRAME_VIEW_DIR").map(PathBuf::from);
        let mut captions: Vec<String> = Vec::new();
        let (started, mut shots) = (Instant::now(), 0);
        while busy(app) && started.elapsed().as_secs() < 600 {
            let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1360.0, 840.0));
            let input = egui::RawInput {
                screen_rect: Some(screen), time: Some(started.elapsed().as_secs_f64()), ..Default::default()
            };
            let output = ctx.run(input, |ctx| app.update_editor(ctx, |_| None));
            raster.update(&output.textures_delta);
            let mut fresh = std::env::var_os("RESTFRAME_VIEW_ALL").is_some();
            for clipped in &output.shapes {
                if let egui::Shape::Text(text) = &clipped.shape {
                    let text = &text.galley.job.text;
                    if crate::job_view::is_caption(text) && !captions.contains(text) {
                        captions.push(text.clone());
                        fresh = true;
                    }
                }
            }
            if let Some(folder) = folder.as_ref().filter(|_| fresh) {
                let image = raster.draw(&ctx.tessellate(output.shapes, output.pixels_per_point), (1360, 840));
                image.save(folder.join(format!("{name}_{shots:03}_{:05}ms.png", started.elapsed().as_millis()))).unwrap();
                shots += 1;
            }
            std::thread::sleep(std::time::Duration::from_millis(15));
        }
        captions
    }

    /// Needs a video, in RESTFRAME_BENCH_VIDEO. Best in a release build.
    #[test]
    #[ignore = "needs a video"]
    fn shows_the_work_on_a_video() {
        restframe::priority::init_low_priority_rayon_pool();
        let path = PathBuf::from(std::env::var_os("RESTFRAME_BENCH_VIDEO").expect("RESTFRAME_BENCH_VIDEO"));
        let ctx = egui::Context::default();
        // Textures are only sent once, so both parts share this.
        let mut raster = crate::raster::Raster::default();
        let mut app = RestframeGuiApp::new_with_context(&ctx, None);
        app.live = LiveView { on: true, large: std::env::var_os("RESTFRAME_VIEW_LARGE").is_some() };
        if let Some((solver, ..)) = std::env::var("RESTFRAME_BENCH_SOLVER").ok()
            .and_then(|key| SOLVERS.iter().find(|choice| choice.1 == key))
        {
            app.params.pano.solver = *solver;
        }
        app.params.pano.trim_loop = std::env::var_os("RESTFRAME_BENCH_LOOP").is_some();
        app.load_video(&path);
        app.params.panogif = true;
        app.request_render();
        let started = Instant::now();
        let said = watch_work(&mut app, &ctx, &mut raster, "preview", |app| {
            started.elapsed().as_millis() < 500 || app.active_render.is_some() || app.preview_view.is_showing_loop()
        });
        println!("Preview, {:?}:\n  {}", started.elapsed(), said.join("\n  "));

        app.show_export_panel = true;
        let output_dir = std::env::temp_dir().join(format!("restframe-view-{}", std::process::id()));
        std::fs::create_dir_all(&output_dir).unwrap();
        let sequence = app.sequence.clone().unwrap();
        let end_frame = sequence.frame_count() - 1;
        let handle = restframe::engine::export::start_export(sequence, ExportConfig {
            output_dir: output_dir.clone(), filename: "view".into(), format: ExportFormat::Gif, retain_audio: false,
            start_frame: 0, end_frame, params: app.params, options: ExportOptions::default(),
        }).unwrap();
        app.export_run = Some(ExportRun {
            filename: "view.gif".into(), folder: output_dir.clone(), total: end_frame + 1,
            progress: TrackedJob::new(&handle.timing),
        });
        app.export_handle = Some(handle);
        let started = Instant::now();
        let said = watch_work(&mut app, &ctx, &mut raster, "export", |app| app.export_handle.is_some());
        println!("Export, {:?}:\n  {}", started.elapsed(), said.join("\n  "));
        std::fs::remove_dir_all(&output_dir).unwrap();
        // The thread of the preview would outlive the test with the frames.
        let frames = match app.sequence.as_deref() {
            Some(MediaSequence::Video(video)) => video.temp_dir.clone(),
            _ => panic!("the video is not open"),
        };
        eframe::App::on_exit(&mut app, None);
        assert!(!frames.exists(), "{} was left behind", frames.display());
        // A short clip can be written while the chosen loop is still on screen.
        assert!(app.params.pano.trim_loop || said.iter().any(|text| text.starts_with("Drawing frame")));
        assert!(said.iter().any(|text| text == "Finishing the file"));
        if app.params.pano.trim_loop {
            assert!(said.iter().any(|text| text.starts_with("Best loop")));
        }
    }

    /// Like `shows_the_work_on_a_video`, for a batch of one.
    #[test]
    #[ignore = "needs a video"]
    fn shows_the_work_in_a_batch() {
        restframe::priority::init_low_priority_rayon_pool();
        let path = PathBuf::from(std::env::var_os("RESTFRAME_BENCH_VIDEO").expect("RESTFRAME_BENCH_VIDEO"));
        let ctx = egui::Context::default();
        let mut raster = crate::raster::Raster::default();
        let mut app = RestframeGuiApp::new_with_context(&ctx, None);
        app.live = LiveView { on: true, large: false };
        app.params.pano.solver = TrackSolver::KltRotationBa;
        app.open_batch();
        let folder = std::env::temp_dir().join(format!("restframe-view-batch-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        app.batch.start_into(&folder, path, app.params, &ctx);
        let said = watch_work(&mut app, &ctx, &mut raster, "batch", |app| app.batch.is_running());
        println!("Batch:\n  {}", said.join("\n  "));
        std::fs::remove_dir_all(&folder).unwrap();
        for start in ["Unpacking frame", "Following the camera, frame", "Drawing frame"] {
            assert!(said.iter().any(|text| text.starts_with(start)), "never said {start}");
        }
    }

    #[test]
    #[ignore = "manual release-mode timing benchmark"]
    fn benchmark_progress_phases() {
        use restframe::engine::timing::render_plan;
        restframe::priority::init_low_priority_rayon_pool();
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
        let video_path = std::env::var_os("RESTFRAME_BENCH_VIDEO");
        for path in std::iter::once(None).chain(video_path.as_deref().map(Some)) {
            for solver in [TrackSolver::AffineLk, TrackSolver::KltRotationBa, TrackSolver::DisKeyframeBa, TrackSolver::SiftRotationBa] {
                let source = open_source(path);
                let mut params = GuiParams { panogif: true, ..GuiParams::default() };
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
                    setup: Arc::default(),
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
                let output = std::env::temp_dir().join(format!("restframe-eta-bench-{}-{stamp}", std::process::id()));
                std::fs::create_dir(&output).unwrap();
                for format in [ExportFormat::PngSequence, ExportFormat::Mp4H264] {
                    let name = format!("timing-{}", format.extension());
                    let handle = restframe::engine::export::start_export(Arc::clone(&source), ExportConfig {
                        output_dir: output.clone(), filename: name, format, retain_audio: false,
                        start_frame: 0, end_frame: 23, params: GuiParams::default(),
                        options: ExportOptions::default(),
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
        for px in frame.data.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&[25, 70, 145, 100]);
        }
        let preview = PreviewImage::from_framebuffer(&frame, PRERENDER_DIM);
        assert_eq!((preview.width, preview.height), (405, 720));
        let expected = preview.rgba8.clone();
        let original = PreviewImage::from_framebuffer(&frame, PRERENDER_DIM);
        let entry = CompressedPreview::encode(RenderSuccess {
            output: preview,
            original: Some(original),
            panogif_stats: None,
            loop_search: None,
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
