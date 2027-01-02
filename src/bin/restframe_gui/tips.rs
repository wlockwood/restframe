//! Tooltips, with an example picture where one says more than words.
//!
//! Wording: say what the control does for the picture, in everyday words. Name
//! the jargon only when it is on the label. Keep it to two or three sentences.

use std::borrow::Cow;
use std::sync::Arc;
use std::time::Duration;

use eframe::egui;
use restframe::panogif::{CanvasMode, Diagnostic, LiveCompositeMode, Projection};
use restframe::params::MotionMode;
use restframe::progress::Stage;
use restframe::solver::TrackSolver;
use restframe::tracking::TrackModel;

use crate::app::theme;
use crate::tip_pictures::{Picture, PAIR, SINGLE};

/// Wide enough for either kind of picture.
pub const WIDTH: f32 = SINGLE.0 as f32;
const FRAME_SECONDS: f64 = 0.12;
/// How many frames long an animation rests on its last one.
const REST: usize = 7;

pub const NEEDS_FFMPEG: &str = "Needs FFmpeg, a free video tool. Install it so that it is on your PATH, then restart Restframe.";

/// What a tooltip says and shows.
#[derive(Clone)]
pub struct Tip {
    text: Cow<'static, str>,
    keys: Option<&'static str>,
    needs: Option<&'static str>,
    picture: Option<Picture>,
}

impl Tip {
    pub fn new(text: impl Into<Cow<'static, str>>) -> Self {
        Self { text: text.into(), keys: None, needs: None, picture: None }
    }

    /// Keyboard shortcut.
    pub fn keys(mut self, keys: &'static str) -> Self {
        self.keys = Some(keys);
        self
    }

    /// What has to happen before the control can be used.
    pub fn needs(mut self, needs: &'static str) -> Self {
        self.needs = Some(needs);
        self
    }

    pub fn picture(mut self, picture: Picture) -> Self {
        self.picture = Some(picture);
        self
    }

    fn show(&self, ui: &mut egui::Ui) {
        ui.set_max_width(WIDTH);
        ui.label(self.text.as_ref());
        if let Some(needs) = self.needs {
            ui.label(egui::RichText::new(needs).color(theme::WARN));
        }
        if let Some(keys) = self.keys {
            ui.label(egui::RichText::new(format!("Shortcut: {keys}")).small().color(theme::INK_MID));
        }
        if let Some(picture) = self.picture {
            ui.add_space(2.0);
            show_picture(ui, picture);
        }
    }
}

impl From<&'static str> for Tip {
    fn from(text: &'static str) -> Self {
        Self::new(text)
    }
}

impl From<String> for Tip {
    fn from(text: String) -> Self {
        Self::new(text)
    }
}

pub trait WithTip: Sized {
    /// Explain the widget, also while it is disabled.
    fn tip(self, tip: impl Into<Tip>) -> Self;
    /// Explain the widget, or why it is disabled.
    fn tip_or(self, tip: impl Into<Tip>, disabled: impl Into<Tip>) -> Self;
    /// Explain a menu option. The usual place below it would cover the options
    /// it is being compared with, so this goes beside the menu.
    fn tip_beside(self, tip: impl Into<Tip>) -> Self;
}

impl WithTip for egui::Response {
    fn tip(self, tip: impl Into<Tip>) -> Self {
        let tip = tip.into();
        self.on_hover_ui(|ui| tip.show(ui)).on_disabled_hover_ui(|ui| tip.show(ui))
    }

    fn tip_or(self, tip: impl Into<Tip>, disabled: impl Into<Tip>) -> Self {
        let (tip, disabled) = (tip.into(), disabled.into());
        self.on_hover_ui(|ui| tip.show(ui)).on_disabled_hover_ui(|ui| disabled.show(ui))
    }

    fn tip_beside(self, tip: impl Into<Tip>) -> Self {
        let hovered = if self.enabled() {
            self.hovered()
        } else {
            self.ctx.rect_contains_pointer(self.layer_id, self.rect)
        };
        if hovered {
            let ctx = &self.ctx;
            let margin = ctx.style().spacing.menu_margin.sum().x + 4.0;
            let (gap, width) = (12.0, WIDTH + margin);
            let right = self.rect.right() + gap;
            let x = if right + width <= ctx.screen_rect().right() {
                right
            } else {
                (self.rect.left() - gap - width).max(0.0)
            };
            let tip = tip.into();
            egui::show_tooltip_at(ctx, self.layer_id, self.id, egui::pos2(x, self.rect.top()), |ui| {
                // The left edge is placed for the full width.
                ui.set_min_width(WIDTH);
                tip.show(ui);
            });
        }
        self
    }
}

// ---- Pictures ----

struct Loaded {
    label: Option<&'static str>,
    frames: Vec<egui::TextureHandle>,
}

/// A picture being drawn or ready to show. Kept in egui's memory, so each one
/// is drawn once, when first needed.
#[derive(Clone)]
enum Slot {
    Drawing,
    Ready(Arc<Vec<Loaded>>),
    Failed,
}

fn picture_slot(ctx: &egui::Context, picture: Picture) -> Slot {
    let name = format!("tip {picture:?}");
    let id = egui::Id::new(&name);
    if let Some(slot) = ctx.data(|data| data.get_temp(id)) {
        return slot;
    }
    ctx.data_mut(|data| data.insert_temp(id, Slot::Drawing));
    let worker = {
        let ctx = ctx.clone();
        move || {
            restframe::priority::lower_current_thread_priority();
            let slot = picture.draw().map_or(Slot::Failed, |panels| {
                Slot::Ready(Arc::new(panels.into_iter().map(|panel| Loaded {
                    label: panel.label,
                    frames: panel.frames.iter().map(|frame| {
                        let size = [frame.width() as usize, frame.height() as usize];
                        let image = egui::ColorImage::from_rgba_unmultiplied(size, frame);
                        ctx.load_texture(&name, image, egui::TextureOptions::LINEAR)
                    }).collect(),
                }).collect()))
            });
            ctx.data_mut(|data| data.insert_temp(id, slot));
            ctx.request_repaint();
        }
    };
    if std::thread::Builder::new().name("tooltip picture".into()).spawn(worker).is_err() {
        ctx.data_mut(|data| data.insert_temp(id, Slot::Failed));
        return Slot::Failed;
    }
    Slot::Drawing
}

fn show_picture(ui: &mut egui::Ui, picture: Picture) {
    let slot = picture_slot(ui.ctx(), picture);
    let (count, size) = if picture.is_pair() { (2, PAIR) } else { (1, SINGLE) };
    let size = egui::vec2(size.0 as f32, size.1 as f32);
    // The same space is taken while drawing, so the tooltip does not jump.
    let place = |ui: &mut egui::Ui, label: Option<&str>, texture: Option<&egui::TextureHandle>| {
        ui.vertical(|ui| {
            let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
            match texture {
                Some(texture) => {
                    egui::Image::new((texture.id(), size)).rounding(3.0).paint_at(ui, rect);
                }
                None => {
                    ui.painter().rect_filled(rect, 3.0, theme::SURFACE);
                }
            }
            if count == 2 {
                ui.label(egui::RichText::new(label.unwrap_or(" ")).small().color(theme::INK_MID));
            }
        });
    };
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = SINGLE.0 as f32 - 2.0 * PAIR.0 as f32;
        match slot {
            Slot::Failed => {}
            Slot::Drawing => (0..count).for_each(|_| place(ui, None, None)),
            Slot::Ready(panels) => {
                let step = (ui.input(|input| input.time) / FRAME_SECONDS) as usize;
                for panel in panels.iter() {
                    let last = panel.frames.len().saturating_sub(1);
                    let index = (step % (panel.frames.len() + REST)).min(last);
                    place(ui, panel.label, panel.frames.get(index));
                }
                if panels.iter().any(|panel| panel.frames.len() > 1) {
                    ui.ctx().request_repaint_after(Duration::from_secs_f64(FRAME_SECONDS));
                }
            }
        }
    });
}

// ---- Menu options ----

/// What a phase of the work does, for the progress displays.
pub fn stage_text(stage: Stage) -> &'static str {
    match stage {
        Stage::Decoding => "Unpacks the video into separate pictures in your temp folder, so that any frame can be read right away. They are deleted afterwards.",
        Stage::Reading => "Loads a small gray copy of every frame. That is enough to follow the camera, and much quicker than using the full pictures.",
        Stage::Tracking => "Follows details from frame to frame to work out how the camera moved.",
        Stage::Revisits => "Lines up frames that are further apart, so that small errors do not add up over the shot. Most trackers also look for moments when the camera comes back to the same place.",
        Stage::Optimizing => "Adjusts all the camera positions together until the whole shot fits as well as it can.",
        Stage::Exposure => "Compares the brightness of neighboring frames, so that the panorama does not get lighter and darker patches.",
        Stage::Panorama => "Combines the frames into one still background. The Canvas setting decides how passing people and objects are treated.",
        Stage::Subject => "Finds where the subject goes, to decide which part of the panorama to keep.",
        Stage::Looping => "Compares frames to find the start and end that make the smoothest loop.",
        Stage::Rendering => "Draws each finished picture. In Panogif mode, that is the panorama with the current video frame on top.",
        Stage::Compressing => "Shrinks each finished picture so that more previews fit in memory.",
        Stage::Writing => "Hands each finished picture to the video encoder, or saves it as an image file.",
        Stage::Finalizing => "Waits for the encoder to finish the last frames and close the file.",
    }
}

pub fn solver(solver: TrackSolver) -> Tip {
    match solver {
        TrackSolver::AdaptiveBa => "Uses the best tracker available (AI matching when installed, KLT otherwise) and asks dense flow for a second opinion wherever points cover little of the frame or disagree.",
        TrackSolver::AffineLk => "The original method. Works for gentle, mostly flat movement. Wide pans, fast swings and cuts can break it.",
        TrackSolver::KltRotationBa => "Follows corners and other small details from frame to frame. A good all-round choice.",
        TrackSolver::DisKeyframeBa => "Follows an even grid of small patches instead of only sharp corners. Worth a try when the scene has few clear details.",
        TrackSolver::SiftRotationBa => "Recognizes distinctive details even after a big jump. Worth a try on fast camera moves.",
        TrackSolver::SuperPointLightGlueBa => "Uses AI models to recognize the same details in different frames. The default when the models are installed, and quicker with an NVIDIA graphics card.",
    }.into()
}

pub fn track_model(model: TrackModel) -> Tip {
    match model {
        TrackModel::Auto => "Tries all of these on a few frames of your clip and keeps the one that lines up best.",
        TrackModel::Raw => "Compares brightness as it is. The quickest, and fine when the lighting stays steady.",
        TrackModel::LocalContrast => "Looks at local detail instead of overall brightness. Good when light changes in only part of the picture. Weaker on plain, flat areas.",
        TrackModel::GainBias => "Allows for the whole picture getting brighter or darker between frames. Cannot handle light that changes in only one part.",
        TrackModel::StaticPrior => "Meant to ignore things that move, but it is not finished. For now it works the same as Raw luma.",
    }.into()
}

pub fn motion_mode(mode: MotionMode) -> Tip {
    match mode {
        MotionMode::Hybrid => "Follows the camera through the clip, one frame to the next. The best choice for most footage.",
        MotionMode::Estimated => "Like Hybrid, but Border Fill also compares each borrowed frame directly with the current one, which is slower.",
        MotionMode::Analytic => "Skips tracking and assumes the camera never moved. Only for shots from a tripod.",
    }.into()
}

pub fn projection(projection: Projection) -> Tip {
    match projection {
        Projection::Auto => Tip::new("Picks for you: curved when the camera turns more than 45°, flat otherwise."),
        Projection::Planar => Tip::new("Flat. Keeps straight lines straight, but stretches the sides when the camera turns a long way.")
            .picture(Picture::Projection(projection)),
        Projection::Cylindrical => Tip::new("Curved, like a phone panorama. Keeps sizes natural on wide turns, but straight lines can bend.")
            .picture(Picture::Projection(projection)),
        Projection::Stacked360 => Tip::new("Splits a 360° circle into stacked horizontal rows with a separator bar so the panorama fits nicely on screen.")
            .picture(Picture::Projection(projection)),
        Projection::LittlePlanet => Tip::new("Wraps a 360° pan into a seamless circular planet centered on the ground below the camera.")
            .picture(Picture::Projection(projection)),
    }
}

pub fn canvas(canvas: CanvasMode) -> Tip {
    Tip::new(match canvas {
        CanvasMode::FirstWriter => "Keeps each spot as the camera first saw it. Someone who walks away leaves a frozen copy behind.",
        CanvasMode::Medoid => "Compares each spot across the whole shot and keeps its usual look, so things that pass by disappear. Something that stays put for most of the shot can remain.",
        CanvasMode::MotionMasked => "Finds what moves differently from the background and leaves it out wherever the background can be seen. Works best with a solver ending in BA.",
        CanvasMode::Ml => "An AI model finds people and leaves them out wherever the background behind them can be seen.",
    }).picture(Picture::Canvas(canvas))
}

pub fn background(mode: u8) -> Tip {
    Tip::new(match mode {
        1 => "Dark gray where the camera has not looked.",
        2 => "See-through where the camera has not looked. Kept in GIF, WebP, PNG and TIFF exports. Other formats show black.",
        _ => "Black where the camera has not looked.",
    }).picture(Picture::Background(mode))
}

pub fn live(mode: LiveCompositeMode) -> Tip {
    Tip::new(match mode {
        LiveCompositeMode::FullBox => "The whole current frame, with hard edges. It is tinted here so you can see where it is.",
        LiveCompositeMode::FeatheredBox => "The whole current frame, with edges that fade into the panorama. It is tinted here so you can see where it is.",
        LiveCompositeMode::SubjectCutout => "Only the moving subject, placed over the panorama.",
        LiveCompositeMode::SubjectPlusViewfinder => "The moving subject, plus an outline that shows where the camera is pointing.",
    }).picture(Picture::Live(mode))
}

pub fn overlay(overlay: Diagnostic) -> Tip {
    let text = match overlay {
        Diagnostic::None => return "Show the normal picture.".into(),
        Diagnostic::Tracks => "Marks the details used to follow the camera. Green ones fit its movement. Red ones do not, usually because they moved on their own.",
        Diagnostic::ForegroundMatte => "Shows what counts as the moving subject. White is subject, black is background.",
        Diagnostic::SeamDiff => "Glows where the current frame and the panorama disagree. Outlines around still objects mean they are not lined up. Moving things always glow.",
    };
    Tip::new(text).picture(Picture::Overlay(overlay))
}
