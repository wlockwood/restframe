//! Cropping a finished panorama by hand, with a frame drawn over the picture.
//!
//! Every change goes straight into the settings, so an export always saves what
//! the frame shows. Until it is done, the preview shows the whole panorama.

use eframe::egui;
use restframe::engine::options::CropArea;
use restframe::engine::pipeline::GuiParams;
use restframe::ofx::OfxRectI;

use crate::app::theme;
use crate::tips::{Tip, WithTip};

/// How close to an edge the mouse has to be to take hold of it, in points.
const REACH: f32 = 10.0;

/// Width and height in pixels.
pub type Size = (usize, usize);

/// What a drag moves, across and down: -1 for the left or top edge, 1 for the
/// right or bottom one. Zeros alone stand for the whole frame.
type Grip = (i8, i8);

const GRIPS: [Grip; 8] = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)];

struct Drag {
    grip: Grip,
    from: egui::Pos2,
    area: OfxRectI,
}

pub struct CropTool {
    /// The crops to go back to if it is cancelled: by hand, and to the subject.
    before: (Option<CropArea>, bool),
    drag: Option<Drag>,
}

/// How cropping ended.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Ending {
    Done,
    Cancelled,
}

fn whole((w, h): Size) -> OfxRectI {
    OfxRectI { x1: 0, y1: 0, x2: w as i32, y2: h as i32 }
}

/// The part of a canvas that was chosen by hand, or else all of it.
pub fn chosen(params: &GuiParams, canvas: Size) -> OfxRectI {
    params.pano.crop.map_or_else(|| whole(canvas), |crop| crop.on(canvas))
}

/// `area` after pulling a grip by so many canvas pixels. An edge moves to where
/// the size is even, so that the opposite one can stay put.
fn pulled(area: OfxRectI, grip: Grip, by: (i32, i32), canvas: Size) -> OfxRectI {
    let axis = |lo: i32, hi: i32, edge: i8, by: i32, limit: usize| {
        let limit = limit as i32;
        let least = CropArea::MIN_SIDE.min(limit);
        match edge {
            _ if grip == (0, 0) => {
                let to = (lo + by).clamp(0, limit - (hi - lo));
                (to, to + hi - lo)
            }
            -1 => match (lo + by).clamp(0, (hi - least).max(0)) {
                0 => (0, hi),
                to => (to - (hi - to) % 2, hi),
            },
            1 => match (hi + by).clamp((lo + least).min(limit), limit) {
                to if to == limit => (lo, limit),
                to => (lo, to + (to - lo) % 2),
            },
            _ => (lo, hi),
        }
    };
    let (x1, x2) = axis(area.x1, area.x2, grip.0, by.0, canvas.0);
    let (y1, y2) = axis(area.y1, area.y2, grip.1, by.1, canvas.1);
    OfxRectI { x1, y1, x2, y2 }
}

/// Where `area` of the canvas is on the screen, if `image` shows all of it.
fn on_screen(area: OfxRectI, image: egui::Rect, canvas: Size) -> egui::Rect {
    let scale = image.size() / egui::vec2(canvas.0 as f32, canvas.1 as f32);
    let at = |x: i32, y: i32| image.min + egui::vec2(x as f32, y as f32) * scale;
    egui::Rect::from_min_max(at(area.x1, area.y1), at(area.x2, area.y2))
}

/// What the mouse would take hold of at `pos`.
fn grip_at(frame: egui::Rect, pos: egui::Pos2) -> Option<Grip> {
    if !frame.expand(REACH).contains(pos) {
        return None;
    }
    let edge = |at: f32, lo: f32, hi: f32| {
        let (to_lo, to_hi) = ((at - lo).abs(), (at - hi).abs());
        if to_lo.min(to_hi) > REACH {
            0
        } else if to_lo < to_hi {
            -1
        } else {
            1
        }
    };
    Some((edge(pos.x, frame.left(), frame.right()), edge(pos.y, frame.top(), frame.bottom())))
}

fn cursor(grip: Grip) -> egui::CursorIcon {
    match grip {
        (0, 0) => egui::CursorIcon::Move,
        (0, _) => egui::CursorIcon::ResizeVertical,
        (_, 0) => egui::CursorIcon::ResizeHorizontal,
        (x, y) if x == y => egui::CursorIcon::ResizeNwSe,
        _ => egui::CursorIcon::ResizeNeSw,
    }
}

impl CropTool {
    /// Start from the crop there is, where `shown` is the part of the canvas on
    /// show. A crop to the subject turns into one made by hand.
    pub fn start(params: &mut GuiParams, shown: OfxRectI, canvas: Size) -> Self {
        let before = (params.pano.crop, params.pano.crop_subject);
        if params.pano.follows_subject() {
            params.pano.crop = CropArea::new(shown, canvas);
        }
        params.pano.crop_subject = false;
        Self { before, drag: None }
    }

    pub fn cancel(self, params: &mut GuiParams) {
        (params.pano.crop, params.pano.crop_subject) = self.before;
    }

    /// The settings to draw the preview with meanwhile: the finished panorama,
    /// all of it.
    pub fn preview(mut params: GuiParams) -> GuiParams {
        params.pano.crop = None;
        params.pano.crop_subject = false;
        params.pano.full_canvas = true;
        params.pano.trim_loop = false;
        params
    }

    /// Follow the mouse over the preview. Returns whether it has hold of the
    /// frame, and so should not move the picture.
    pub fn drag(&mut self, response: &egui::Response, image: egui::Rect, params: &mut GuiParams, canvas: Size) -> bool {
        let area = chosen(params, canvas);
        let grip = |pos| {
            grip_at(on_screen(area, image, canvas), pos)
                // A frame around everything has nowhere to go.
                .filter(|&grip| grip != (0, 0) || area != whole(canvas))
        };
        if response.drag_started_by(egui::PointerButton::Primary) {
            let from = response.ctx.input(|input| input.pointer.press_origin());
            self.drag = from.and_then(|from| Some(Drag { grip: grip(from)?, from, area }));
        }
        let held = self.drag.as_ref().map(|drag| drag.grip);
        if let Some(icon) = held.or_else(|| grip(response.hover_pos()?)).map(cursor) {
            response.ctx.set_cursor_icon(icon);
        }
        if let (Some(drag), Some(pos)) = (&self.drag, response.interact_pointer_pos()) {
            let by = (pos - drag.from) * egui::vec2(canvas.0 as f32, canvas.1 as f32) / image.size();
            let area = pulled(drag.area, drag.grip, (by.x.round() as i32, by.y.round() as i32), canvas);
            params.pano.crop = CropArea::new(area, canvas);
        }
        // Also if the button came up where nobody was looking.
        if !response.dragged_by(egui::PointerButton::Primary) {
            self.drag = None;
        }
        held.is_some()
    }

    pub fn paint(&self, painter: &egui::Painter, image: egui::Rect, params: &GuiParams, canvas: Size) {
        let area = chosen(params, canvas);
        let frame = on_screen(area, image, canvas);
        // As one mesh, because the soft edges of separate shapes would show
        // where they meet.
        let mut shade = egui::Mesh::default();
        for outside in [
            egui::Rect::from_min_max(image.min, egui::pos2(image.right(), frame.top())),
            egui::Rect::from_min_max(egui::pos2(image.left(), frame.bottom()), image.max),
            egui::Rect::from_min_max(egui::pos2(image.left(), frame.top()), frame.left_bottom()),
            egui::Rect::from_min_max(frame.right_top(), egui::pos2(image.right(), frame.bottom())),
        ] {
            if outside.is_positive() {
                shade.add_colored_rect(outside, egui::Color32::from_black_alpha(165));
            }
        }
        painter.add(shade);
        if self.drag.is_some() {
            let thin = egui::Stroke::new(1.0_f32, egui::Color32::from_white_alpha(90));
            for part in [1.0 / 3.0, 2.0 / 3.0] {
                painter.vline(frame.left() + frame.width() * part, frame.y_range(), thin);
                painter.hline(frame.x_range(), frame.top() + frame.height() * part, thin);
            }
        }
        painter.rect_stroke(frame, 0.0, egui::Stroke::new(1.5_f32, egui::Color32::WHITE));
        for (x, y) in GRIPS {
            let half = frame.size() / 2.0;
            let at = frame.center() + egui::vec2(half.x * f32::from(x), half.y * f32::from(y));
            let knob = egui::Rect::from_center_size(at, egui::Vec2::splat(9.0));
            painter.rect(knob, 2.0, theme::ACCENT, egui::Stroke::new(1.0_f32, egui::Color32::WHITE));
        }
        if self.drag.is_some() {
            let text = format!("{} × {}", area.width(), area.height());
            let font = egui::FontId::proportional(13.0);
            let text = painter.layout_no_wrap(text, font, theme::INK);
            let at = frame.center() - text.size() / 2.0;
            let chip = egui::Rect::from_min_size(at, text.size()).expand2(egui::vec2(7.0, 4.0));
            painter.rect_filled(chip, 5.0, egui::Color32::from_black_alpha(185));
            painter.galley(at, text, theme::INK);
        }
    }

    /// The side panel. `canvas` is missing until the whole panorama is on show.
    pub fn panel(&self, ui: &mut egui::Ui, params: &mut GuiParams, canvas: Option<Size>) -> Option<Ending> {
        let mut ending = None;
        ui.heading("Crop the panorama");
        ui.separator();
        ui.label("Drag the edges or corners of the frame on the picture. Drag inside it to move it. Outside it, drag to move the picture.");
        ui.add_space(4.0);
        ui.small("The crop stays put for the whole clip. Play it, or move along the timeline, to check that nothing important is cut off.");
        ui.add_space(8.0);
        if let Some(canvas) = canvas {
            let before = chosen(params, canvas);
            let mut area = before;
            egui::Grid::new("crop_numbers").num_columns(2).min_col_width(82.0).spacing([10.0, 7.0]).show(ui, |ui| {
                for (name, tip, across, resize) in [
                    ("Left", "How far the crop starts from the left side of the panorama. Changing it moves the crop.", true, false),
                    ("Top", "How far the crop starts from the top of the panorama. Changing it moves the crop.", false, false),
                    ("Width", "How wide the crop is. Changing it moves the right edge.", true, true),
                    ("Height", "How tall the crop is. Changing it moves the bottom edge.", false, true),
                ] {
                    let (lo, hi, limit) = if across {
                        (area.x1, area.x2, canvas.0 as i32)
                    } else {
                        (area.y1, area.y2, canvas.1 as i32)
                    };
                    let size = hi - lo;
                    let old = if resize { size } else { lo };
                    let range = if resize { CropArea::MIN_SIDE.min(limit - lo)..=limit - lo } else { 0..=limit - size };
                    let mut new = old;
                    ui.label(name).tip(tip);
                    ui.add(egui::DragValue::new(&mut new).range(range).suffix(" px")).tip(tip);
                    ui.end_row();
                    if new != old {
                        let by = if across { (new - old, 0) } else { (0, new - old) };
                        let grip = if !resize { (0, 0) } else if across { (1, 0) } else { (0, 1) };
                        area = pulled(area, grip, by, canvas);
                    }
                }
            });
            if area != before {
                params.pano.crop = CropArea::new(area, canvas);
            }
            ui.add_space(4.0);
            ui.label(format!("Whole panorama: {} × {} px", canvas.0, canvas.1))
                .tip("The size without a crop.");
        } else {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Preparing the whole panorama");
            });
        }
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if ui.button("Done").tip(Tip::new("Keep this crop. Exports save only this part.").keys("Enter")).clicked() {
                ending = Some(Ending::Done);
            }
            if ui.button("Cancel").tip(Tip::new("Go back to the crop from before.").keys("Esc")).clicked() {
                ending = Some(Ending::Cancelled);
            }
            if ui.add_enabled(params.pano.crop.is_some(), egui::Button::new("Whole panorama"))
                .tip_or("Put the frame back around everything.", "The frame is already around everything.")
                .clicked()
            {
                params.pano.crop = None;
            }
        });
        ending
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn area(x1: i32, y1: i32, x2: i32, y2: i32) -> OfxRectI {
        OfxRectI { x1, y1, x2, y2 }
    }

    #[test]
    fn a_pulled_edge_leaves_the_others_alone_and_stays_on_the_canvas() {
        let canvas = (401, 200);
        let start = area(100, 50, 200, 150);
        assert_eq!(pulled(start, (0, 0), (-500, 20), canvas), area(0, 70, 100, 170));
        assert_eq!(pulled(start, (0, 0), (500, 500), canvas), area(301, 100, 401, 200));
        assert_eq!(pulled(start, (-1, 0), (-30, 99), canvas), area(70, 50, 200, 150));
        assert_eq!(pulled(start, (1, 1), (500, 500), canvas), area(100, 50, 401, 200));
        // Edges do not pass each other.
        assert_eq!(pulled(start, (-1, -1), (500, 500), canvas), area(184, 134, 200, 150));
        assert_eq!(pulled(start, (1, 1), (-500, -500), canvas), area(100, 50, 116, 66));
        for by in -120..120 {
            for grip in GRIPS {
                let now = pulled(start, grip, (by, by), canvas);
                let fixed = |edge: i8, lo: (i32, i32), hi: (i32, i32)| (edge < 0 || lo.0 == lo.1) && (edge > 0 || hi.0 == hi.1);
                assert!(fixed(grip.0, (now.x1, start.x1), (now.x2, start.x2)), "{grip:?} by {by}: {now:?}");
                assert!(fixed(grip.1, (now.y1, start.y1), (now.y2, start.y2)), "{grip:?} by {by}: {now:?}");
                // What is exported is exactly what was pulled.
                assert_eq!(CropArea::new(now, canvas).unwrap().on(canvas), now);
                assert!(now.width() % 2 == 0 && now.height() % 2 == 0, "{now:?}");
            }
        }
        let tiny = (10, 6);
        assert_eq!(pulled(whole(tiny), (1, 1), (-9, -9), tiny), whole(tiny));
        assert_eq!(pulled(whole(tiny), (-1, -1), (9, 9), tiny), whole(tiny));
    }

    #[test]
    fn the_nearest_edge_is_taken() {
        let frame = egui::Rect::from_min_max(egui::pos2(100.0, 100.0), egui::pos2(300.0, 200.0));
        for (x, y, grip) in [
            (200.0, 150.0, Some((0, 0))), (97.0, 150.0, Some((-1, 0))), (305.0, 195.0, Some((1, 1))),
            (200.0, 104.0, Some((0, -1))), (80.0, 150.0, None), (95.0, 205.0, Some((-1, 1))),
        ] {
            assert_eq!(grip_at(frame, egui::pos2(x, y)), grip, "{x}, {y}");
        }
        let narrow = egui::Rect::from_min_max(egui::pos2(100.0, 100.0), egui::pos2(106.0, 200.0));
        assert_eq!(grip_at(narrow, egui::pos2(101.0, 150.0)), Some((-1, 0)));
        assert_eq!(grip_at(narrow, egui::pos2(105.0, 150.0)), Some((1, 0)));
    }
}
