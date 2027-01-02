//! Cropping a finished panorama by hand, with a frame drawn over the picture.
//!
//! Every change goes straight into the settings, so an export always saves what
//! the frame shows. Until it is done, the preview shows the whole panorama.
//! Works alongside subject auto-crop: can detect the subject on demand, show
//! where it moves as a dashed guide, snap edges to it, warn when clipped, and
//! expand only the clipped edges with one click.

use eframe::egui;
use restframe::engine::options::CropArea;
use restframe::engine::pipeline::GuiParams;
use restframe::ofx::OfxRectI;
use restframe::panogif::SubjectExtent;

use crate::app::theme;
use crate::tips::{Tip, WithTip};

/// How close to an edge the mouse has to be to take hold of it, in points.
const REACH: f32 = 10.0;
/// Snap distance to subject edges, in screen points.
const SNAP_POINTS: f32 = 8.0;

/// Width and height in pixels.
pub type Size = (usize, usize);

/// What a drag moves, across and down: -1 for the left or top edge, 1 for the
/// right or bottom one. Zeros alone stand for the whole frame.
type Grip = (i8, i8);

const GRIPS: [Grip; 8] = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)];

/// Aspect ratio lock options for cropping.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum AspectRatio {
    #[default]
    Free,
    Source,
    Wide16x9,
    Tall9x16,
    Classic4x3,
    Portrait4x5,
    Square1x1,
}

impl AspectRatio {
    const ALL: [Self; 7] = [
        Self::Free,
        Self::Source,
        Self::Wide16x9,
        Self::Tall9x16,
        Self::Classic4x3,
        Self::Portrait4x5,
        Self::Square1x1,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Free => "Free",
            Self::Source => "Source clip",
            Self::Wide16x9 => "16:9 (Widescreen)",
            Self::Tall9x16 => "9:16 (Vertical)",
            Self::Classic4x3 => "4:3",
            Self::Portrait4x5 => "4:5 (Portrait)",
            Self::Square1x1 => "1:1 (Square)",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Free => "Free",
            Self::Source => "Source",
            Self::Wide16x9 => "16:9",
            Self::Tall9x16 => "9:16",
            Self::Classic4x3 => "4:3",
            Self::Portrait4x5 => "4:5",
            Self::Square1x1 => "1:1",
        }
    }

    fn description(self) -> &'static str {
        match self {
            Self::Free => "Drag any edge freely without keeping a fixed shape.",
            Self::Source => "Match the width-to-height ratio of the original clip.",
            Self::Wide16x9 => "Standard widescreen video for YouTube, TVs and desktop screens.",
            Self::Tall9x16 => "Full-screen vertical video for phones, Reels and Shorts.",
            Self::Classic4x3 => "Classic photo and tablet proportions.",
            Self::Portrait4x5 => "Tall portrait proportions favored by social feeds.",
            Self::Square1x1 => "Equal width and height for feeds and thumbnails.",
        }
    }

    pub fn ratio(self, source: (u32, u32)) -> Option<f64> {
        match self {
            Self::Free => None,
            Self::Source => Some(f64::from(source.0.max(1)) / f64::from(source.1.max(1))),
            Self::Wide16x9 => Some(16.0 / 9.0),
            Self::Tall9x16 => Some(9.0 / 16.0),
            Self::Classic4x3 => Some(4.0 / 3.0),
            Self::Portrait4x5 => Some(4.0 / 5.0),
            Self::Square1x1 => Some(1.0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SubjectState {
    Unknown,
    Searching,
    NotFound,
    Found(SubjectExtent),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PanelAction {
    End(Ending),
    FindSubject,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SnappedGuides {
    left: bool,
    right: bool,
    top: bool,
    bottom: bool,
}

impl SnappedGuides {
    fn any(self) -> bool {
        self.left || self.right || self.top || self.bottom
    }
}

struct Drag {
    grip: Grip,
    from: egui::Pos2,
    area: OfxRectI,
}

pub struct CropTool {
    /// The crops to go back to if it is cancelled: by hand, auto-subject flag, and breathing room.
    before: (Option<CropArea>, bool, f32),
    drag: Option<Drag>,
    aspect: AspectRatio,
    show_subject: bool,
    subject: SubjectState,
    snapped: SnappedGuides,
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

/// Whether `outer` completely contains `inner`.
fn contains_rect(outer: OfxRectI, inner: OfxRectI) -> bool {
    outer.x1 <= inner.x1 && outer.y1 <= inner.y1 && outer.x2 >= inner.x2 && outer.y2 >= inner.y2
}

/// Round a span to even length inside `0..limit`, widening by 1 px when odd.
fn even_span_clamped(lo: i32, hi: i32, limit: i32) -> (i32, i32) {
    let lo = lo.clamp(0, (limit - 1).max(0));
    let hi = hi.clamp(lo + 1, limit.max(lo + 1));
    match (hi - lo) % 2 {
        0 => (lo, hi),
        _ if hi < limit => (lo, hi + 1),
        _ if lo > 0 => (lo - 1, hi),
        _ => (lo, hi),
    }
}

/// Round an axis length down/nearest to an even value within `[least, max_len]`.
fn even_len(desired: f64, least: i32, max_len: i32) -> i32 {
    if max_len < 2 {
        return max_len.max(1);
    }
    let max_even = max_len & !1;
    let min_even = ((least + 1) & !1).clamp(2, max_even);
    let rounded = ((desired.round() as i32 + 1) & !1).clamp(min_even, max_even);
    rounded
}

/// Fit a rectangle with aspect `ratio` centered around `target` inside `canvas`.
/// Encloses `target` when the canvas is large enough to hold it at that aspect.
pub fn fit_aspect_around(target: OfxRectI, ratio: f64, canvas: Size) -> OfxRectI {
    let (cw, ch) = (canvas.0 as i32, canvas.1 as i32);
    let ratio = ratio.max(0.05);
    let tw = f64::from(target.width().max(1));
    let th = f64::from(target.height().max(1));
    let (mut fw, mut fh) = if target == whole(canvas) {
        // Largest box of this ratio inside the canvas.
        let canvas_r = f64::from(cw) / f64::from(ch.max(1));
        if canvas_r >= ratio {
            (f64::from(ch) * ratio, f64::from(ch))
        } else {
            (f64::from(cw), f64::from(cw) / ratio)
        }
    } else if tw / th >= ratio {
        (tw, tw / ratio)
    } else {
        (th * ratio, th)
    };
    if fw > f64::from(cw) {
        fw = f64::from(cw);
        fh = fw / ratio;
    }
    if fh > f64::from(ch) {
        fh = f64::from(ch);
        fw = fh * ratio;
    }
    let w = even_len(fw, CropArea::MIN_SIDE.min(cw), cw);
    let h = even_len(fh, CropArea::MIN_SIDE.min(ch), ch);
    let cx = f64::from(target.x1 + target.x2) * 0.5;
    let cy = f64::from(target.y1 + target.y2) * 0.5;
    let x1 = ((cx - f64::from(w) * 0.5).round() as i32).clamp(0, (cw - w).max(0));
    let y1 = ((cy - f64::from(h) * 0.5).round() as i32).clamp(0, (ch - h).max(0));
    OfxRectI { x1, y1, x2: x1 + w, y2: y1 + h }
}

/// Expand only the edges of `area` needed to enclose `subject_tight`.
/// If `aspect` is locked, fits the union to that ratio centered around it.
pub fn include_subject(
    area: OfxRectI,
    subject_tight: OfxRectI,
    canvas: Size,
    aspect: Option<f64>,
) -> OfxRectI {
    let (cw, ch) = (canvas.0 as i32, canvas.1 as i32);
    let (x1, x2) = even_span_clamped(area.x1.min(subject_tight.x1), area.x2.max(subject_tight.x2), cw);
    let (y1, y2) = even_span_clamped(area.y1.min(subject_tight.y1), area.y2.max(subject_tight.y2), ch);
    let union = OfxRectI { x1, y1, x2, y2 };
    match aspect {
        Some(r) => fit_aspect_around(union, r, canvas),
        None => union,
    }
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

/// Like [`pulled`], but preserves a locked width/height ratio while resizing.
fn pulled_with_aspect(
    area: OfxRectI,
    grip: Grip,
    by: (i32, i32),
    canvas: Size,
    aspect: Option<f64>,
) -> OfxRectI {
    let Some(r) = aspect else {
        return pulled(area, grip, by, canvas);
    };
    if grip == (0, 0) {
        return pulled(area, grip, by, canvas);
    }
    let (cw, ch) = (canvas.0 as i32, canvas.1 as i32);
    let (gx, gy) = grip;
    let r = r.max(0.05);

    // Anchor on the opposite corner/edge.
    let min_w_f = f64::from(CropArea::MIN_SIDE.min(cw));
    let min_h_f = f64::from(CropArea::MIN_SIDE.min(ch));

    // Available space on each axis from the anchor to the canvas border.
    let max_w = if gx < 0 {
        area.x2
    } else if gx > 0 {
        cw - area.x1
    } else {
        cw
    };
    let max_h = if gy < 0 {
        area.y2
    } else if gy > 0 {
        ch - area.y1
    } else {
        ch
    };
    let max_w_clamped = f64::from(max_w).min(f64::from(max_h) * r).max(2.0);
    let min_w_clamped = min_w_f.max(min_h_f * r).min(max_w_clamped);

    let desired_w = match (gx, gy) {
        (_, 0) => f64::from(area.width() + i32::from(gx) * by.0),
        (0, _) => f64::from(area.height() + i32::from(gy) * by.1) * r,
        _ => {
            let dw_x = f64::from(area.width() + i32::from(gx) * by.0);
            let dw_y = f64::from(area.height() + i32::from(gy) * by.1) * r;
            let cur_w = f64::from(area.width());
            if (dw_x - cur_w).abs() >= (dw_y - cur_w).abs() { dw_x } else { dw_y }
        }
    };
    let clamped_w = desired_w.clamp(min_w_clamped, max_w_clamped);
    let w = even_len(clamped_w, CropArea::MIN_SIDE.min(cw), max_w);
    let h = even_len(f64::from(w) / r, CropArea::MIN_SIDE.min(ch), max_h);

    let (x1, x2) = if gx < 0 {
        (area.x2 - w, area.x2)
    } else if gx > 0 {
        (area.x1, area.x1 + w)
    } else {
        let cx = f64::from(area.x1 + area.x2) * 0.5;
        let x1 = ((cx - f64::from(w) * 0.5).round() as i32).clamp(0, (cw - w).max(0));
        (x1, x1 + w)
    };
    let (y1, y2) = if gy < 0 {
        (area.y2 - h, area.y2)
    } else if gy > 0 {
        (area.y1, area.y1 + h)
    } else {
        let cy = f64::from(area.y1 + area.y2) * 0.5;
        let y1 = ((cy - f64::from(h) * 0.5).round() as i32).clamp(0, (ch - h).max(0));
        (y1, y1 + h)
    };
    OfxRectI { x1, y1, x2, y2 }
}

/// Magnetically snap dragged edges to the subject's tight or breathing-room bounds.
fn snap_to_subject(
    mut area: OfxRectI,
    grip: Grip,
    tight: OfxRectI,
    room: OfxRectI,
    threshold: i32,
    canvas: Size,
) -> (OfxRectI, SnappedGuides) {
    let mut guides = SnappedGuides::default();
    if threshold <= 0 {
        return (area, guides);
    }
    let (cw, ch) = (canvas.0 as i32, canvas.1 as i32);
    let nearest = |val: i32, a: i32, b: i32| -> Option<i32> {
        let da = (val - a).abs();
        let db = (val - b).abs();
        if da <= db && da <= threshold {
            Some(a)
        } else if db <= threshold {
            Some(b)
        } else {
            None
        }
    };
    let least_x = CropArea::MIN_SIDE.min(cw);
    let least_y = CropArea::MIN_SIDE.min(ch);

    if grip == (0, 0) {
        let (w, h) = (area.width(), area.height());
        if let Some(target) = nearest(area.x1, tight.x1, room.x1) {
            if target >= 0 && target + w <= cw {
                area.x1 = target;
                area.x2 = target + w;
                guides.left = true;
            }
        } else if let Some(target) = nearest(area.x2, tight.x2, room.x2) {
            if target <= cw && target - w >= 0 {
                area.x2 = target;
                area.x1 = target - w;
                guides.right = true;
            }
        }
        if let Some(target) = nearest(area.y1, tight.y1, room.y1) {
            if target >= 0 && target + h <= ch {
                area.y1 = target;
                area.y2 = target + h;
                guides.top = true;
            }
        } else if let Some(target) = nearest(area.y2, tight.y2, room.y2) {
            if target <= ch && target - h >= 0 {
                area.y2 = target;
                area.y1 = target - h;
                guides.bottom = true;
            }
        }
        return (area, guides);
    }

    if grip.0 < 0 {
        if let Some(target) = nearest(area.x1, tight.x1, room.x1) {
            let candidate = target.clamp(0, (area.x2 - least_x).max(0));
            let snapped = candidate - (area.x2 - candidate) % 2;
            if snapped >= 0 && (area.x2 - snapped) >= least_x {
                area.x1 = snapped;
                guides.left = true;
            }
        }
    } else if grip.0 > 0 {
        if let Some(target) = nearest(area.x2, tight.x2, room.x2) {
            let candidate = target.clamp((area.x1 + least_x).min(cw), cw);
            let snapped = candidate + (candidate - area.x1) % 2;
            if snapped <= cw && (snapped - area.x1) >= least_x {
                area.x2 = snapped;
                guides.right = true;
            }
        }
    }
    if grip.1 < 0 {
        if let Some(target) = nearest(area.y1, tight.y1, room.y1) {
            let candidate = target.clamp(0, (area.y2 - least_y).max(0));
            let snapped = candidate - (area.y2 - candidate) % 2;
            if snapped >= 0 && (area.y2 - snapped) >= least_y {
                area.y1 = snapped;
                guides.top = true;
            }
        }
    } else if grip.1 > 0 {
        if let Some(target) = nearest(area.y2, tight.y2, room.y2) {
            let candidate = target.clamp((area.y1 + least_y).min(ch), ch);
            let snapped = candidate + (candidate - area.y1) % 2;
            if snapped <= ch && (snapped - area.y1) >= least_y {
                area.y2 = snapped;
                guides.bottom = true;
            }
        }
    }
    (area, guides)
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

fn draw_dashed_line(painter: &egui::Painter, from: egui::Pos2, to: egui::Pos2, stroke: egui::Stroke, dash: f32, gap: f32) {
    let delta = to - from;
    let len = delta.length();
    if len <= 0.5 {
        return;
    }
    let dir = delta / len;
    let mut dist = 0.0;
    while dist < len {
        let end = (dist + dash).min(len);
        painter.line_segment([from + dir * dist, from + dir * end], stroke);
        dist = end + gap;
    }
}

fn draw_dashed_rect(painter: &egui::Painter, rect: egui::Rect, stroke: egui::Stroke, dash: f32, gap: f32) {
    draw_dashed_line(painter, rect.left_top(), rect.right_top(), stroke, dash, gap);
    draw_dashed_line(painter, rect.right_top(), rect.right_bottom(), stroke, dash, gap);
    draw_dashed_line(painter, rect.right_bottom(), rect.left_bottom(), stroke, dash, gap);
    draw_dashed_line(painter, rect.left_bottom(), rect.left_top(), stroke, dash, gap);
}

impl CropTool {
    /// Start from the crop there is, where `shown` is the part of the canvas on
    /// show. A crop to the subject turns into one made by hand.
    pub fn start(
        params: &mut GuiParams,
        shown: OfxRectI,
        subject: Option<SubjectExtent>,
        subject_searched: bool,
        canvas: Size,
    ) -> Self {
        let before = (params.pano.crop, params.pano.crop_subject, params.pano.crop_room);
        if params.pano.follows_subject() {
            params.pano.crop = CropArea::new(shown, canvas);
        }
        params.pano.crop_subject = false;
        let subject_state = match (subject, subject_searched) {
            (Some(ext), _) => SubjectState::Found(ext),
            (None, true) => SubjectState::NotFound,
            (None, false) => SubjectState::Unknown,
        };
        Self {
            before,
            drag: None,
            aspect: AspectRatio::Free,
            show_subject: true,
            subject: subject_state,
            snapped: SnappedGuides::default(),
        }
    }

    pub fn cancel(self, params: &mut GuiParams) {
        (params.pano.crop, params.pano.crop_subject, params.pano.crop_room) = self.before;
    }

    /// Update subject status when preview stats arrive, without overwriting an active search.
    pub fn sync_subject(&mut self, subject: Option<SubjectExtent>, searched: bool) {
        if matches!(self.subject, SubjectState::Searching) {
            return;
        }
        match (subject, searched) {
            (Some(ext), _) => self.subject = SubjectState::Found(ext),
            (None, true) => self.subject = SubjectState::NotFound,
            (None, false) => {}
        }
    }

    pub fn begin_subject_search(&mut self) {
        self.subject = SubjectState::Searching;
    }

    pub fn on_subject_found(
        &mut self,
        found: Option<SubjectExtent>,
        params: &mut GuiParams,
        canvas: Option<Size>,
        source: (u32, u32),
    ) {
        self.subject = found.map_or(SubjectState::NotFound, SubjectState::Found);
        if let (Some(ext), Some(canvas)) = (found, canvas) {
            params.pano.crop = self.fit_subject_rect(ext, params.pano.crop_room, canvas, source);
        }
    }

    fn fit_subject_rect(
        &self,
        ext: SubjectExtent,
        room: f32,
        canvas: Size,
        source: (u32, u32),
    ) -> Option<CropArea> {
        let base = ext.crop(room, canvas);
        let rect = match self.aspect.ratio(source) {
            Some(r) => fit_aspect_around(base, r, canvas),
            None => base,
        };
        CropArea::new(rect, canvas)
    }

    #[cfg(test)]
    pub fn subject_state(&self) -> SubjectState {
        self.subject
    }

    #[cfg(test)]
    pub fn set_subject_for_test(&mut self, state: SubjectState) {
        self.subject = state;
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
    pub fn drag(
        &mut self,
        response: &egui::Response,
        image: egui::Rect,
        params: &mut GuiParams,
        canvas: Size,
        source: (u32, u32),
    ) -> bool {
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
        self.snapped = SnappedGuides::default();
        if let (Some(drag), Some(pos)) = (&self.drag, response.interact_pointer_pos()) {
            let by = (pos - drag.from) * egui::vec2(canvas.0 as f32, canvas.1 as f32) / image.size();
            let mut next = pulled_with_aspect(
                drag.area,
                drag.grip,
                (by.x.round() as i32, by.y.round() as i32),
                canvas,
                self.aspect.ratio(source),
            );
            let skip_snap = response.ctx.input(|i| i.modifiers.alt);
            if !skip_snap
                && self.show_subject
                && (self.aspect == AspectRatio::Free || drag.grip == (0, 0))
            {
                if let SubjectState::Found(ext) = self.subject {
                    let threshold = (SNAP_POINTS * canvas.0 as f32 / image.width().max(1.0))
                        .round()
                        .max(1.0) as i32;
                    let tight = ext.tight_bounds(canvas);
                    let room = ext.crop(params.pano.crop_room, canvas);
                    let (snapped, guides) = snap_to_subject(next, drag.grip, tight, room, threshold, canvas);
                    next = snapped;
                    self.snapped = guides;
                }
            }
            params.pano.crop = CropArea::new(next, canvas);
        }
        // Also if the button came up where nobody was looking.
        if !response.dragged_by(egui::PointerButton::Primary) {
            self.drag = None;
            self.snapped = SnappedGuides::default();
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

        // Subject path overlay
        if self.show_subject {
            if let SubjectState::Found(ext) = self.subject {
                let tight = ext.tight_bounds(canvas);
                let subj_rect = on_screen(tight, image, canvas);
                let clipped = !contains_rect(area, tight);
                let color = if clipped {
                    theme::DANGER
                } else {
                    theme::WARN.gamma_multiply(0.9)
                };
                draw_dashed_rect(painter, subj_rect, egui::Stroke::new(1.5_f32, color), 6.0, 4.0);
                let label = if clipped { "Subject clipped" } else { "Subject path" };
                let font = egui::FontId::proportional(11.5);
                let galley = painter.layout_no_wrap(label.to_string(), font, color);
                let pad = egui::vec2(5.0, 2.0);
                let chip_size = galley.size() + pad * 2.0;
                let lx = subj_rect.left().clamp(image.left() + 2.0, (image.right() - chip_size.x - 2.0).max(image.left() + 2.0));
                let ly = (subj_rect.top() - chip_size.y - 3.0).clamp(image.top() + 2.0, (image.bottom() - chip_size.y - 2.0).max(image.top() + 2.0));
                let chip = egui::Rect::from_min_size(egui::pos2(lx, ly), chip_size);
                painter.rect_filled(chip, 3.0, egui::Color32::from_black_alpha(190));
                painter.galley(chip.min + pad, galley, color);
            }
        }

        // Snap guide lines while dragging
        if self.drag.is_some() && self.snapped.any() {
            let guide = egui::Stroke::new(1.0_f32, theme::ACCENT.gamma_multiply(0.85));
            if self.snapped.left {
                painter.vline(frame.left(), image.y_range(), guide);
            }
            if self.snapped.right {
                painter.vline(frame.right(), image.y_range(), guide);
            }
            if self.snapped.top {
                painter.hline(image.x_range(), frame.top(), guide);
            }
            if self.snapped.bottom {
                painter.hline(image.x_range(), frame.bottom(), guide);
            }
        }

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
            let text = if self.aspect == AspectRatio::Free {
                format!("{} × {}", area.width(), area.height())
            } else {
                format!("{} × {} · {}", area.width(), area.height(), self.aspect.short_label())
            };
            let font = egui::FontId::proportional(13.0);
            let text = painter.layout_no_wrap(text, font, theme::INK);
            let at = frame.center() - text.size() / 2.0;
            let chip = egui::Rect::from_min_size(at, text.size()).expand2(egui::vec2(7.0, 4.0));
            painter.rect_filled(chip, 5.0, egui::Color32::from_black_alpha(185));
            painter.galley(at, text, theme::INK);
        }
    }

    /// The side panel. `canvas` is missing until the whole panorama is on show.
    pub fn panel(
        &mut self,
        ui: &mut egui::Ui,
        params: &mut GuiParams,
        canvas: Option<Size>,
        source: (u32, u32),
    ) -> Option<PanelAction> {
        let mut action = None;
        ui.heading("Crop the panorama");
        ui.separator();
        ui.label("Drag the edges or corners of the frame on the picture. Drag inside it to move it. Outside it, drag to move the picture.");
        ui.add_space(4.0);
        ui.small("The crop stays put for the whole clip. Play it, or move along the timeline, to check that nothing important is cut off.");
        ui.add_space(8.0);

        // Subject auto-crop assistant
        ui.group(|ui| {
            ui.set_min_width(ui.available_width());
            ui.label(egui::RichText::new("Subject").strong().color(theme::STAGE_PANO));
            match self.subject {
                SubjectState::Found(ext) => {
                    let area = canvas.map(|c| chosen(params, c));
                    let tight = canvas.map(|c| ext.tight_bounds(c));
                    let clipped = match (area, tight) {
                        (Some(a), Some(t)) => !contains_rect(a, t),
                        _ => false,
                    };
                    if let Some(canvas) = canvas {
                        ui.horizontal(|ui| {
                            let tip = "How much space to leave around the moving subject when fitting the crop. Drag to preview live.";
                            ui.add_sized([92.0, 20.0], egui::Label::new("Breathing room")).tip(tip);
                            let mut percent = params.pano.crop_room * 100.0;
                            if ui
                                .add(egui::Slider::new(&mut percent, 0.0..=300.0).step_by(5.0).suffix("%"))
                                .tip(tip)
                                .changed()
                            {
                                params.pano.crop_room = percent / 100.0;
                                params.pano.crop = self.fit_subject_rect(ext, params.pano.crop_room, canvas, source);
                            }
                        });
                        ui.horizontal(|ui| {
                            if ui
                                .button("Fit to subject")
                                .tip("Set the crop tightly around the subject with the breathing room above, honoring the aspect ratio.")
                                .clicked()
                            {
                                params.pano.crop = self.fit_subject_rect(ext, params.pano.crop_room, canvas, source);
                            }
                            if ui
                                .add_enabled(clipped, egui::Button::new("Include subject"))
                                .tip_or(
                                    "Expand only the edges that cut into the subject's path, keeping the rest of your crop.",
                                    "The entire subject path is already inside your crop.",
                                )
                                .clicked()
                            {
                                if let (Some(a), Some(t)) = (area, tight) {
                                    let expanded = include_subject(a, t, canvas, self.aspect.ratio(source));
                                    params.pano.crop = CropArea::new(expanded, canvas);
                                }
                            }
                        });
                    }
                    if clipped {
                        ui.colored_label(theme::DANGER, "Crop cuts into the subject's path.");
                    }
                    ui.checkbox(&mut self.show_subject, "Show subject guide")
                        .tip("Show where the subject moves across the shot as a dashed guide, and snap dragged edges to it. Hold Alt while dragging to skip snapping.");
                }
                SubjectState::Searching => {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label("Finding where the subject moves…");
                    });
                }
                SubjectState::Unknown => {
                    if ui
                        .add_enabled(canvas.is_some(), egui::Button::new("Find & fit subject"))
                        .tip_or(
                            "Detect where the moving subject goes across the clip, show its guide, and fit the crop around it. Reuses the panorama without re-tracking.",
                            "Wait for the whole panorama to finish loading first.",
                        )
                        .clicked()
                    {
                        action = Some(PanelAction::FindSubject);
                    }
                    ui.small("Reuses the built panorama without repeating tracking.");
                }
                SubjectState::NotFound => {
                    ui.small("No moving subject stood out in this shot. Drag the frame to crop by hand.");
                }
            }
        });

        ui.add_space(6.0);
        if let Some(canvas) = canvas {
            let before = chosen(params, canvas);
            let mut area = before;
            ui.group(|ui| {
                ui.set_min_width(ui.available_width());
                ui.label(egui::RichText::new("Frame").strong().color(theme::ACCENT));
                egui::Grid::new("crop_numbers").num_columns(2).min_col_width(82.0).spacing([10.0, 7.0]).show(ui, |ui| {
                    let aspect_tip = "Lock the crop to a width-to-height ratio while dragging or resizing.";
                    ui.label("Aspect").tip(aspect_tip);
                    let prev_aspect = self.aspect;
                    egui::ComboBox::from_id_salt("crop_aspect")
                        .width(ui.available_width().min(190.0))
                        .selected_text(self.aspect.label())
                        .show_ui(ui, |ui| {
                            for option in AspectRatio::ALL {
                                ui.selectable_value(&mut self.aspect, option, option.label())
                                    .tip_beside(option.description());
                            }
                        })
                        .response
                        .tip(aspect_tip);
                    ui.end_row();

                    if self.aspect != prev_aspect {
                        if let Some(r) = self.aspect.ratio(source) {
                            area = fit_aspect_around(area, r, canvas);
                        }
                    }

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
                            area = pulled_with_aspect(area, grip, by, canvas, self.aspect.ratio(source));
                        }
                    }
                });
                if area != before {
                    params.pano.crop = CropArea::new(area, canvas);
                }
                ui.add_space(4.0);
                let crop_px = (area.width() as u64) * (area.height() as u64);
                let full_px = (canvas.0 as u64) * (canvas.1 as u64);
                let pct = if full_px > 0 { crop_px as f64 * 100.0 / full_px as f64 } else { 100.0 };
                ui.label(format!(
                    "Crop: {} × {} px ({:.0}% of {} × {} px)",
                    area.width(), area.height(), pct, canvas.0, canvas.1,
                ))
                .tip("Output size compared with the whole panorama.");
            });
        } else {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Preparing the whole panorama");
            });
        }

        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if ui.button("Done").tip(Tip::new("Keep this crop. Exports save only this part.").keys("Enter")).clicked() {
                action = Some(PanelAction::End(Ending::Done));
            }
            if ui.button("Cancel").tip(Tip::new("Go back to the crop from before.").keys("Esc")).clicked() {
                action = Some(PanelAction::End(Ending::Cancelled));
            }
            if ui.add_enabled(params.pano.crop.is_some(), egui::Button::new("Whole panorama"))
                .tip_or("Put the frame back around everything.", "The frame is already around everything.")
                .clicked()
            {
                params.pano.crop = None;
            }
        });
        action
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

    #[test]
    fn fit_aspect_encloses_subject_and_stays_in_canvas() {
        let canvas = (640, 360);
        let subj = area(200, 120, 320, 220);
        let sq = fit_aspect_around(subj, 1.0, canvas);
        assert!(contains_rect(sq, subj), "{sq:?} should contain {subj:?}");
        assert!(contains_rect(whole(canvas), sq));
        assert_eq!(sq.width() % 2, 0);
        assert_eq!(sq.height() % 2, 0);
        assert!((f64::from(sq.width()) / f64::from(sq.height()) - 1.0).abs() < 0.05);

        let wide = fit_aspect_around(whole(canvas), 16.0 / 9.0, canvas);
        assert_eq!(wide, whole(canvas));

        let tall = fit_aspect_around(whole(canvas), 9.0 / 16.0, canvas);
        assert!(contains_rect(whole(canvas), tall));
        assert!((f64::from(tall.width()) / f64::from(tall.height()) - 9.0 / 16.0).abs() < 0.05);
    }

    #[test]
    fn include_subject_expands_only_clipped_edges() {
        let canvas = (400, 300);
        let current = area(100, 80, 260, 220);
        let subject = area(60, 100, 240, 260);
        let expanded = include_subject(current, subject, canvas, None);
        // Left and bottom expanded; right and top stayed fixed.
        assert_eq!(expanded, area(60, 80, 260, 260));
        assert!(contains_rect(expanded, subject));

        let locked = include_subject(current, subject, canvas, Some(1.0));
        assert!(contains_rect(locked, subject));
        assert_eq!(locked.width() % 2, 0);
        assert_eq!(locked.height() % 2, 0);
    }

    #[test]
    fn dragging_with_locked_aspect_preserves_ratio_and_even_sides() {
        let canvas = (640, 480);
        let start = area(100, 100, 260, 190); // 160x90 (16:9)
        for grip in GRIPS {
            let moved = pulled_with_aspect(start, grip, (64, 20), canvas, Some(16.0 / 9.0));
            assert!(contains_rect(whole(canvas), moved), "{grip:?}: {moved:?}");
            assert_eq!(moved.width() % 2, 0);
            assert_eq!(moved.height() % 2, 0);
            let ratio = f64::from(moved.width()) / f64::from(moved.height());
            assert!((ratio - 16.0 / 9.0).abs() < 0.06, "{grip:?}: ratio={ratio} {moved:?}");
            assert_eq!(CropArea::new(moved, canvas).unwrap().on(canvas), moved);
        }
    }

    #[test]
    fn magnetic_snap_locks_to_subject_edges_within_threshold() {
        let canvas = (400, 300);
        let tight = area(100, 60, 220, 180);
        let room = area(80, 40, 240, 200);
        let near = area(104, 60, 220, 180);
        let (snapped, guides) = snap_to_subject(near, (-1, 0), tight, room, 6, canvas);
        assert_eq!(snapped.x1, 100);
        assert!(guides.left && !guides.right);

        let far = area(115, 60, 220, 180);
        let (not_snapped, no_guides) = snap_to_subject(far, (-1, 0), tight, room, 6, canvas);
        assert_eq!(not_snapped, far);
        assert!(!no_guides.any());

        // Moving the whole box preserves width/height.
        let moving = area(83, 42, 183, 142);
        let (moved, m_guides) = snap_to_subject(moving, (0, 0), tight, room, 6, canvas);
        assert_eq!(moved, area(80, 40, 180, 140));
        assert!(m_guides.left && m_guides.top);
    }
}
