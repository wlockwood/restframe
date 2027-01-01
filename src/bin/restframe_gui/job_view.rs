//! Shows what a job is doing while it runs, from the pictures it offers.
//!
//! Colors mean one thing each: green dots are details that are used, rose
//! crosses are ignored, and warm and cool are the earlier and the later of two
//! frames that are laid over each other.

use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use eframe::egui::{self, pos2, vec2, Color32, Pos2, Rect, Shape, Stroke};
use restframe::panogif::LoopTrim;
use restframe::progress::{Progress, ProgressSnapshot, Stage};
use restframe::viewer::{overlay, Color, Grey, Mark, Painting, Picture, Scene, Solving};

use crate::app::theme;
use crate::tips::WithTip;

const FADE: Duration = Duration::from_millis(150);
const WIPE: Duration = Duration::from_millis(450);
/// The chosen loop is the one thing worth reading after its phase is over.
const LOOP_STAYS: Duration = Duration::from_millis(1200);
/// The tints that `overlay` gives the earlier and the later frame.
const EARLIER: Color32 = Color32::from_rgb(255, 150, 60);
const LATER: Color32 = Color32::from_rgb(70, 150, 255);
/// Narrower than this, there is no room for the path beside the close-up.
const ROOM_FOR_PATH: f32 = 560.0;
/// How much the close-up of a pair magnifies. The caption says so.
pub const CLOSE_UP: f32 = 3.0;
const WHOLE: Rect = Rect { min: Pos2::ZERO, max: pos2(1.0, 1.0) };

/// Whether to show the work, and how large.
#[derive(Clone, Copy)]
pub struct LiveView {
    pub on: bool,
    /// Exports and batches use the preview area instead of a card.
    pub large: bool,
}

impl LiveView {
    /// Returns whether a card should be drawn below the controls.
    pub fn controls(&mut self, ui: &mut egui::Ui) -> bool {
        ui.horizontal(|ui| {
            self.checkbox(ui);
            if self.on {
                ui.checkbox(&mut self.large, "Enlarge")
                    .tip("Show it in the preview area while this panel is open.");
            }
        });
        self.on && !self.large
    }

    pub fn checkbox(&mut self, ui: &mut egui::Ui) {
        ui.checkbox(&mut self.on, "Show the work")
            .tip("Watch each step as it happens. The pictures come from the real work, about eight a second at most.");
    }
}

struct Shown {
    picture: Arc<Picture>,
    texture: Option<egui::TextureHandle>,
    since: Instant,
    change: Change,
}

/// How a picture takes over from the last one.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Change {
    Cut,
    Fade,
    Wipe,
}

#[derive(Default)]
pub struct JobView {
    job: Option<Arc<Progress>>,
    shown: Option<Shown>,
    /// The last picture, while it gives way to the next.
    before: Option<egui::TextureHandle>,
}

fn is_footage(scene: &Scene) -> bool {
    matches!(scene, Scene::Frame { .. } | Scene::Tracked { .. } | Scene::Finished { .. })
}

/// How long a picture stays at the least, though the work has moved on.
fn stays(scene: &Scene) -> Duration {
    match scene {
        Scene::Canvas { state: Painting::Done, .. } => WIPE,
        Scene::Looped { .. } => LOOP_STAYS,
        _ => Duration::ZERO,
    }
}

fn change(from: &Scene, to: &Scene) -> Change {
    match (from, to) {
        (Scene::Canvas { .. }, Scene::Canvas { state: Painting::Done, .. }) => Change::Wipe,
        _ if is_footage(from) && is_footage(to) => Change::Fade,
        // A blend of two comparisons would show edges that are in neither.
        _ => Change::Cut,
    }
}

fn load(ctx: &egui::Context, scene: &Scene) -> Option<egui::TextureHandle> {
    let grey = |image: &Grey| egui::ColorImage::from_gray([image.width, image.height], &image.luma);
    let color = |image: &Color| {
        egui::ColorImage::from_rgba_unmultiplied([image.width, image.height], &image.rgba)
    };
    let image = match scene {
        Scene::Frame { image, .. } | Scene::Tracked { image, .. } => grey(image),
        Scene::Aligned(pair) | Scene::Looped { ends: pair, .. } => {
            color(&overlay(pair, (0.5, 0.5), 1.0, (pair.later.width, pair.later.height)))
        }
        Scene::Solving(solving) => {
            let close = solving.pair.as_ref()?;
            let size = (close.pair.later.width, close.pair.later.height);
            color(&overlay(&close.pair, close.center, CLOSE_UP, size))
        }
        Scene::Canvas { image, .. } => color(image),
        Scene::Finished { image, .. } => color(image),
    };
    Some(ctx.load_texture("job_view", image, egui::TextureOptions::LINEAR))
}

impl JobView {
    /// Take in the latest picture. Nothing is made for a job unless this is
    /// called often. Returns whether there is something to show.
    pub fn follow(&mut self, ctx: &egui::Context, job: &Arc<Progress>) -> bool {
        if !self.job.as_ref().is_some_and(|known| Arc::ptr_eq(known, job)) {
            *self = Self { job: Some(Arc::clone(job)), ..Self::default() };
        }
        let latest = job.viewer().look();
        ctx.request_repaint_after(Duration::from_millis(50));
        let Some(picture) = latest else { return false };
        if let Some(shown) = &self.shown {
            // The work carries on meanwhile.
            if shown.since.elapsed() < stays(&shown.picture.scene) {
                return true;
            }
        }
        let picture = job.viewer().take_news().unwrap_or(picture);
        if self.shown.as_ref().is_some_and(|shown| shown.picture.serial == picture.serial) {
            return true;
        }
        let texture = load(ctx, &picture.scene);
        let last = self.shown.take();
        let change = last.as_ref().map_or(Change::Cut, |last| change(&last.picture.scene, &picture.scene));
        self.before = last.and_then(|last| last.texture);
        self.shown = Some(Shown { picture, texture, since: Instant::now(), change });
        true
    }

    /// Whether the chosen loop has not had its time on screen, for a job that may
    /// be over already.
    pub fn is_showing_loop(&self) -> bool {
        self.job.as_ref().is_some_and(|job| job.viewer().has_news()) || self.shown.as_ref().is_some_and(|shown| {
            matches!(shown.picture.scene, Scene::Looped { .. }) && shown.since.elapsed() < LOOP_STAYS
        })
    }

    /// A small view for a side panel.
    pub fn card(&mut self, ui: &mut egui::Ui, job: &Arc<Progress>) {
        if self.follow(ui.ctx(), job) {
            let width = ui.available_width();
            let size = vec2(width, (width * 0.62 + 64.0).clamp(180.0, 330.0));
            let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
            ui.painter().rect_filled(rect, 5.0, theme::GROUND);
            self.paint(ui, rect.shrink(6.0));
            ui.add_space(4.0);
        }
    }

    pub fn paint(&self, ui: &mut egui::Ui, rect: Rect) {
        let (Some(shown), Some(job)) = (&self.shown, &self.job) else { return };
        let Some(run) = job.snapshot() else { return };
        let picture = &shown.picture;
        let words = describe(picture, &run);

        let text_height = 36.0;
        let (body, text) = rect.split_top_bottom_at_y(rect.bottom() - text_height);
        ui.allocate_new_ui(egui::UiBuilder::new().max_rect(text), |ui| {
            ui.spacing_mut().item_spacing.y = 1.0;
            ui.vertical_centered(|ui| {
                ui.add(egui::Label::new(egui::RichText::new(words.0).color(theme::INK)).truncate());
                ui.add(egui::Label::new(egui::RichText::new(words.1).small().color(theme::INK_MID)).truncate());
            });
        });

        let painter = ui.painter_at(rect);
        let (body, strip) = body.split_top_bottom_at_y(body.bottom() - 18.0);
        let strip = strip.shrink2(vec2(10.0, 4.0));
        let body = body.shrink(2.0);
        match &picture.scene {
            Scene::Frame { frame, .. } => {
                self.image(ui, &painter, body, theme::INK);
                show_position(&painter, strip, picture.clip, &[(*frame, theme::INK_MID)]);
            }
            Scene::Tracked { frame, marks, .. } => {
                // Dimmed, so that the marks stand out.
                let at = self.image(ui, &painter, body, Color32::from_gray(175));
                show_marks(&painter, at, marks);
                show_position(&painter, strip, picture.clip, &[(*frame, theme::INK_MID)]);
            }
            Scene::Aligned(pair) => {
                self.image(ui, &painter, body, Color32::WHITE);
                show_position(&painter, strip, picture.clip, &[(pair.frames.0, EARLIER), (pair.frames.1, LATER)]);
            }
            Scene::Looped { ends, .. } => {
                self.image(ui, &painter, body, Color32::WHITE);
                show_kept(&painter, strip, picture.clip, ends.frames);
                show_position(&painter, strip, picture.clip, &[(ends.frames.0, EARLIER), (ends.frames.1, LATER)]);
            }
            Scene::Solving(solving) => {
                let mut close = body;
                if rect.width() >= ROOM_FOR_PATH || solving.pair.is_none() {
                    let split = if solving.pair.is_some() { 0.55 } else { 0.0 };
                    let (left, right) = body.split_left_right_at_fraction(split);
                    close = left.shrink(3.0);
                    show_path(&painter, right.shrink(8.0), solving);
                }
                if solving.pair.is_some() {
                    self.image(ui, &painter, close, Color32::WHITE);
                }
                show_trend(&painter, strip, solving);
            }
            Scene::Canvas { state, .. } => {
                let at = self.image(ui, &painter, body, Color32::WHITE);
                match state {
                    Painting::Landed { outline, frame } => {
                        let points: Vec<_> = outline.iter().map(|&(x, y)| within(at, (x, y))).collect();
                        painter.add(Shape::closed_line(points.clone(), Stroke::new(4.0_f32, Color32::from_black_alpha(150))));
                        painter.add(Shape::closed_line(points, Stroke::new(1.8_f32, theme::ACCENT)));
                        show_position(&painter, strip, picture.clip, &[(*frame, theme::ACCENT)]);
                    }
                    Painting::Cleaning { done, total } => {
                        let ratio = done.load(Ordering::Relaxed) as f32 / (*total).max(1) as f32;
                        show_bar(&painter, strip, ratio);
                    }
                    Painting::Done => {}
                }
            }
            Scene::Finished { frame, .. } => {
                self.image(ui, &painter, body, Color32::WHITE);
                show_position(&painter, strip, picture.clip, &[(*frame, theme::INK_MID)]);
            }
        }
    }

    /// Draw the picture as large as fits, and return where it went.
    fn image(&self, ui: &egui::Ui, painter: &egui::Painter, room: Rect, tint: Color32) -> Rect {
        let Some((shown, texture)) = self.shown.as_ref().and_then(|s| Some((s, s.texture.as_ref()?))) else {
            return room;
        };
        let size = texture.size_vec2();
        let scale = (room.width() / size.x).min(room.height() / size.y).max(0.0);
        let at = Rect::from_center_size(room.center(), size * scale);
        if matches!(shown.picture.scene, Scene::Canvas { .. } | Scene::Finished { .. }) {
            show_checks(painter, at);
        }
        let age = shown.since.elapsed();
        // A picture of another shape cannot be blended with this one.
        let before = self.before.as_ref().filter(|before| before.size() == texture.size());
        match (before, shown.change) {
            (Some(before), Change::Fade) if age < FADE => {
                painter.image(before.id(), at, WHOLE, tint);
                painter.image(texture.id(), at, WHOLE, tint.gamma_multiply(age.as_secs_f32() / FADE.as_secs_f32()));
            }
            (Some(before), Change::Wipe) if age < WIPE => {
                let t = age.as_secs_f32() / WIPE.as_secs_f32();
                let x = at.left() + at.width() * t;
                for (id, from, to) in [(texture.id(), 0.0, t), (before.id(), t, 1.0)] {
                    let part = Rect::from_x_y_ranges(at.left() + at.width() * from..=at.left() + at.width() * to, at.y_range());
                    painter.image(id, part, Rect::from_x_y_ranges(from..=to, 0.0..=1.0), tint);
                }
                painter.vline(x, at.y_range(), Stroke::new(1.5_f32, theme::INK));
            }
            _ => {
                painter.image(texture.id(), at, WHOLE, tint);
                return at;
            }
        }
        ui.ctx().request_repaint();
        at
    }
}

/// What is happening, and how to read the picture.
fn describe(picture: &Picture, run: &ProgressSnapshot) -> (String, String) {
    let active = run.phases.iter().find(|phase| phase.active);
    let total = active.map_or(0, |phase| phase.total);
    let of = |n: usize, total: usize| if total > 0 { format!("{n} of {total}") } else { n.to_string() };
    let stage = active.map_or(picture.stage, |phase| phase.stage);
    if let Scene::Looped { ends, seam } = &picture.scene {
        let (first, last) = ends.frames;
        let verdict = LoopTrim { first, last, seam: *seam }.verdict();
        return (
            format!("Best loop: frames {first} to {last}, {verdict}"),
            "Orange is the start, blue is the end, gray is a match.".into(),
        );
    }
    let output = |stage| matches!(stage, Stage::Rendering | Stage::Writing | Stage::Compressing);
    // The next phase may not have a picture yet, or never have one.
    if stage != picture.stage && !(output(stage) && output(picture.stage)) {
        return (waiting(stage).into(), String::new());
    }
    match &picture.scene {
        Scene::Frame { frame, .. } => match stage {
            Stage::Reading if active.is_some_and(|phase| phase.done + 1 >= phase.total) => {
                ("Starting the tracker".into(), "This can take a moment the first time.".into())
            }
            Stage::Tracking => (
                format!("Frame {frame} could not be matched to the one before it"),
                "Trying earlier frames instead.".into(),
            ),
            Stage::Revisits => (
                format!("Checking which frames line up with frame {frame}"),
                String::new(),
            ),
            Stage::Decoding => (
                format!("Unpacking frame {}", of(frame + 1, picture.clip)),
                "This is the small gray copy used for tracking.".into(),
            ),
            _ => (
                format!("Reading frame {}", of(frame + 1, picture.clip)),
                "A small gray copy is enough to follow the camera.".into(),
            ),
        },
        Scene::Tracked { frame, marks, .. } => {
            let used = marks.iter().filter(|mark| mark.used).count();
            (
                format!("Following the camera, frame {}", of(frame + 1, picture.clip)),
                format!("{used} green dots are used. {} pink crosses are ignored.", marks.len() - used),
            )
        }
        Scene::Aligned(pair) => {
            let (a, b) = pair.frames;
            let title = if stage == Stage::Revisits {
                let checked = active.map_or(0, |phase| phase.done);
                format!("Frames {a} and {b} line up · checked {}", of(checked, total))
            } else {
                format!("Lining up frames {a} and {b}")
            };
            (title, "Orange is earlier, blue is later, gray is a match.".into())
        }
        Scene::Solving(solving) => {
            let what = if solving.lens { "Adjusting again without lens distortion" } else { "Adjusting the whole path" };
            let title = match solving.step {
                0 => format!("{what}, from a first guess"),
                step => format!("{what}, step {step} of up to {}", solving.steps),
            };
            let detail = solving.pair.as_ref().map_or_else(
                || "Dashed is the first guess. Solid is the path now.".into(),
                |close| format!(
                    "Frames {} and {}, {CLOSE_UP}× closer: {:.1} px off, now {:.1} px",
                    close.pair.frames.0, close.pair.frames.1, close.gap.0, close.gap.1,
                ),
            );
            (title, detail)
        }
        Scene::Canvas { state, .. } => match state {
            Painting::Landed { frame, .. } => (
                format!("Adding frame {}", of(frame + 1, picture.clip)),
                "Each frame fills in the parts that are still missing.".into(),
            ),
            Painting::Cleaning { done, total } => (
                format!("Refining the background, {} strips", of(done.load(Ordering::Relaxed).min(*total), *total)),
                "Comparing views of each spot to leave out what moved.".into(),
            ),
            Painting::Done => ("The finished background".into(), String::new()),
        },
        Scene::Looped { .. } => unreachable!("described above"),
        Scene::Finished { .. } if stage == Stage::Looping && active.is_some_and(|phase| phase.done >= phase.total) => (
            "Choosing the best start and end".into(),
            "Every start is compared with every end.".into(),
        ),
        Scene::Finished { frame, .. } if stage == Stage::Looping => (
            format!("Looking for a loop, frame {}", of(frame + 1, picture.clip)),
            "The start and the end should look alike.".into(),
        ),
        Scene::Finished { frame, .. } => (format!("Drawing frame {frame}"), String::new()),
    }
}

/// For a phase without a picture of its own.
fn waiting(stage: Stage) -> &'static str {
    match stage {
        Stage::Decoding => "Unpacking the video",
        Stage::Reading => "Reading small gray copies of the frames",
        Stage::Tracking => "Following the camera",
        Stage::Revisits => "Checking which other frames line up",
        Stage::Optimizing => "Getting ready to adjust the path",
        Stage::Exposure => "Matching the brightness of the frames",
        Stage::Panorama => "Laying out the panorama",
        Stage::Subject => "Finding the subject",
        Stage::Looping => "Finding the best loop",
        Stage::Rendering => "Drawing the result",
        Stage::Compressing => "Storing previews",
        Stage::Writing => "Writing the result",
        Stage::Finalizing => "Finishing the file",
    }
}

fn within(rect: Rect, (x, y): (f32, f32)) -> Pos2 {
    rect.lerp_inside(vec2(x, y))
}

fn show_checks(painter: &egui::Painter, at: Rect) {
    const SIDE: f32 = 9.0;
    painter.rect_filled(at, 0.0, theme::PANEL);
    let mut mesh = egui::Mesh::default();
    for row in 0..(at.height() / SIDE).ceil() as usize {
        for column in (row % 2..(at.width() / SIDE).ceil() as usize).step_by(2) {
            let corner = at.min + vec2(column as f32, row as f32) * SIDE;
            mesh.add_colored_rect(Rect::from_min_size(corner, vec2(SIDE, SIDE)).intersect(at), theme::SURFACE);
        }
    }
    painter.add(mesh);
}

/// Shapes differ as well as colors, for those who cannot tell green from rose.
fn show_marks(painter: &egui::Painter, at: Rect, marks: &[Mark]) {
    for mark in marks {
        let Some(&head) = mark.trail.first() else { continue };
        let tint = if mark.used { theme::OK } else { theme::DANGER };
        for (age, step) in mark.trail.windows(2).enumerate() {
            let left = 1.0 - age as f32 / mark.trail.len() as f32;
            painter.line_segment(
                [within(at, step[0]), within(at, step[1])],
                Stroke::new(1.5_f32, tint.gamma_multiply(left * 0.8)),
            );
        }
        let head = within(at, head);
        if mark.used {
            painter.circle(head, 2.6, tint, Stroke::new(0.8_f32, Color32::from_black_alpha(160)));
        } else {
            for arm in [vec2(3.2, 3.2), vec2(3.2, -3.2)] {
                painter.line_segment([head - arm, head + arm], Stroke::new(1.6_f32, tint));
            }
        }
    }
}

/// Where in the clip some frames are.
fn show_position(painter: &egui::Painter, strip: Rect, clip: usize, frames: &[(usize, Color32)]) {
    if clip < 2 {
        return;
    }
    painter.hline(strip.x_range(), strip.center().y, Stroke::new(2.0_f32, theme::RULE));
    for &(frame, tint) in frames {
        let x = strip.left() + strip.width() * (frame as f32 / (clip - 1) as f32).min(1.0);
        painter.rect_filled(Rect::from_center_size(pos2(x, strip.center().y), vec2(4.0, strip.height())), 1.5, tint);
    }
}

/// The part of the clip that is kept.
fn show_kept(painter: &egui::Painter, strip: Rect, clip: usize, (first, last): (usize, usize)) {
    let x = |frame: usize| strip.left() + strip.width() * (frame as f32 / clip.saturating_sub(1).max(1) as f32).min(1.0);
    let kept = Rect::from_x_y_ranges(x(first)..=x(last), strip.y_range()).shrink2(vec2(0.0, 1.5));
    painter.rect_filled(kept, 1.5, theme::ACCENT.gamma_multiply(0.45));
}

fn show_bar(painter: &egui::Painter, strip: Rect, ratio: f32) {
    let line = Rect::from_center_size(strip.center(), vec2(strip.width(), 4.0));
    painter.rect_filled(line, 2.0, theme::RULE);
    let (done, _) = line.split_left_right_at_fraction(ratio.clamp(0.0, 1.0));
    painter.rect_filled(done, 2.0, theme::ACCENT);
}

/// The overall mismatch after each step. It has no unit, so it gets no number.
fn show_trend(painter: &egui::Painter, strip: Rect, solving: &Solving) {
    let top = solving.trend.iter().copied().fold(f32::MIN_POSITIVE, f32::max);
    let steps = solving.steps.max(solving.trend.len()).max(2) - 1;
    let points: Vec<_> = solving.trend.iter().enumerate()
        .map(|(i, &value)| pos2(
            strip.left() + strip.width() * i as f32 / steps as f32,
            strip.bottom() - strip.height() * (value / top).clamp(0.0, 1.0),
        ))
        .collect();
    painter.hline(strip.x_range(), strip.bottom(), Stroke::new(1.0_f32, theme::RULE));
    if let Some(&last) = points.last() {
        painter.add(Shape::line(points, Stroke::new(1.5_f32, theme::ACCENT)));
        painter.circle_filled(last, 2.5, theme::ACCENT);
    }
}

/// Where the camera looked: the first guess dashed, the path now solid. Both
/// are drawn to the same scale, without exaggeration.
fn show_path(painter: &egui::Painter, room: Rect, solving: &Solving) {
    let mut bounds = Rect::NOTHING;
    let all = solving.start.iter().chain(&solving.now).flatten().chain(solving.outlines.iter().flatten());
    for &(x, y) in all {
        bounds.extend_with(pos2(x, y));
    }
    if !bounds.is_finite() || room.width() <= 0.0 || room.height() <= 0.0 {
        return;
    }
    let scale = (room.width() / bounds.width().max(0.05)).min(room.height() / bounds.height().max(0.05));
    let place = |(x, y): (f32, f32)| room.center() + (pos2(x, y) - bounds.center()) * scale;
    for outline in &solving.outlines {
        painter.add(Shape::closed_line(
            outline.iter().map(|&p| place(p)).collect(),
            Stroke::new(1.0_f32, theme::ACCENT.gamma_multiply(0.35)),
        ));
    }
    for line in runs(&solving.start) {
        let points: Vec<_> = line.into_iter().map(place).collect();
        painter.extend(Shape::dashed_line(&points, Stroke::new(1.2_f32, theme::INK_MID), 5.0, 4.0));
    }
    for line in runs(&solving.now) {
        painter.add(Shape::line(line.into_iter().map(place).collect(), Stroke::new(2.0_f32, theme::ACCENT)));
    }
}

/// The unbroken stretches of a route, thinned out if it is long.
fn runs(route: &[Option<(f32, f32)>]) -> Vec<Vec<(f32, f32)>> {
    let step = route.len().div_ceil(300).max(1);
    route.split(Option::is_none)
        .filter(|run| run.len() > 1)
        .map(|run| {
            let last = run.len() - 1;
            run.iter().enumerate()
                .filter(|(i, _)| i % step == 0 || *i == last)
                .filter_map(|(_, p)| *p)
                .collect()
        })
        .collect()
}

/// Whether some text on screen is the first line of a caption.
#[cfg(test)]
pub fn is_caption(text: &str) -> bool {
    const STARTS: [&str; 19] = [
        "Unpacking", "Reading frame", "Reading small", "Starting the tracker", "Following the camera", "Frames ",
        "Checking which", "Lining up", "Adjusting", "Adding frame", "Refining", "The finished background",
        "Drawing", "Writing the result", "Finishing the file", "Looking for a loop", "Finding the best loop", "Choosing the best", "Best loop",
    ];
    STARTS.iter().any(|start| text.starts_with(start))
        || text == "Laying out the panorama" || text == "Getting ready to adjust the path"
}
