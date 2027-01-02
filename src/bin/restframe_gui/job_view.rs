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
use restframe::viewer::{overlay, Color, Grey, Mark, Matched, Movement, Painting, Picture, Scene, Solving};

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
/// Two matched frames are first shown beside each other for this long, in
/// seconds, and then move together. `viewer::MATCHED` leaves time to look at
/// the result.
const COMPARE: f32 = 1.0;
const JOIN: f32 = 0.7;
/// Once the work has moved on, the comparison is cut to this, the rest runs
/// `HURRY` times as fast, and the result stays for `RESULT` at that pace.
const BRIEFLY: f32 = 0.5;
const HURRY: f32 = 2.0;
const RESULT: f32 = 1.3;
/// The shortest arrow that still shows where it points.
const MIN_ARROW: f32 = 28.0;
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
    /// Two for frames that are matched, and at most one for the rest.
    textures: Vec<egui::TextureHandle>,
    since: Instant,
    change: Change,
    /// When the work moved on from two frames that are still moving together,
    /// and how far along they were to be by then.
    hurried: Option<(Instant, f32)>,
}

impl Shown {
    /// How far along the picture is, in seconds.
    fn age(&self) -> f32 {
        self.hurried.map_or_else(
            || self.since.elapsed().as_secs_f32(),
            |(since, age)| age + since.elapsed().as_secs_f32() * HURRY,
        )
    }

    /// Whether this is a pair of frames that is still moving together. If so,
    /// it does not take longer than needed from here.
    fn is_landing(&mut self) -> bool {
        if !matches!(self.picture.scene, Scene::Matched(_)) {
            return false;
        }
        if self.hurried.is_none() {
            // What is left of the comparison, if it was up for less than that.
            let left = (BRIEFLY - self.age()).max(0.0) * HURRY;
            self.hurried = Some((Instant::now(), self.age().max(COMPARE - left)));
        }
        self.age() < COMPARE + JOIN + RESULT
    }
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

fn load(ctx: &egui::Context, scene: &Scene) -> Vec<egui::TextureHandle> {
    let grey = |image: &Grey| egui::ColorImage::from_gray([image.width, image.height], &image.luma);
    let color = |image: &Color| {
        egui::ColorImage::from_rgba_unmultiplied([image.width, image.height], &image.rgba)
    };
    let images = match scene {
        Scene::Matched(matched) => matched.pair.levelled().iter().map(grey).collect(),
        Scene::Frame { image, .. } | Scene::Tracked { image, .. } => vec![grey(image)],
        Scene::Aligned(pair) | Scene::Looped { ends: pair, .. } => {
            vec![color(&overlay(pair, (0.5, 0.5), 1.0, (pair.later.width, pair.later.height)))]
        }
        Scene::Solving(solving) => solving.pair.iter().map(|close| {
            let size = (close.pair.later.width, close.pair.later.height);
            color(&overlay(&close.pair, close.center, CLOSE_UP, size))
        }).collect(),
        Scene::Canvas { image, .. } => vec![color(image)],
        Scene::Finished { image, .. } => vec![color(image)],
    };
    images.into_iter().map(|image| ctx.load_texture("job_view", image, egui::TextureOptions::LINEAR)).collect()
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
        if let Some(shown) = &mut self.shown {
            // The work carries on meanwhile.
            if shown.since.elapsed() < stays(&shown.picture.scene)
                || picture.stage != shown.picture.stage && shown.is_landing()
            {
                return true;
            }
        }
        let picture = job.viewer().take_news().unwrap_or(picture);
        if self.shown.as_ref().is_some_and(|shown| shown.picture.serial == picture.serial) {
            return true;
        }
        let textures = load(ctx, &picture.scene);
        let last = self.shown.take();
        let change = last.as_ref().map_or(Change::Cut, |last| change(&last.picture.scene, &picture.scene));
        self.before = last.and_then(|last| last.textures.into_iter().next());
        self.shown = Some(Shown { picture, textures, since: Instant::now(), change, hurried: None });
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
        let age = shown.age();
        let words = describe(picture, &run, age);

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
            Scene::Matched(matched) => {
                if let [earlier, later] = &shown.textures[..] {
                    show_match(&painter, body, matched, [earlier.id(), later.id()], age);
                }
                if age < COMPARE + JOIN + FADE.as_secs_f32() {
                    ui.ctx().request_repaint();
                }
                let (a, b) = matched.pair.frames;
                show_position(&painter, strip, picture.clip, &[(a, EARLIER), (b, LATER)]);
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
        let Some((shown, texture)) = self.shown.as_ref().and_then(|s| Some((s, s.textures.first()?))) else {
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

/// What is happening, and how to read the picture, which was up for `age`
/// seconds.
fn describe(picture: &Picture, run: &ProgressSnapshot, age: f32) -> (String, String) {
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
    if let Scene::Matched(matched) = &picture.scene {
        let (a, b) = matched.pair.frames;
        let checked = active.filter(|phase| phase.stage == picture.stage)
            .map_or_else(String::new, |phase| format!(" · checked {}", of(phase.done, total)));
        if age < COMPARE {
            let (agree, all) = matched.agree;
            return (
                format!("Comparing frames {a} and {b}{checked}"),
                format!("{agree} of {all} matched details agree on one movement."),
            );
        }
        return (format!("Frames {a} and {b} line up{checked}"), tell(matched.pair.movement()));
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
            (format!("Lining up frames {a} and {b}"), "Orange is earlier, blue is later, gray is a match.".into())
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
        Scene::Looped { .. } | Scene::Matched(_) => unreachable!("described above"),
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

/// A movement of the view in words.
fn tell(movement: Movement) -> String {
    let mut parts = Vec::new();
    for (share, forth, back) in [(movement.right, "right", "left"), (movement.down, "down", "up")] {
        let percent = percent(share);
        if percent >= 1.0 {
            parts.push(format!("{percent}% {}", if share > 0.0 { forth } else { back }));
        }
    }
    if movement.turn.abs() >= 0.5 {
        parts.push(format!("turned {:.0}°", movement.turn.abs().max(1.0)));
    }
    if movement.closer >= 1.05 {
        parts.push(format!("{:.1}× closer", movement.closer));
    } else if movement.closer <= 1.0 / 1.05 {
        parts.push(format!("{:.1}× wider", movement.closer.recip()));
    }
    if parts.is_empty() {
        return "The camera shows the same view in both.".into();
    }
    format!("Camera movement: {}", parts.join(", "))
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
        show_mark(painter, within(at, head), mark.used, tint);
    }
}

fn show_mark(painter: &egui::Painter, at: Pos2, used: bool, tint: Color32) {
    if used {
        let edge = Color32::from_black_alpha((160.0 * tint.a() as f32 / 255.0) as u8);
        painter.circle(at, 2.6, tint, Stroke::new(0.8_f32, edge));
    } else {
        for arm in [vec2(3.2, 3.2), vec2(3.2, -3.2)] {
            painter.line_segment([at - arm, at + arm], Stroke::new(1.6_f32, tint));
        }
    }
}

/// Two frames beside each other, and then the earlier one where the warp puts it
/// on the later one. Both are drawn whole. The details that were matched are
/// joined by lines, which shrink to nothing if the warp is right.
fn show_match(painter: &egui::Painter, room: Rect, matched: &Matched, textures: [egui::TextureId; 2], age: f32) {
    let pair = &matched.pair;
    let room = room.shrink(2.0);
    let size = vec2(pair.later.width as f32, pair.later.height as f32);
    if !room.is_positive() || size.min_elem() < 1.0 {
        return;
    }
    let fit = |size: egui::Vec2| (room.width() / size.x).min(room.height() / size.y);

    // Beside each other, or one above the other if that makes them larger.
    const SPACE: f32 = 1.06;
    let (beside, above) = (vec2(size.x * (1.0 + SPACE), size.y), vec2(size.x, size.y * (1.0 + SPACE)));
    let (scale, step) = if fit(beside) >= fit(above) {
        (fit(beside), vec2(size.x * SPACE, 0.0))
    } else {
        (fit(above), vec2(0.0, size.y * SPACE))
    };
    let apart = [-0.5, 0.5].map(|side| Rect::from_center_size(room.center() + step * side * scale, size * scale));

    // Around both, unless the earlier one is far larger.
    let mut bounds = WHOLE;
    for corner in CORNERS {
        if let Some((x, y)) = pair.place(corner) {
            bounds.extend_with(pos2(x.clamp(-1.6, 2.6), y.clamp(-1.6, 2.6)));
        }
    }
    let scale = size * fit(bounds.size() * size);
    let together = |(x, y): (f32, f32)| room.center() + (pos2(x, y) - bounds.center()) * scale;

    let t = ((age - COMPARE) / JOIN).clamp(0.0, 1.0);
    let t = t * t * (3.0 - 2.0 * t);
    let earlier = |p| Some(within(apart[0], p).lerp(together(pair.place(p)?), t));
    let later = |p| Some(within(apart[1], p).lerp(together(p), t));

    // Added to each other, the two tints give gray where the frames agree. They
    // start out gray, and have to be there by the time the frames overlap.
    let tint = |full: [f32; 3]| {
        let [r, g, b] = full.map(|v| (230.0 + (v - 230.0) * (t * 3.0).min(1.0)).round() as u8);
        Color32::from_rgba_premultiplied(r, g, b, 0)
    };
    let backs = [sheet(textures[0], Color32::BLACK, earlier), sheet(textures[1], Color32::BLACK, later)];
    let fronts = [
        sheet(textures[0], tint([255.0, 128.0, 0.0]), earlier),
        sheet(textures[1], tint([0.0, 127.0, 255.0]), later),
    ];
    for mesh in backs.into_iter().chain(fronts) {
        painter.add(mesh);
    }
    for (corners, color) in [(CORNERS.map(earlier), EARLIER), (CORNERS.map(later), LATER)] {
        if let [Some(a), Some(b), Some(c), Some(d)] = corners {
            painter.add(Shape::closed_line(vec![a, b, c, d], Stroke::new(1.5_f32, color)));
        }
    }

    let appear = (age / 0.3).clamp(0.0, 1.0);
    let leave = 1.0 - ((age - COMPARE - JOIN) / FADE.as_secs_f32()).clamp(0.0, 1.0);
    for join in &matched.joins {
        // Lines that do not fit would only be in the way while the frames move.
        let strength = appear * if join.used { leave } else { 1.0 - t };
        let (Some(a), Some(b)) = (earlier(join.earlier), later(join.later)) else { continue };
        if strength <= 0.0 {
            continue;
        }
        let tint = if join.used { theme::OK } else { theme::DANGER };
        painter.line_segment([a, b], Stroke::new(1.0_f32, tint.gamma_multiply(strength * 0.55)));
        for end in [a, b] {
            show_mark(painter, end, join.used, tint.gamma_multiply(strength));
        }
    }

    // From the middle of the earlier view to the middle of the later one, as they
    // will be. It does not wait for that, as a short job can be over before.
    let arrow = (((age - COMPARE) / JOIN - 0.5) * 3.0).clamp(0.0, 1.0);
    if let Some(from) = pair.place((0.5, 0.5)).filter(|_| arrow > 0.0) {
        show_movement(painter, together(from), together((0.5, 0.5)), moved(pair.movement()), arrow);
    }
}

/// Whether the caption has a movement to tell of, apart from turns and zooms.
fn moved(movement: Movement) -> bool {
    percent(movement.right).max(percent(movement.down)) >= 1.0
}

fn percent(share: f64) -> f64 {
    (share.abs() * 100.0).round()
}

/// An arrow from `a` to `b`, or a ring if the view stayed where it was. A short
/// arrow is drawn longer, as it would be too small to read. The caption has the
/// real distance.
fn show_movement(painter: &egui::Painter, a: Pos2, b: Pos2, moved: bool, strength: f32) {
    const HEAD: f32 = 15.0;
    // White on black stands out from any picture.
    let (back, front) = (Color32::BLACK.gamma_multiply(strength), Color32::WHITE.gamma_multiply(strength));
    let (middle, way) = (a + (b - a) * 0.5, (b - a).normalized());
    if !moved || way == egui::Vec2::ZERO {
        for (width, color) in [(7.0_f32, back), (3.0, front)] {
            painter.circle_stroke(middle, 9.0, Stroke::new(width, color));
        }
        return;
    }
    let half = way * (a.distance(b).max(MIN_ARROW) / 2.0);
    let (from, tip) = (middle - half, middle + half);
    for (edge, color) in [(2.0_f32, back), (0.0, front)] {
        let neck = tip - way * HEAD;
        painter.line_segment([from - way * edge, neck + way], Stroke::new(4.0 + 2.0 * edge, color));
        // The edge is wider at the tip, which is sharp.
        let (neck, tip, side) = (neck - way * edge, tip + way * (edge * 2.0), way.rot90() * (HEAD * 0.5 + edge * 1.6));
        painter.add(Shape::convex_polygon(vec![tip, neck + side, neck - side], color, Stroke::NONE));
    }
}

const CORNERS: [(f32, f32); 4] = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];

/// A picture bent to where `place` puts each part of it.
fn sheet(texture: egui::TextureId, tint: Color32, place: impl Fn((f32, f32)) -> Option<Pos2>) -> egui::Mesh {
    /// Triangles do not follow perspective, so there have to be many.
    const PARTS: u32 = 16;
    let mut mesh = egui::Mesh::with_texture(texture);
    let at = |i: u32| (i % (PARTS + 1), i / (PARTS + 1));
    let spots: Vec<_> = (0..(PARTS + 1).pow(2)).map(|i| {
        let (x, y) = at(i);
        let uv = (x as f32 / PARTS as f32, y as f32 / PARTS as f32);
        let pos = place(uv);
        mesh.vertices.push(egui::epaint::Vertex { pos: pos.unwrap_or_default(), uv: uv.into(), color: tint });
        pos
    }).collect();
    for i in 0..spots.len() as u32 {
        let (x, y) = at(i);
        let corners = [i, i + 1, i + PARTS + 1, i + PARTS + 2];
        if x < PARTS && y < PARTS && corners.iter().all(|&i| spots[i as usize].is_some()) {
            let [a, b, c, d] = corners;
            mesh.add_triangle(a, b, c);
            mesh.add_triangle(c, b, d);
        }
    }
    mesh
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
    const STARTS: [&str; 20] = [
        "Unpacking", "Reading frame", "Reading small", "Starting the tracker", "Following the camera", "Frames ",
        "Checking which", "Comparing frames", "Lining up", "Adjusting", "Adding frame", "Refining", "The finished background",
        "Drawing", "Writing the result", "Finishing the file", "Looking for a loop", "Finding the best loop", "Choosing the best", "Best loop",
    ];
    STARTS.iter().any(|start| text.starts_with(start))
        || text == "Laying out the panorama" || text == "Getting ready to adjust the path"
}

#[cfg(test)]
mod tests {
    use super::*;
    use restframe::math::{v2, Mat3};
    use restframe::viewer::{Join, Pair};

    fn view(shift: f64) -> Arc<Grey> {
        let (width, height) = (160, 90);
        let luma = (0..width * height).map(|i| {
            let (x, y) = ((i % width) as f64 + shift, (i / width) as f64);
            (120.0 + 60.0 * (x * 0.21).sin() + 50.0 * (y * 0.17 + x * 0.05).cos()) as u8
        }).collect();
        Arc::new(Grey { width, height, luma })
    }

    /// Set RESTFRAME_VIEW_DIR to save the pictures.
    #[test]
    fn matched_frames_start_apart_and_cancel_to_gray() {
        // The camera went a quarter of the frame to the right.
        let warp = Mat3::translation(-0.25, 0.0);
        let joins = (0..12).map(|i| {
            let p = v2(0.3 + 0.2 * f64::from(i % 4), 0.2 + 0.3 * f64::from(i / 4));
            let q = warp.transform_point(p);
            Join { earlier: (p.x as f32, p.y as f32), later: (q.x as f32, q.y as f32), used: true }
        }).collect();
        let pair = Pair { earlier: view(0.0), later: view(40.0), frames: (3, 90), warp };
        assert_eq!(tell(pair.movement()), "Camera movement: 25% right");
        let matched = Matched { pair, joins, agree: (12, 12) };
        let (width, height) = (400, 200);
        let screen = Rect::from_min_size(Pos2::ZERO, vec2(width as f32, height as f32));
        let ctx = egui::Context::default();
        let mut raster = crate::raster::Raster::default();
        let textures = load(&ctx, &Scene::Matched(Box::new(matched.clone())));
        let mut draw = |age: f32| {
            let input = egui::RawInput { screen_rect: Some(screen), ..Default::default() };
            let output = ctx.run(input, |ctx| {
                let painter = ctx.layer_painter(egui::LayerId::background());
                show_match(&painter, screen, &matched, [textures[0].id(), textures[1].id()], age);
            });
            raster.update(&output.textures_delta);
            let image = raster.draw(&ctx.tessellate(output.shapes, 1.0), (width, height));
            if let Some(folder) = std::env::var_os("RESTFRAME_VIEW_DIR") {
                image.save(std::path::Path::new(&folder).join(format!("match_{:04}ms.png", (age * 1e3) as u32))).unwrap();
            }
            image
        };
        // How much more red than blue there is around a place.
        let tint = |image: &image::RgbaImage, x: u32, y: u32| {
            let around = (x - 12..x + 12).flat_map(|x| (y - 12..y + 12).map(move |y| (x, y)));
            around.map(|(x, y)| image.get_pixel(x, y).0).map(|p| i32::from(p[0]) - i32::from(p[2])).sum::<i32>() / 576
        };
        let apart = draw(0.0);
        assert!([(100, 70), (300, 120)].iter().all(|&(x, y)| tint(&apart, x, y).abs() < 4), "plain at first");
        draw(0.5);
        draw(COMPARE + JOIN * 0.5);
        // Both frames together are 1.25 wide and 284 by 160 each.
        let done = draw(COMPARE + JOIN + 0.5);
        assert!(tint(&done, 50, 100) > 30, "only the earlier frame is here");
        assert!(tint(&done, 350, 100) < -30, "only the later frame is here");
        for (x, y) in [(130, 60), (200, 150), (270, 60)] {
            assert!(tint(&done, x, y).abs() < 8, "{x} {y}: {:?}", done.get_pixel(x, y));
        }
    }

    #[test]
    fn every_movement_in_the_caption_gets_an_arrow() {
        let screen = Rect::from_min_size(Pos2::ZERO, vec2(300.0, 200.0));
        let gray = Arc::new(Grey { width: 160, height: 90, luma: vec![235; 160 * 90] });
        // The bright pixels inside the dark edge, left and right of the middle.
        let drawn = |right: f64| {
            let pair = Pair { earlier: gray.clone(), later: gray.clone(), frames: (0, 40), warp: Mat3::translation(-right, 0.0) };
            let matched = Matched { pair, joins: Vec::new(), agree: (20, 24) };
            let ctx = egui::Context::default();
            let textures = load(&ctx, &Scene::Matched(Box::new(matched.clone())));
            let input = egui::RawInput { screen_rect: Some(screen), ..Default::default() };
            let output = ctx.run(input, |ctx| {
                let painter = ctx.layer_painter(egui::LayerId::background());
                show_match(&painter, screen, &matched, [textures[0].id(), textures[1].id()], COMPARE + JOIN + 0.5);
            });
            let mut raster = crate::raster::Raster::default();
            raster.update(&output.textures_delta);
            let image = raster.draw(&ctx.tessellate(output.shapes, 1.0), (300, 200));
            let dark = |x: u32, y: u32| image.get_pixel(x, y).0[0] < 60;
            // How far the dark edge reaches above the middle line, on each side.
            [142..146u32, 154..158].map(|side| side.flat_map(|x| (80..100).map(move |y| (x, y)))
                .filter(|&(x, y)| dark(x, y)).map(|(_, y)| 100 - y).max().unwrap_or(0))
        };
        for right in [0.01, 0.04, 0.25] {
            let ([left, head], [tail, other]) = (drawn(right), drawn(-right));
            assert!(left > 0 && tail > 0 && head > 0 && other > 0, "no arrow for {right}");
            if right < 0.1 {
                assert!(head > left && tail > other, "{right} points the wrong way: {left} {head}, {tail} {other}");
            }
        }
        let [left, right] = drawn(0.0);
        assert!(left.abs_diff(right) <= 2 && left > 4, "no ring: {left} {right}");
    }

    #[test]
    fn a_match_lands_even_if_the_work_has_moved_on() {
        let (ctx, job) = (egui::Context::default(), Arc::new(Progress::default()));
        let mut view = JobView::default();
        view.follow(&ctx, &job);
        let still = view_pair();
        job.viewer().insist(Stage::Revisits, Duration::ZERO, || Some(still));
        view.follow(&ctx, &job);
        job.viewer().insist(Stage::Optimizing, Duration::ZERO, || {
            Some(Scene::Frame { image: (*self::view(0.0)).clone(), frame: 0 })
        });
        let started = Instant::now();
        let shows_match = |view: &JobView| matches!(view.shown.as_ref().unwrap().picture.scene, Scene::Matched(_));
        while shows_match(&view) {
            view.follow(&ctx, &job);
            let age = view.shown.as_ref().unwrap().age();
            assert!(!shows_match(&view) || age < COMPARE + JOIN + RESULT + 0.5, "{age}");
            std::thread::sleep(Duration::from_millis(10));
        }
        let took = started.elapsed().as_secs_f32();
        assert!(((JOIN + RESULT) / HURRY + BRIEFLY * 0.5..(JOIN + RESULT) / HURRY + BRIEFLY + 0.5).contains(&took), "{took}");
    }

    fn view_pair() -> Scene {
        let pair = Pair { earlier: view(0.0), later: view(0.0), frames: (0, 40), warp: Mat3::IDENTITY };
        assert_eq!(tell(pair.movement()), "The camera shows the same view in both.");
        Scene::Matched(Box::new(Matched { pair, joins: Vec::new(), agree: (20, 24) }))
    }
}
