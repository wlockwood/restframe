//! The progress bar for a batch or a single job.

use std::sync::atomic::{AtomicUsize, Ordering};

use eframe::egui;
use restframe::engine::timeline::{ClipState, ClipView, TimelineView};

use crate::app::theme;
use crate::tips;

/// Each job's bar glides on its own, and not from where the last one stopped.
pub fn new_bar_id() -> egui::Id {
    static BARS: AtomicUsize = AtomicUsize::new(0);
    egui::Id::new(("timeline_bar", BARS.fetch_add(1, Ordering::Relaxed)))
}

/// Where the lines between the phases of a video go, in points from the left of
/// the bar. Sections too narrow to tell apart lose the line between them.
fn phase_lines(clip: &ClipView, width: f32) -> Vec<f32> {
    const CLOSEST: f32 = 4.0;
    let end = clip.end as f32 * width;
    let mut last = clip.start as f32 * width;
    let mut lines = Vec::new();
    for section in &clip.sections {
        let x = section.end as f32 * width;
        if x - last >= CLOSEST && end - x >= CLOSEST {
            lines.push(x);
            last = x;
        }
    }
    lines
}

/// The work as one bar. Thick green lines separate the videos, and thin orange
/// lines separate the phases of each.
///
/// `name` gives the file a video comes from, or `None` when there is only one.
pub fn show_timeline(ui: &mut egui::Ui, id: egui::Id, view: &TimelineView, name: impl Fn(usize) -> Option<String>) {
    let (rect, response) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 22.0), egui::Sense::hover());
    let (width, painter) = (rect.width(), ui.painter_at(rect));
    let across = |from: f32, to: f32| egui::Rect::from_min_max(
        egui::pos2(rect.left() + from, rect.top()), egui::pos2(rect.left() + to, rect.bottom()),
    );
    painter.rect_filled(rect, 3.0, theme::TRACK_EMPTY);
    // Glides over the small steps between updates.
    let position = ui.ctx().animate_value_with_time(id, view.position as f32, 0.3);
    for clip in &view.clips {
        let (from, to) = (clip.start as f32, (clip.end as f32).min(position));
        if to > from {
            let fill = if clip.state == ClipState::Stopped { theme::DANGER } else { theme::ACCENT };
            painter.rect_filled(across(from * width, to * width), 0.0, fill.gamma_multiply(0.6));
        }
    }
    for clip in &view.clips {
        for x in phase_lines(clip, width) {
            painter.rect_filled(across(x - 0.5, x + 0.5), 0.0, theme::WARN);
        }
    }
    let shortest = view.clips.iter().map(|clip| clip.end - clip.start).fold(1.0, f64::min) as f32 * width;
    let thick = (shortest / 4.0).clamp(1.0, 4.0);
    for clip in view.clips.iter().skip(1) {
        let x = clip.start as f32 * width;
        painter.rect_filled(across(x - thick / 2.0, x + thick / 2.0), 0.0, theme::OK);
    }

    let Some(pointer) = response.hover_pos() else { return };
    let at = f64::from((pointer.x - rect.left()) / width);
    let Some(clip) = view.clips.iter().find(|clip| at < clip.end).or(view.clips.last()) else { return };
    response.on_hover_ui_at_pointer(|ui| {
        ui.set_max_width(tips::WIDTH);
        if let Some(name) = name(clip.job) {
            ui.label(egui::RichText::new(name).strong());
            ui.label(format!("{} frames, {:.0}% of the batch", clip.frames, (clip.end - clip.start) * 100.0));
            ui.separator();
        }
        if let Some(section) = clip.sections.iter().find(|section| at < section.end).or(clip.sections.last()) {
            ui.label(egui::RichText::new(section.label).strong());
            ui.label(tips::stage_text(section.stage));
            ui.label(egui::RichText::new(format!("Usually about {:.0}% of the time.", section.share * 100.0)).small().color(theme::INK_MID));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use restframe::engine::timeline::SectionView;
    use restframe::progress::Stage;

    #[test]
    fn the_bar_separates_videos_in_green_and_phases_in_orange() {
        let clip = |job: usize, start: f64, end: f64, state| ClipView {
            job, frames: 100, start, end, state,
            sections: [("Track camera", 0.5), ("Build panorama", 0.498), ("Finalize export", 0.002)]
                .into_iter()
                .scan(start, |at, (label, share)| {
                    *at += share * (end - start);
                    Some(SectionView { label, stage: Stage::Tracking, share, end: *at })
                })
                .collect(),
        };
        let view = TimelineView {
            clips: vec![clip(0, 0.0, 0.75, ClipState::Done), clip(1, 0.75, 1.0, ClipState::Running)],
            position: 0.8,
            elapsed: std::time::Duration::ZERO,
            remaining: std::time::Duration::ZERO,
        };
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(400.0, 100.0))),
            ..Default::default()
        };
        let output = egui::Context::default().run(input, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                show_timeline(ui, egui::Id::new("bar"), &view, |job| Some(job.to_string()));
            });
        });
        let rects = |color: egui::Color32| -> Vec<egui::Rect> {
            output.shapes.iter().filter_map(|shape| match &shape.shape {
                egui::Shape::Rect(rect) if rect.fill == color => Some(rect.rect),
                _ => None,
            }).collect()
        };
        let bar = rects(theme::TRACK_EMPTY)[0];
        let across = |rect: &egui::Rect| (rect.center().x - bar.left()) / bar.width();
        let green = rects(theme::OK);
        assert_eq!(green.len(), 1);
        assert!((across(&green[0]) - 0.75).abs() < 1e-3);
        // The last phase is too short to tell apart from the end of its video.
        let orange = rects(theme::WARN);
        assert_eq!(orange.len(), 2);
        assert!((across(&orange[0]) - 0.375).abs() < 1e-3 && (across(&orange[1]) - 0.875).abs() < 1e-3);
        assert!(green[0].width() >= 3.0 * orange[0].width());
        let filled = rects(theme::ACCENT.gamma_multiply(0.6));
        assert!((filled.last().unwrap().right() - bar.left() - 0.8 * bar.width()).abs() < 0.1);
    }
}
