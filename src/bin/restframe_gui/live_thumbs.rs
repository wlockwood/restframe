//! Example thumbnails for the live composite modes.
//!
//! Each one is a small synthetic scene run through the real compositor, so the
//! pictures cannot drift from what the modes do.

use std::sync::Arc;

use eframe::egui;
use restframe::engine::pipeline::FrameBuffer;
use restframe::math::Mat3;
use restframe::panogif::{
    CanvasMode, CleanPlate, Diagnostic, LiveCompositeMode, PlateFrame, ProjectedPlan, Projection,
};
use restframe::solver::CameraPath;

const FRAME: (u32, u32) = (156, 104);
/// Camera positions. The corners span the canvas; the last is the live frame.
const OFFSETS: [(u32, u32); 5] = [(0, 0), (84, 0), (0, 32), (84, 32), (50, 18)];
const CANVAS: (u32, u32) = (FRAME.0 + 84, FRAME.1 + 32);

/// The still scene, in canvas pixels.
fn scenery(x: u32, y: u32) -> [u8; 3] {
    let (fx, fy) = (x as f32, y as f32);
    let ridge = 62.0 + 11.0 * (fx * 0.037).sin() + 6.0 * (fx * 0.091).sin();
    // Posts give the ground something to line up across the frame edge.
    if (x + 9) % 34 < 4 && (84..112).contains(&y) {
        [92, 68, 50]
    } else if fy < ridge {
        let t = (fy / 80.0 * 40.0) as u8;
        [78 + t, 122 + t, 176 + t / 2]
    } else if fy < 92.0 {
        [70, 104, 84]
    } else {
        let stripe = if (x + y * 2) % 22 < 11 { 8 } else { 0 };
        [104 + stripe, 128 + stripe, 72]
    }
}

/// The moving subject, present only in the live frame.
fn subject(x: u32, y: u32) -> Option<[u8; 3]> {
    let (dx, y) = (x as i32 - 128, y as i32);
    if dx * dx + (y - 58) * (y - 58) <= 81 {
        Some([236, 190, 150])
    } else if dx.abs() <= 11 && (68..100).contains(&y) {
        Some([214, 48, 52])
    } else if (3..=10).contains(&dx.abs()) && (100..122).contains(&y) {
        Some([34, 38, 66])
    } else {
        None
    }
}

fn frame(offset: (u32, u32), live: bool) -> FrameBuffer {
    let mut data = Vec::with_capacity((FRAME.0 * FRAME.1 * 4) as usize);
    for y in offset.1..offset.1 + FRAME.1 {
        for x in offset.0..offset.0 + FRAME.0 {
            let mut color = scenery(x, y);
            if live {
                // A warmer exposure than the canvas, so the frame's edges can
                // be seen. Small enough not to count as subject motion.
                color = subject(x, y).unwrap_or([
                    color[0].saturating_add(20),
                    color[1],
                    color[2].saturating_sub(20),
                ]);
            }
            data.extend_from_slice(&[color[0], color[1], color[2], 255]);
        }
    }
    FrameBuffer::from_rgba8_vec(FRAME.0, FRAME.1, data)
}

fn render(mode: LiveCompositeMode) -> Option<egui::ColorImage> {
    let path = CameraPath::from_affine(
        OFFSETS
            .map(|(x, y)| Some(Mat3::affine(1.0, 0.0, x.into(), 0.0, 1.0, y.into())))
            .into(),
        (FRAME.0 as usize, FRAME.1 as usize),
    );
    let live = frame(OFFSETS[4], true);
    let plan = ProjectedPlan::new(&path, live.rect(), Projection::Planar, 1 << 20)?;
    let plate = CleanPlate::build(plan, &path, CanvasMode::FirstWriter, None, |i| {
        Ok::<_, ()>(Some(PlateFrame {
            pixels: Arc::new(frame(OFFSETS[i], false)),
            matte: None,
        }))
    })
    .ok()?;
    let mut out = FrameBuffer::new(CANVAS.0, CANVAS.1);
    plate.render(
        &out.writer(),
        4,
        4,
        Some(&live.view()),
        &path,
        mode,
        Diagnostic::None,
        [0.0, 0.0, 0.0, 1.0],
        1.0,
    );
    Some(egui::ColorImage::from_rgba_unmultiplied(
        [CANVAS.0 as usize, CANVAS.1 as usize],
        &out.data,
    ))
}

fn caption(mode: LiveCompositeMode) -> &'static str {
    match mode {
        LiveCompositeMode::FullBox => "The whole frame, with hard edges.",
        LiveCompositeMode::FeatheredBox => "The whole frame, faded into the panorama at the edges.",
        LiveCompositeMode::SubjectCutout => "Only the moving subject, over the panorama.",
        LiveCompositeMode::SubjectPlusViewfinder => {
            "The subject, plus an outline showing where the camera is."
        }
    }
}

/// Show the example for `mode` while its option is hovered.
///
/// It goes beside the dropdown, because the usual place below the option would
/// cover the ones it is being compared with.
pub fn on_hover(option: &egui::Response, mode: LiveCompositeMode) {
    if !option.hovered() {
        return;
    }
    let ctx = &option.ctx;
    let width = CANVAS.0 as f32 + 16.0;
    let gap = 12.0;
    let right = option.rect.right() + gap;
    let x = if right + width <= ctx.screen_rect().right() {
        right
    } else {
        option.rect.left() - gap - width
    };
    egui::show_tooltip_at(
        ctx,
        option.layer_id,
        option.id,
        egui::pos2(x, option.rect.top()),
        |ui| tooltip(ui, mode),
    );
}

/// Tooltip body for one composite mode. The thumbnail is drawn on first hover.
fn tooltip(ui: &mut egui::Ui, mode: LiveCompositeMode) {
    let id = egui::Id::new(("live_thumb", mode as u8));
    let cached = ui.data(|d| d.get_temp::<egui::TextureHandle>(id));
    let texture = cached.or_else(|| {
        let texture = ui.ctx().load_texture(
            format!("live_thumb_{}", mode as u8),
            render(mode)?,
            egui::TextureOptions::LINEAR,
        );
        ui.data_mut(|d| d.insert_temp(id, texture.clone()));
        Some(texture)
    });
    ui.set_max_width(CANVAS.0 as f32);
    ui.label(caption(mode));
    if let Some(texture) = texture {
        ui.image((texture.id(), texture.size_vec2()));
    }
    ui.small("Example: the current frame is tinted warmer to show its edges.");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_mode_renders_a_distinct_thumbnail() {
        let images: Vec<_> = restframe::engine::options::LIVE_MODES
            .iter()
            .map(|&(mode, ..)| render(mode).expect("thumbnail"))
            .collect();
        for (i, a) in images.iter().enumerate() {
            for b in &images[i + 1..] {
                assert_ne!(a.pixels, b.pixels);
            }
        }
        // Set RESTFRAME_THUMB_DIR to look at them.
        if let Some(dir) = std::env::var_os("RESTFRAME_THUMB_DIR") {
            for (i, image) in images.iter().enumerate() {
                let bytes: Vec<u8> = image.pixels.iter().flat_map(|p| p.to_array()).collect();
                image::save_buffer(
                    std::path::Path::new(&dir).join(format!("{i}.png")),
                    &bytes,
                    CANVAS.0,
                    CANVAS.1,
                    image::ExtendedColorType::Rgba8,
                )
                .unwrap();
            }
        }
    }
}
