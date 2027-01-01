// Release builds are a GUI subsystem binary, so launching Restframe from Explorer
// no longer opens a console window beside the window. Debug builds keep the
// console, which is where panics and the engine's diagnostics go.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod batch;
mod tip_pictures;
mod timeline_bar;
mod tips;

use app::RestframeGuiApp;
use eframe::egui;

/// The window and taskbar icon, drawn rather than shipped as an asset.
///
/// A rotated frame leaving an uncovered corner, which is the problem the
/// program exists to solve.
fn app_icon() -> egui::IconData {
    const S: usize = 64;
    let mut rgba = vec![0u8; S * S * 4];
    let (cx, cy) = (S as f32 / 2.0, S as f32 / 2.0);
    let (sin, cos) = (-0.28f32).sin_cos();

    for y in 0..S {
        for x in 0..S {
            // Inverse-rotate into the source frame's space; anything landing
            // outside it is the uncovered wedge.
            let (dx, dy) = (x as f32 + 0.5 - cx, y as f32 + 0.5 - cy);
            let (u, v) = (dx * cos + dy * sin, -dx * sin + dy * cos);
            let inside = u.abs() < 25.0 && v.abs() < 17.0;
            let in_disc = dx * dx + dy * dy < 30.0 * 30.0;

            let px = match (in_disc, inside) {
                (false, _) => [0, 0, 0, 0],
                (true, true) => [90, 178, 232, 255],
                (true, false) => [62, 207, 142, 255],
            };
            rgba[(y * S + x) * 4..(y * S + x) * 4 + 4].copy_from_slice(&px);
        }
    }

    egui::IconData { rgba, width: S as u32, height: S as u32 }
}

fn main() -> eframe::Result<()> {
    restframe::priority::init_low_priority_rayon_pool();

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Restframe")
            .with_app_id("restframe")
            .with_icon(app_icon())
            .with_inner_size([1360.0, 840.0])
            .with_min_inner_size([900.0, 600.0]),
        // Restores window geometry, and backs the settings `App::save` writes.
        persist_window: true,
        ..Default::default()
    };

    eframe::run_native(
        "restframe",
        native_options,
        Box::new(|cc| Ok(Box::new(RestframeGuiApp::new(cc)))),
    )
}
