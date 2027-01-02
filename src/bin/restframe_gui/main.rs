// Release builds are a GUI subsystem binary, so launching Restframe from Explorer
// no longer opens a console window beside the window. Debug builds keep the
// console, which is where panics and the engine's diagnostics go.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod ai_setup;
mod app;
mod export_preview;
mod batch;
mod crop_tool;
mod job_view;
mod output_ui;
#[cfg(test)]
mod raster;
mod tip_pictures;
mod timeline_bar;
mod tips;

use app::RestframeGuiApp;
use eframe::egui;

/// The window and taskbar icon, embedded from `assets/restframe-icon.png`.
fn app_icon() -> egui::IconData {
    let bytes = include_bytes!("../../../assets/restframe-icon.png");
    let img = image::load_from_memory(bytes)
        .expect("embedded Restframe icon must be valid PNG")
        .to_rgba8();
    let (width, height) = img.dimensions();
    egui::IconData { rgba: img.into_raw(), width, height }
}

fn main() -> eframe::Result<()> {
    restframe::priority::init_low_priority_rayon_pool();
    std::thread::spawn(|| {
        restframe::priority::lower_current_thread_priority();
        restframe::engine::leftovers::remove();
    });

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
