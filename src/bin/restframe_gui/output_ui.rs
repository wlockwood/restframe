//! Shared export format selector, collapsible output options, and size estimate display.

use eframe::egui;
use restframe::engine::estimate::{format_bytes, format_range, FormatAdvice, SizeEstimate};
use restframe::engine::export::{
    ExportFormat, ExportOptions, ExportQuality, ExportSpeed, FrameRateCap, MaxResolution,
};

use crate::app::theme;
use crate::tips::{Tip, WithTip};

const FORMATS: &[(ExportFormat, &str)] = &[
    (
        ExportFormat::Mp4H264,
        "The safe choice. Fast to encode and plays on nearly every phone, computer and website. Larger than H.265 or AV1 on big static panoramas.",
    ),
    (
        ExportFormat::Mp4H265,
        "Great for panogifs: often 2–3× smaller than H.264 on large static panoramas at similar quality. Plays on most modern phones and desktops, though some older browsers cannot play it.",
    ),
    (
        ExportFormat::Mp4Av1,
        "Smallest files for mostly-static panogifs — up to 4–6× smaller than H.264 — and fast on large canvases. Plays in modern browsers and newer devices.",
    ),
    (
        ExportFormat::Webp,
        "Animated image that auto-loops in modern browsers and chats. Full color, transparency and 5–30× smaller than GIF. No sound, and slower to encode on large panoramas.",
    ),
    (
        ExportFormat::Gif,
        "A looping animation that plays almost anywhere, such as older chats and web pages. No sound, fewer colors and very large files at full size.",
    ),
    (
        ExportFormat::MovProRes,
        "Very high quality for further editing in programs such as DaVinci Resolve or Final Cut. Encodes every frame in full, so files are very large.",
    ),
    (
        ExportFormat::PngSequence,
        "One picture per frame, with no quality loss. Keeps see-through areas.",
    ),
    (
        ExportFormat::JpegSequence,
        "One picture per frame. Smaller than PNG, with a slight loss of quality.",
    ),
    (
        ExportFormat::TiffSequence,
        "One picture per frame, with no quality loss. Uncompressed and larger than PNG, for programs that prefer TIFF. Keeps see-through areas.",
    ),
];

pub(crate) fn export_format_combo(ui: &mut egui::Ui, salt: &str, format: &mut ExportFormat) {
    egui::ComboBox::from_id_salt(salt)
        .truncate()
        .selected_text(format.label())
        .show_ui(ui, |ui| {
            for &(option, desc) in FORMATS {
                let available = option.is_available();
                let mut tip = Tip::new(desc);
                if !available {
                    tip = tip.needs("Your copy of FFmpeg does not include this encoder.");
                }
                ui.add_enabled_ui(available, |ui| {
                    ui.selectable_value(format, option, option.label()).tip_beside(tip);
                });
            }
        })
        .response
        .tip("The kind of file to save. H.264 plays everywhere. H.265 and AV1 make much smaller panogifs. WebP is a much smaller alternative to GIF.");
}

/// A batch may contain clips both with and without audio.
pub(crate) fn show_audio(ui: &mut egui::Ui, format: ExportFormat, source_audio: Option<bool>, keep: &mut bool) {
    if !format.supports_audio() {
        let name = if format == ExportFormat::Webp { "WebP" } else { "GIF" };
        ui.label(format!("No audio track — {name} is silent."))
            .tip("Choose MP4 or MOV to include sound in the video.");
    } else if source_audio == Some(false) {
        ui.label("No audio — the source is silent.")
            .tip("There is no audio track to export.");
    } else {
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(keep, "Keep audio")
                .tip("Include sound from the selected frames when the source has audio.");
            let status = match (*keep, format.is_video(), source_audio) {
                (false, _, _) => "Export without audio",
                (true, true, Some(_)) => "Audio track included in video",
                (true, false, Some(_)) => "Audio saved as a separate WAV",
                (true, true, None) => "Audio track in video if available",
                (true, false, None) => "Separate WAV if audio is available",
            };
            ui.label(status);
        });
    }
}

#[test]
fn output_audio_follows_format_and_source_without_changing_preference() {
    use ExportFormat::*;
    let ctx = egui::Context::default();
    for (format, source, keep, expected) in [
        (Mp4H264, Some(true), true, "Audio track included in video"),
        (MovProRes, Some(true), false, "Export without audio"),
        (Mp4Av1, Some(false), true, "No audio — the source is silent."),
        (Gif, Some(true), true, "No audio track — GIF is silent."),
        (Webp, None, true, "No audio track — WebP is silent."),
        (JpegSequence, Some(true), true, "Audio saved as a separate WAV"),
        (PngSequence, None, true, "Separate WAV if audio is available"),
        (Mp4H265, None, true, "Audio track in video if available"),
    ] {
        let mut preference = keep;
        let output = ctx.run(Default::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| show_audio(ui, format, source, &mut preference));
        });
        assert!(output.shapes.iter().any(|s| matches!(&s.shape, egui::Shape::Text(t) if t.galley.job.text == expected)), "{expected}");
        assert_eq!(preference, keep);
    }
}

/// Collapsible section for controlling quality, encoding speed, max dimensions and frame rate.
pub(crate) fn show_output_options(
    ui: &mut egui::Ui,
    salt: &str,
    format: ExportFormat,
    options: &mut ExportOptions,
) {
    let title = if options.is_default() {
        "Output options".to_string()
    } else {
        format!("Output options · {}", options.summary())
    };
    egui::CollapsingHeader::new(title)
        .id_salt((salt, "encoding_options"))
        .default_open(salt == "export")
        .show(ui, |ui| {
            ui.add_space(2.0);
            egui::Grid::new((salt, "output_options_grid"))
                .num_columns(2)
                .min_col_width(82.0)
                .spacing([10.0, 6.0])
                .show(ui, |ui| {
                    // Quality
                    let q_enabled = format.supports_quality();
                    let q_tip = if q_enabled {
                        Tip::new("Balances visual fidelity against file size.")
                    } else {
                        Tip::new("Balances visual fidelity against file size.")
                            .needs("Lossless PNG and TIFF always save full quality.")
                    };
                    ui.label("Quality").tip(q_tip.clone());
                    ui.add_enabled_ui(q_enabled, |ui| {
                        egui::ComboBox::from_id_salt((salt, "out_quality"))
                            .width(ui.available_width().min(190.0))
                            .selected_text(options.quality.label())
                            .show_ui(ui, |ui| {
                                for (value, desc) in [
                                    (ExportQuality::Compact, "Smaller files with slightly softer detail. Good for sharing in chats and on the web."),
                                    (ExportQuality::Balanced, "The default sweet spot: visually sharp while keeping files reasonable."),
                                    (ExportQuality::High, "Near-original quality for archiving or further editing. Larger files."),
                                ] {
                                    ui.selectable_value(&mut options.quality, value, value.label()).tip_beside(desc);
                                }
                            })
                            .response
                            .tip(q_tip);
                    });
                    ui.end_row();

                    // Encoding speed
                    let s_enabled = format.supports_speed();
                    let s_tip = if s_enabled {
                        Tip::new("Trades export time for slightly smaller files.")
                    } else {
                        Tip::new("Trades export time for slightly smaller files.")
                            .needs("This format does not have an encoder speed setting.")
                    };
                    ui.label("Speed").tip(s_tip.clone());
                    ui.add_enabled_ui(s_enabled, |ui| {
                        egui::ComboBox::from_id_salt((salt, "out_speed"))
                            .width(ui.available_width().min(190.0))
                            .selected_text(options.speed.label())
                            .show_ui(ui, |ui| {
                                for (value, desc) in [
                                    (ExportSpeed::Fast, "Finishes encoding faster with slightly larger files."),
                                    (ExportSpeed::Balanced, "Good mix of encoding speed and file size."),
                                    (ExportSpeed::Small, "Spends longer compressing for the smallest file size."),
                                ] {
                                    ui.selectable_value(&mut options.speed, value, value.label()).tip_beside(desc);
                                }
                            })
                            .response
                            .tip(s_tip);
                    });
                    ui.end_row();

                    // Max size
                    let m_tip = "Caps the longest edge while keeping proportions. Never enlarges smaller canvases. Shrinking cuts size and export time dramatically.";
                    ui.label("Max size").tip(m_tip);
                    egui::ComboBox::from_id_salt((salt, "out_max_edge"))
                        .width(ui.available_width().min(190.0))
                        .selected_text(options.max_edge.label())
                        .show_ui(ui, |ui| {
                            for (value, desc) in [
                                (MaxResolution::Original, "Keep the full canvas resolution."),
                                (MaxResolution::Px3840, "Shrink if larger than 3840 px on the longest side."),
                                (MaxResolution::Px1920, "Shrink if larger than 1920 px on the longest side. Great for video sharing."),
                                (MaxResolution::Px1280, "Shrink if larger than 1280 px on the longest side. Cuts size and GIF/WebP time sharply."),
                                (MaxResolution::Px720, "Shrink if larger than 720 px on the longest side. Best for compact GIFs and chats."),
                            ] {
                                ui.selectable_value(&mut options.max_edge, value, value.label()).tip_beside(desc);
                            }
                        })
                        .response
                        .tip(m_tip);
                    ui.end_row();

                    // Frame rate cap
                    let f_enabled = format.is_video();
                    let f_tip = if f_enabled {
                        Tip::new("Caps the output frame rate. Only lowers faster sources. Halving FPS cuts GIF and WebP size and time sharply.")
                    } else {
                        Tip::new("Caps the output frame rate.")
                            .needs("Image sequences keep every frame in the export range.")
                    };
                    ui.label("Frame rate").tip(f_tip.clone());
                    ui.add_enabled_ui(f_enabled, |ui| {
                        egui::ComboBox::from_id_salt((salt, "out_fps_cap"))
                            .width(ui.available_width().min(190.0))
                            .selected_text(options.fps_cap.label())
                            .show_ui(ui, |ui| {
                                for (value, desc) in [
                                    (FrameRateCap::Original, "Keep the source frame rate."),
                                    (FrameRateCap::Fps30, "Cap at 30 frames per second."),
                                    (FrameRateCap::Fps24, "Cap at 24 frames per second."),
                                    (FrameRateCap::Fps15, "Cap at 15 frames per second. Good balance for animated WebP and GIF."),
                                    (FrameRateCap::Fps12, "Cap at 12 frames per second. Smallest and fastest for GIF and WebP."),
                                ] {
                                    ui.selectable_value(&mut options.fps_cap, value, value.label()).tip_beside(desc);
                                }
                            })
                            .response
                            .tip(f_tip);
                    });
                    ui.end_row();
                });
            ui.add_space(2.0);
        })
        .header_response
        .tip("Adjust quality, encoding speed, maximum size and frame rate to control file size and export time.");
}

/// Display the estimated output size, optional disk-space warning, and format suggestion.
pub(crate) fn show_size_estimate(
    ui: &mut egui::Ui,
    label: &str,
    est: &SizeEstimate,
    detail_tip: String,
    advice: Option<FormatAdvice>,
    disk_free: Option<u64>,
) {
    ui.horizontal_wrapped(|ui| {
        ui.label(egui::RichText::new(format!("{label}:")).small().color(theme::INK_MID))
            .tip(detail_tip.clone());
        ui.label(egui::RichText::new(format_range(est)).small().strong().color(theme::INK))
            .tip(detail_tip);
    });
    if let Some(free) = disk_free {
        if est.high_bytes > free.saturating_mul(8) / 10 {
            ui.label(
                egui::RichText::new(format!("Only {} free on the destination drive.", format_bytes(free)))
                    .small()
                    .color(theme::WARN),
            );
        }
    }
    if let Some(adv) = advice {
        let color = if adv.warning { theme::WARN } else { theme::INK_MID };
        ui.label(egui::RichText::new(adv.text).small().color(color));
    }
}
