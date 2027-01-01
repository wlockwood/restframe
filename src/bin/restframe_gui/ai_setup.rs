//! Gets the AI models when they are missing, and offers them once they are there.
use std::sync::Arc;
use std::time::Duration;

use eframe::egui;
use restframe::engine::downloads::{self, Download};

use crate::app::theme;
use crate::tips::WithTip;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Row {
    #[default]
    Hidden,
    /// Bytes downloaded, and bytes in all.
    Getting(u64, u64),
    /// The models are there, but the open clip does not use them.
    Ready,
}

/// What happened since the last look.
pub enum News {
    Ready,
    Failed(String),
}

/// What was clicked in the row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Asked {
    UseNow,
    Hide,
}

#[derive(Default)]
pub struct AiSetup {
    /// Whether the person turned off downloading without being asked.
    pub only_on_request: bool,
    pub row: Row,
    download: Option<Arc<Download>>,
}

fn megabytes(bytes: u64) -> u64 {
    bytes.div_ceil(1_000_000)
}

impl AiSetup {
    pub fn new(only_on_request: bool) -> Self {
        Self { only_on_request, ..Self::default() }
    }

    /// Get what is missing when Restframe starts.
    pub fn start_automatically(&mut self) {
        if !self.only_on_request && downloads::allowed() {
            self.start(false);
        }
    }

    fn start(&mut self, superpoint: bool) {
        if self.download.is_none() {
            self.download = Download::start(superpoint);
        }
    }

    pub fn poll(&mut self, ctx: &egui::Context) -> Option<News> {
        let download = self.download.as_ref()?;
        let Some(result) = download.result() else {
            let (done, total) = download.progress();
            self.row = Row::Getting(done, total);
            ctx.request_repaint_after(Duration::from_millis(200));
            return None;
        };
        let news = match result {
            Ok(()) => Some(News::Ready),
            Err(_) if download.cancelled() => None,
            Err(reason) => Some(News::Failed(reason.clone())),
        };
        self.download = None;
        self.row = Row::Hidden;
        news
    }

    pub fn stop(&mut self) {
        if let Some(download) = &self.download {
            download.cancel();
        }
    }

    /// One line at the top of the window while there is something to say.
    pub fn show_row(&mut self, ui: &mut egui::Ui) -> Option<Asked> {
        let mut asked = None;
        match self.row {
            Row::Hidden => return None,
            Row::Getting(done, total) => {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("Getting the AI models for better tracking and backgrounds").color(theme::INK_MID));
                    let share = done as f32 / total.max(1) as f32;
                    ui.add(
                        egui::ProgressBar::new(share)
                            .desired_width(220.0)
                            .text(format!("{} of {} MB", done / 1_000_000, megabytes(total))),
                    );
                    if ui
                        .small_button("Stop")
                        .tip("Stop downloading. Restframe keeps working with its built-in tracking, and tries again the next time it starts. You can turn that off in Settings.")
                        .clicked()
                    {
                        self.stop();
                    }
                });
            }
            Row::Ready => {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("The AI models are ready.").color(theme::OK));
                    if ui
                        .small_button("Use them for this clip")
                        .tip("Switch Solver and Canvas to the AI versions. The preview is worked out again. The next clip you open uses them anyway.")
                        .clicked()
                    {
                        asked = Some(Asked::UseNow);
                    }
                    if ui.small_button("×").tip("Hide this message.").clicked() {
                        asked = Some(Asked::Hide);
                    }
                });
            }
        }
        ui.add_space(4.0);
        asked
    }

    pub fn show_settings(&mut self, ui: &mut egui::Ui) {
        ui.label(egui::RichText::new("AI models").strong());
        let mut automatic = !self.only_on_request;
        ui.checkbox(&mut automatic, "Download missing AI models automatically")
            .tip("When Restframe starts, get the AI models and ONNX Runtime, which runs them, if they are missing. Your videos are never uploaded.");
        self.only_on_request = !automatic;

        let busy = self.download.is_some();
        let missing = Download::size(false);
        ui.horizontal(|ui| {
            if busy {
                ui.label("Downloading…");
            } else if missing == 0 {
                ui.label(egui::RichText::new("Nothing is missing.").color(theme::OK));
            } else if ui
                .button(format!("Download now ({} MB)", megabytes(missing)))
                .tip("Get the AI models and ONNX Runtime from the projects that publish them: GitHub, Hugging Face and NuGet.")
                .clicked()
            {
                self.start(false);
            }
        });
        let superpoint = Download::size(true);
        if superpoint == 0 || busy {
            return;
        }
        if ui
            .button(format!("Get SuperPoint ({} MB)", megabytes(superpoint)))
            .tip("Finds details in place of DISK. It is quicker, and a little better in the dark, but worse when there are flashes. Its license allows only noncommercial research and does not let you pass it on.")
            .clicked()
        {
            self.start(true);
        }
        ui.label(egui::RichText::new("For noncommercial research only.").small().color(theme::INK_DIM));
    }
}
