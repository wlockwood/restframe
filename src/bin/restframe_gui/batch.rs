//! The side panel that runs the current settings over many videos.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;

use crossbeam_channel::{Receiver, Sender, TryRecvError};
use eframe::egui;
use rayon::prelude::*;
use restframe::engine::batch::{self, BatchEvent, BatchJob, BatchSettings, Outcome};
use restframe::engine::estimate::{self, EstimateInput, SizeEstimate};
use restframe::engine::export::{ExportFormat, ExportOptions};
use restframe::engine::options::{CANVASES, SOLVERS};
use restframe::engine::pipeline::GuiParams;
use restframe::engine::timeline::Timeline;
use restframe::engine::timing::Workload;
use restframe::engine::video::{probe_video, VideoMetadata};
use restframe::progress::Progress;
use restframe::solver::TrackSolver;

use crate::job_view::LiveView;
use crate::output_ui::{export_format_combo, show_output_options, show_size_estimate};
use crate::timeline_bar::{new_bar_id, show_timeline};
use crate::tips::{Tip, WithTip};
use crate::app::{reveal_in_file_manager, show_phase_rows, theme, time_text};

enum ProbeState {
    Pending,
    Ready(Option<VideoMetadata>),
}

#[derive(Clone, PartialEq)]
enum Row {
    Waiting,
    Preparing,
    Rendering,
    Finished(Outcome),
}

struct Run {
    events: Receiver<(usize, BatchEvent)>,
    cancel: Arc<AtomicBool>,
    worker: JoinHandle<()>,
    current: usize,
    timing: Option<Arc<Progress>>,
    timeline: Arc<Timeline>,
    bar: egui::Id,
}

pub struct BatchPanel {
    inputs: Vec<PathBuf>,
    jobs: Vec<BatchJob>,
    rows: Vec<Row>,
    /// What `jobs` was planned for, because planning reads the disk.
    planned: Option<(ExportFormat, Option<PathBuf>)>,
    /// Result of the last folder scan or drop, when it needs explaining.
    message: Option<String>,
    beside_source: bool,
    folder: PathBuf,
    overwrite: bool,
    run: Option<Run>,
    probed: HashMap<PathBuf, ProbeState>,
    probe_tx: Sender<(PathBuf, Option<VideoMetadata>)>,
    probe_rx: Receiver<(PathBuf, Option<VideoMetadata>)>,
}

impl BatchPanel {
    pub fn new(folder: PathBuf) -> Self {
        let (probe_tx, probe_rx) = crossbeam_channel::unbounded();
        Self {
            inputs: Vec::new(),
            jobs: Vec::new(),
            rows: Vec::new(),
            planned: None,
            message: None,
            beside_source: true,
            folder,
            overwrite: false,
            run: None,
            probed: HashMap::new(),
            probe_tx,
            probe_rx,
        }
    }

    pub fn is_running(&self) -> bool {
        self.run.is_some()
    }

    /// The video being worked on.
    pub fn job(&self) -> Option<&Arc<Progress>> {
        self.run.as_ref()?.timing.as_ref()
    }

    /// Headline and detail for the main pane while a batch is running without a picture yet.
    pub fn waiting_status(&self) -> Option<(String, &'static str)> {
        let run = self.run.as_ref()?;
        if run.cancel.load(Ordering::Relaxed) {
            return Some(("Cancelling batch".into(), "Finishing the current step."));
        }
        if let Some(timing) = &run.timing {
            let name = self.jobs.get(run.current)
                .map_or_else(|| "Batch processing".into(), |job| file_name(&job.input));
            let detail = timing.snapshot()
                .and_then(|snap| snap.phases.into_iter().find(|p| p.active))
                .map_or("Preparing video", |p| crate::job_view::waiting(p.stage));
            return Some((name, detail));
        }
        let detail = if run.timeline.view().is_none() {
            "Measuring the videos"
        } else {
            "Starting the next video"
        };
        Some(("Batch processing".into(), detail))
    }

    /// Something is running, or finished and not yet dismissed.
    pub fn has_status(&self) -> bool {
        self.is_running() || self.rows.iter().any(|row| matches!(row, Row::Finished(_)))
    }

    pub fn dismiss(&mut self) {
        if !self.is_running() {
            self.rows.fill(Row::Waiting);
            self.planned = None;
        }
    }

    /// Add video files and the videos inside folders. Returns how many were found.
    pub fn add(&mut self, paths: &[PathBuf]) -> usize {
        if self.is_running() {
            return 0;
        }
        let (mut found, mut left_out, mut errors) = (Vec::new(), 0, Vec::new());
        for path in paths {
            if path.is_dir() {
                match batch::videos_in_folder(path) {
                    Ok(scan) => {
                        left_out += scan.left_out;
                        found.extend(scan.videos);
                    }
                    Err(e) => errors.push(format!("Could not read {}: {e}", path.display())),
                }
            } else if batch::is_video(path) {
                found.push(path.clone());
            }
        }
        if left_out > 0 {
            errors.push(format!("Left out {left_out} earlier Restframe results."));
        }
        if found.is_empty() {
            errors.push("No videos found.".into());
        }
        self.message = (!errors.is_empty()).then(|| errors.join(" "));
        let count = found.len();
        self.inputs.extend(found);
        self.planned = None;
        count
    }

    fn settings(
        &self,
        params: GuiParams,
        format: ExportFormat,
        options: ExportOptions,
        retain_audio: bool,
    ) -> BatchSettings {
        BatchSettings {
            output_dir: (!self.beside_source).then(|| self.folder.clone()),
            format,
            retain_audio,
            overwrite: self.overwrite,
            params,
            options,
        }
    }

    fn poll_probes(&mut self) {
        while let Ok((path, meta)) = self.probe_rx.try_recv() {
            self.probed.insert(path, ProbeState::Ready(meta));
        }
    }

    fn ensure_probed(&mut self, ctx: &egui::Context) {
        let missing: Vec<PathBuf> = self
            .jobs
            .iter()
            .filter(|job| !self.probed.contains_key(&job.input))
            .map(|job| job.input.clone())
            .collect();
        if missing.is_empty() {
            return;
        }
        for path in &missing {
            self.probed.insert(path.clone(), ProbeState::Pending);
        }
        let tx = self.probe_tx.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            restframe::priority::lower_current_thread_priority();
            missing.into_par_iter().for_each(|path| {
                let meta = probe_video(&path).ok();
                let _ = tx.send((path, meta));
                ctx.request_repaint();
            });
        });
    }

    fn job_estimate(
        &self,
        job: &BatchJob,
        params: &GuiParams,
        format: ExportFormat,
        options: ExportOptions,
        retain_audio: bool,
    ) -> Option<SizeEstimate> {
        let ProbeState::Ready(Some(meta)) = self.probed.get(&job.input)? else {
            return None;
        };
        let (width, height) = estimate::panogif_canvas_guess(meta.width, meta.height, params);
        let trimming = params.panogif && params.pano.trim_loop;
        let full_frames = Workload::of_video(meta).frames;
        let frames = if trimming {
            ((full_frames as f64) * 0.65).round().max(1.0) as usize
        } else {
            full_frames
        };
        Some(estimate::estimate_size(&EstimateInput {
            width,
            height,
            frames,
            fps: meta.fps,
            format,
            options,
            has_audio: retain_audio,
            is_panogif: params.panogif,
            subject_only_live: EstimateInput::subject_only(params),
            canvas_estimated: params.panogif,
            frames_estimated: trimming,
        }))
    }

    fn replan(&mut self, settings: &BatchSettings) {
        self.jobs = batch::plan(&self.inputs, settings);
        self.inputs = self.jobs.iter().map(|job| job.input.clone()).collect();
        self.rows = vec![Row::Waiting; self.jobs.len()];
        self.planned = Some((settings.format, settings.output_dir.clone()));
    }

    fn start(&mut self, settings: BatchSettings, ctx: &egui::Context) {
        self.replan(&settings);
        let (sender, events) = crossbeam_channel::unbounded();
        let cancel = Arc::new(AtomicBool::new(false));
        let jobs = self.jobs.clone();
        let stop = Arc::clone(&cancel);
        let timeline = Arc::new(Timeline::default());
        let progress = Arc::clone(&timeline);
        let ctx = ctx.clone();
        let worker = std::thread::spawn(move || {
            restframe::priority::lower_current_thread_priority();
            batch::run(&jobs, &settings, &stop, &progress, &mut |index, event| {
                let _ = sender.send((index, event));
                ctx.request_repaint();
            });
        });
        self.run = Some(Run { events, cancel, worker, current: 0, timing: None, timeline, bar: new_bar_id() });
    }

    #[cfg(test)]
    pub fn start_into(&mut self, folder: &Path, video: PathBuf, params: GuiParams, ctx: &egui::Context) {
        self.add(&[video]);
        (self.beside_source, self.folder) = (false, folder.to_path_buf());
        self.start(self.settings(params, ExportFormat::Mp4H264, ExportOptions::default(), false), ctx);
    }

    #[cfg(test)]
    pub fn set_running_for_test(&mut self, video: PathBuf, timing: Option<Arc<Progress>>) {
        self.jobs = vec![BatchJob { input: video.clone(), output: video, exists: false, problem: None }];
        self.rows = vec![if timing.is_some() { Row::Preparing } else { Row::Waiting }];
        self.run = Some(Run {
            events: crossbeam_channel::never(),
            cancel: Arc::new(AtomicBool::new(false)),
            worker: std::thread::spawn(|| {}),
            current: 0,
            timing,
            timeline: Arc::new(Timeline::default()),
            bar: new_bar_id(),
        });
    }

    /// Take in what the worker has reported since the last frame.
    pub fn poll(&mut self) {
        self.poll_probes();
        let Some(run) = &mut self.run else { return };
        loop {
            match run.events.try_recv() {
                Ok((index, event)) => {
                    run.current = index;
                    self.rows[index] = match event {
                        BatchEvent::Working { timing, total, .. } => {
                            run.timing = Some(timing);
                            if total == 0 { Row::Preparing } else { Row::Rendering }
                        }
                        BatchEvent::Finished(outcome) => {
                            run.timing = None;
                            Row::Finished(outcome)
                        }
                    };
                }
                Err(TryRecvError::Empty) => return,
                Err(TryRecvError::Disconnected) => break,
            }
        }
        if let Some(run) = self.run.take() {
            let _ = run.worker.join();
        }
        // The button counts what is still to do, such as failed videos.
        for job in &mut self.jobs {
            job.exists = job.output.exists();
        }
    }

    /// Stop and wait, so the extracted frames of the current video are deleted.
    pub fn shutdown(&mut self) {
        if let Some(run) = self.run.take() {
            run.cancel.store(true, Ordering::Relaxed);
            let _ = run.worker.join();
        }
    }

    fn count(&self, wanted: impl Fn(&Outcome) -> bool) -> usize {
        self.rows.iter().filter(|row| matches!(row, Row::Finished(outcome) if wanted(outcome))).count()
    }

    pub fn show_status(&self, ui: &mut egui::Ui) {
        let total = self.rows.len();
        let finished = self.count(|_| true);
        if let Some(run) = &self.run {
            let cancelling = run.cancel.load(Ordering::Relaxed);
            let name = self.jobs.get(run.current).map_or(String::new(), |job| file_name(&job.input));
            let view = run.timeline.view();
            ui.horizontal_wrapped(|ui| {
                let title = if cancelling {
                    "Cancelling batch".to_string()
                } else {
                    format!("Batch · video {} of {total}", (run.current + 1).min(total))
                };
                ui.label(egui::RichText::new(title).strong());
                ui.label(name);
                if let Some(view) = &view {
                    let mut text = format!("{:.0}%", (view.position * 100.0).floor());
                    if !cancelling {
                        text += &format!(" · ETA {}", time_text(view.remaining));
                    }
                    ui.label(egui::RichText::new(text).monospace());
                }
            });
            if let Some(view) = &view {
                show_timeline(ui, run.bar, view, |job| self.jobs.get(job).map(|job| file_name(&job.input)));
            } else {
                ui.label(egui::RichText::new("Measuring the videos").color(theme::INK_MID));
            }
            // Frames are unpacked and counted without an event for each.
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(100));
        } else if finished > 0 {
            let failed = self.count(|outcome| matches!(outcome, Outcome::Failed(_)));
            let mut parts = vec![format!("{} saved", self.count(|outcome| matches!(outcome, Outcome::Done { .. })))];
            for (count, label) in [
                (self.count(|outcome| *outcome == Outcome::Skipped), "skipped"),
                (failed, "failed"),
                (self.count(|outcome| *outcome == Outcome::Cancelled), "cancelled"),
            ] {
                if count > 0 {
                    parts.push(format!("{count} {label}"));
                }
            }
            let tint = if failed > 0 { theme::DANGER } else { theme::OK };
            ui.label(egui::RichText::new(format!("Batch finished: {}", parts.join(", "))).strong().color(tint));
        }
    }

    /// Draws the panel. Returns true when the user wants to go back.
    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        params: GuiParams,
        format: &mut ExportFormat,
        options: &mut ExportOptions,
        retain_audio: &mut bool,
        live: &mut LiveView,
        blocked: Option<&str>,
    ) -> bool {
        let mut close = false;
        ui.horizontal(|ui| {
            ui.heading("Batch videos");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                close = ui.button("Back to settings")
                    .tip(Tip::new("Close this and go back to the picture settings. A running batch carries on.").keys("Esc"))
                    .clicked();
            });
        });
        ui.separator();

        if self.has_status() {
            self.show_status(ui);
            if let Some(run) = &self.run {
                let cancelling = run.cancel.load(Ordering::Relaxed);
                let label = if cancelling { "Cancelling…" } else { "Cancel batch" };
                if ui.add_enabled(!cancelling, egui::Button::new(label))
                    .tip_or("Stop now. Finished videos are kept.", "Stopping. This can take a moment.")
                    .clicked()
                {
                    run.cancel.store(true, Ordering::Relaxed);
                }
                live.checkbox(ui);
            }
            ui.separator();
        }

        let running = self.is_running();
        egui::ScrollArea::vertical().id_salt("batch_controls").show(ui, |ui| {
            if !running {
                self.show_setup(ui, params, format, options, retain_audio, blocked);
            }
            self.show_list(ui, &params, *format, *options, *retain_audio);
            if let Some(phases) = self.run.as_ref().and_then(|run| run.timing.as_ref()).and_then(|t| t.snapshot()) {
                ui.separator();
                show_phase_rows(ui, "Current video", &phases);
            }
        });
        close
    }

    fn show_setup(
        &mut self,
        ui: &mut egui::Ui,
        params: GuiParams,
        format: &mut ExportFormat,
        options: &mut ExportOptions,
        retain_audio: &mut bool,
        blocked: Option<&str>,
    ) {
        self.poll_probes();
        ui.horizontal(|ui| {
            if ui.button("Add videos…").tip("Pick one or more video files. You can also drop them on the window.").clicked() {
                let picked = rfd::FileDialog::new()
                    .add_filter("Video files", batch::VIDEO_EXTENSIONS)
                    .pick_files();
                if let Some(paths) = picked {
                    self.add(&paths);
                }
            }
            if ui.button("Add folder…").tip("Add every video in a folder. Folders inside it are not searched.").clicked() {
                if let Some(path) = rfd::FileDialog::new().pick_folder() {
                    self.add(&[path]);
                }
            }
            if ui.add_enabled(!self.inputs.is_empty(), egui::Button::new("Clear"))
                .tip_or("Empty the list. The video files are not deleted.", "The list is already empty.")
                .clicked() {
                self.inputs.clear();
                self.probed.clear();
                self.message = None;
                self.planned = None;
            }
        });
        if let Some(message) = &self.message {
            ui.label(egui::RichText::new(message).small().color(theme::WARN));
        }
        ui.separator();

        ui.label("Save results");
        ui.radio_value(&mut self.beside_source, true, "Beside each video")
            .tip("Save each result in the same folder as its video, with _restframe added to the name.");
        ui.horizontal(|ui| {
            ui.radio_value(&mut self.beside_source, false, "In one folder")
                .tip("Save all results together in a folder you choose.");
            if !self.beside_source {
                if ui.button("Browse…").tip("Choose the folder to save in.").clicked() {
                    if let Some(path) = rfd::FileDialog::new().set_directory(&self.folder).pick_folder() {
                        self.folder = path;
                    }
                }
                let folder = self.folder.to_string_lossy();
                ui.add(egui::Label::new(egui::RichText::new(folder.as_ref()).monospace()).truncate())
                    .tip(folder.to_string());
            }
        });
        ui.horizontal(|ui| {
            ui.label("Format");
            export_format_combo(ui, "batch_fmt_combo", format);
        });
        ui.checkbox(retain_audio, "Keep audio")
            .tip("Keep the sound of each video. Works for MP4 and MOV; image sequences save a .wav beside them. GIF and WebP have no sound.");
        ui.checkbox(&mut self.overwrite, "Replace existing results")
            .tip("Make every result again and overwrite the old ones. When off, videos that already have a result are skipped, even if you have changed the settings.");

        ui.add_space(4.0);
        show_output_options(ui, "batch", *format, options);

        ui.separator();
        ui.label(egui::RichText::new(describe(&params)).color(theme::ACCENT))
            .tip("Every video uses your settings from the main panel, as they are when you start.");
        if params.panogif && params.pano.solver == TrackSolver::AffineLk {
            ui.label(egui::RichText::new(
                "Affine LK fails on videos with cuts or whip pans. KLT + rotation BA copes with more footage.",
            ).small().color(theme::INK_MID));
        }

        let settings = self.settings(params, *format, *options, *retain_audio);
        if self.planned.as_ref() != Some(&(settings.format, settings.output_dir.clone())) {
            self.replan(&settings);
        }
        self.ensure_probed(ui.ctx());

        let ready_jobs: Vec<&BatchJob> = self.jobs.iter()
            .filter(|job| job.problem.is_none() && (self.overwrite || !job.exists))
            .collect();
        let ready = ready_jobs.len();

        if ready > 0 {
            let pending = ready_jobs
                .iter()
                .any(|job| matches!(self.probed.get(&job.input), None | Some(ProbeState::Pending)));
            let estimates: Vec<SizeEstimate> = ready_jobs
                .iter()
                .filter_map(|job| self.job_estimate(job, &params, *format, *options, *retain_audio))
                .collect();
            ui.add_space(2.0);
            if let Some(total_est) = estimate::sum_estimates(&estimates) {
                let label = if pending {
                    format!("Estimated total ({}/{ready} measured)", estimates.len())
                } else if estimates.len() < ready {
                    format!("Estimated total ({}/{ready} measured)", estimates.len())
                } else {
                    "Estimated total".to_string()
                };
                let detail_tip = format!(
                    "Estimated combined size for {} video{} ({} output frames). Actual size varies with panorama size, motion and fine detail.",
                    estimates.len(),
                    if estimates.len() == 1 { "" } else { "s" },
                    total_est.out_frames,
                );
                let advice = estimate::advice(*format, *options, &total_est, params.panogif, ready);
                let dest_folder = if !self.beside_source {
                    Some(self.folder.as_path())
                } else {
                    ready_jobs.first().and_then(|job| job.output.parent())
                };
                let disk_free = dest_folder.and_then(batch::free_space);
                show_size_estimate(ui, &label, &total_est, detail_tip, advice, disk_free);
            } else if pending {
                ui.label(egui::RichText::new("Estimating output size…").small().color(theme::INK_MID))
                    .tip("Reading video lengths and dimensions in the background.");
            } else {
                ui.label(egui::RichText::new("Size estimate unavailable").small().color(theme::INK_DIM))
                    .tip("Could not read video dimensions or length to estimate output size.");
            }
            ui.add_space(2.0);
        }

        ui.horizontal(|ui| {
            let label = match ready {
                1 => "Process 1 video".to_string(),
                _ => format!("Process {ready} videos"),
            };
            let reason = blocked.unwrap_or(if self.jobs.is_empty() {
                "Add some videos first."
            } else {
                "Every video already has a result. Turn on Replace existing results to redo them."
            });
            if ui.add_enabled(ready > 0 && blocked.is_none(), egui::Button::new(label))
                .tip_or("Start working through the list. You can keep using Restframe while it runs.", reason.to_string())
                .clicked()
            {
                self.start(settings, ui.ctx());
            }
            if self.count(|outcome| matches!(outcome, Outcome::Done { .. })) > 0
                && ui.button("Show in folder").tip("Open the folder with the finished videos.").clicked()
            {
                let saved = self.rows.iter().position(|row| matches!(row, Row::Finished(Outcome::Done { .. })));
                if let Some(folder) = saved.and_then(|index| self.jobs[index].output.parent()) {
                    reveal_in_file_manager(folder);
                }
            }
        });
        ui.separator();
    }

    fn show_list(
        &mut self,
        ui: &mut egui::Ui,
        params: &GuiParams,
        format: ExportFormat,
        options: ExportOptions,
        retain_audio: bool,
    ) {
        if self.jobs.is_empty() {
            ui.label(egui::RichText::new("Add videos or a folder, or drop them on the window.").color(theme::INK_DIM));
            return;
        }
        let running = self.is_running();
        let mut remove = None;
        for (index, (job, row)) in self.jobs.iter().zip(&self.rows).enumerate() {
            let est = matches!(row, Row::Waiting)
                .then(|| self.job_estimate(job, params, format, options, retain_audio))
                .flatten();
            let (status, tint, detail) = match row {
                Row::Preparing => ("Reading video", theme::WARN, None),
                Row::Rendering => ("Processing", theme::ACCENT, None),
                Row::Finished(Outcome::Done { warning: None }) => ("Saved", theme::OK, None),
                Row::Finished(Outcome::Done { warning }) => ("Saved, check it", theme::WARN, warning.as_deref()),
                Row::Finished(Outcome::Skipped) => ("Skipped", theme::INK_DIM, None),
                Row::Finished(Outcome::Failed(reason)) => ("Failed", theme::DANGER, Some(reason.as_str())),
                Row::Finished(Outcome::Cancelled) => ("Cancelled", theme::INK_DIM, None),
                Row::Waiting if job.problem.is_some() => ("Cannot run", theme::DANGER, job.problem.as_deref()),
                Row::Waiting if job.exists && self.overwrite => ("Will be replaced", theme::WARN, None),
                Row::Waiting if job.exists => ("Has a result, will be skipped", theme::INK_DIM, None),
                Row::Waiting => ("Waiting", theme::INK_DIM, None),
            };
            let mut row_tip = format!("{}\nSaves to {}", job.input.display(), job.output.display());
            if let Some(est) = est {
                row_tip.push_str(&format!(
                    "\nEst. {} ({} × {} px, {} frames @ {:.1} fps)",
                    estimate::format_range(&est),
                    est.out_width,
                    est.out_height,
                    est.out_frames,
                    est.out_fps,
                ));
            }
            ui.horizontal(|ui| {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if !running && ui.small_button("×").tip("Take this video off the list. The file is not deleted.").clicked() {
                        remove = Some(index);
                    }
                    if let Some(est) = est.filter(|_| job.problem.is_none() && (self.overwrite || !job.exists)) {
                        ui.label(
                            egui::RichText::new(format!("~{}", estimate::format_bytes(est.typical_bytes)))
                                .small()
                                .color(theme::INK_DIM),
                        );
                    }
                    ui.label(egui::RichText::new(status).small().color(tint));
                    ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                        ui.add(egui::Label::new(file_name(&job.input)).truncate())
                            .tip(row_tip);
                    });
                });
            });
            if let Some(detail) = detail {
                ui.label(egui::RichText::new(detail).small().color(tint));
            }
        }
        if let Some(index) = remove {
            self.inputs.remove(index);
            self.planned = None;
        }
    }
}

fn file_name(path: &Path) -> String {
    path.file_name().unwrap_or(path.as_os_str()).to_string_lossy().into_owned()
}

fn describe(params: &GuiParams) -> String {
    if params.panogif {
        let solver = SOLVERS.iter().find(|choice| choice.0 == params.pano.solver).map_or("", |choice| choice.2);
        let canvas = CANVASES.iter().find(|choice| choice.0 == params.pano.canvas).map_or("", |choice| choice.2);
        let trim = if params.pano.trim_loop { " · trimmed for loop" } else { "" };
        return format!("Panogif · {solver} · {canvas}{trim}");
    }
    let mut text = "Border fill".to_string();
    if params.rotation_degrees != 0.0 {
        text += &format!(" · rotated {:.1}°", params.rotation_degrees);
    }
    if params.scale != 1.0 {
        text += &format!(" · scaled {:.2}×", params.scale);
    }
    if params.pan_x != 0.0 || params.pan_y != 0.0 {
        text += &format!(" · shifted {:.0}, {:.0}", params.pan_x, params.pan_y);
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires FFmpeg on PATH"]
    fn a_batch_reports_every_video_and_can_be_repeated() {
        let dir = std::env::temp_dir().join(format!("restframe-batch-panel-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let made = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=160x120:r=12:d=1", "-pix_fmt", "yuv420p"])
            .arg(dir.join("good.mp4"))
            .status()
            .unwrap();
        assert!(made.success());
        std::fs::write(dir.join("bad.mp4"), "not a video").unwrap();

        let ctx = egui::Context::default();
        let mut panel = BatchPanel::new(dir.clone());
        assert_eq!(panel.add(std::slice::from_ref(&dir)), 2);
        let finish = |panel: &mut BatchPanel| {
            panel.start(panel.settings(GuiParams::default(), ExportFormat::Mp4H264, ExportOptions::default(), true), &ctx);
            while panel.is_running() {
                panel.poll();
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            panel.rows.clone()
        };
        let rows = finish(&mut panel);
        assert!(matches!(rows[0], Row::Finished(Outcome::Failed(_))));
        assert!(rows[1] == Row::Finished(Outcome::Done { warning: None }));
        assert!(dir.join("good_restframe.mp4").is_file());
        assert!(finish(&mut panel)[1] == Row::Finished(Outcome::Skipped));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
