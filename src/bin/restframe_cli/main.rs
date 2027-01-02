//! Restframe CLI — Headless command-line engine for PanoGIF and Panorama creation.
//!
//! Designed for integration with Adobe Photoshop Lightroom Classic, automated
//! batch rendering, and headless command-line workflows.

use std::fs;
use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use crossbeam_channel::RecvTimeoutError;

use restframe::engine::batch::{self, BatchEvent, BatchSettings, Outcome};
use restframe::engine::downloads::{self, Download};
use restframe::engine::timeline::Timeline;
use restframe::engine::export::{
    refuse_to_replace_source, save_image_to_disk, start_export_cancellable, ExportConfig, ExportFormat,
    ExportOptions, ExportProgress, ExportQuality, ExportSpeed, FrameRateCap, MaxResolution,
};
use restframe::engine::pipeline::{render_consensus_panorama, FrameSource, GuiParams, PipelineScratch};
use restframe::engine::sequence::{ImageSequence, MediaSequence};
use restframe::engine::video::VideoSequence;
use restframe::params::MotionMode;
use restframe::tracking::TrackModel;
use restframe::engine::options::*;
use restframe::solver::TrackSolver;
use restframe::panogif::CanvasMode;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CliMode {
    PanoGif,
    Panorama,
}

#[derive(Clone, Debug)]
struct CliArgs {
    manifest_path: Option<PathBuf>,
    input_files: Vec<PathBuf>,
    input_dir: Option<PathBuf>,
    video_path: Option<PathBuf>,
    batch_videos: Vec<PathBuf>,
    batch_dir: Option<PathBuf>,
    overwrite: bool,

    output_dir: Option<PathBuf>,
    output_name: Option<String>,
    output_file: Option<PathBuf>,
    format: Option<ExportFormat>,
    export_options: ExportOptions,

    mode: CliMode,
    pano: PanoOptions,
    models_dir: Option<PathBuf>,
    motion_mode: MotionMode,
    track_model: TrackModel,
    exposure_equalize: bool,
    show_live: bool,
    bg_mode: u8,
    fps: Option<f32>,
    start_frame: Option<usize>,
    end_frame: Option<usize>,
    pano_span: i32,

    progress_json: bool,
    cancel_file: Option<PathBuf>,
    benchmark: bool,
    ml_check: bool,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            manifest_path: None,
            input_files: Vec::new(),
            input_dir: None,
            video_path: None,
            batch_videos: Vec::new(),
            batch_dir: None,
            overwrite: false,

            output_dir: None,
            output_name: None,
            output_file: None,
            format: None,
            export_options: ExportOptions::default(),

            mode: CliMode::PanoGif,
            pano: PanoOptions::default(),
            models_dir: None,
            motion_mode: MotionMode::Hybrid,
            track_model: TrackModel::Auto,
            exposure_equalize: true,
            show_live: true,
            bg_mode: 0,
            fps: None,
            start_frame: None,
            end_frame: None,
            pano_span: 48,

            progress_json: false,
            cancel_file: None,
            benchmark: false,
            ml_check: false,
        }
    }
}

fn print_help() {
    println!("Restframe CLI — Video stabilization that pins the scene, not the frame (Panogif & Static Panorama)");
    println!();
    println!("USAGE:");
    println!("    restframe-cli [OPTIONS]");
    println!();
    println!("INPUT OPTIONS (Choose one):");
    println!("    --manifest <FILE>        Path to text file containing list of input image paths");
    println!("    --inputs <FILES...>      One or more input image files");
    println!("    --dir <DIR>              Directory of input images (sorted naturally)");
    println!("    --video <FILE>           Input video file (MP4, MOV, etc.)");
    println!();
    println!("BATCH INPUT (Process many videos with the same settings, one after another):");
    println!("    --videos <FILES...>      One or more video files");
    println!("    --video-dir <DIR>        Every video directly inside a folder");
    println!("    --overwrite              Replace results that already exist (default: skip them)");
    println!("    Results are named <video>_restframe and saved beside each video, or in --output-dir.");
    println!("    The default format is mp4. Works with --mode panogif only.");
    println!();
    println!("OUTPUT OPTIONS:");
    println!("    --output-file <FILE>     Full destination output path (e.g. out.gif, out.mp4, out.tif)");
    println!("    --output-dir <DIR>       Destination output directory (default: current dir)");
    println!("    --output-name <NAME>     Base output filename (without extension)");
    println!("    --format <FORMAT>        Export format (default: gif, or png with --mode panorama)");
    println!("                             Choices: gif, webp, mp4, mp4-h265, mp4-av1, mov-prores, tiff, png, jpeg");
    println!("    --quality <LEVEL>        Output quality: compact, balanced (default), high");
    println!("    --encode-speed <MODE>    Encoder speed vs size: fast, balanced (default), small");
    println!("    --max-size <PIXELS>      Cap longest edge: original (default), 3840, 1920, 1280, 720");
    println!("    --max-fps <FPS>          Cap output frame rate: original (default), 30, 24, 15, 12");
    println!();
    println!("PROCESSING OPTIONS:");
    println!("    --mode <MODE>            Processing mode (default: panogif)");
    println!("                             Choices: panogif, panorama (static consensus panorama)");
    println!("    --track-solver <NAME>    adaptive-ba, affine-lk, klt-ba, dis-ba, sift-ba, ml-ba");
    println!("                             Default: adaptive-ba (uses AI matching when installed, with DIS fallback)");
    println!("    --projection <MODE>      auto (default), planar, cylindrical, stacked-360, little-planet");
    println!("    --no-wrap-360            Unroll 360°+ cylindrical panoramas instead of wrapping modulo 360°");
    println!("    --seam-angle <auto|DEG>  Break/rotation azimuth in degrees (0..360) for 360° layouts (default: auto)");
    println!("    --stack-rows <auto|N>    Row count for stacked-360: auto (default) or 2..4");
    println!("    --straighten-360 <PCT>   Reduce broad vertical waves in 360° strips, 0..100 (default: 0)");
    println!("    --structure-360          Guide straightening with repeated edges (80% unless explicitly set)");
    println!("    --trim-360 <PCT>         Maximum row height to crop from uneven edges, 0..50 (default: 0)");
    println!("    --stack-overlap <PCT>    Horizontal overlap between stacked rows in percent, 0..25 (default: 10)");
    println!("    --stack-mirror           Mirror alternating rows horizontally for continuous flow in stacked-360");
    println!("    --stack-separator <PX>   Separator bar thickness in pixels between stacked rows, 0..32 (default: 8)");
    println!("    --canvas-mode <MODE>     first-writer, medoid, motion-masked, ml");
    println!("                             Default: ml if the AI models can run here, or else medoid.");
    println!("                             With affine-lk the default is always first-writer");
    println!("    --full-canvas            Show the whole panorama from the first frame instead of revealing it");
    println!("    --trim-for-loop          Cut to the frames that loop with the least visible jump.");
    println!("                             Shows the whole panorama throughout. --start-frame and --end-frame limit the search");
    println!("    --crop-to-subject        Show only the part of the panorama the subject passes through");
    println!("    --crop-room <PERCENT>    Space around the subject, as a percentage of its size (default: 25).");
    println!("                             Lower is tighter. Turns on --crop-to-subject");
    println!("    --live-mode <MODE>       box (default), feathered, subject, viewfinder");
    println!("    --diagnostic <VIEW>      none (default), tracks, matte, seam");
    println!("    --polish-to-canvas       Refine each frame against the revealed panorama");
    println!("    --mesh                   Local parallax correction (experimental)");
    println!("    --no-lens-correction     Never correct lens distortion. By default it is corrected in shots");
    println!("                             that show it clearly. Needs a BA solver");
    println!("    --ml-models-dir <DIR>    Directory containing optional ONNX models");
    #[cfg(feature = "ml")]
    println!("    --ml-download            Get the AI models and ONNX Runtime now, and exit. Exports also do this");
    #[cfg(feature = "ml")]
    println!("                             when they are missing");
    #[cfg(feature = "ml")]
    println!("    --ml-download-superpoint Get SuperPoint to use instead of DISK, and exit. Its license allows only");
    #[cfg(feature = "ml")]
    println!("                             noncommercial research");
    println!("    --no-download            Never download anything. Setting RESTFRAME_NO_DOWNLOAD=1 does the same");
    #[cfg(feature = "ml")]
    println!("    --ml-check               Time the ML models on each device here, and exit");
    println!("    --benchmark              Run a ~30-second CPU, GPU, memory, and disk benchmark for Restframe, and exit");
    println!("    --motion-mode <MODE>     Motion alignment mode (default: hybrid). Others select affine-lk");
    println!("                             Choices: hybrid, estimated, analytic");
    println!("    --track-model <MODEL>    Photometric tracking model (default: auto). Others select affine-lk");
    println!("                             Choices: auto, raw, local-contrast, gain-bias, static-prior");
    println!("    --exposure-equalize      Enable photometric exposure equalization (default)");
    println!("    --no-exposure-equalize   Disable exposure equalization");
    println!("    --show-live              Overlay live active frame on progressive canvas (default)");
    println!("    --no-show-live           Render only accumulated background canvas");
    println!("    --bg-mode <MODE>         Canvas background fill (default: black)");
    println!("                             Choices: black, charcoal, transparent");
    println!("    --fps <FPS>              Frames per second (default: 24, or that of the video). Images play at this");
    println!("                             rate. A video keeps its speed, and frames are dropped or repeated");
    println!("    --start-frame <N>        Start frame index (0-indexed)");
    println!("    --end-frame <N>          End frame index (0-indexed)");
    println!("    --pano-span <N>          Temporal search span for consensus panorama (default: 48)");
    println!();
    println!("HOST & INTEGRATION OPTIONS:");
    println!("    --progress-json          Output machine-readable line-delimited JSON progress to stdout");
    println!("    --cancel-file <FILE>     Watch file path for cancellation from host");
    println!("    -h, --help               Print this help information");
}

fn choice<T: Copy>(name: &str, value: &str, options: &[Choice<T>]) -> Result<T, String> {
    options.iter().find(|(_, key, _)| key.eq_ignore_ascii_case(value))
        .map(|c| c.0).ok_or_else(|| format!("Invalid {name} value '{value}'. Choose from {}",
            options.iter().map(|c| c.1).collect::<Vec<_>>().join(", ")))
}

fn parse_args() -> Result<CliArgs, String> {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    if raw_args.is_empty() {
        print_help();
        std::process::exit(0);
    }
    read_args(&raw_args)
}

/// Whether a list of files ends here. File names may start with one dash.
fn is_option(arg: &str) -> bool {
    arg.starts_with("--") || arg == "-o" || arg == "-h"
}

fn read_args(raw_args: &[String]) -> Result<CliArgs, String> {
    let mut args = CliArgs::default();
    let mut solver_given = false;
    let mut canvas_given = false;
    // Tests read options too.
    let mut may_download = downloads::allowed() && !cfg!(test);
    #[cfg_attr(not(feature = "ml"), allow(unused_mut))]
    let (mut only_get_models, mut superpoint) = (false, false);
    let mut i = 0;

    while i < raw_args.len() {
        let arg = &raw_args[i];
        match arg.as_str() {
            "-h" | "--help" => {
                print_help();
                std::process::exit(0);
            }
            "--manifest" | "--manifest-file" => {
                i += 1;
                if i >= raw_args.len() {
                    return Err("--manifest requires a file path".to_string());
                }
                args.manifest_path = Some(PathBuf::from(&raw_args[i]));
            }
            "--inputs" => {
                i += 1;
                let first = i;
                while i < raw_args.len() && !is_option(&raw_args[i]) {
                    args.input_files.push(PathBuf::from(&raw_args[i]));
                    i += 1;
                }
                if i == first {
                    return Err("--inputs requires at least one image file".to_string());
                }
                continue;
            }
            "--dir" | "--input-dir" => {
                i += 1;
                if i >= raw_args.len() {
                    return Err("--dir requires a directory path".to_string());
                }
                args.input_dir = Some(PathBuf::from(&raw_args[i]));
            }
            "--video" | "--input-video" => {
                i += 1;
                if i >= raw_args.len() {
                    return Err("--video requires a video file path".to_string());
                }
                args.video_path = Some(PathBuf::from(&raw_args[i]));
            }
            "--videos" => {
                i += 1;
                let first = i;
                while i < raw_args.len() && !is_option(&raw_args[i]) {
                    args.batch_videos.push(PathBuf::from(&raw_args[i]));
                    i += 1;
                }
                if i == first {
                    return Err("--videos requires at least one video file".to_string());
                }
                continue;
            }
            "--video-dir" => {
                i += 1;
                let dir = raw_args.get(i).ok_or("--video-dir requires a directory path")?;
                args.batch_dir = Some(PathBuf::from(dir));
            }
            "--overwrite" => args.overwrite = true,
            "--output-file" | "-o" => {
                i += 1;
                if i >= raw_args.len() {
                    return Err("--output-file requires a file path".to_string());
                }
                let p = PathBuf::from(&raw_args[i]);
                if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
                    let known = ExportFormat::from_str_loose(ext);
                    let known = known.ok_or_else(|| {
                        format!("--output-file cannot end in .{ext}. Use .gif, .webp, .mp4, .mov, .png, .tif or .jpg")
                    })?;
                    // Several formats end in .mp4, and --format may have named one.
                    args.format = args.format.filter(|format| format.extension() == known.extension()).or(Some(known));
                }
                args.output_file = Some(p);
            }
            "--output-dir" => {
                i += 1;
                if i >= raw_args.len() {
                    return Err("--output-dir requires a directory path".to_string());
                }
                args.output_dir = Some(PathBuf::from(&raw_args[i]));
            }
            "--output-name" => {
                i += 1;
                if i >= raw_args.len() {
                    return Err("--output-name requires a string".to_string());
                }
                args.output_name = Some(raw_args[i].clone());
            }
            "--format" => {
                i += 1;
                if i >= raw_args.len() {
                    return Err("--format requires a format name".to_string());
                }
                args.format = Some(ExportFormat::from_str_loose(&raw_args[i])
                    .ok_or_else(|| format!("Unknown format '{}'", raw_args[i]))?);
            }
            "--quality" => {
                i += 1;
                let value = raw_args.get(i).ok_or("--quality requires compact, balanced, or high")?;
                args.export_options.quality = ExportQuality::from_str_loose(value)
                    .ok_or_else(|| format!("Invalid --quality value '{value}'. Choose from compact, balanced, high"))?;
            }
            "--encode-speed" => {
                i += 1;
                let value = raw_args.get(i).ok_or("--encode-speed requires fast, balanced, or small")?;
                args.export_options.speed = ExportSpeed::from_str_loose(value)
                    .ok_or_else(|| format!("Invalid --encode-speed value '{value}'. Choose from fast, balanced, small"))?;
            }
            "--max-size" => {
                i += 1;
                let value = raw_args.get(i).ok_or("--max-size requires original, 3840, 1920, 1280, or 720")?;
                args.export_options.max_edge = MaxResolution::from_str_loose(value)
                    .ok_or_else(|| format!("Invalid --max-size value '{value}'. Choose from original, 3840, 1920, 1280, 720"))?;
            }
            "--max-fps" => {
                i += 1;
                let value = raw_args.get(i).ok_or("--max-fps requires original, 30, 24, 15, or 12")?;
                args.export_options.fps_cap = FrameRateCap::from_str_loose(value)
                    .ok_or_else(|| format!("Invalid --max-fps value '{value}'. Choose from original, 30, 24, 15, 12"))?;
            }
            "--mode" => {
                i += 1;
                if i >= raw_args.len() {
                    return Err("--mode requires 'panogif' or 'panorama'".to_string());
                }
                match raw_args[i].to_ascii_lowercase().as_str() {
                    "panogif" | "pano-gif" | "progressive" => args.mode = CliMode::PanoGif,
                    "panorama" | "consensus" | "pano" => args.mode = CliMode::Panorama,
                    other => return Err(format!("Unknown mode '{}'. Expected 'panogif' or 'panorama'", other)),
                }
            }
            "--motion-mode" => {
                i += 1;
                if i >= raw_args.len() {
                    return Err("--motion-mode requires a mode".to_string());
                }
                match raw_args[i].to_ascii_lowercase().as_str() {
                    "hybrid" => args.motion_mode = MotionMode::Hybrid,
                    "estimated" | "affine" => args.motion_mode = MotionMode::Estimated,
                    "analytic" => args.motion_mode = MotionMode::Analytic,
                    other => return Err(format!("Unknown motion mode '{}'", other)),
                }
            }
            #[cfg(feature = "ml")]
            "--ml-check" => args.ml_check = true,
            "--benchmark" => args.benchmark = true,
            #[cfg(feature = "ml")]
            "--ml-download" | "--ml-download-superpoint" => {
                only_get_models = true;
                superpoint |= arg == "--ml-download-superpoint";
            }
            "--no-download" => may_download = false,
            "--polish-to-canvas" => args.pano.polish = true,
            "--mesh" => args.pano.mesh = true,
            "--no-lens-correction" => args.pano.lens = false,
            "--full-canvas" => args.pano.full_canvas = true,
            "--trim-for-loop" => args.pano.trim_loop = true,
            "--crop-to-subject" => args.pano.crop_subject = true,
            "--crop-room" => {
                i += 1;
                let percent = raw_args.get(i).and_then(|v| v.trim_end_matches('%').parse::<f32>().ok())
                    .filter(|p| (0.0..=1000.0).contains(p))
                    .ok_or("--crop-room requires a percentage from 0 to 1000")?;
                args.pano.crop_subject = true;
                args.pano.crop_room = percent / 100.0;
            }
            "--track-solver" | "--projection" | "--canvas-mode" | "--live-mode"
            | "--diagnostic" | "--ml-models-dir" => {
                i += 1;
                let value = raw_args.get(i).ok_or_else(|| format!("{arg} requires a value"))?;
                match arg.as_str() {
                    "--track-solver" => {
                        args.pano.solver = if value.eq_ignore_ascii_case("adaptive")
                            || value.eq_ignore_ascii_case("auto")
                        {
                            TrackSolver::AdaptiveBa
                        } else {
                            choice(arg, value, SOLVERS)?
                        };
                        solver_given = true;
                    }
                    "--projection" => args.pano.projection = choice(arg, value, PROJECTIONS)?,
                    "--canvas-mode" => {
                        args.pano.canvas = choice(arg, value, CANVASES)?;
                        canvas_given = true;
                    }
                    "--live-mode" => args.pano.live = choice(arg, value, LIVE_MODES)?,
                    "--diagnostic" => args.pano.diagnostic = choice(arg, value, DIAGNOSTICS)?,
                    _ => args.models_dir = Some(value.into()),
                }
            }
            "--no-wrap-360" => args.pano.layout_360.wrap_360 = false,
            "--seam-angle" => {
                i += 1;
                let value = raw_args.get(i).ok_or("--seam-angle requires auto or degrees (0..360)")?;
                if value.eq_ignore_ascii_case("auto") {
                    args.pano.layout_360.seam_degrees = None;
                } else {
                    let deg: f64 = value
                        .parse()
                        .ok()
                        .filter(|d: &f64| d.is_finite())
                        .ok_or("--seam-angle requires auto or a number of degrees")?;
                    args.pano.layout_360.seam_degrees = Some(deg.rem_euclid(360.0).round() as i16);
                }
            }
            "--structure-360" => {
                args.pano.layout_360.structure_aware = true;
                if !raw_args.iter().any(|s| s == "--straighten-360") {
                    args.pano.layout_360.straighten_pct = 80;
                }
            }
            "--straighten-360" | "--trim-360" => {
                let flag = &raw_args[i];
                let trim = flag == "--trim-360";
                let max = if trim { 50 } else { 100 };
                i += 1;
                let pct = raw_args.get(i)
                    .and_then(|value| value.strip_suffix('%').unwrap_or(value).parse::<u8>().ok())
                    .filter(|&value| value <= max)
                    .ok_or_else(|| format!("{flag} requires an integer from 0 to {max}"))?;
                if trim {
                    args.pano.layout_360.trim_edges_pct = pct;
                } else {
                    args.pano.layout_360.straighten_pct = pct;
                }
            }
            "--stack-rows" => {
                i += 1;
                let value = raw_args.get(i).ok_or("--stack-rows requires auto or 2..4")?;
                if value.eq_ignore_ascii_case("auto") {
                    args.pano.layout_360.stack_rows = 0;
                } else {
                    let rows: u8 = value
                        .parse()
                        .ok()
                        .filter(|&r| (2..=4).contains(&r))
                        .ok_or("--stack-rows requires auto, 2, 3, or 4")?;
                    args.pano.layout_360.stack_rows = rows;
                }
            }
            "--stack-overlap" => {
                i += 1;
                let value = raw_args.get(i).ok_or("--stack-overlap requires 0..25")?;
                let pct: u8 = value
                    .trim_end_matches('%')
                    .parse()
                    .ok()
                    .filter(|&p| p <= 25)
                    .ok_or("--stack-overlap requires an integer from 0 to 25")?;
                args.pano.layout_360.stack_overlap_pct = pct;
            }
            "--stack-mirror" => args.pano.layout_360.stack_mirror = true,
            "--stack-separator" => {
                i += 1;
                let value = raw_args.get(i).ok_or("--stack-separator requires 0..32")?;
                let px: u8 = value
                    .parse()
                    .ok()
                    .filter(|&p| p <= 32)
                    .ok_or("--stack-separator requires an integer from 0 to 32")?;
                args.pano.layout_360.stack_separator_px = px;
            }
            "--track-model" => {
                i += 1;
                if i >= raw_args.len() {
                    return Err("--track-model requires a model name".to_string());
                }
                match raw_args[i].to_ascii_lowercase().as_str() {
                    "auto" => args.track_model = TrackModel::Auto,
                    "raw" => args.track_model = TrackModel::Raw,
                    "local-contrast" | "contrast" => args.track_model = TrackModel::LocalContrast,
                    "gain-bias" | "gain" => args.track_model = TrackModel::GainBias,
                    "static-prior" | "prior" => args.track_model = TrackModel::StaticPrior,
                    other => return Err(format!("Unknown track model '{}'", other)),
                }
            }
            "--exposure-equalize" => args.exposure_equalize = true,
            "--no-exposure-equalize" => args.exposure_equalize = false,
            "--show-live" => args.show_live = true,
            "--no-show-live" => args.show_live = false,
            "--bg-mode" => {
                i += 1;
                if i >= raw_args.len() {
                    return Err("--bg-mode requires a mode name (black, charcoal, transparent)".to_string());
                }
                match raw_args[i].to_ascii_lowercase().as_str() {
                    "black" | "0" => args.bg_mode = 0,
                    "charcoal" | "1" => args.bg_mode = 1,
                    "transparent" | "2" => args.bg_mode = 2,
                    other => return Err(format!("Unknown bg mode '{}'", other)),
                }
            }
            "--fps" => {
                i += 1;
                if i >= raw_args.len() {
                    return Err("--fps requires a number".to_string());
                }
                let fps = raw_args[i].parse().ok().filter(|fps| (0.1..=480.0).contains(fps));
                args.fps = Some(fps.ok_or("--fps must be a number from 0.1 to 480")?);
            }
            "--start-frame" => {
                i += 1;
                if i >= raw_args.len() {
                    return Err("--start-frame requires an integer".to_string());
                }
                args.start_frame = Some(raw_args[i].parse().map_err(|_| "Invalid start-frame".to_string())?);
            }
            "--end-frame" => {
                i += 1;
                if i >= raw_args.len() {
                    return Err("--end-frame requires an integer".to_string());
                }
                args.end_frame = Some(raw_args[i].parse().map_err(|_| "Invalid end-frame".to_string())?);
            }
            "--pano-span" => {
                i += 1;
                if i >= raw_args.len() {
                    return Err("--pano-span requires an integer".to_string());
                }
                args.pano_span = raw_args[i].parse().map_err(|_| "Invalid pano-span".to_string())?;
            }
            "--progress-json" => args.progress_json = true,
            "--cancel-file" => {
                i += 1;
                if i >= raw_args.len() {
                    return Err("--cancel-file requires a file path".to_string());
                }
                args.cancel_file = Some(PathBuf::from(&raw_args[i]));
            }
            unknown => return Err(format!("Unknown option '{}'. Use --help for usage.", unknown)),
        }
        i += 1;
    }

    check_batch_options(&args)?;
    if let (Some(start), Some(end)) = (args.start_frame, args.end_frame) {
        if start > end {
            return Err(format!("--start-frame {start} comes after --end-frame {end}"));
        }
    }
    if args.mode == CliMode::Panorama {
        if args.format.is_some_and(|format| format.is_video()) {
            return Err("--mode panorama makes one still picture. Use --format png, tiff or jpeg".into());
        }
        if args.motion_mode == MotionMode::Analytic {
            return Err("--mode panorama has to follow the camera. Use --motion-mode hybrid or estimated".into());
        }
        if args.pano_span <= 0 {
            return Err("--mode panorama needs a --pano-span of at least 1".into());
        }
    }
    if args.mode != CliMode::PanoGif && args.pano != PanoOptions::default() {
        return Err("Panogif tracking and canvas options require --mode panogif".into());
    }
    if let Some(dir) = &args.models_dir {
        // Set once at CLI startup before any worker threads are launched.
        std::env::set_var("RESTFRAME_MODELS_DIR", dir);
    }
    if only_get_models {
        get_models(superpoint, None)?;
        println!("The AI models are installed.");
        std::process::exit(0);
    }
    if args.benchmark || args.ml_check {
        return Ok(args);
    }
    if args.mode == CliMode::PanoGif && may_download && source_exists(&args) {
        let tracking = if solver_given {
            matches!(args.pano.solver, TrackSolver::SuperPointLightGlueBa | TrackSolver::AdaptiveBa)
        } else {
            !asks_for_affine(&args)
        };
        let masking = if canvas_given { args.pano.canvas == CanvasMode::Ml } else { tracking || solver_given && args.pano.solver != TrackSolver::AffineLk };
        if tracking || masking {
            if let Err(reason) = get_models(false, args.cancel_file.as_deref()) {
                eprintln!("{reason}. Continuing without the AI models that are missing.");
            }
        }
    }
    if args.mode == CliMode::PanoGif && !(solver_given && canvas_given) {
        let recommended = PanoOptions::recommended();
        if !solver_given {
            args.pano.solver = if asks_for_affine(&args) { TrackSolver::AffineLk } else { recommended.solver };
        }
        // Affine LK with the first view is the original planar result.
        if !canvas_given && args.pano.solver != TrackSolver::AffineLk {
            args.pano.canvas = recommended.canvas;
        }
    }
    if args.pano.solver == TrackSolver::SuperPointLightGlueBa && !ml_available(false) {
        eprintln!("ML tracking requires a build with ML, ONNX Runtime, and DISK or SuperPoint with its LightGlue model. Using KLT.");
        args.pano.solver = TrackSolver::KltRotationBa;
    }
    if args.pano.canvas == CanvasMode::Ml && !ml_available(true) {
        eprintln!("ML masking requires a build with ML, ONNX Runtime and modnet.onnx. Using the medoid.");
        args.pano.canvas = CanvasMode::Medoid;
    }
    if args.pano.solver == TrackSolver::AffineLk &&
        (matches!(
            args.pano.projection,
            restframe::panogif::Projection::Cylindrical
                | restframe::panogif::Projection::Stacked360
                | restframe::panogif::Projection::LittlePlanet
        ) || args.pano.mesh ||
        args.pano.diagnostic == restframe::panogif::Diagnostic::Tracks) {
        return Err("Cylindrical, stacked 360°, Little Planet, mesh correction and track overlays require a BA solver. Try --track-solver adaptive-ba.".into());
    }
    Ok(args)
}

/// Only Affine LK has these options, so asking for one asks for it.
fn asks_for_affine(args: &CliArgs) -> bool {
    args.motion_mode != MotionMode::Hybrid || args.track_model != TrackModel::Auto
}

/// Whether there is something to work on. A typing mistake should not start a
/// large download.
fn source_exists(args: &CliArgs) -> bool {
    let single = [&args.manifest_path, &args.input_dir, &args.video_path, &args.batch_dir];
    let mut given = single.into_iter().flatten().chain(&args.input_files).chain(&args.batch_videos);
    given.any(|path| path.exists())
}

/// Get the AI models and ONNX Runtime, if any are missing. Messages go to
/// stderr, because a host reads stdout.
fn get_models(superpoint: bool, cancel_file: Option<&Path>) -> Result<(), String> {
    let Some(download) = Download::start(superpoint) else { return Ok(()) };
    let live = io::stderr().is_terminal();
    let (_, total) = download.progress();
    let megabytes = total.div_ceil(1_000_000);
    eprintln!("Getting the AI models, {megabytes} MB. This happens once.");
    let mut shown = 0;
    while download.result().is_none() {
        std::thread::sleep(std::time::Duration::from_millis(100));
        if cancel_file.is_some_and(Path::exists) {
            download.cancel();
        }
        let percent = download.progress().0 * 100 / total;
        if live && percent != shown {
            eprint!("\r{percent:3}%");
        } else if !live && percent / 25 != shown / 25 {
            eprintln!("{percent}%");
        }
        shown = percent;
    }
    if live {
        eprintln!();
    }
    download.result().cloned().unwrap_or(Ok(()))
}

fn is_batch(args: &CliArgs) -> bool {
    !args.batch_videos.is_empty() || args.batch_dir.is_some()
}

/// Options that make no sense for many videos are errors, not surprises.
fn check_batch_options(args: &CliArgs) -> Result<(), String> {
    if !is_batch(args) {
        return if args.overwrite {
            Err("--overwrite only applies to --videos and --video-dir. Other exports always replace the output file.".into())
        } else {
            Ok(())
        };
    }
    let conflicts = [
        (args.manifest_path.is_some(), "--manifest"),
        (!args.input_files.is_empty(), "--inputs"),
        (args.input_dir.is_some(), "--dir"),
        (args.video_path.is_some(), "--video"),
        (args.output_file.is_some(), "--output-file"),
        (args.output_name.is_some(), "--output-name"),
        (args.start_frame.is_some(), "--start-frame"),
        (args.end_frame.is_some(), "--end-frame"),
        (args.fps.is_some(), "--fps"),
        (args.mode == CliMode::Panorama, "--mode panorama"),
    ];
    if let Some((_, option)) = conflicts.iter().find(|(used, _)| *used) {
        return Err(format!("{option} cannot be combined with --videos or --video-dir"));
    }
    if let Some(pattern) = args.batch_videos.iter().find(|path| path.to_string_lossy().contains(['*', '?'])) {
        return Err(format!("'{}' was not expanded by the shell. Use --video-dir to process a whole folder.", pattern.display()));
    }
    Ok(())
}

fn load_media_sequence(args: &CliArgs) -> Result<Arc<MediaSequence>, String> {
    let images = |sequence: Option<ImageSequence>, error: String| {
        let mut sequence = sequence.ok_or(error)?;
        sequence.fps = args.fps.unwrap_or(sequence.fps);
        Ok(Arc::new(MediaSequence::ImageSeq(sequence)))
    };

    // 1. Manifest file
    if let Some(manifest_p) = &args.manifest_path {
        let file = fs::File::open(manifest_p)
            .map_err(|e| format!("Failed to open manifest file {}: {}", manifest_p.display(), e))?;
        let reader = io::BufReader::new(file);
        let mut paths = Vec::new();
        for line in reader.lines() {
            let l = line.map_err(|e| format!("Error reading manifest: {}", e))?;
            let trimmed = l.trim();
            if !trimmed.is_empty() && !trimmed.starts_with('#') {
                paths.push(PathBuf::from(trimmed));
            }
        }
        if paths.is_empty() {
            return Err("Manifest file contains no valid paths".to_string());
        }
        return images(ImageSequence::from_files(paths), "Failed to load image sequence from manifest files".into());
    }

    // 2. Direct inputs
    if !args.input_files.is_empty() {
        return images(
            ImageSequence::from_files(args.input_files.clone()),
            "Failed to load image sequence from provided input files".into(),
        );
    }

    // 3. Directory
    if let Some(dir) = &args.input_dir {
        return images(
            ImageSequence::from_directory(dir),
            format!("No supported image files found in directory {}", dir.display()),
        );
    }

    // 4. Video
    if let Some(vid_p) = &args.video_path {
        let seq = VideoSequence::open_at(vid_p, args.fps)
            .map_err(|e| format!("Failed to open video file {}: {}", vid_p.display(), e))?;
        return Ok(Arc::new(MediaSequence::Video(seq)));
    }

    Err("No input specified. Provide --manifest, --inputs, --dir, or --video.".to_string())
}

fn json_string(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' | '\\' => out.extend(['\\', c]),
            c if c.is_control() => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn emit_progress(
    json_mode: bool,
    current: usize,
    total: usize,
    fps: f32,
    status: &str,
    is_complete: bool,
    error: Option<&str>,
) {
    let share = if total > 0 { current as f64 / total as f64 } else { 0.0 };
    emit_share(json_mode, share, current, total, fps, status, is_complete, error);
}

/// [`emit_progress`], for work that is more than its frames.
#[allow(clippy::too_many_arguments)]
fn emit_share(
    json_mode: bool,
    share: f64,
    current: usize,
    total: usize,
    fps: f32,
    status: &str,
    is_complete: bool,
    error: Option<&str>,
) {
    if json_mode {
        let err_json = match error {
            Some(e) => json_string(e),
            None => "null".to_string(),
        };
        println!(
            r#"{{"progress":{:.4},"current":{},"total":{},"fps":{:.2},"status":"{}","is_complete":{},"error":{}}}"#,
            share, current, total, fps, status, is_complete, err_json
        );
    } else if let Some(err) = error {
        eprintln!("[ERROR] {}", err);
    } else if is_complete {
        println!("[COMPLETE] Finished processing {}/{} frames ({:.1} fps)", current, total, fps);
    } else {
        let pct = (share * 100.0) as usize;
        let line = format!("[PROGRESS {pct:3}%] {current}/{total} frames ({fps:.1} fps) - {status}");
        print!("\r{line:<78}");
        let _ = io::stdout().flush();
    }
}

fn render_static_consensus_panorama(
    sequence: Arc<MediaSequence>,
    output_path: &Path,
    params: &GuiParams,
    range: (usize, usize),
    json_mode: bool,
    cancel_flag: Arc<AtomicBool>,
) -> Result<(), String> {
    const CANCELLED: &str = "Operation cancelled by host";
    refuse_to_replace_source(&sequence, [output_path.to_path_buf()])?;
    let cancelled = || cancel_flag.load(Ordering::Relaxed);
    let mut scratch = PipelineScratch::default();
    emit_share(json_mode, 0.0, 0, 1, 0.0, "Reading the source", false, None);
    if !sequence.wait_for(None, &scratch.progress, &cancelled) {
        return Err(CANCELLED.to_string());
    }
    if let MediaSequence::Video(video) = sequence.as_ref() {
        video.check_extraction()?;
    }
    let last = sequence.frame_count().checked_sub(1).ok_or("Media sequence is empty")?;
    let range = range.0..=range.1.min(last);
    if range.is_empty() {
        return Err(format!("There is no frame {}. The source has {} frames, counted from 0", range.start(), last + 1));
    }

    emit_share(json_mode, 0.1, 0, 1, 0.0, "Building the panorama", false, None);
    let background = match params.panogif_bg_mode {
        1 => [0.12, 0.12, 0.14, 1.0],
        2 => [0.0; 4],
        _ => [0.0, 0.0, 0.0, 1.0],
    };
    let picture = render_consensus_panorama(
        range, sequence.as_ref(), params, background, &mut scratch, Some(&cancel_flag),
    );
    if cancelled() {
        return Err(CANCELLED.to_string());
    }
    let picture = picture.ok_or("Failed to generate consensus panorama for sequence")?;

    emit_share(json_mode, 0.9, 0, 1, 0.0, "Saving panorama to disk", false, None);
    save_image_to_disk(&picture, output_path)?;

    emit_progress(json_mode, 1, 1, 0.0, "Done", true, None);
    Ok(())
}

fn gui_params(args: &CliArgs) -> GuiParams {
    GuiParams {
        pano: args.pano,
        motion_mode: args.motion_mode,
        track_model: args.track_model,
        match_exposure: args.exposure_equalize,
        panogif: args.mode == CliMode::PanoGif,
        panogif_exposure: args.exposure_equalize,
        panogif_show_live: args.show_live,
        panogif_bg_mode: args.bg_mode,
        pano_span: args.pano_span,
        ..GuiParams::default()
    }
}

/// One line of batch output. `is_complete` marks the end of the whole batch.
fn emit_batch_json(progress: f64, current: usize, total: usize, status: &str, item: Option<String>, error: Option<&str>) {
    println!(
        r#"{{"progress":{progress:.4},"current":{current},"total":{total},"fps":0.00,"status":{},"is_complete":{},"error":{},"item":{}}}"#,
        json_string(status), item.is_none(),
        error.map_or("null".into(), json_string), item.unwrap_or("null".into()),
    );
}

fn run_batch(args: &CliArgs, cancel: &Arc<AtomicBool>) -> i32 {
    let json = args.progress_json;
    let fail = |message: &str| {
        emit_progress(json, 0, 0, 0.0, "Error", true, Some(message));
        1
    };
    let mut inputs = args.batch_videos.clone();
    if let Some(dir) = &args.batch_dir {
        match batch::videos_in_folder(dir) {
            Ok(scan) => {
                if scan.left_out > 0 && !json {
                    println!("Left out {} earlier Restframe results in {}", scan.left_out, dir.display());
                }
                inputs.extend(scan.videos);
            }
            Err(e) => return fail(&format!("Failed to read folder {}: {e}", dir.display())),
        }
    }
    if inputs.is_empty() {
        return fail("No video files found");
    }

    let settings = BatchSettings {
        output_dir: args.output_dir.clone(),
        format: args.format.unwrap_or(ExportFormat::Mp4H264),
        retain_audio: true,
        overwrite: args.overwrite,
        params: gui_params(args),
        options: args.export_options,
    };
    let jobs = batch::plan(&inputs, &settings);
    let count = jobs.len();
    let (mut done, mut skipped, mut failed, mut cancelled) = (0, 0, 0, 0);
    let mut shown = String::new();
    let mut announced = None;
    let timeline = Timeline::default();
    batch::run(&jobs, &settings, cancel, &timeline, &mut |index, event| {
        let job = &jobs[index];
        let item_with = |state: &str, warning: Option<&str>| Some(format!(
            r#"{{"index":{},"count":{count},"state":"{state}","input":{},"output":{},"warning":{}}}"#,
            index + 1, json_string(&job.input.to_string_lossy()), json_string(&job.output.to_string_lossy()),
            warning.map_or("null".into(), json_string),
        ));
        let item = |state: &str| item_with(state, None);
        let view = timeline.view();
        let position = view.as_ref().map_or(0.0, |view| view.position);
        let label = format!("[{}/{count}]", index + 1);
        match event {
            BatchEvent::Working { .. } if announced != Some(index) => {
                announced = Some(index);
                shown.clear();
                if json {
                    emit_batch_json(position, 0, 0, "Preparing", item("preparing"), None);
                } else {
                    println!("{label} {}", job.input.display());
                }
            }
            BatchEvent::Working { timing, written, total } => {
                let run = timing.snapshot();
                let phase = run.as_ref().and_then(|run| run.phases.iter().find(|phase| phase.active));
                let status = phase.map_or("Rendering", |phase| phase.stage.label());
                let mut line = match phase.filter(|phase| written == 0 && phase.total > 0) {
                    Some(phase) => format!("{status} {}/{}", phase.done, phase.total),
                    None => format!("{status} {written}/{total} frames"),
                };
                // Repeated states carry no news for a log or a host.
                if line == shown {
                    return;
                }
                shown.clone_from(&line);
                if json {
                    emit_batch_json(position, written, total, status, item(if total == 0 { "preparing" } else { "rendering" }), None);
                } else {
                    if let Some(view) = &view {
                        let left = view.remaining.as_secs();
                        line += &format!(" · batch {:.0}%, {}:{:02} left", (position * 100.0).floor(), left / 60, left % 60);
                    }
                    print!("\r{line:<78}");
                    let _ = io::stdout().flush();
                }
            }
            BatchEvent::Finished(outcome) => {
                let mut warned = None;
                let (state, text, error) = match outcome {
                    Outcome::Done { warning } => {
                        done += 1;
                        let note = warning.as_ref().map_or(String::new(), |w| format!("\n      Warning: {w}"));
                        warned = warning;
                        ("done", format!("Saved {}{note}", job.output.display()), None)
                    }
                    Outcome::Skipped => {
                        skipped += 1;
                        ("skipped", format!("Skipped {}, because {} already exists", job.input.display(), job.output.display()), None)
                    }
                    Outcome::Failed(reason) => {
                        failed += 1;
                        ("failed", format!("FAILED {}: {reason}", job.input.display()), Some(reason))
                    }
                    Outcome::Cancelled => {
                        cancelled += 1;
                        ("cancelled", format!("Cancelled {}", job.input.display()), None)
                    }
                };
                if json {
                    emit_batch_json(position, 0, 0, state, item_with(state, warned.as_deref()), error.as_deref());
                } else {
                    if !shown.is_empty() {
                        println!();
                        shown.clear();
                    }
                    println!("{label} {text}");
                }
            }
        }
    });

    let summary = format!("{done} saved, {skipped} skipped, {failed} failed, {cancelled} cancelled");
    let ok = failed + cancelled == 0;
    if json {
        emit_batch_json(1.0, done + skipped, count, &summary, None, (!ok).then_some(summary.as_str()));
    } else {
        println!("\n{summary}");
        if skipped > 0 {
            println!("Skipped results may have been made with other settings. Use --overwrite to replace them.");
        }
    }
    i32::from(!ok)
}

fn main() {
    // Exiting only after `run` returns lets the source delete its frames.
    let code = run();
    std::process::exit(code);
}

fn run() -> i32 {
    let mut args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("Error: {}", e);
            return 1;
        }
    };

    // Before Ctrl+C is handled, because this cannot be cancelled in between.
    #[cfg(feature = "ml")]
    if args.ml_check {
        restframe::solver::ml::check();
        return 0;
    }

    let cancel_flag = Arc::new(AtomicBool::new(false));
    let ctrl_c = Arc::clone(&cancel_flag);
    let handler = ctrlc::set_handler(move || {
        // A second Ctrl+C gives up on cleaning.
        if ctrl_c.swap(true, Ordering::Relaxed) {
            std::process::exit(130);
        }
        eprintln!("\nCancelling. Press Ctrl+C again to quit without cleaning up.");
    });
    if let Err(e) = handler {
        eprintln!("Ctrl+C will not clean up temporary files ({e})");
    }
    if args.benchmark {
        restframe::priority::init_low_priority_rayon_pool();
        let completed = restframe::engine::benchmark::run(&cancel_flag);
        return i32::from(!completed);
    }
    // Before unpacking a video, which may need the space.
    restframe::engine::leftovers::remove();
    // Watcher thread for cancellation file
    if let Some(cancel_path) = args.cancel_file.take() {
        let cancel_flag = Arc::clone(&cancel_flag);
        std::thread::spawn(move || {
            while !cancel_path.exists() {
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
            cancel_flag.store(true, Ordering::Relaxed);
        });
    }

    if args.mode == CliMode::PanoGif && !args.progress_json {
        let solver = SOLVERS.iter().find(|choice| choice.0 == args.pano.solver).map_or("", |choice| choice.2);
        let canvas = CANVASES.iter().find(|choice| choice.0 == args.pano.canvas).map_or("", |choice| choice.2);
        println!("Camera tracking: {solver}. Canvas: {canvas}.");
    }

    restframe::priority::init_low_priority_rayon_pool();
    if is_batch(&args) {
        return run_batch(&args, &cancel_flag);
    }
    let format = args.format.unwrap_or(match args.mode {
        CliMode::PanoGif => ExportFormat::Gif,
        CliMode::Panorama => ExportFormat::PngSequence,
    });
    let sequence = match load_media_sequence(&args) {
        Ok(s) => s,
        Err(e) => {
            emit_progress(args.progress_json, 0, 0, 0.0, "Error", true, Some(&e));
            return 1;
        }
    };

    let total_frames = sequence.frame_count();
    let start_frame = args.start_frame.unwrap_or(0);
    // A video may turn out to be longer than its container says.
    let end_frame = args.end_frame.unwrap_or(usize::MAX);

    // Determine output path & directory
    let (output_dir, filename, final_format) = if let Some(out_p) = &args.output_file {
        let parent = out_p.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
        let stem = out_p.file_stem().and_then(|s| s.to_str()).unwrap_or("output").to_string();
        (parent, stem, format)
    } else {
        let dir = args.output_dir.clone().unwrap_or_else(|| PathBuf::from("."));
        let name = args.output_name.clone().unwrap_or_else(|| {
            format!("{}_{}", sequence.name(), match args.mode {
                CliMode::PanoGif => "panogif",
                CliMode::Panorama => "panorama",
            })
        });
        (dir, name, format)
    };

    if !output_dir.exists() {
        if let Err(e) = fs::create_dir_all(&output_dir) {
            emit_progress(args.progress_json, 0, 0, 0.0, "Error", true, Some(&format!("Failed to create output dir: {}", e)));
            return 1;
        }
    }

    let gui_params = gui_params(&args);

    match args.mode {
        CliMode::Panorama => {
            // The caller will look for the name it asked for, such as .tif.
            let named = args.output_file.as_ref().filter(|path| {
                path.extension().and_then(|ext| ext.to_str()).and_then(ExportFormat::from_str_loose) == Some(final_format)
            });
            let out_file = named.cloned()
                .unwrap_or_else(|| output_dir.join(format!("{}.{}", filename, final_format.extension())));
            if let Err(e) = render_static_consensus_panorama(
                sequence,
                &out_file,
                &gui_params,
                (start_frame, end_frame),
                args.progress_json,
                cancel_flag,
            ) {
                emit_progress(args.progress_json, 0, total_frames, 0.0, "Failed", true, Some(&e));
                return 1;
            }
            if !args.progress_json {
                println!("\nConsensus panorama successfully saved to: {}", out_file.display());
            }
        }
        CliMode::PanoGif => {
            let export_cfg = ExportConfig {
                output_dir: output_dir.clone(),
                filename: filename.clone(),
                format: final_format,
                retain_audio: true,
                start_frame,
                end_frame,
                params: gui_params,
                options: args.export_options,
            };

            let handle = match start_export_cancellable(sequence, export_cfg, cancel_flag) {
                Ok(h) => h,
                Err(e) => {
                    emit_progress(args.progress_json, 0, total_frames, 0.0, "Failed", true, Some(&e));
                    return 1;
                }
            };

            let timeline = Timeline::follow(&handle.timing);
            let mut progress = ExportProgress { current: 0, total: total_frames, fps: 0.0, is_complete: false, error: None };
            let mut shown = None;
            loop {
                match handle.progress_rx.recv_timeout(Duration::from_millis(250)) {
                    Ok(update) => progress = update,
                    // Tracking takes a while before the first frame is written.
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => {
                        handle.wait();
                        emit_progress(args.progress_json, 0, total_frames, 0.0, "Failed", true, Some("Export worker stopped unexpectedly"));
                        return 1;
                    }
                }
                let ExportProgress { current, total, fps, .. } = progress;
                if let Some(err) = &progress.error {
                    emit_progress(args.progress_json, current, total, fps, "Error", true, Some(err));
                    handle.wait();
                    return 1;
                }
                if progress.is_complete {
                    emit_progress(args.progress_json, current, total, fps, "Complete", true, None);
                    break;
                }
                let (position, left) = timeline.view().map_or((0.0, 0), |view| (view.position, view.remaining.as_secs()));
                let phase = handle.timing.snapshot()
                    .and_then(|run| run.phases.iter().find(|phase| phase.active).map(|phase| phase.stage.label()))
                    .unwrap_or("Rendering");
                if shown != Some((position, current, phase)) {
                    shown = Some((position, current, phase));
                    let status = if args.progress_json {
                        phase.into()
                    } else {
                        format!("{phase}, {}:{:02} left", left / 60, left % 60)
                    };
                    emit_share(args.progress_json, position, current, total, fps, &status, false, None);
                }
            }
            handle.wait();

            if !args.progress_json {
                let numbered = if final_format.is_video() { "" } else { "_*" };
                let out_file = output_dir.join(format!("{filename}{numbered}.{}", final_format.extension()));
                println!("\nPanoGIF successfully exported to: {}", out_file.display());
            }
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(line: &str) -> Result<CliArgs, String> {
        read_args(&line.split_whitespace().map(String::from).collect::<Vec<_>>())
    }

    #[test]
    fn flattening_controls_accept_percentages_and_enforce_limits() {
        let args = read("--dir in --projection stacked-360 --stack-rows 2 --straighten-360 80% --trim-360 18").unwrap();
        assert_eq!(args.pano.layout_360.straighten_pct, 80);
        assert_eq!(args.pano.layout_360.trim_edges_pct, 18);
        for flag in ["--straighten-360 101", "--trim-360 51", "--trim-360 -1", "--straighten-360"] {
            assert!(read(&format!("--dir in {flag}")).is_err(), "{flag}");
        }
    }

    #[test]
    fn structure_uses_the_requested_strength_in_either_order() {
        let layout = read("--dir in --structure-360").unwrap().pano.layout_360;
        assert!(layout.structure_aware);
        assert_eq!(layout.straighten_pct, 80);
        for flags in [
            "--structure-360 --straighten-360 65",
            "--straighten-360 65 --structure-360",
        ] {
            let layout = read(&format!("--dir in {flags}")).unwrap().pano.layout_360;
            assert!(layout.structure_aware);
            assert_eq!(layout.straighten_pct, 65);
        }
    }

    #[test]
    fn rejects_what_cannot_be_exported() {
        for line in [
            "--dir in --fps nan",
            "--dir in --output-file scene.exr",
            "--dir in --fps 0",
            "--dir in --fps -5",
            "--dir in --start-frame 10 --end-frame 5",
            "--inputs --format mp4",
            "--dir in --mode panorama --format gif",
            "--dir in --mode panorama --output-file wide.mp4",
            "--dir in --mode panorama --motion-mode analytic",
            "--dir in --mode panorama --pano-span 0",
        ] {
            assert!(read(line).is_err(), "{line}");
        }
    }

    #[test]
    fn benchmark_flag_skips_source_requirements() {
        let args = read("--benchmark").unwrap();
        assert!(args.benchmark);
        let with_dir = read("--benchmark --ml-models-dir models").unwrap();
        assert!(with_dir.benchmark);
        assert_eq!(with_dir.models_dir, Some(PathBuf::from("models")));
    }

    #[test]
    #[cfg(feature = "ml")]
    fn checking_the_models_waits_for_their_folder() {
        for line in ["--ml-check --ml-models-dir models", "--ml-models-dir models --ml-check"] {
            let args = read(line).unwrap();
            assert!(args.ml_check);
            assert_eq!(args.models_dir, Some(PathBuf::from("models")));
        }
    }

    #[test]
    fn the_output_name_and_rate_are_taken_as_given() {
        let args = read("--dir in --mode panorama --output-file wide.tif").unwrap();
        assert_eq!(args.format, Some(ExportFormat::TiffSequence));
        assert_eq!(read("--dir in --fps 12.5").unwrap().fps, Some(12.5));
        assert!(read("--dir in --start-frame 5 --end-frame 5").is_ok());
    }

    #[test]
    fn a_list_of_files_ends_at_a_short_option() {
        let args = read("--inputs a.png -b.png -o out.gif").unwrap();
        assert_eq!(args.input_files, [PathBuf::from("a.png"), PathBuf::from("-b.png")]);
        assert_eq!(args.output_file, Some(PathBuf::from("out.gif")));
        assert!(read("--videos a.mp4 b.mp4 -o out.gif").is_err());
    }

    #[test]
    fn the_order_of_format_and_output_does_not_matter() {
        for line in ["--dir in --format mp4-h265 -o a.mp4", "--dir in -o a.mp4 --format mp4-h265"] {
            assert_eq!(read(line).unwrap().format, Some(ExportFormat::Mp4H265), "{line}");
        }
        assert_eq!(read("--dir in --format gif -o a.mp4").unwrap().format, Some(ExportFormat::Mp4H264));
    }

    #[test]
    fn parses_new_formats_and_output_options() {
        let args = read("--dir in --format av1 --quality compact --encode-speed fast --max-size 1280 --max-fps 15").unwrap();
        assert_eq!(args.format, Some(ExportFormat::Mp4Av1));
        assert_eq!(args.export_options.quality, ExportQuality::Compact);
        assert_eq!(args.export_options.speed, ExportSpeed::Fast);
        assert_eq!(args.export_options.max_edge, MaxResolution::Px1280);
        assert_eq!(args.export_options.fps_cap, FrameRateCap::Fps15);
        assert_eq!(read("--dir in --output-file loop.webp").unwrap().format, Some(ExportFormat::Webp));
        assert!(read("--dir in --quality bogus").is_err());
        assert!(read("--dir in --max-size 999").is_err());
        assert!(read("--dir in --max-fps 17").is_err());
    }
}
