//! Teffy CLI — Headless command-line engine for PanoGIF and Panorama creation.
//!
//! Designed for integration with Adobe Photoshop Lightroom Classic, automated
//! batch rendering, and headless command-line workflows.

use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use teffy::engine::export::{
    save_image_to_disk, start_export_cancellable, ExportConfig, ExportFormat,
};
use teffy::engine::pipeline::{
    ensure_pipeline_panorama, FrameBuffer, GuiParams, PipelineScratch,
};
use teffy::engine::sequence::{ImageSequence, MediaSequence};
use teffy::engine::video::VideoSequence;
use teffy::params::{FallbackFill, MotionMode};
use teffy::tracking::TrackModel;
use teffy::engine::options::*;
use teffy::solver::TrackSolver;
use teffy::panogif::CanvasMode;
use teffy::warp::{resolve, PanoSource, ResolveParams};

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

    output_dir: Option<PathBuf>,
    output_name: Option<String>,
    output_file: Option<PathBuf>,
    format: ExportFormat,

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
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            manifest_path: None,
            input_files: Vec::new(),
            input_dir: None,
            video_path: None,

            output_dir: None,
            output_name: None,
            output_file: None,
            format: ExportFormat::Gif,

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
        }
    }
}

fn print_help() {
    println!("Teffy CLI — Panogif & Static Panorama");
    println!();
    println!("USAGE:");
    println!("    teffy-cli [OPTIONS]");
    println!();
    println!("INPUT OPTIONS (Choose one):");
    println!("    --manifest <FILE>        Path to text file containing list of input image paths");
    println!("    --inputs <FILES...>      One or more input image files");
    println!("    --dir <DIR>              Directory of input images (sorted naturally)");
    println!("    --video <FILE>           Input video file (MP4, MOV, etc.)");
    println!();
    println!("OUTPUT OPTIONS:");
    println!("    --output-file <FILE>     Full destination output path (e.g. out.gif, out.mp4, out.tif)");
    println!("    --output-dir <DIR>       Destination output directory (default: current dir)");
    println!("    --output-name <NAME>     Base output filename (without extension)");
    println!("    --format <FORMAT>        Export format (default: gif)");
    println!("                             Choices: gif, mp4, mp4-h265, mov-prores, tiff, png, jpeg");
    println!();
    println!("PROCESSING OPTIONS:");
    println!("    --mode <MODE>            Processing mode (default: panogif)");
    println!("                             Choices: panogif, panorama (static consensus panorama)");
    println!("    --track-solver <NAME>    affine-lk (default), klt-ba, dis-ba, sift-ba, ml-ba");
    println!("    --projection <MODE>      auto (default), planar, cylindrical");
    println!("    --canvas-mode <MODE>     first-writer (default), medoid, motion-masked, ml");
    println!("    --live-mode <MODE>       box (default), feathered, subject, viewfinder");
    println!("    --diagnostic <VIEW>      none (default), tracks, matte, seam");
    println!("    --polish-to-canvas       Refine each frame against the revealed panorama");
    println!("    --mesh                   Local parallax correction (experimental)");
    println!("    --ml-models-dir <DIR>    Directory containing optional ONNX models");
    println!("    --motion-mode <MODE>     Motion alignment mode (default: hybrid)");
    println!("                             Choices: hybrid, estimated, analytic");
    println!("    --track-model <MODEL>    Photometric tracking model (default: auto)");
    println!("                             Choices: auto, raw, local-contrast, gain-bias, static-prior");
    println!("    --exposure-equalize      Enable photometric exposure equalization (default)");
    println!("    --no-exposure-equalize   Disable exposure equalization");
    println!("    --show-live              Overlay live active frame on progressive canvas (default)");
    println!("    --no-show-live           Render only accumulated background canvas");
    println!("    --bg-mode <MODE>         Canvas background fill (default: black)");
    println!("                             Choices: black, charcoal, transparent");
    println!("    --fps <FPS>              Playback framerate for animations (default: 24.0 or from video)");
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

    let mut args = CliArgs::default();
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
                while i < raw_args.len() && !raw_args[i].starts_with("--") {
                    args.input_files.push(PathBuf::from(&raw_args[i]));
                    i += 1;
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
            "--output-file" | "-o" => {
                i += 1;
                if i >= raw_args.len() {
                    return Err("--output-file requires a file path".to_string());
                }
                let p = PathBuf::from(&raw_args[i]);
                if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
                    if let Some(fmt) = ExportFormat::from_str_loose(ext) {
                        args.format = fmt;
                    }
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
                args.format = ExportFormat::from_str_loose(&raw_args[i])
                    .ok_or_else(|| format!("Unknown format '{}'", raw_args[i]))?;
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
            "--polish-to-canvas" => args.pano.polish = true,
            "--mesh" => args.pano.mesh = true,
            "--track-solver" | "--projection" | "--canvas-mode" | "--live-mode"
            | "--diagnostic" | "--ml-models-dir" => {
                i += 1;
                let value = raw_args.get(i).ok_or_else(|| format!("{arg} requires a value"))?;
                match arg.as_str() {
                    "--track-solver" => args.pano.solver = choice(arg, value, SOLVERS)?,
                    "--projection" => args.pano.projection = choice(arg, value, PROJECTIONS)?,
                    "--canvas-mode" => args.pano.canvas = choice(arg, value, CANVASES)?,
                    "--live-mode" => args.pano.live = choice(arg, value, LIVE_MODES)?,
                    "--diagnostic" => args.pano.diagnostic = choice(arg, value, DIAGNOSTICS)?,
                    _ => args.models_dir = Some(value.into()),
                }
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
                args.fps = Some(raw_args[i].parse().map_err(|_| "Invalid fps".to_string())?);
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

    if args.mode != CliMode::PanoGif && args.pano != PanoOptions::default() {
        return Err("Panogif tracking and canvas options require --mode panogif".into());
    }
    if let Some(dir) = &args.models_dir {
        // Set once at CLI startup before any worker threads are launched.
        std::env::set_var("TEFFY_MODELS_DIR", dir);
    }
    if args.pano.solver == TrackSolver::SuperPointLightGlueBa && !ml_available(false) {
        eprintln!("ML tracking requires a build with ML and the SuperPoint/LightGlue models. Using KLT.");
        args.pano.solver = TrackSolver::KltRotationBa;
    }
    if args.pano.canvas == CanvasMode::Ml && !ml_available(true) {
        eprintln!("ML masking requires a build with ML and modnet.onnx. Using motion masking.");
        args.pano.canvas = CanvasMode::MotionMasked;
    }
    if args.pano.solver == TrackSolver::AffineLk &&
        (args.pano.projection == teffy::panogif::Projection::Cylindrical || args.pano.mesh ||
        args.pano.diagnostic == teffy::panogif::Diagnostic::Tracks) {
        return Err("Cylindrical projection, mesh correction and track overlays require a BA solver. Try --track-solver klt-ba.".into());
    }
    Ok(args)
}

fn load_media_sequence(args: &CliArgs) -> Result<Arc<MediaSequence>, String> {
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
        let seq = ImageSequence::from_files(paths)
            .ok_or_else(|| "Failed to load image sequence from manifest files".to_string())?;
        return Ok(Arc::new(MediaSequence::ImageSeq(seq)));
    }

    // 2. Direct inputs
    if !args.input_files.is_empty() {
        let seq = ImageSequence::from_files(args.input_files.clone())
            .ok_or_else(|| "Failed to load image sequence from provided input files".to_string())?;
        return Ok(Arc::new(MediaSequence::ImageSeq(seq)));
    }

    // 3. Directory
    if let Some(dir) = &args.input_dir {
        let seq = ImageSequence::from_directory(dir)
            .ok_or_else(|| format!("No supported image files found in directory {}", dir.display()))?;
        return Ok(Arc::new(MediaSequence::ImageSeq(seq)));
    }

    // 4. Video
    if let Some(vid_p) = &args.video_path {
        let seq = VideoSequence::open(vid_p)
            .map_err(|e| format!("Failed to open video file {}: {}", vid_p.display(), e))?;
        return Ok(Arc::new(MediaSequence::Video(seq)));
    }

    Err("No input specified. Provide --manifest, --inputs, --dir, or --video.".to_string())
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
    if json_mode {
        let frac = if total > 0 {
            current as f64 / total as f64
        } else {
            0.0
        };
        let err_json = match error {
            Some(e) => format!(r#""{}""#, e.replace('\\', "\\\\").replace('"', "\\\"")),
            None => "null".to_string(),
        };
        println!(
            r#"{{"progress":{:.4},"current":{},"total":{},"fps":{:.2},"status":"{}","is_complete":{},"error":{}}}"#,
            frac, current, total, fps, status, is_complete, err_json
        );
    } else if let Some(err) = error {
        eprintln!("[ERROR] {}", err);
    } else if is_complete {
        println!("[COMPLETE] Finished processing {}/{} frames ({:.1} fps)", current, total, fps);
    } else {
        let pct = if total > 0 {
            (current as f32 / total as f32 * 100.0) as usize
        } else {
            0
        };
        print!("\r[PROGRESS {:3}%] {}/{} frames ({:.1} fps) - {}    ", pct, current, total, fps, status);
        let _ = io::stdout().flush();
    }
}

fn render_static_consensus_panorama(
    sequence: Arc<MediaSequence>,
    output_path: &Path,
    params: &GuiParams,
    json_mode: bool,
    cancel_flag: Arc<AtomicBool>,
) -> Result<(), String> {
    let total = sequence.frame_count();
    if total == 0 {
        return Err("Media sequence is empty".to_string());
    }

    let reference_frame_idx = total / 2;
    emit_progress(json_mode, 0, total, 0.0, "Analyzing motion trajectory", false, None);

    let mut scratch = PipelineScratch::default();
    let ref_fb = sequence
        .get_or_load(reference_frame_idx)
        .ok_or_else(|| "Failed to load reference frame".to_string())?;
    let win = ref_fb.rect();

    let pano_ready = ensure_pipeline_panorama(
        sequence.as_ref(),
        reference_frame_idx as isize,
        win,
        &mut scratch,
        params,
        Some(&cancel_flag),
    );

    if cancel_flag.load(Ordering::Relaxed) {
        return Err("Operation cancelled by host".to_string());
    }

    if !pano_ready || scratch.panorama.plan.is_none() {
        return Err("Failed to generate consensus panorama for sequence".to_string());
    }

    let plan = scratch.panorama.plan.unwrap();
    let mut dst_fb = FrameBuffer::new(plan.w as u32, plan.h as u32);
    let src_view = ref_fb.view();

    let w = plan.w;
    let h = plan.h;
    scratch.ensure_frame(w, h);

    let PipelineScratch {
        mask,
        off,
        holes,
        accum,
        row_start,
        residual,
        panorama,
        traj,
        ..
    } = &mut scratch;

    let pano_src = traj
        .chain(reference_frame_idx as i64, plan.reference)
        .and_then(|to_ref| {
            panorama
                .canvas_to_cells(teffy::math::Mat3::IDENTITY, to_ref.warp)
                .map(|canvas_to_cells| PanoSource {
                    pano: panorama,
                    canvas_to_cells,
                })
        });

    let rp = ResolveParams {
        feather: params.feather,
        fallback: FallbackFill::Transparent,
        debug: teffy::params::DebugView::Off,
        max_layers: 1,
        pano: pano_src,
        border_source: 1.0,
    };

    resolve(
        &dst_fb.writer(),
        &src_view,
        teffy::math::Mat3::IDENTITY,
        dst_fb.rect(),
        &mask[..w * h],
        &off[..w * h],
        &holes[..0],
        &accum[..0],
        row_start,
        &rp,
        residual,
    );

    emit_progress(json_mode, total, total, 30.0, "Saving panorama to disk", false, None);
    save_image_to_disk(&dst_fb, output_path)?;

    emit_progress(json_mode, total, total, 30.0, "Done", true, None);
    Ok(())
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("Error: {}", e);
            std::process::exit(1);
        }
    };

    teffy::priority::init_low_priority_rayon_pool();
    let sequence = match load_media_sequence(&args) {
        Ok(s) => s,
        Err(e) => {
            emit_progress(args.progress_json, 0, 0, 0.0, "Error", true, Some(&e));
            std::process::exit(1);
        }
    };

    let total_frames = sequence.frame_count();
    let start_frame = args.start_frame.unwrap_or(0).min(total_frames.saturating_sub(1));
    let end_frame = args.end_frame.unwrap_or(total_frames.saturating_sub(1)).min(total_frames.saturating_sub(1));

    // Determine output path & directory
    let (output_dir, filename, final_format) = if let Some(out_p) = &args.output_file {
        let parent = out_p.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
        let stem = out_p.file_stem().and_then(|s| s.to_str()).unwrap_or("output").to_string();
        (parent, stem, args.format)
    } else {
        let dir = args.output_dir.clone().unwrap_or_else(|| PathBuf::from("."));
        let name = args.output_name.clone().unwrap_or_else(|| {
            format!("{}_{}", sequence.name(), match args.mode {
                CliMode::PanoGif => "panogif",
                CliMode::Panorama => "panorama",
            })
        });
        (dir, name, args.format)
    };

    if !output_dir.exists() {
        if let Err(e) = fs::create_dir_all(&output_dir) {
            emit_progress(args.progress_json, 0, 0, 0.0, "Error", true, Some(&format!("Failed to create output dir: {}", e)));
            std::process::exit(1);
        }
    }

    let mut gui_params = GuiParams::default();
    gui_params.pano = args.pano;
    gui_params.motion_mode = args.motion_mode;
    gui_params.track_model = args.track_model;
    gui_params.match_exposure = args.exposure_equalize;
    gui_params.panogif = args.mode == CliMode::PanoGif;
    gui_params.panogif_exposure = args.exposure_equalize;
    gui_params.panogif_show_live = args.show_live;
    gui_params.panogif_bg_mode = args.bg_mode;
    gui_params.pano_span = args.pano_span;

    let cancel_flag = Arc::new(AtomicBool::new(false));
    let cancel_flag_watcher = Arc::clone(&cancel_flag);

    // Watcher thread for cancellation file
    if let Some(cancel_p) = args.cancel_file {
        let cancel_path_clone = cancel_p.clone();
        std::thread::spawn(move || {
            loop {
                if cancel_path_clone.exists() {
                    cancel_flag_watcher.store(true, Ordering::Relaxed);
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
        });
    }

    match args.mode {
        CliMode::Panorama => {
            let out_file = output_dir.join(format!("{}.{}", filename, final_format.extension()));
            if let Err(e) = render_static_consensus_panorama(
                sequence,
                &out_file,
                &gui_params,
                args.progress_json,
                cancel_flag,
            ) {
                emit_progress(args.progress_json, 0, total_frames, 0.0, "Failed", true, Some(&e));
                std::process::exit(1);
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
            };

            let handle = match start_export_cancellable(sequence, export_cfg, cancel_flag) {
                Ok(h) => h,
                Err(e) => {
                    emit_progress(args.progress_json, 0, total_frames, 0.0, "Failed", true, Some(&e));
                    std::process::exit(1);
                }
            };

            loop {
                let Ok(progress) = handle.progress_rx.recv() else {
                    emit_progress(args.progress_json, 0, total_frames, 0.0, "Failed", true, Some("Export worker stopped unexpectedly"));
                    std::process::exit(1);
                };
                if let Some(err) = &progress.error {
                    emit_progress(
                        args.progress_json,
                        progress.current,
                        progress.total,
                        progress.fps,
                        "Error",
                        true,
                        Some(err),
                    );
                    std::process::exit(1);
                }

                emit_progress(
                    args.progress_json,
                    progress.current,
                    progress.total,
                    progress.fps,
                    if progress.is_complete { "Complete" } else { "Rendering" },
                    progress.is_complete,
                    None,
                );

                if progress.is_complete {
                    break;
                }
            }

            if !args.progress_json {
                let out_file = output_dir.join(format!("{}.{}", filename, final_format.extension()));
                println!("\nPanoGIF successfully exported to: {}", out_file.display());
            }
        }
    }
}
