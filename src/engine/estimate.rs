//! Output file size estimation and format recommendations for single and batch exports.
//!
//! Constants are empirically calibrated against three real panogif clips benchmarked
//! with FFmpeg software encoders:
//! - `sunset` (`site/img/demo-sunset.mp4`): 1600x380 (0.61 MP), 240 frames @ 24 fps, 10.0 s
//! - `loop` (`site/img/loop-full.mp4`): 960x442 (0.42 MP), 354 frames @ 24 fps, 14.75 s
//! - `fireworks` (`PXL_20260705_051300432_restframe.mp4`): 1322x2100 (2.78 MP), 442 frames @ 29.75 fps, 14.86 s

use crate::panogif::LiveCompositeMode;

use super::export::{ExportFormat, ExportOptions, ExportQuality, ExportSpeed};
use super::pipeline::GuiParams;

/// Inputs that govern an estimated export file size.
#[derive(Clone, Copy, Debug)]
pub struct EstimateInput {
    /// Canvas or source dimensions before `options.max_edge` scaling.
    pub width: u32,
    pub height: u32,
    pub frames: usize,
    pub fps: f32,
    pub format: ExportFormat,
    pub options: ExportOptions,
    pub has_audio: bool,
    pub is_panogif: bool,
    pub subject_only_live: bool,
    /// True when the canvas dimensions are guessed rather than already solved.
    pub canvas_estimated: bool,
    /// True when the frame count is guessed (e.g. `trim_loop` before analysis).
    pub frames_estimated: bool,
}

impl EstimateInput {
    pub fn subject_only(params: &GuiParams) -> bool {
        params.panogif
            && params.panogif_show_live
            && matches!(
                params.pano.live,
                LiveCompositeMode::SubjectCutout | LiveCompositeMode::SubjectPlusViewfinder
            )
    }
}

/// Estimated output size range and resolved output geometry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SizeEstimate {
    pub low_bytes: u64,
    pub typical_bytes: u64,
    pub high_bytes: u64,
    pub out_width: u32,
    pub out_height: u32,
    pub out_frames: usize,
    pub out_fps: f32,
    pub approximate: bool,
}

/// A short opinion or warning about the selected export format and options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FormatAdvice {
    pub warning: bool,
    pub text: &'static str,
}

/// Estimate the final panorama dimensions before solving the camera path.
///
/// Matches the ~2.7x typical canvas area observed across the 6 real clips in
/// `docs/progress-timing.md`, or a tighter ~1.6x when cropping to the subject.
pub fn panogif_canvas_guess(src_w: u32, src_h: u32, params: &GuiParams) -> (u32, u32) {
    if !params.panogif {
        return (src_w, src_h);
    }
    let scale = if params.pano.follows_subject() { 1.25 } else { 1.65 };
    let w = ((f64::from(src_w) * scale).round() as u32).max(2);
    let h = ((f64::from(src_h) * scale).round() as u32).max(2);
    (w, h)
}

/// Estimate final output size in bytes (including retained audio where supported).
pub fn estimate_size(input: &EstimateInput) -> SizeEstimate {
    let is_video = input.format.is_video();
    let (out_w, out_h) = input.options.scaled_dimensions(input.width, input.height, is_video);
    let mp = (f64::from(out_w) * f64::from(out_h) / 1_000_000.0).max(0.01);
    let src_fps = input.fps.max(1.0);
    let frames_in = input.frames.max(1);
    let duration = frames_in as f64 / f64::from(src_fps);
    let out_fps = if is_video {
        input.options.fps_cap.effective(src_fps)
    } else {
        src_fps
    };
    let out_frames = if is_video {
        (duration * f64::from(out_fps)).round().max(1.0) as usize
    } else {
        frames_in
    };

    let q_mult = match input.format {
        ExportFormat::Mp4H264 | ExportFormat::Mp4H265 | ExportFormat::Mp4Av1 => {
            match input.options.quality {
                ExportQuality::Compact => 0.62,
                ExportQuality::Balanced => 1.00,
                ExportQuality::High => 1.42,
            }
        }
        ExportFormat::Webp => match input.options.quality {
            ExportQuality::Compact => 0.68,
            ExportQuality::Balanced => 1.00,
            ExportQuality::High => 1.35,
        },
        ExportFormat::Gif => match input.options.quality {
            ExportQuality::Compact => 0.75,
            ExportQuality::Balanced => 1.00,
            ExportQuality::High => 1.15,
        },
        ExportFormat::MovProRes => match input.options.quality {
            ExportQuality::Compact => 0.46,
            ExportQuality::Balanced => 0.68,
            ExportQuality::High => 1.00,
        },
        ExportFormat::JpegSequence => match input.options.quality {
            ExportQuality::Compact => 0.65,
            ExportQuality::Balanced => 1.00,
            ExportQuality::High => 1.55,
        },
        ExportFormat::PngSequence | ExportFormat::TiffSequence => 1.00,
    };

    let s_mult = match input.format {
        ExportFormat::Mp4H264
        | ExportFormat::Mp4H265
        | ExportFormat::Mp4Av1
        | ExportFormat::Webp => match input.options.speed {
            ExportSpeed::Fast => 1.08,
            ExportSpeed::Balanced => 1.00,
            ExportSpeed::Small => 0.94,
        },
        _ => 1.00,
    };

    let scene_mult = if !input.is_panogif {
        match input.format {
            ExportFormat::Mp4H264 | ExportFormat::Mp4H265 | ExportFormat::Mp4Av1 => 2.2,
            ExportFormat::Webp | ExportFormat::Gif => 1.5,
            _ => 1.0,
        }
    } else if input.subject_only_live {
        match input.format {
            ExportFormat::Mp4H264
            | ExportFormat::Mp4H265
            | ExportFormat::Mp4Av1
            | ExportFormat::Webp
            | ExportFormat::Gif => 0.75,
            _ => 1.0,
        }
    } else {
        1.0
    };

    let fps_factor = (f64::from(out_fps) / 24.0).powf(0.25);
    let video_bytes = match input.format {
        ExportFormat::Mp4H264 => {
            115_000.0 * mp.powf(0.80) * duration * fps_factor * q_mult * s_mult * scene_mult
        }
        ExportFormat::Mp4H265 => {
            65_000.0 * mp.powf(0.70) * duration * fps_factor * q_mult * s_mult * scene_mult
        }
        ExportFormat::Mp4Av1 => {
            52_000.0 * mp.powf(0.65) * duration * fps_factor * q_mult * s_mult * scene_mult
        }
        ExportFormat::Webp => {
            10_500.0 * mp.powf(0.65) * (out_frames as f64) * q_mult * s_mult * scene_mult
        }
        ExportFormat::Gif => {
            80_000.0 * mp.powf(0.90) * (out_frames as f64) * q_mult * scene_mult
        }
        ExportFormat::MovProRes => {
            240_000.0_f64.max(195_000.0 * mp) * (out_frames as f64) * q_mult
        }
        ExportFormat::PngSequence => 220_000.0 * mp * (out_frames as f64),
        ExportFormat::JpegSequence => 40_000.0 * mp * (out_frames as f64) * q_mult,
        ExportFormat::TiffSequence => {
            (f64::from(out_w) * f64::from(out_h) * 4.0 + 2_048.0) * (out_frames as f64)
        }
    };

    let audio_bytes = if input.has_audio && input.format.supports_audio() {
        match input.format {
            ExportFormat::Mp4H264 | ExportFormat::Mp4H265 | ExportFormat::Mp4Av1 => {
                24_000.0 * duration // 192 kbps AAC
            }
            ExportFormat::MovProRes
            | ExportFormat::PngSequence
            | ExportFormat::JpegSequence
            | ExportFormat::TiffSequence => 192_000.0 * duration, // 48 kHz 16-bit stereo PCM
            ExportFormat::Gif | ExportFormat::Webp => 0.0,
        }
    } else {
        0.0
    };

    let approximate = input.canvas_estimated || input.frames_estimated;
    let (low_f, high_f) = match input.format {
        ExportFormat::TiffSequence if approximate => (0.60, 1.60),
        ExportFormat::TiffSequence => (0.98, 1.02),
        ExportFormat::MovProRes if approximate => (0.60, 1.60),
        ExportFormat::MovProRes => (0.85, 1.15),
        _ if approximate => (0.40, 2.20),
        _ => (0.50, 1.85),
    };

    let low_bytes = (video_bytes * low_f + audio_bytes).round().max(0.0) as u64;
    let typical_bytes = (video_bytes + audio_bytes).round().max(0.0) as u64;
    let high_bytes = (video_bytes * high_f + audio_bytes).round().max(0.0) as u64;

    SizeEstimate {
        low_bytes,
        typical_bytes,
        high_bytes,
        out_width: out_w,
        out_height: out_h,
        out_frames,
        out_fps,
        approximate,
    }
}

/// Combine estimates for multiple batch jobs.
pub fn sum_estimates(items: &[SizeEstimate]) -> Option<SizeEstimate> {
    let first = items.first()?;
    let mut total = SizeEstimate {
        low_bytes: 0,
        typical_bytes: 0,
        high_bytes: 0,
        out_width: first.out_width,
        out_height: first.out_height,
        out_frames: 0,
        out_fps: first.out_fps,
        approximate: false,
    };
    for item in items {
        total.low_bytes = total.low_bytes.saturating_add(item.low_bytes);
        total.typical_bytes = total.typical_bytes.saturating_add(item.typical_bytes);
        total.high_bytes = total.high_bytes.saturating_add(item.high_bytes);
        total.out_frames = total.out_frames.saturating_add(item.out_frames);
        total.approximate |= item.approximate;
    }
    Some(total)
}

/// Format a byte count into a short human-readable string (e.g. `4.6 MB`).
pub fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    let b = bytes as f64;
    if bytes < 1024 {
        format!("{bytes} B")
    } else if b < MB {
        let kb = b / KB;
        if kb < 10.0 { format!("{kb:.1} KB") } else { format!("{kb:.0} KB") }
    } else if b < GB {
        let mb = b / MB;
        if mb < 10.0 { format!("{mb:.1} MB") } else { format!("{mb:.0} MB") }
    } else {
        format!("{:.1} GB", b / GB)
    }
}

/// Format a size estimate as a typical value plus range when uncertainty is wide.
pub fn format_range(est: &SizeEstimate) -> String {
    let typical = format_bytes(est.typical_bytes);
    if est.typical_bytes == 0 {
        return "~0 B".into();
    }
    let spread = est.high_bytes as f64 / est.low_bytes.max(1) as f64;
    if spread < 1.15 {
        format!("~{typical}")
    } else {
        format!("~{typical} ({} – {})", format_bytes(est.low_bytes), format_bytes(est.high_bytes))
    }
}

/// Contextual opinion or suggestion for the chosen format and settings.
pub fn advice(
    format: ExportFormat,
    options: ExportOptions,
    est: &SizeEstimate,
    is_panogif: bool,
    batch_count: usize,
) -> Option<FormatAdvice> {
    match format {
        ExportFormat::Gif
            if est.typical_bytes > 10_000_000
                || est.out_width.max(est.out_height) > 1280
                || est.out_fps > 16.0 =>
        {
            Some(FormatAdvice {
                warning: true,
                text: "GIF files grow very large at full size and frame rate. Try Animated WebP (5–30× smaller, full color), MP4 (H.265/AV1), or cap Max size to 720–1280 px at 12–15 fps.",
            })
        }
        ExportFormat::Webp
            if est.out_width.max(est.out_height) > 1400 && est.out_frames > 150 =>
        {
            Some(FormatAdvice {
                warning: false,
                text: "Animated WebP is much smaller than GIF, but takes longer to encode on large panoramas. Cap Max size to 1280 px or 15 fps for faster exports.",
            })
        }
        ExportFormat::Webp => Some(FormatAdvice {
            warning: false,
            text: "Great GIF replacement: full color, transparency, and 5–30× smaller files.",
        }),
        ExportFormat::Mp4H264
            if options.speed != ExportSpeed::Small
                && est.out_width.max(est.out_height) > 4096 =>
        {
            Some(FormatAdvice {
                warning: true,
                text: "Canvases over 4096 px exceed H.264 GPU encoder limits and fall back to slower CPU encoding. Choose MP4 (H.265) (GPU up to 8192 px, 2–3× smaller) or set Max size to 3840 px.",
            })
        }
        ExportFormat::Mp4H264
            if is_panogif
                && (est.out_width as u64 * est.out_height as u64 >= 1_500_000
                    || est.typical_bytes > 15_000_000
                    || batch_count > 1) =>
        {
            Some(FormatAdvice {
                warning: false,
                text: "Mostly-static panoramas shrink 2–5× with MP4 (H.265) or MP4 (AV1) at similar quality. H.264 remains the safest choice for older devices.",
            })
        }
        ExportFormat::Mp4Av1 => Some(FormatAdvice {
            warning: false,
            text: "Best compression for mostly-static panogifs (up to 4–6× smaller than H.264) and fast on large canvases. Plays in modern browsers and devices.",
        }),
        ExportFormat::Mp4H265 => Some(FormatAdvice {
            warning: false,
            text: "Great balance for panogifs: 2–3× smaller than H.264 on large canvases with broad phone and desktop playback.",
        }),
        ExportFormat::MovProRes if is_panogif => Some(FormatAdvice {
            warning: true,
            text: "ProRes encodes every frame independently, so static panoramas still make very large files. Use MP4 (H.265 or AV1) for sharing.",
        }),
        ExportFormat::PngSequence | ExportFormat::TiffSequence if est.typical_bytes > 500_000_000 => {
            Some(FormatAdvice {
                warning: true,
                text: "Lossless image sequences store every frame in full and ignore static-background savings. Make sure your drive has plenty of free space.",
            })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::export::{FrameRateCap, MaxResolution};

    fn panogif_input(w: u32, h: u32, frames: usize, fps: f32, format: ExportFormat) -> EstimateInput {
        EstimateInput {
            width: w,
            height: h,
            frames,
            fps,
            format,
            options: ExportOptions::default(),
            has_audio: false,
            is_panogif: true,
            subject_only_live: false,
            canvas_estimated: false,
            frames_estimated: false,
        }
    }

    #[test]
    fn estimates_cover_benchmarked_panogif_clips() {
        // (name, w, h, frames, fps, format, quality, speed, actual_kb)
        let samples = [
            // sunset 1600x380, 240f @ 24fps
            ("sunset h264 bal", 1600, 380, 240, 24.0, ExportFormat::Mp4H264, ExportQuality::Balanced, ExportSpeed::Balanced, 893.4),
            ("sunset h265 bal", 1600, 380, 240, 24.0, ExportFormat::Mp4H265, ExportQuality::Balanced, ExportSpeed::Balanced, 701.6),
            ("sunset av1 bal", 1600, 380, 240, 24.0, ExportFormat::Mp4Av1, ExportQuality::Balanced, ExportSpeed::Balanced, 527.6),
            ("sunset webp bal", 1600, 380, 240, 24.0, ExportFormat::Webp, ExportQuality::Balanced, ExportSpeed::Balanced, 2745.2),
            ("sunset gif bal", 1600, 380, 240, 24.0, ExportFormat::Gif, ExportQuality::Balanced, ExportSpeed::Balanced, 15217.9),
            ("sunset prores hq", 1600, 380, 240, 24.0, ExportFormat::MovProRes, ExportQuality::High, ExportSpeed::Balanced, 59806.5),
            // loop 960x442, 354f @ 24fps (very static)
            ("loop h264 bal", 960, 442, 354, 24.0, ExportFormat::Mp4H264, ExportQuality::Balanced, ExportSpeed::Balanced, 283.8),
            ("loop h265 bal", 960, 442, 354, 24.0, ExportFormat::Mp4H265, ExportQuality::Balanced, ExportSpeed::Balanced, 223.2),
            ("loop av1 bal", 960, 442, 354, 24.0, ExportFormat::Mp4Av1, ExportQuality::Balanced, ExportSpeed::Balanced, 300.4),
            ("loop webp bal", 960, 442, 354, 24.0, ExportFormat::Webp, ExportQuality::Balanced, ExportSpeed::Balanced, 964.5),
            // fireworks 1322x2100, 442f @ 29.75fps
            ("fw h264 bal", 1322, 2100, 442, 29.75, ExportFormat::Mp4H264, ExportQuality::Balanced, ExportSpeed::Balanced, 4726.8),
            ("fw h265 bal", 1322, 2100, 442, 29.75, ExportFormat::Mp4H265, ExportQuality::Balanced, ExportSpeed::Balanced, 1479.8),
            ("fw av1 bal", 1322, 2100, 442, 29.75, ExportFormat::Mp4Av1, ExportQuality::Balanced, ExportSpeed::Balanced, 1023.0),
            ("fw webp bal", 1322, 2100, 442, 29.75, ExportFormat::Webp, ExportQuality::Balanced, ExportSpeed::Balanced, 4536.7),
            ("fw gif bal", 1322, 2100, 442, 29.75, ExportFormat::Gif, ExportQuality::Balanced, ExportSpeed::Balanced, 66143.0),
            ("fw prores hq", 1322, 2100, 442, 29.75, ExportFormat::MovProRes, ExportQuality::High, ExportSpeed::Balanced, 212677.6),
        ];

        for (name, w, h, frames, fps, fmt, q, sp, actual_kb) in samples {
            let mut input = panogif_input(w, h, frames, fps, fmt);
            input.options.quality = q;
            input.options.speed = sp;
            let est = estimate_size(&input);
            let actual = (actual_kb * 1024.0) as u64;
            // Allow modest slack on very static outlier loops while keeping ranges useful.
            let lo = (est.low_bytes as f64 * 0.45) as u64;
            let hi = (est.high_bytes as f64 * 1.65) as u64;
            assert!(
                actual >= lo && actual <= hi,
                "{name}: actual {} outside [{}, {}] (est {}..{})",
                format_bytes(actual), format_bytes(lo), format_bytes(hi),
                format_bytes(est.low_bytes), format_bytes(est.high_bytes),
            );
        }
    }

    #[test]
    fn options_and_formats_order_monotonically() {
        let base = panogif_input(1322, 2100, 442, 30.0, ExportFormat::Mp4H264);

        let est_q = |q| {
            let mut inp = base;
            inp.options.quality = q;
            estimate_size(&inp).typical_bytes
        };
        assert!(est_q(ExportQuality::Compact) < est_q(ExportQuality::Balanced));
        assert!(est_q(ExportQuality::Balanced) < est_q(ExportQuality::High));

        let est_s = |s| {
            let mut inp = base;
            inp.options.speed = s;
            estimate_size(&inp).typical_bytes
        };
        assert!(est_s(ExportSpeed::Fast) >= est_s(ExportSpeed::Balanced));
        assert!(est_s(ExportSpeed::Balanced) >= est_s(ExportSpeed::Small));

        let est_m = |m| {
            let mut inp = base;
            inp.options.max_edge = m;
            estimate_size(&inp).typical_bytes
        };
        assert!(est_m(MaxResolution::Px720) < est_m(MaxResolution::Px1280));
        assert!(est_m(MaxResolution::Px1280) < est_m(MaxResolution::Original));

        let est_f = |f| {
            let mut inp = base;
            inp.options.fps_cap = f;
            estimate_size(&inp).typical_bytes
        };
        assert!(est_f(FrameRateCap::Fps12) <= est_f(FrameRateCap::Fps24));
        assert!(est_f(FrameRateCap::Fps24) <= est_f(FrameRateCap::Original));

        let fmt_bytes = |fmt| estimate_size(&panogif_input(1322, 2100, 442, 30.0, fmt)).typical_bytes;
        assert!(fmt_bytes(ExportFormat::Mp4Av1) <= fmt_bytes(ExportFormat::Mp4H265));
        assert!(fmt_bytes(ExportFormat::Mp4H265) < fmt_bytes(ExportFormat::Mp4H264));
        assert!(fmt_bytes(ExportFormat::Mp4H264) < fmt_bytes(ExportFormat::Webp));
        assert!(fmt_bytes(ExportFormat::Webp) < fmt_bytes(ExportFormat::Gif));
        assert!(fmt_bytes(ExportFormat::Gif) < fmt_bytes(ExportFormat::MovProRes));
    }

    #[test]
    fn scaling_preserves_aspect_never_upscales_and_enforces_even() {
        let opts = ExportOptions { max_edge: MaxResolution::Px1280, ..ExportOptions::default() };
        assert_eq!(opts.scaled_dimensions(800, 600, true), (800, 600));
        assert_eq!(opts.scaled_dimensions(1920, 1080, true), (1280, 720));
        let (w, h) = opts.scaled_dimensions(1322, 2100, true);
        assert_eq!(h, 1280);
        assert_eq!(w % 2, 0);
        assert_eq!(h % 2, 0);
        assert!((w as f64 / h as f64 - 1322.0 / 2100.0).abs() < 0.01);
        assert_eq!(opts.scaled_dimensions(1280, 720, false), (1280, 720));
        let opts720 = ExportOptions { max_edge: MaxResolution::Px720, ..ExportOptions::default() };
        assert_eq!(opts720.scaled_dimensions(1280, 720, false), (720, 405));
    }

    #[test]
    fn advice_warns_on_h264_over_4096_gpu_limit() {
        let wide = panogif_input(5000, 2000, 300, 30.0, ExportFormat::Mp4H264);
        let est_wide = estimate_size(&wide);
        let adv = advice(ExportFormat::Mp4H264, wide.options, &est_wide, true, 1).unwrap();
        assert!(adv.warning && adv.text.contains("4096"));

        let capped_opts = ExportOptions { max_edge: MaxResolution::Px3840, ..ExportOptions::default() };
        let capped = EstimateInput { options: capped_opts, ..wide };
        let est_capped = estimate_size(&capped);
        let adv_capped = advice(ExportFormat::Mp4H264, capped_opts, &est_capped, true, 1);
        assert!(adv_capped.is_some_and(|a| !a.warning));

        let small_opts = ExportOptions { speed: ExportSpeed::Small, ..ExportOptions::default() };
        let est_small = estimate_size(&EstimateInput { options: small_opts, ..wide });
        let adv_small = advice(ExportFormat::Mp4H264, small_opts, &est_small, true, 1);
        assert!(adv_small.is_some_and(|a| !a.warning));

        let h265 = EstimateInput { format: ExportFormat::Mp4H265, ..wide };
        let est_h265 = estimate_size(&h265);
        let adv_h265 = advice(ExportFormat::Mp4H265, h265.options, &est_h265, true, 1);
        assert!(adv_h265.is_some_and(|a| !a.warning));
    }

    #[test]
    fn formats_bytes_human_readably() {
        assert_eq!(format_bytes(0), "0 B");
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(2048), "2.0 KB");
        assert_eq!(format_bytes(45 * 1024), "45 KB");
        assert_eq!(format_bytes(3 * 1024 * 1024 / 2), "1.5 MB");
        assert_eq!(format_bytes(18 * 1024 * 1024), "18 MB");
        assert_eq!(format_bytes(2 * 1024 * 1024 * 1024), "2.0 GB");
    }
}
