//! Command-line options that depend on which FFmpeg is installed.

use std::collections::HashSet;
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use crate::priority::configure_background_command;

/// How FFmpeg fits frames to the output's frame rate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameSync {
    /// Repeat or drop frames to keep a constant rate.
    Constant,
    /// Keep the time of every frame.
    Variable,
}

impl FrameSync {
    /// The option for one output, in the spelling the installed FFmpeg accepts.
    pub fn args(self) -> [&'static str; 2] {
        self.args_for(codec_version())
    }

    /// FFmpeg 5.1 brought `-fps_mode`, and later releases dropped `-vsync`. Both
    /// work in the releases between, so 6.0 (libavcodec 60) is a safe place to switch.
    fn args_for(self, codec_version: Option<u32>) -> [&'static str; 2] {
        // Assume a current FFmpeg if it does not say.
        let option = if codec_version.is_some_and(|major| major < 60) { "-vsync" } else { "-fps_mode" };
        [option, match self {
            Self::Constant => "cfr",
            Self::Variable => "vfr",
        }]
    }
}

/// The major version of the installed libavcodec. FFmpeg's own version is no use
/// here, because builds between releases give a date or a commit instead.
fn codec_version() -> Option<u32> {
    // Only success is remembered, so that FFmpeg can be installed meanwhile.
    static FOUND: OnceLock<u32> = OnceLock::new();
    if let Some(&major) = FOUND.get() {
        return Some(major);
    }
    let mut command = Command::new("ffmpeg");
    configure_background_command(&mut command);
    let output = command.arg("-version").stdin(Stdio::null()).output().ok()?;
    let major = parse_codec_version(&String::from_utf8_lossy(&output.stdout))?;
    Some(*FOUND.get_or_init(|| major))
}

fn parse_codec_version(text: &str) -> Option<u32> {
    let numbers = text.lines().find_map(|line| line.trim_start().strip_prefix("libavcodec"))?;
    numbers.split('.').next()?.trim().parse().ok()
}

/// Whether the installed FFmpeg advertises `name` among its encoders.
///
/// Only successful probes are cached, matching [`codec_version`]. Returns
/// `true` when FFmpeg cannot be run at all, so the existing missing-FFmpeg
/// error paths stay in charge of reporting that.
pub fn has_encoder(name: &str) -> bool {
    static FOUND: OnceLock<HashSet<String>> = OnceLock::new();
    if let Some(encoders) = FOUND.get() {
        return encoders.contains(name);
    }
    let mut command = Command::new("ffmpeg");
    configure_background_command(&mut command);
    let Ok(output) = command.args(["-hide_banner", "-encoders"]).stdin(Stdio::null()).output() else {
        return true;
    };
    if !output.status.success() {
        return true;
    }
    let parsed = parse_encoders(&String::from_utf8_lossy(&output.stdout));
    FOUND.get_or_init(|| parsed).contains(name)
}

fn parse_encoders(text: &str) -> HashSet<String> {
    let mut after_rule = false;
    let mut encoders = HashSet::new();
    for line in text.lines() {
        if !after_rule {
            if line.trim_start().starts_with("------") {
                after_rule = true;
            }
            continue;
        }
        if let Some(name) = line.split_whitespace().nth(1) {
            encoders.insert(name.to_string());
        }
    }
    encoders
}

/// Video codecs that may be encoded with a hardware accelerator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoCodec {
    H264,
    H265,
    Av1,
}

/// A hardware encoder that works here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hardware {
    pub encoder: HardwareEncoder,
    /// Options that make files smaller at the same quality. Older GPUs reject
    /// them, so they are empty there.
    pub extra: &'static [&'static str],
}

/// Hardware encoders supported by Restframe's FFmpeg export path.
///
/// `hevc_amf` is intentionally excluded because FFmpeg 2022 builds emit missing
/// VPS/SPS warnings when muxed with `-tag:v hvc1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HardwareEncoder {
    H264Nvenc,
    HevcNvenc,
    Av1Nvenc,
    H264Qsv,
    HevcQsv,
    Av1Qsv,
    H264Amf,
    H264VideoToolbox,
    HevcVideoToolbox,
}

impl HardwareEncoder {
    pub fn name(self) -> &'static str {
        match self {
            Self::H264Nvenc => "h264_nvenc",
            Self::HevcNvenc => "hevc_nvenc",
            Self::Av1Nvenc => "av1_nvenc",
            Self::H264Qsv => "h264_qsv",
            Self::HevcQsv => "hevc_qsv",
            Self::Av1Qsv => "av1_qsv",
            Self::H264Amf => "h264_amf",
            Self::H264VideoToolbox => "h264_videotoolbox",
            Self::HevcVideoToolbox => "hevc_videotoolbox",
        }
    }

    pub fn supports_dimensions(self, width: u32, height: u32) -> bool {
        if width < 256 || height < 256 {
            return false;
        }
        let max_side = match self {
            Self::H264Nvenc | Self::H264Qsv | Self::H264Amf | Self::H264VideoToolbox => 4096,
            Self::HevcNvenc
            | Self::HevcQsv
            | Self::HevcVideoToolbox
            | Self::Av1Nvenc
            | Self::Av1Qsv => 8192,
        };
        width <= max_side && height <= max_side
    }

    /// Options that not every GPU supports. On a panorama they made H.264 files
    /// 10 to 20% smaller at the same VMAF, and H.265 files a few percent.
    fn extra_args(self) -> &'static [&'static str] {
        match self {
            Self::H264Nvenc | Self::HevcNvenc => &["-bf", "3", "-b_ref_mode", "middle", "-rc-lookahead", "20"],
            _ => &[],
        }
    }

    fn probe_args(self) -> &'static [&'static str] {
        match self {
            Self::H264Nvenc => &["-preset", "p4", "-rc", "vbr", "-cq", "22", "-b:v", "0", "-pix_fmt", "yuv420p"],
            Self::HevcNvenc => &["-preset", "p4", "-rc", "vbr", "-cq", "24", "-b:v", "0", "-tag:v", "hvc1", "-pix_fmt", "yuv420p"],
            Self::Av1Nvenc => &["-preset", "p4", "-rc", "vbr", "-cq", "30", "-b:v", "0", "-pix_fmt", "yuv420p"],
            Self::H264Qsv => &["-preset", "medium", "-global_quality", "22", "-pix_fmt", "nv12"],
            Self::HevcQsv => &["-preset", "medium", "-global_quality", "24", "-tag:v", "hvc1", "-pix_fmt", "nv12"],
            Self::Av1Qsv => &["-preset", "medium", "-global_quality", "30", "-pix_fmt", "nv12"],
            Self::H264Amf => &["-quality", "balanced", "-rc", "cqp", "-qp_i", "22", "-qp_p", "22", "-pix_fmt", "yuv420p"],
            Self::H264VideoToolbox => &["-q:v", "62", "-pix_fmt", "yuv420p"],
            Self::HevcVideoToolbox => &["-q:v", "62", "-tag:v", "hvc1", "-pix_fmt", "yuv420p"],
        }
    }
}

fn hw_encode_disabled() -> bool {
    std::env::var_os("RESTFRAME_NO_HW_ENCODE")
        .is_some_and(|v| !v.is_empty() && v != "0")
}

fn probe_hardware_encoder(codec: VideoCodec) -> Option<Hardware> {
    #[cfg(target_os = "macos")]
    let candidates: &[HardwareEncoder] = match codec {
        VideoCodec::H264 => &[HardwareEncoder::H264VideoToolbox],
        VideoCodec::H265 => &[HardwareEncoder::HevcVideoToolbox],
        VideoCodec::Av1 => &[],
    };
    #[cfg(not(target_os = "macos"))]
    let candidates: &[HardwareEncoder] = match codec {
        VideoCodec::H264 => &[
            HardwareEncoder::H264Nvenc,
            HardwareEncoder::H264Qsv,
            HardwareEncoder::H264Amf,
        ],
        VideoCodec::H265 => &[HardwareEncoder::HevcNvenc, HardwareEncoder::HevcQsv],
        VideoCodec::Av1 => &[HardwareEncoder::Av1Nvenc, HardwareEncoder::Av1Qsv],
    };

    for &cand in candidates {
        if !has_encoder(cand.name()) {
            continue;
        }
        let extra = cand.extra_args();
        if !extra.is_empty() && encodes(cand, extra) {
            return Some(Hardware { encoder: cand, extra });
        }
        if encodes(cand, &[]) {
            return Some(Hardware { encoder: cand, extra: &[] });
        }
    }
    None
}

/// Whether a test picture can be encoded with these options.
fn encodes(encoder: HardwareEncoder, extra: &[&str]) -> bool {
    let mut command = Command::new("ffmpeg");
    configure_background_command(&mut command);
    command
        .args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=black:s=256x256:r=30:d=0.04",
            "-frames:v",
            "1",
            "-c:v",
            encoder.name(),
        ])
        .args(encoder.probe_args())
        .args(extra)
        .args(["-f", "null", "-"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

/// Returns the first working hardware encoder for `codec`, if available and not
/// disabled via `RESTFRAME_NO_HW_ENCODE`.
pub fn hardware_encoder(codec: VideoCodec) -> Option<Hardware> {
    if hw_encode_disabled() {
        return None;
    }
    static H264: OnceLock<Option<Hardware>> = OnceLock::new();
    static H265: OnceLock<Option<Hardware>> = OnceLock::new();
    static AV1: OnceLock<Option<Hardware>> = OnceLock::new();
    match codec {
        VideoCodec::H264 => *H264.get_or_init(|| probe_hardware_encoder(VideoCodec::H264)),
        VideoCodec::H265 => *H265.get_or_init(|| probe_hardware_encoder(VideoCodec::H265)),
        VideoCodec::Av1 => *AV1.get_or_init(|| probe_hardware_encoder(VideoCodec::Av1)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hardware_encoder_dimension_limits() {
        let h264_encoders = [
            HardwareEncoder::H264Nvenc,
            HardwareEncoder::H264Qsv,
            HardwareEncoder::H264Amf,
            HardwareEncoder::H264VideoToolbox,
        ];
        for enc in h264_encoders {
            assert!(!enc.supports_dimensions(254, 256), "{enc:?}");
            assert!(!enc.supports_dimensions(256, 254), "{enc:?}");
            assert!(enc.supports_dimensions(256, 256), "{enc:?}");
            assert!(enc.supports_dimensions(4096, 4096), "{enc:?}");
            assert!(!enc.supports_dimensions(4098, 2160), "{enc:?}");
            assert!(!enc.supports_dimensions(2160, 4098), "{enc:?}");
        }

        let wide_encoders = [
            HardwareEncoder::HevcNvenc,
            HardwareEncoder::HevcQsv,
            HardwareEncoder::HevcVideoToolbox,
            HardwareEncoder::Av1Nvenc,
            HardwareEncoder::Av1Qsv,
        ];
        for enc in wide_encoders {
            assert!(!enc.supports_dimensions(254, 256), "{enc:?}");
            assert!(enc.supports_dimensions(256, 256), "{enc:?}");
            assert!(enc.supports_dimensions(4098, 2160), "{enc:?}");
            assert!(enc.supports_dimensions(8192, 8192), "{enc:?}");
            assert!(!enc.supports_dimensions(8194, 4320), "{enc:?}");
            assert!(!enc.supports_dimensions(4320, 8194), "{enc:?}");
        }
    }

    #[test]
    #[ignore = "requires FFmpeg on PATH"]
    fn probes_hardware_encoders_cleanly() {
        for codec in [VideoCodec::H264, VideoCodec::H265, VideoCodec::Av1] {
            println!("{codec:?} -> {:?}", hardware_encoder(codec));
        }
    }

    #[test]
    fn parses_ffmpeg_encoder_list() {
        let sample = "\
Encoders:
 V..... = Video
 ------
 V....D libsvtav1            SVT-AV1(Scalable Video Technology for AV1) encoder (codec av1)
 V....D libx264              libx264 H.264 / AVC / MPEG-4 AVC / MPEG-4 part 10 (codec h264)
 V....D libx265              libx265 H.265 / HEVC (codec hevc)
 VFS... prores_ks            Apple ProRes (iCodec Pro) (codec prores)
 V....D libwebp_anim         libwebp WebP image (codec webp)
 V..... gif                  GIF (Graphics Interchange Format)
";
        let parsed = parse_encoders(sample);
        for name in ["libx264", "libx265", "libsvtav1", "libwebp_anim", "prores_ks", "gif"] {
            assert!(parsed.contains(name), "missing {name}");
        }
        assert!(!parsed.contains("no_such_codec"));
    }

    #[test]
    fn each_ffmpeg_gets_an_option_it_accepts() {
        let args = |text: &str| FrameSync::Constant.args_for(parse_codec_version(text));
        let dated = "ffmpeg version 2022-05-23-git-6076dbcb55-full_build Copyright (c) 2000-2022\n\
            libavutil      57. 25.100 / 57. 25.100\nlibavcodec     59. 28.100 / 59. 28.100\n";
        assert_eq!(args(dated), ["-vsync", "cfr"]);
        let current = "ffmpeg version 9.1-essentials_build Copyright (c) 2000-2026\r\n\
            libavutil      61. 19.100 / 61. 19.100\r\nlibavcodec     63. 24.100 / 63. 24.100\r\n";
        assert_eq!(args(current), ["-fps_mode", "cfr"]);
        assert_eq!(args("something else"), ["-fps_mode", "cfr"]);
        assert_eq!(FrameSync::Variable.args_for(Some(60)), ["-fps_mode", "vfr"]);
    }

    #[test]
    #[ignore = "requires FFmpeg on PATH"]
    fn the_installed_ffmpeg_accepts_the_options() {
        println!("libavcodec {:?}: {:?}", codec_version(), FrameSync::Constant.args());
        assert!(codec_version().is_some());
        for sync in [FrameSync::Constant, FrameSync::Variable] {
            let output = Command::new("ffmpeg")
                .args(["-v", "error", "-f", "lavfi", "-i", "color=d=0.1"])
                .args(sync.args()).args(["-f", "null", "-"]).output().unwrap();
            assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        }
    }
}
