//! Command-line options that depend on which FFmpeg is installed.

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

#[cfg(test)]
mod tests {
    use super::*;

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
