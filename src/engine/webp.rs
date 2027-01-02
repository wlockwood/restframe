//! Writes animated WebP.
//!
//! libwebp uses one thread, so FFmpeg encodes short pieces of the clip side by
//! side, and the pieces are joined here without encoding them again.

use std::fs::File;
use std::io::{self, BufWriter, Seek, SeekFrom, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use crossbeam_channel::{Receiver, RecvTimeoutError, Sender};

use super::export::{ExportQuality, ExportSpeed};
use super::ordered::Ordered;
use super::pipeline::FrameBuffer;

/// Every piece starts with a whole picture, which makes the file 1 or 2% larger.
const PIECE: usize = 16;
const CANCELLED: &str = "Export cancelled by user";

#[derive(Clone)]
struct Settings {
    size: (u32, u32),
    fps: f32,
    quality: &'static str,
    effort: &'static str,
}

/// Frames that are encoded together. They arrive while they are encoded.
struct Piece {
    first: usize,
    frames: Receiver<Vec<u8>>,
}

struct Encoded {
    frames: usize,
    has_alpha: bool,
    pictures: Vec<u8>,
}

pub(super) struct WebpWriter {
    opaque: bool,
    frame_bytes: usize,
    frames: usize,
    piece: Option<Sender<Vec<u8>>>,
    used: Receiver<Vec<u8>>,
    /// Buffers that can still be allocated.
    spare: usize,
    stop: Arc<AtomicBool>,
    parts: Ordered<Piece>,
}

impl WebpWriter {
    /// Only a clip that is `opaque` can be divided. A piece cannot remove what
    /// the one before it left on the screen.
    pub fn new(
        path: &Path,
        size: (u32, u32),
        fps: f32,
        (quality, speed): (ExportQuality, ExportSpeed),
        opaque: bool,
        encoded: Arc<AtomicUsize>,
    ) -> Result<Self, String> {
        const MEMORY: usize = 1 << 30;
        let settings = Settings {
            size,
            fps,
            quality: match quality {
                ExportQuality::High => "85",
                ExportQuality::Balanced => "75",
                ExportQuality::Compact => "60",
            },
            effort: match speed {
                ExportSpeed::Fast => "1",
                ExportSpeed::Balanced => "2",
                ExportSpeed::Small => "4",
            },
        };
        let frame_bytes = size.0 as usize * size.1 as usize * 4;
        let cores = thread::available_parallelism().map_or(1, usize::from);
        let threads = if opaque { (cores / 2).clamp(1, 16) } else { 1 };
        let spare = (MEMORY / frame_bytes.max(1)).clamp(4, PIECE * threads);
        let (recycle, used) = crossbeam_channel::unbounded();
        let stop = Arc::new(AtomicBool::new(false));
        let encoder_stop = Arc::clone(&stop);
        let file = File::create(path).map_err(|e| format!("Could not create {}: {e}", path.display()))?;
        let mut file = Joined::new(BufWriter::new(file), size).map_err(|e| format!("Could not write the WebP: {e}"))?;
        let parts = Ordered::new(
            threads,
            move |piece| encode(&settings, &piece, &recycle, &encoder_stop),
            move |piece: Option<Encoded>| {
                match piece {
                    Some(piece) => file.add(&piece).map(|()| {
                        encoded.fetch_add(piece.frames, Ordering::Relaxed);
                    }),
                    None => file.finish(),
                }.map_err(|e| format!("Could not write the WebP: {e}"))
            },
        );
        Ok(Self { opaque, frame_bytes, frames: 0, piece: None, used, spare, stop, parts })
    }

    /// `waiting` is called if all encoders are busy, and can give up.
    pub fn push(&mut self, frame: &FrameBuffer, mut waiting: impl FnMut() -> Result<(), String>) -> Result<(), String> {
        self.parts.check()?;
        let mut buffer = match self.used.try_recv() {
            Ok(buffer) => buffer,
            Err(_) if self.spare > 0 => {
                self.spare -= 1;
                Vec::with_capacity(self.frame_bytes)
            }
            Err(_) => loop {
                waiting()?;
                self.parts.check()?;
                if let Ok(buffer) = self.used.recv_timeout(Duration::from_millis(50)) {
                    break buffer;
                }
            },
        };
        buffer.clear();
        buffer.extend_from_slice(frame.as_rgba8());
        if self.opaque {
            buffer.as_chunks_mut::<4>().0.iter_mut().for_each(|pixel| pixel[3] = 255);
        }
        if self.piece.is_none() || self.opaque && self.frames.is_multiple_of(PIECE) {
            let (sender, frames) = crossbeam_channel::unbounded();
            // Closing the last piece lets its encoder finish.
            self.piece = None;
            self.parts.submit(Piece { first: self.frames, frames })?;
            self.piece = Some(sender);
        }
        self.frames += 1;
        // If the encoder gave up, the next check says why.
        let _ = self.piece.as_ref().expect("just opened").send(buffer);
        Ok(())
    }

    /// Write the last frames. See [`Ordered::finish`].
    pub fn finish(mut self, waiting: impl FnMut() -> Result<(), String>) -> Result<(), String> {
        self.piece = None;
        self.parts.finish(waiting)
    }
}

impl Drop for WebpWriter {
    fn drop(&mut self) {
        // The encoders are waited for next, so they should not go on for long.
        self.stop.store(true, Ordering::Relaxed);
        self.piece = None;
    }
}

fn encode(settings: &Settings, piece: &Piece, recycle: &Sender<Vec<u8>>, stop: &AtomicBool) -> Result<Encoded, String> {
    let (w, h) = settings.size;
    let mut command = Command::new("ffmpeg");
    crate::priority::configure_background_command(&mut command);
    let mut child = command
        .args(["-nostats", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", &format!("{w}x{h}")])
        .args(["-framerate", &format!("{:.6}", settings.fps), "-i", "-", "-c:v", "libwebp_anim", "-lossless", "0"])
        .args(["-q:v", settings.quality, "-compression_level", settings.effort, "-loop", "0", "-f", "webp", "-"])
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Failed to spawn FFmpeg: {e}. Ensure FFmpeg is installed and accessible."))?;
    let mut input = child.stdin.take().expect("FFmpeg input uses stdin");
    let mut frames = 0;
    let fed = loop {
        if stop.load(Ordering::Relaxed) {
            break Err(io::Error::other(CANCELLED));
        }
        match piece.frames.recv_timeout(Duration::from_millis(50)) {
            Ok(frame) => {
                let written = input.write_all(&frame);
                let _ = recycle.send(frame);
                if written.is_err() {
                    break written;
                }
                frames += 1;
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break Ok(()),
        }
    };
    drop(input);
    if stop.load(Ordering::Relaxed) {
        let _ = child.kill();
        let _ = child.wait();
        return Err(CANCELLED.into());
    }
    // FFmpeg only writes once it has every frame, so this cannot get stuck above.
    let output = child.wait_with_output().map_err(|e| format!("Failed to wait for FFmpeg: {e}"))?;
    let said = String::from_utf8_lossy(&output.stderr).trim().to_string();
    if !output.status.success() {
        return Err(format!("FFmpeg encoding failed ({}): {said}", output.status));
    }
    fed.map_err(|e| format!("FFmpeg stopped taking frames ({e}) {said}"))?;
    let time = |frame: usize| (frame as f64 * 1000.0 / f64::from(settings.fps)).round() as u32;
    let length = time(piece.first + frames) - time(piece.first);
    let (pictures, has_alpha) = pictures(&output.stdout, settings.size, length).ok_or("FFmpeg made a WebP that could not be read")?;
    Ok(Encoded { frames, has_alpha, pictures })
}

const ALPHA: u8 = 0x10;
const ANIMATION: u8 = 0x02;

fn u24(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], 0])
}

/// The `ANMF` chunks of a WebP, which last `length` milliseconds in total, and
/// whether any of them has transparency. If all its frames look the same the
/// file is not animated, and becomes a single chunk.
fn pictures(file: &[u8], (w, h): (u32, u32), length: u32) -> Option<(Vec<u8>, bool)> {
    const DURATION: usize = 8 + 12;
    if file.get(..4)? != b"RIFF" || file.get(8..12)? != b"WEBP" {
        return None;
    }
    let (mut at, mut found, mut alpha) = (12, Vec::with_capacity(file.len()), false);
    let (mut last, mut before) = (None, 0);
    let mut still = Vec::new();
    while let Some(head) = file.get(at..at + 8) {
        let size = u32::from_le_bytes(head[4..].try_into().ok()?) as usize;
        let end = at + 8 + size + size % 2;
        let chunk = file.get(at..end)?;
        match &head[..4] {
            b"VP8X" => alpha |= *chunk.get(8)? & ALPHA != 0,
            b"ANMF" => {
                if let Some(last) = last {
                    before += u24(&found[last + DURATION..]);
                }
                last = Some(found.len());
                chunk.get(..DURATION + 4)?;
                found.extend_from_slice(chunk);
            }
            b"ALPH" | b"VP8 " | b"VP8L" => {
                alpha |= &head[..4] != b"VP8 ";
                still.extend_from_slice(chunk);
            }
            _ => {}
        }
        at = end;
    }
    if last.is_none() && !still.is_empty() {
        const REPLACE: u8 = 0x02;
        found.extend_from_slice(b"ANMF");
        found.extend_from_slice(&(16 + still.len() as u32).to_le_bytes());
        for value in [0, 0, w - 1, h - 1, length] {
            found.extend_from_slice(&value.to_le_bytes()[..3]);
        }
        found.push(REPLACE);
        found.append(&mut still);
        last = Some(0);
    }
    // libwebp guesses how long the last picture lasts, and every piece rounds
    // its times from zero. This keeps the whole clip at the right speed.
    let duration = last? + DURATION;
    found[duration..duration + 3].copy_from_slice(&length.saturating_sub(before).max(1).to_le_bytes()[..3]);
    Some((found, alpha))
}

/// A WebP file whose pictures come from several others.
struct Joined<W> {
    file: W,
    bytes: u64,
    flags: u8,
}

impl<W: Write + Seek> Joined<W> {
    fn new(mut file: W, (w, h): (u32, u32)) -> io::Result<Self> {
        file.write_all(b"RIFF\0\0\0\0WEBPVP8X\x0a\0\0\0\0\0\0\0")?;
        file.write_all(&(w - 1).to_le_bytes()[..3])?;
        file.write_all(&(h - 1).to_le_bytes()[..3])?;
        // White behind transparency, as libwebp has it, and repeating forever.
        file.write_all(b"ANIM\x06\0\0\0\xff\xff\xff\xff\0\0")?;
        Ok(Self { file, bytes: 44, flags: ANIMATION })
    }

    fn add(&mut self, piece: &Encoded) -> io::Result<()> {
        self.flags |= if piece.has_alpha { ALPHA } else { 0 };
        self.bytes += piece.pictures.len() as u64;
        self.file.write_all(&piece.pictures)
    }

    fn finish(&mut self) -> io::Result<()> {
        let size = u32::try_from(self.bytes - 8).map_err(|_| io::Error::other("it is larger than 4 GB"))?;
        self.file.seek(SeekFrom::Start(4))?;
        self.file.write_all(&size.to_le_bytes())?;
        self.file.seek(SeekFrom::Start(20))?;
        self.file.write_all(&[self.flags])?;
        self.file.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(name: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut chunk = [name, &(body.len() as u32).to_le_bytes()[..], body].concat();
        chunk.resize(chunk.len().next_multiple_of(2), 0);
        chunk
    }

    fn file(chunks: &[Vec<u8>]) -> Vec<u8> {
        let body = chunks.concat();
        [b"RIFF", &(body.len() as u32 + 4).to_le_bytes()[..], b"WEBP", &body].concat()
    }

    #[test]
    fn pieces_keep_their_total_length() {
        let picture = |duration: u8| chunk(b"ANMF", &[&[0; 12][..], &[duration, 0, 0, 0], b"VP8 \x02\0\0\0ab"].concat());
        let source = file(&[chunk(b"VP8X", &[0x12, 0, 0, 0, 9, 0, 0, 9, 0, 0]), chunk(b"ANIM", &[0; 6]), picture(33), picture(34), picture(7)]);
        let (found, alpha) = pictures(&source, (10, 10), 100).unwrap();
        assert!(alpha);
        assert_eq!(found, [picture(33), picture(34), picture(33)].concat());
        assert!(pictures(&source[..source.len() - 3], (10, 10), 100).is_none_or(|(found, _)| found.len() == 2 * picture(0).len()));
        assert!(pictures(b"GIF89a", (10, 10), 100).is_none());
    }

    #[test]
    fn a_still_picture_becomes_part_of_the_animation() {
        let (found, alpha) = pictures(&file(&[chunk(b"VP8 ", b"abc")]), (300, 2), 500).unwrap();
        assert!(!alpha);
        let head = [0, 0, 0, 0, 0, 0, 43, 1, 0, 1, 0, 0, 244, 1, 0, 2];
        assert_eq!(found, chunk(b"ANMF", &[&head[..], &chunk(b"VP8 ", b"abc")].concat()));
    }
}
