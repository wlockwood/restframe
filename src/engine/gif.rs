//! Writes animated GIFs with one palette for the whole clip.
//!
//! The palette comes from a sample of the frames, so that the rest can be
//! encoded as they are drawn, many at once, without keeping them all in memory.

use std::borrow::Cow;
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;

use rayon::prelude::*;

use super::export::ExportQuality;
use super::ordered::Ordered;
use super::pipeline::FrameBuffer;

/// Browsers slow down anything faster than this.
pub(super) const MAX_FPS: f32 = 50.0;
/// Frames that the palette is made from.
pub(super) const SAMPLES: usize = 16;

/// Bits of each channel that the colour lookup distinguishes.
const BITS: usize = 7;

#[derive(Clone, Copy)]
struct Look {
    /// Colours, including the one that stands for transparency.
    colors: usize,
    /// Strength of the dither pattern. Higher is weaker.
    bayer_scale: u32,
    /// How far each channel of a pixel may be from what is already on screen
    /// before it is drawn again. Noise below this costs nothing.
    tolerance: u8,
}

impl Look {
    fn of(quality: ExportQuality) -> Self {
        let (colors, bayer_scale, tolerance) = match quality {
            ExportQuality::High => (256, 2, 1),
            ExportQuality::Balanced => (256, 3, 2),
            ExportQuality::Compact => (128, 5, 5),
        };
        Self { colors, bayer_scale, tolerance }
    }
}

/// Counts the colours of sample frames.
pub(super) struct PaletteBuilder {
    look: Look,
    bins: Vec<Bin>,
    last: Vec<u8>,
}

#[derive(Clone, Copy, Default)]
struct Bin {
    sum: [u64; 3],
    count: u64,
}

impl PaletteBuilder {
    const BITS: usize = 6;

    pub fn new(quality: ExportQuality) -> Self {
        Self { look: Look::of(quality), bins: vec![Bin::default(); 1 << (3 * Self::BITS)], last: Vec::new() }
    }

    /// Count what changed since the last sample, so that a still background does
    /// not take the colours of what moves in front of it.
    pub fn add(&mut self, frame: &FrameBuffer) {
        const MOST: usize = 1 << 20;
        let pixels = frame.data.as_chunks::<4>().0;
        let known = self.last.len() == frame.data.len();
        let last = self.last.as_chunks::<4>().0;
        // An odd step does not stay in the same columns.
        let step = (pixels.len() / MOST) | 1;
        for i in (0..pixels.len()).step_by(step) {
            let [r, g, b, a] = pixels[i];
            if a < 128 || known && last[i] == pixels[i] {
                continue;
            }
            let cell = |v: u8| usize::from(v) >> (8 - Self::BITS);
            let bin = &mut self.bins[cell(r) << (2 * Self::BITS) | cell(g) << Self::BITS | cell(b)];
            bin.count += 1;
            for (sum, v) in bin.sum.iter_mut().zip([r, g, b]) {
                *sum += u64::from(v);
            }
        }
        self.last.clone_from(&frame.data);
    }

    pub fn build(self) -> Palette {
        let mut points: Vec<Point> = self.bins.iter().filter(|bin| bin.count > 0).map(|bin| Point {
            color: bin.sum.map(|sum| sum as f32 / bin.count as f32),
            // Rare colours, such as sparks, should not all be lost to common ones.
            weight: (bin.count as f32).sqrt(),
        }).collect();
        let centers = refine(&points, split(&mut points.clone(), self.look.colors - 1));
        points.clear();
        Palette::new(centers.iter().map(|c| c.map(|v| v.round().clamp(0.0, 255.0) as u8)).collect(), self.look)
    }
}

#[derive(Clone, Copy)]
struct Point {
    color: [f32; 3],
    weight: f32,
}

fn mean(points: &[Point]) -> [f32; 3] {
    let weight: f64 = points.iter().map(|p| f64::from(p.weight)).sum();
    [0, 1, 2].map(|c| (points.iter().map(|p| f64::from(p.weight * p.color[c])).sum::<f64>() / weight) as f32)
}

/// The squared error of showing `points` in one colour, and the channel that
/// contributes most to it.
fn spread(points: &[Point]) -> (f64, usize) {
    let mean = mean(points);
    let errors = [0, 1, 2].map(|c| points.iter().map(|p| f64::from(p.weight * (p.color[c] - mean[c]).powi(2))).sum::<f64>());
    let widest = (0..3).max_by(|&a, &b| errors[a].total_cmp(&errors[b])).unwrap_or(0);
    (errors.iter().sum(), widest)
}

/// Divide the colours into groups, always splitting the one with the largest
/// error where that helps most.
fn split(points: &mut [Point], count: usize) -> Vec<[f32; 3]> {
    if points.is_empty() {
        return vec![[0.0; 3]];
    }
    let mut groups = vec![(0..points.len(), spread(points))];
    while groups.len() < count {
        let Some(worst) = (0..groups.len()).filter(|&g| groups[g].0.len() > 1 && groups[g].1.0 > 0.0)
            .max_by(|&a, &b| groups[a].1.0.total_cmp(&groups[b].1.0)) else { break };
        let (range, (_, channel)) = groups.swap_remove(worst);
        let group = &mut points[range.clone()];
        group.sort_by(|a, b| a.color[channel].total_cmp(&b.color[channel]));
        let total = group.iter().fold((0.0, 0.0), |(w, s), p| (w + f64::from(p.weight), s + f64::from(p.weight * p.color[channel])));
        let (mut left, mut best) = ((0.0, 0.0), (f64::MIN, 1));
        for (i, p) in group[..group.len() - 1].iter().enumerate() {
            left = (left.0 + f64::from(p.weight), left.1 + f64::from(p.weight * p.color[channel]));
            let gain = left.1 * left.1 / left.0 + (total.1 - left.1).powi(2) / (total.0 - left.0).max(1e-9);
            if gain > best.0 {
                best = (gain, i + 1);
            }
        }
        let middle = range.start + best.1;
        for part in [range.start..middle, middle..range.end] {
            let error = spread(&points[part.clone()]);
            groups.push((part, error));
        }
    }
    groups.into_iter().map(|(range, _)| mean(&points[range])).collect()
}

fn nearest(centers: &[[f32; 3]], color: [f32; 3]) -> usize {
    let mut best = (f32::MAX, 0);
    for (i, c) in centers.iter().enumerate() {
        let distance = (c[0] - color[0]).powi(2) + (c[1] - color[1]).powi(2) + (c[2] - color[2]).powi(2);
        if distance < best.0 {
            best = (distance, i);
        }
    }
    best.1
}

/// Move every colour to the middle of the points that are nearest to it.
fn refine(points: &[Point], mut centers: Vec<[f32; 3]>) -> Vec<[f32; 3]> {
    for _ in 0..8 {
        let owners: Vec<usize> = points.par_iter().with_min_len(512).map(|p| nearest(&centers, p.color)).collect();
        let mut sums = vec![([0.0f64; 3], 0.0f64); centers.len()];
        for (point, owner) in points.iter().zip(owners) {
            let (sum, weight) = &mut sums[owner];
            *weight += f64::from(point.weight);
            for (sum, v) in sum.iter_mut().zip(point.color) {
                *sum += f64::from(point.weight * v);
            }
        }
        for (center, (sum, weight)) in centers.iter_mut().zip(sums) {
            if weight > 0.0 {
                *center = sum.map(|sum| (sum / weight) as f32);
            }
        }
    }
    centers
}

pub(super) struct Palette {
    colors: Vec<[u8; 3]>,
    /// The nearest colour to each combination of the top bits.
    nearest: Vec<u8>,
    look: Look,
}

impl Palette {
    fn new(colors: Vec<[u8; 3]>, look: Look) -> Self {
        let centers: Vec<_> = colors.iter().map(|c| c.map(f32::from)).collect();
        let middle = |cell: usize| ((cell << (8 - BITS)) as f32) + ((1 << (8 - BITS)) - 1) as f32 / 2.0;
        let mask = (1 << BITS) - 1;
        let nearest = (0..1usize << (3 * BITS)).into_par_iter().with_min_len(1 << BITS).map(|cell| {
            nearest(&centers, [middle(cell >> (2 * BITS)), middle(cell >> BITS & mask), middle(cell & mask)]) as u8
        }).collect();
        Self { colors, nearest, look }
    }

    fn transparent(&self) -> u8 {
        (self.look.colors - 1) as u8
    }

    fn bytes(&self) -> Vec<u8> {
        let mut bytes = self.colors.concat();
        bytes.resize(self.look.colors * 3, 0);
        bytes
    }
}

/// An 8 by 8 ordered dither pattern, the same as FFmpeg's.
fn bayer(scale: u32) -> [[i16; 8]; 8] {
    std::array::from_fn(|y| std::array::from_fn(|x| {
        let (q, p) = (x ^ y, y);
        let value = (p & 4) >> 2 | (q & 4) >> 1 | (p & 2) << 1 | (q & 2) << 2 | (p & 1) << 4 | (q & 1) << 5;
        (value >> scale) as i16 - (1 << (5 - scale))
    }))
}

/// Pixels as palette entries, where the transparent one leaves the screen as it is.
struct Picture {
    pixels: Vec<u8>,
    /// Empty the screen afterwards, because the next frame has to remove something.
    clear: bool,
    delay: u16,
}

pub(super) struct GifWriter {
    size: (usize, usize),
    fps: f64,
    palette: Palette,
    dither: [[i16; 8]; 8],
    /// What a viewer shows by now.
    shown: Vec<u8>,
    /// Waits for the next frame, which may need it to empty the screen.
    pending: Option<Picture>,
    frames: usize,
    parts: Ordered<Picture>,
}

impl GifWriter {
    pub fn new(path: &Path, size: (u32, u32), fps: f32, palette: Palette, encoded: Arc<AtomicUsize>) -> Result<Self, String> {
        let (Ok(w), Ok(h)) = (u16::try_from(size.0), u16::try_from(size.1)) else {
            return Err(format!("GIF cannot be larger than 65535 px (got {} × {} px)", size.0, size.1));
        };
        let transparent = palette.transparent();
        let file = File::create(path).map_err(|e| format!("Could not create {}: {e}", path.display()))?;
        let failed = |e: gif::EncodingError| format!("Could not write the GIF: {e}");
        let mut encoder = gif::Encoder::new(BufWriter::with_capacity(1 << 20, file), w, h, &palette.bytes()).map_err(failed)?;
        encoder.set_repeat(gif::Repeat::Infinite).map_err(failed)?;
        let mut encoder = Some(encoder);
        let threads = thread::available_parallelism().map_or(1, usize::from);
        let parts = Ordered::new((threads * 3 / 4).clamp(1, 24), move |picture| Ok(compress(&picture, w, transparent)), move |frame: Option<gif::Frame>| {
            match frame {
                Some(frame) => {
                    encoder.as_mut().expect("open until the end").write_lzw_pre_encoded_frame(&frame).map_err(failed)?;
                    encoded.fetch_add(1, Ordering::Relaxed);
                }
                // Dropping it would hide a full disk.
                None => if let Some(encoder) = encoder.take() {
                    let file = encoder.into_inner().map_err(failed)?;
                    file.into_inner().map_err(|e| format!("Could not write the GIF: {e}"))?;
                }
            }
            Ok(())
        });
        let size = (usize::from(w), usize::from(h));
        Ok(Self {
            size,
            fps: f64::from(fps),
            dither: bayer(palette.look.bayer_scale),
            palette,
            shown: vec![transparent; size.0 * size.1],
            pending: None,
            frames: 0,
            parts,
        })
    }

    pub fn push(&mut self, frame: &FrameBuffer) -> Result<(), String> {
        let (mut pixels, mut clears) = self.draw(frame);
        if clears {
            self.shown.fill(self.palette.transparent());
            (pixels, _) = self.draw(frame);
        }
        // Times are in hundredths of a second. Rounding them, and not the
        // delays, keeps the speed right.
        let time = |frame: usize| (frame as f64 * 100.0 / self.fps).round() as usize;
        let delay = (time(self.frames + 1) - time(self.frames)).clamp(1, usize::from(u16::MAX)) as u16;
        self.frames += 1;
        clears &= self.pending.is_some();
        if let Some(mut last) = self.pending.replace(Picture { pixels, clear: false, delay }) {
            last.clear = clears;
            self.parts.submit(last)?;
        }
        self.parts.check()
    }

    /// Update what is shown, and return the changes. If something has to become
    /// transparent again the second value is true, and the result is no use.
    fn draw(&mut self, frame: &FrameBuffer) -> (Vec<u8>, bool) {
        const ROWS: usize = 16;
        let (w, palette, dither) = (self.size.0, &self.palette, &self.dither);
        let (transparent, tolerance) = (palette.transparent(), palette.look.tolerance);
        let mut pixels = vec![transparent; self.shown.len()];
        let clears = pixels.par_chunks_mut(w * ROWS)
            .zip(self.shown.par_chunks_mut(w * ROWS))
            .zip(frame.data.par_chunks(w * ROWS * 4))
            .map(|((out, shown), source)| {
                let mut clears = false;
                for (i, ((out, shown), &[r, g, b, a])) in out.iter_mut().zip(shown).zip(source.as_chunks::<4>().0).enumerate() {
                    if a < 128 {
                        clears |= *shown != transparent;
                        continue;
                    }
                    if *shown != transparent {
                        let [x, y, z] = palette.colors[usize::from(*shown)];
                        if r.abs_diff(x).max(g.abs_diff(y)).max(b.abs_diff(z)) <= tolerance {
                            continue;
                        }
                    }
                    let shift = dither[(i / w) & 7][(i % w) & 7];
                    let cell = |v: u8| (i16::from(v) + shift).clamp(0, 255) as usize >> (8 - BITS);
                    let index = palette.nearest[cell(r) << (2 * BITS) | cell(g) << BITS | cell(b)];
                    if index != *shown {
                        *shown = index;
                        *out = index;
                    }
                }
                clears
            })
            .reduce(|| false, |a, b| a | b);
        (pixels, clears)
    }

    /// Write the last frames. See [`Ordered::finish`].
    pub fn finish(mut self, waiting: impl FnMut() -> Result<(), String>) -> Result<(), String> {
        if let Some(last) = self.pending.take() {
            self.parts.submit(last)?;
        }
        self.parts.finish(waiting)
    }
}

/// Crop a picture to what changed, and compress it.
fn compress(picture: &Picture, w: u16, transparent: u8) -> gif::Frame<'static> {
    let width = usize::from(w);
    let rows = || picture.pixels.chunks_exact(width);
    let drawn = |row: &[u8]| row.iter().any(|&pixel| pixel != transparent);
    let height = picture.pixels.len() / width;
    // Emptying the screen only affects the area of the frame.
    let area = if picture.clear { Some((0, 0, width, height)) } else {
        rows().position(drawn).map(|top| {
            let bottom = height - rows().rev().position(drawn).unwrap_or(0);
            let (mut left, mut right) = (width, 0);
            for row in rows().take(bottom).skip(top) {
                left = row[..left].iter().position(|&p| p != transparent).unwrap_or(left);
                right = right + row[right..].iter().rposition(|&p| p != transparent).map_or(0, |at| at + 1);
            }
            (left, top, right, bottom)
        })
    };
    // Even a frame without changes takes its time.
    let (left, top, right, bottom) = area.unwrap_or((0, 0, 1, 1));
    let mut pixels = Vec::with_capacity((right - left) * (bottom - top));
    rows().take(bottom).skip(top).for_each(|row| pixels.extend_from_slice(&row[left..right]));
    let mut frame = gif::Frame {
        delay: picture.delay,
        dispose: if picture.clear { gif::DisposalMethod::Background } else { gif::DisposalMethod::Keep },
        transparent: Some(transparent),
        left: left as u16,
        top: top as u16,
        width: (right - left) as u16,
        height: (bottom - top) as u16,
        buffer: Cow::Owned(pixels),
        ..gif::Frame::default()
    };
    frame.make_lzw_pre_encoded();
    frame
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(frames: &[FrameBuffer], fps: f32, quality: ExportQuality) -> Vec<(u16, Vec<u8>)> {
        let path = crate::engine::leftovers::temp_path("restframe_test_", ".gif");
        let size = (frames[0].width, frames[0].height);
        let mut palette = PaletteBuilder::new(quality);
        frames.iter().for_each(|frame| palette.add(frame));
        let encoded = Arc::new(AtomicUsize::new(0));
        let mut writer = GifWriter::new(&path, size, fps, palette.build(), Arc::clone(&encoded)).unwrap();
        frames.iter().for_each(|frame| writer.push(frame).unwrap());
        writer.finish(|| Ok(())).unwrap();
        assert_eq!(encoded.load(Ordering::Relaxed), frames.len());
        let shown = play(&path, size);
        std::fs::remove_file(path).unwrap();
        shown
    }

    /// What a viewer shows for each frame, and for how long.
    fn play(path: &Path, (w, h): (u32, u32)) -> Vec<(u16, Vec<u8>)> {
        let mut options = gif::DecodeOptions::new();
        options.set_color_output(gif::ColorOutput::RGBA);
        let mut decoder = options.read_info(File::open(path).unwrap()).unwrap();
        assert_eq!((u32::from(decoder.width()), u32::from(decoder.height())), (w, h));
        let mut screen = vec![0u8; (w * h * 4) as usize];
        let mut shown = Vec::new();
        while let Some(frame) = decoder.read_next_frame().unwrap() {
            let at = |i: usize| {
                let (x, y) = (i % usize::from(frame.width), i / usize::from(frame.width));
                ((y + usize::from(frame.top)) * w as usize + x + usize::from(frame.left)) * 4
            };
            for (i, pixel) in frame.buffer.as_chunks::<4>().0.iter().enumerate().filter(|(_, pixel)| pixel[3] > 0) {
                screen[at(i)..at(i) + 4].copy_from_slice(pixel);
            }
            shown.push((frame.delay, screen.clone()));
            if frame.dispose == gif::DisposalMethod::Background {
                (0..frame.buffer.len() / 4).for_each(|i| screen[at(i)..at(i) + 4].fill(0));
            }
        }
        shown
    }

    fn picture(w: u32, h: u32, color: impl Fn(u32, u32) -> [u8; 4]) -> FrameBuffer {
        FrameBuffer::from_rgba8_vec(w, h, (0..w * h).flat_map(|i| color(i % w, i / w)).collect())
    }

    #[test]
    fn a_gif_shows_what_was_drawn() {
        // A bright square that moves over a gradient, on an odd size.
        let frames: Vec<_> = (0..9).map(|n| picture(61, 43, |x, y| {
            if (n * 5..n * 5 + 12).contains(&x) && (10..25).contains(&y) { [250, 90, 20, 255] } else { [x as u8 * 2, y as u8 * 3, 60, 255] }
        })).collect();
        for quality in [ExportQuality::High, ExportQuality::Balanced, ExportQuality::Compact] {
            let shown = write(&frames, 30.0, quality);
            assert_eq!(shown.len(), frames.len());
            for (n, (frame, (_, shown))) in frames.iter().zip(&shown).enumerate() {
                let error: u64 = frame.data.iter().zip(shown).map(|(&a, &b)| u64::from(a.abs_diff(b)).pow(2)).sum();
                let error = error as f64 / frame.data.len() as f64;
                assert!(error < 40.0, "{quality:?} frame {n}: mean squared error {error}");
            }
            // 30 fps is not a whole number of hundredths.
            assert_eq!(shown.iter().map(|(delay, _)| u32::from(*delay)).sum::<u32>(), 30);
        }
    }

    #[test]
    fn what_becomes_transparent_disappears() {
        let bar = |at: u32| picture(20, 6, move |x, _| if (at..at + 4).contains(&x) { [200, 30, 30, 255] } else { [0; 4] });
        let frames = [bar(0), bar(0), bar(9), bar(2), picture(20, 6, |_, _| [0; 4]), bar(16)];
        let shown = write(&frames, 10.0, ExportQuality::Balanced);
        assert_eq!(shown.len(), frames.len());
        for (n, (frame, (delay, shown))) in frames.iter().zip(&shown).enumerate() {
            assert_eq!(*delay, 10);
            let visible = |data: &[u8]| data.as_chunks::<4>().0.iter().map(|p| p[3] > 127).collect::<Vec<_>>();
            assert_eq!(visible(&frame.data), visible(shown), "frame {n}");
        }
    }

    #[test]
    fn few_colors_are_kept_exactly() {
        let colors = [[0, 0, 0, 255], [255, 255, 255, 255], [200, 16, 46, 255], [3, 60, 120, 255]];
        let mut palette = PaletteBuilder::new(ExportQuality::Balanced);
        palette.add(&picture(8, 8, |x, y| colors[((x + y) % 4) as usize]));
        let mut found = palette.build().colors;
        found.sort();
        let mut expected = colors.map(|[r, g, b, _]| [r, g, b]);
        expected.sort();
        assert_eq!(found, expected);
    }
}
